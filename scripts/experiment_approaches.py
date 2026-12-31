"""Isolated approach-comparison benchmark for Voice-Agent bridge fixes (Problems 2-7).

Runs with zero third-party dependencies, zero `.env` secrets, and zero real `agy`
quota usage by exercising mocked subprocesses and an ephemeral loopback
`AntigravityServiceServer`.

Comparisons (3 approaches each):
  - Problem 2: False HTTP 200 success on CLI failure (A1 vs A2 vs A3)
  - Problem 4: Orphan child pipes on timeout / cancel (B1 vs B2 vs B3)
  - Problem 5: default_conversation_id race & /reset resurrection (C1 vs C2 vs C3)

Synced checks:
  - Problem 3: Prompt validation (NUL -> 400, oversized UTF-8 -> 413)
  - Problem 6: Liveness (/health 200) vs readiness (/ready 503 after upstream failures)
  - Problem 7: Deeply nested JSON (400), Transfer-Encoding (501), invalid env (ValueError)
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from voice_agent.providers.agents.antigravity import (
    _SUCCESS_STATUSES,
    parse_agy_json,
    validate_prompt,
)
from voice_agent.providers.agents.base import run_cli
from voice_agent.services.antigravity_server import (
    AntigravityServiceServer,
    parse_service_config_from_env,
)


def _pid_alive(pid: int) -> bool:
    """Cross-platform check for whether a non-zombie process is currently alive."""
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        handle = ctypes.windll.kernel32.OpenProcess(
            PROCESS_QUERY_LIMITED_INFORMATION, False, pid
        )
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            ok = ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
            return bool(ok) and code.value == STILL_ACTIVE
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    stat_path = Path(f"/proc/{pid}/stat")
    if stat_path.exists():
        try:
            parts = stat_path.read_text(encoding="utf-8", errors="ignore").split(") ", 1)
            if len(parts) == 2 and parts[1].startswith("Z"):
                return False
        except OSError:
            pass
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _force_kill_pid(pid: int) -> None:
    if pid <= 0 or not _pid_alive(pid):
        return
    if os.name == "nt":
        with contextlib.suppress(Exception):
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3.0,
                check=False,
            )
        return
    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
        os.kill(pid, signal.SIGKILL)


def _http_raw(
    method: str,
    url: str,
    *,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any]]:
    hdrs = dict(headers or {})
    req = urllib.request.Request(url, data=body, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


# ---------------------------------------------------------------------------
# Problem 2: False HTTP 200 success on CLI failure (A1 vs A2 vs A3)
# ---------------------------------------------------------------------------

def _bench_problem_2() -> dict[str, Any]:
    cases = [
        {
            "name": "ok_json",
            "rc": 0,
            "stdout": json.dumps({"status": "SUCCESS", "response": "Fixed auth bug."}),
            "stderr": "",
            "expect_ok": True,
        },
        {
            "name": "ok_stream_json",
            "rc": 0,
            "stdout": (
                json.dumps({"type": "init", "conversation_id": "c1"})
                + "\n"
                + json.dumps({"type": "result", "status": "SUCCESS", "response": "Done."})
            ),
            "stderr": "",
            "expect_ok": True,
        },
        {
            "name": "rc2_plain_stdout",
            "rc": 2,
            "stdout": "ERROR: authentication expired, run agy login",
            "stderr": "",
            "expect_ok": False,
        },
        {
            "name": "rc1_json_no_err_key",
            "rc": 1,
            "stdout": json.dumps({"status": "FAILED", "response": "quota exceeded"}),
            "stderr": "",
            "expect_ok": False,
        },
        {
            "name": "rc0_status_failed",
            "rc": 0,
            "stdout": json.dumps({"status": "FAILED", "response": ""}),
            "stderr": "",
            "expect_ok": False,
        },
        {
            "name": "rc0_unknown_status",
            "rc": 0,
            "stdout": json.dumps({"status": "QUOTA_EXCEEDED", "response": "Individual quota reached"}),
            "stderr": "",
            "expect_ok": False,
        },
        {
            "name": "rc0_non_json_stdout",
            "rc": 0,
            "stdout": "Traceback (most recent call last): crash",
            "stderr": "",
            "expect_ok": False,
        },
    ]

    def eval_a1(case: dict[str, Any]) -> tuple[bool, str]:
        parsed = parse_agy_json(case["stdout"], strict=False)
        if case["rc"] != 0 and not parsed.text:
            return False, case["stderr"] or case["stdout"]
        return True, parsed.text

    def eval_a2(case: dict[str, Any]) -> tuple[bool, str]:
        parsed = parse_agy_json(case["stdout"], strict=False)
        if case["rc"] != 0:
            return False, parsed.text or case["stderr"] or case["stdout"]
        return True, parsed.text

    def eval_a3(case: dict[str, Any]) -> tuple[bool, str]:
        parsed = parse_agy_json(case["stdout"], strict=True)
        if case["rc"] != 0 or parsed.status.upper() not in _SUCCESS_STATUSES:
            return False, parsed.text or case["stderr"] or case["stdout"]
        return True, parsed.text

    results: dict[str, Any] = {}
    iterations = 200
    for label, fn in (
        ("A1_legacy_rc_and_empty", eval_a1),
        ("A2_rc_only", eval_a2),
        ("A3_rc_plus_allowlist_strict", eval_a3),
    ):
        t0 = time.perf_counter()
        false_successes = 0
        false_failures = 0
        preserved_err_detail = 0
        failing_total = sum(1 for c in cases if not c["expect_ok"])
        for it in range(iterations):
            for c in cases:
                ok, detail = fn(c)
                if it == 0:
                    if ok and not c["expect_ok"]:
                        false_successes += 1
                    if not ok and c["expect_ok"]:
                        false_failures += 1
                    if not ok and not c["expect_ok"] and detail.strip():
                        preserved_err_detail += 1
        avg_us = ((time.perf_counter() - t0) / (iterations * len(cases))) * 1_000_000
        results[label] = {
            "false_successes": false_successes,
            "false_failures": false_failures,
            "error_detail_kept": f"{preserved_err_detail}/{failing_total}",
            "avg_overhead_us": round(avg_us, 1),
        }
    return results


# ---------------------------------------------------------------------------
# Problem 4: Orphan child pipes on timeout / cancel (B1 vs B2 vs B3)
# ---------------------------------------------------------------------------

def _grandchild_script(pid_file: Path, sleep_s: float, hold_stdio: bool) -> str:
    if hold_stdio:
        return (
            "import os, pathlib, subprocess, sys, time\n"
            f"child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep({sleep_s})'])\n"
            f"pathlib.Path({str(pid_file)!r}).write_text(str(child.pid), encoding='utf-8')\n"
            "time.sleep(5.0)\n"
        )
    return (
        "import pathlib, subprocess, sys\n"
        f"child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep({sleep_s})'], "
        "stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)\n"
        f"pathlib.Path({str(pid_file)!r}).write_text(str(child.pid), encoding='utf-8')\n"
    )


async def _run_b1_direct_kill(cmd: list[str], timeout_s: float) -> None:
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
    except TimeoutError:
        with contextlib.suppress(ProcessLookupError, OSError):
            proc.kill()
        with contextlib.suppress(Exception):
            await asyncio.wait_for(proc.wait(), timeout=1.0)
        raise


async def _run_b3_always_kill_pgid(cmd: list[str], timeout_s: float) -> None:
    kwargs: dict[str, Any] = {
        "stdin": asyncio.subprocess.DEVNULL,
        "stdout": asyncio.subprocess.PIPE,
        "stderr": asyncio.subprocess.PIPE,
    }
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    proc = await asyncio.create_subprocess_exec(*cmd, **kwargs)
    try:
        await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
    finally:
        if os.name == "nt":
            with contextlib.suppress(Exception):
                subprocess.run(
                    ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=3.0,
                    check=False,
                )
        else:
            with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                os.killpg(proc.pid, signal.SIGKILL)
        with contextlib.suppress(Exception):
            await asyncio.wait_for(proc.wait(), timeout=1.0)


async def _bench_problem_4() -> dict[str, Any]:
    results: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for label, runner in (
            ("B1_direct_kill_only", _run_b1_direct_kill),
            ("B2_pgid_on_error_only", lambda c, t: run_cli(c, timeout_s=t)),
            ("B3_always_kill_pgid", _run_b3_always_kill_pgid),
        ):
            # Scenario 1: Timeout with pipe-inheriting grandchild
            pid_file_t = tmp_path / f"{label}_timeout.pid"
            cmd_t = [sys.executable, "-c", _grandchild_script(pid_file_t, 8.0, hold_stdio=True)]
            t0 = time.perf_counter()
            timed_out = False
            try:
                await runner(cmd_t, 0.35)
            except TimeoutError:
                timed_out = True
            elapsed_ms = (time.perf_counter() - t0) * 1000
            await asyncio.sleep(0.1)
            gc_pid_t = int(pid_file_t.read_text(encoding="utf-8")) if pid_file_t.exists() else 0
            survived_on_timeout = _pid_alive(gc_pid_t)
            _force_kill_pid(gc_pid_t)

            # Scenario 2: Healthy exit (rc=0) that spawned a benign background helper
            pid_file_ok = tmp_path / f"{label}_ok.pid"
            cmd_ok = [sys.executable, "-c", _grandchild_script(pid_file_ok, 1.5, hold_stdio=False)]
            await runner(cmd_ok, 3.0)
            await asyncio.sleep(0.08)
            gc_pid_ok = int(pid_file_ok.read_text(encoding="utf-8")) if pid_file_ok.exists() else 0
            healthy_helper_killed = not _pid_alive(gc_pid_ok)
            _force_kill_pid(gc_pid_ok)

            results[label] = {
                "timed_out": timed_out,
                "timeout_return_ms": round(elapsed_ms, 1),
                "grandchild_survived_timeout": survived_on_timeout,
                "healthy_helper_killed_on_rc0": healthy_helper_killed,
            }
    return results


# ---------------------------------------------------------------------------
# Problem 5: default_conversation_id race & /reset resurrection (C1 vs C2 vs C3)
# ---------------------------------------------------------------------------

async def _bench_problem_5() -> dict[str, Any]:
    results: dict[str, Any] = {}

    # C1: Shared mutable ID, no epoch, no lock/guard
    c1_state = {"default_id": ""}
    c1_started = asyncio.Event()

    async def c1_ask(delay: float, cid_out: str) -> str:
        c1_started.set()
        await asyncio.sleep(delay)
        c1_state["default_id"] = cid_out
        return cid_out

    t1 = asyncio.create_task(c1_ask(0.25, "conv-stale-1"))
    await c1_started.wait()
    c1_state["default_id"] = ""  # simulated /reset mid-flight
    t_second = time.perf_counter()
    t2 = asyncio.create_task(c1_ask(0.05, "conv-2"))
    await t2
    c1_second_ms = (time.perf_counter() - t_second) * 1000
    await t1
    results["C1_no_epoch_no_lock"] = {
        "second_caller_ms": round(c1_second_ms, 1),
        "second_caller_status": 200,
        "reset_resurrected": c1_state["default_id"] == "conv-stale-1",
        "race_overwrite": c1_state["default_id"] != "conv-2",
        "explicit_id_blocked": False,
    }

    # C2: Epoch + asyncio.Lock serialization
    c2_state = {"default_id": "", "epoch": 0}
    c2_lock = asyncio.Lock()
    c2_started = asyncio.Event()

    async def c2_ask(delay: float, cid_out: str) -> str:
        async with c2_lock:
            ep = c2_state["epoch"]
            c2_started.set()
            await asyncio.sleep(delay)
            if ep == c2_state["epoch"]:
                c2_state["default_id"] = cid_out
            return cid_out

    t1 = asyncio.create_task(c2_ask(0.25, "conv-stale-1"))
    await c2_started.wait()
    c2_state["epoch"] += 1
    c2_state["default_id"] = ""
    t_second = time.perf_counter()
    t2 = asyncio.create_task(c2_ask(0.05, "conv-2"))
    await t2
    c2_second_ms = (time.perf_counter() - t_second) * 1000
    await t1
    results["C2_epoch_plus_lock_wait"] = {
        "second_caller_ms": round(c2_second_ms, 1),
        "second_caller_status": 200,
        "reset_resurrected": c2_state["default_id"] == "conv-stale-1",
        "race_overwrite": False,
        "explicit_id_blocked": False,
    }

    # C3: Real AntigravityServiceServer (epoch + 409 Conflict fast-fail)
    import voice_agent.services.antigravity_server as srv_mod

    orig_adapter = srv_mod.AntigravityAdapter
    entered = asyncio.Event()

    class _MockAdapter:
        def __init__(self, cwd="", timeout_s=120.0, model="", output_format="json", on_spawn=None, on_exit=None):
            self.conversation_id = ""
            self.last_result = None

        def connection_status(self) -> dict[str, Any]:
            return {"cli_available": True, "active_path": "mock", "output_format": "json"}

        async def ask(self, prompt: str) -> str:
            if prompt == "slow":
                entered.set()
                await asyncio.sleep(0.25)
                self.conversation_id = "conv-stale-1"
                return "slow-ok"
            self.conversation_id = "conv-explicit"
            return "fast-ok"

    srv_mod.AntigravityAdapter = _MockAdapter  # type: ignore[misc]
    srv = AntigravityServiceServer(host="127.0.0.1", port=0, max_concurrent_requests=4)
    _, port = await srv.start()
    base = f"http://127.0.0.1:{port}"
    try:
        hdrs = {"Content-Type": "application/json"}
        t1 = asyncio.create_task(
            asyncio.to_thread(
                _http_raw, "POST", f"{base}/ask", body=b'{"prompt":"slow"}', headers=hdrs
            )
        )
        await entered.wait()

        # Concurrent omitted-key request -> 409 fast-fail
        t_second = time.perf_counter()
        c3_code, _ = await asyncio.to_thread(
            _http_raw, "POST", f"{base}/ask", body=b'{"prompt":"collide"}', headers=hdrs
        )
        c3_second_ms = (time.perf_counter() - t_second) * 1000

        # Explicit conversation_id call stays unblocked
        exp_code, _ = await asyncio.to_thread(
            _http_raw,
            "POST",
            f"{base}/ask",
            body=b'{"prompt":"explicit","conversation_id":"my-conv"}',
            headers=hdrs,
        )

        # /reset during in-flight slow request must prevent resurrection
        await asyncio.to_thread(_http_raw, "POST", f"{base}/reset", body=b"{}", headers=hdrs)
        await t1

        results["C3_epoch_plus_409_fast_fail"] = {
            "second_caller_ms": round(c3_second_ms, 1),
            "second_caller_status": c3_code,
            "reset_resurrected": srv.default_conversation_id != "",
            "race_overwrite": False,
            "explicit_id_blocked": exp_code != 200,
        }
    finally:
        await srv.stop()
        srv_mod.AntigravityAdapter = orig_adapter

    return results


# ---------------------------------------------------------------------------
# Synced checks for Problems 3, 6, 7 on live AntigravityServiceServer
# ---------------------------------------------------------------------------

async def _verify_synced_problems() -> dict[str, Any]:
    import voice_agent.services.antigravity_server as srv_mod

    orig_adapter = srv_mod.AntigravityAdapter

    class _SyncMockAdapter:
        def __init__(self, cwd="", timeout_s=120.0, model="", output_format="json", on_spawn=None, on_exit=None):
            self.conversation_id = ""
            self.last_result = None

        def connection_status(self) -> dict[str, Any]:
            return {"cli_available": True, "active_path": "mock", "output_format": "json"}

        async def ask(self, prompt: str) -> str:
            if prompt == "fail":
                raise RuntimeError("agy rc=2: quota exhausted")
            self.conversation_id = "conv-ok"
            return "recovered"

    srv_mod.AntigravityAdapter = _SyncMockAdapter  # type: ignore[misc]
    srv = AntigravityServiceServer(
        host="127.0.0.1", port=0, max_concurrent_requests=4, degraded_threshold=3
    )
    _, port = await srv.start()
    base = f"http://127.0.0.1:{port}"
    hdrs = {"Content-Type": "application/json"}
    try:
        # Problem 3: NUL byte -> 400, oversized prompt -> 413
        c_nul, b_nul = await asyncio.to_thread(
            _http_raw,
            "POST",
            f"{base}/ask",
            body=json.dumps({"prompt": "hi\x00there"}).encode("utf-8"),
            headers=hdrs,
        )
        c_big, b_big = await asyncio.to_thread(
            _http_raw,
            "POST",
            f"{base}/ask",
            body=json.dumps({"prompt": "x" * 140_000}).encode("utf-8"),
            headers=hdrs,
        )

        # Problem 7: RecursionError JSON -> 400, Transfer-Encoding -> 501, bad env -> ValueError
        c_rec, _ = await asyncio.to_thread(
            _http_raw,
            "POST",
            f"{base}/ask",
            body=(b"[" * 2000 + b"]" * 2000),
            headers=hdrs,
        )
        # Raw socket for Transfer-Encoding: chunked
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(
            b"POST /ask HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n"
        )
        await writer.drain()
        raw_resp = await asyncio.wait_for(reader.read(), timeout=2.0)
        writer.close()
        with contextlib.suppress(Exception):
            await writer.wait_closed()
        c_chunked = int(raw_resp.split(b" ", 2)[1])

        bad_env_rejected = False
        try:
            parse_service_config_from_env({"ANTIGRAVITY_SERVICE_PORT": "99999"})
        except ValueError:
            bad_env_rejected = True

        # Problem 6: Client errors above must NOT degrade /ready
        r_before, _ = await asyncio.to_thread(_http_raw, "GET", f"{base}/ready")
        failures_after_client_errs = srv._consecutive_failures

        # 3 upstream failures flip /ready -> 503 while /health remains 200
        for _ in range(3):
            await asyncio.to_thread(
                _http_raw, "POST", f"{base}/ask", body=b'{"prompt":"fail"}', headers=hdrs
            )
        h_deg, h_body = await asyncio.to_thread(_http_raw, "GET", f"{base}/health")
        r_deg, _ = await asyncio.to_thread(_http_raw, "GET", f"{base}/ready")

        # 1 healthy reply restores /ready -> 200
        ok_code, _ = await asyncio.to_thread(
            _http_raw, "POST", f"{base}/ask", body=b'{"prompt":"ping"}', headers=hdrs
        )
        r_rec, _ = await asyncio.to_thread(_http_raw, "GET", f"{base}/ready")

        local_nul_blocked = False
        try:
            validate_prompt("abc\x00def")
        except ValueError:
            local_nul_blocked = True

        return {
            "problem_3": {
                "nul_status": c_nul,
                "nul_code": b_nul.get("code"),
                "oversized_status": c_big,
                "oversized_code": b_big.get("code"),
                "local_validate_blocked": local_nul_blocked,
            },
            "problem_6": {
                "ready_after_client_4xx_501": r_before,
                "consecutive_failures_after_client_errs": failures_after_client_errs,
                "health_status_when_degraded": h_deg,
                "health_degraded_flag": h_body.get("degraded"),
                "ready_when_degraded": r_deg,
                "ask_recovery_status": ok_code,
                "ready_after_recovery": r_rec,
            },
            "problem_7": {
                "deep_json_status": c_rec,
                "chunked_status": c_chunked,
                "bad_env_rejected": bad_env_rejected,
            },
        }
    finally:
        await srv.stop()
        srv_mod.AntigravityAdapter = orig_adapter


async def main() -> int:
    report = {
        "platform": sys.platform,
        "python": sys.version.split()[0],
        "problem_2_approaches": _bench_problem_2(),
        "problem_4_approaches": await _bench_problem_4(),
        "problem_5_approaches": await _bench_problem_5(),
        "synced_checks": await _verify_synced_problems(),
        "selected_for_voice_ai": {
            "problem_2": "A3_rc_plus_allowlist_strict",
            "problem_4": "B2_pgid_on_error_only",
            "problem_5": "C3_epoch_plus_409_fast_fail",
        },
    }
    print(json.dumps(report, indent=2))

    # Enforce invariants so solver container exits non-zero on regression.
    p2 = report["problem_2_approaches"]["A3_rc_plus_allowlist_strict"]
    p4 = report["problem_4_approaches"]["B2_pgid_on_error_only"]
    p5 = report["problem_5_approaches"]["C3_epoch_plus_409_fast_fail"]
    sc = report["synced_checks"]
    checks = [
        p2["false_successes"] == 0 and p2["false_failures"] == 0,
        p4["timed_out"] and not p4["grandchild_survived_timeout"] and not p4["healthy_helper_killed_on_rc0"],
        p5["second_caller_status"] == 409 and not p5["reset_resurrected"] and not p5["explicit_id_blocked"],
        sc["problem_3"]["nul_status"] == 400 and sc["problem_3"]["oversized_status"] == 413,
        sc["problem_6"]["ready_after_client_4xx_501"] == 200
        and sc["problem_6"]["consecutive_failures_after_client_errs"] == 0
        and sc["problem_6"]["health_status_when_degraded"] == 200
        and sc["problem_6"]["health_degraded_flag"] is True
        and sc["problem_6"]["ready_when_degraded"] == 503
        and sc["problem_6"]["ready_after_recovery"] == 200,
        sc["problem_7"]["deep_json_status"] == 400
        and sc["problem_7"]["chunked_status"] == 501
        and sc["problem_7"]["bad_env_rejected"] is True,
    ]
    return 0 if all(checks) else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
