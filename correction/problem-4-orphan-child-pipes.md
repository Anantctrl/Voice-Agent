# Problem 4 — Timeout/cancel kills only the direct `agy` child; helpers keep pipes open

**Severity:** Medium
**Component:** `src/voice_agent/providers/agents/base.py:85-120`; `src/voice_agent/services/antigravity_server.py:359-400`

## Problem

`run_cli()` spawns `agy` with `stdout=PIPE, stderr=PIPE` and on timeout/cancel calls `proc.kill()` / `proc.wait()` only on the direct child.

Observed in the inner link trace: an `agy -p` request spawns helper processes (`agy --bg-updater`, `agy --version`) that inherit the parent's stdout/stderr pipe FDs:

```text
bridge pid 1
  └─ agy pid 9039 (request)
       └─ agy --bg-updater pid 9083  ppid=9039
            fd 11 -> pipe:[431405]  (same pipe as bridge fd 10 / agy stdout)
            fd 12 -> pipe:[431406]  (same pipe as bridge fd 12 / agy stderr)
```

- A pipe reaches EOF only when **all** write ends are closed. A surviving helper keeps the child pipes open.
- `proc.kill()` signals only the direct PID, not the process group/tree.
- On timeout, `proc.communicate()` is cancelled, then only the direct process is killed; helper processes can remain as orphans and hold pipe FDs/process slots.

## Observed behaviour (observer trace, Dec 2026)

- `12:21:01.800 [agy] SPAWN pid=9083 ppid=9039 ... cmd=.../agy --bg-updater ...`
- `12:21:01.805 [link] bridge pid=1 fd=10(read) <-> agy pid=9083 fd=11(write) inode=pipe:[431405]`
- Helper exited naturally after `dur_ms=7482.9`; in a hung-helper case it would outlive `agy` and the request.

## Why this matters in this project

- Each timed-out/cancelled `/ask` can leak helper processes/FDs and delay pipe cleanup; repeated timeouts can degrade the bridge container.
- `agy` regularly spawns helper/background processes, so the tree (not just the root PID) is the real unit of work.
- Server shutdown only stops the listener; active child trees are not explicitly cleaned up.

## Suggested fix

1. On POSIX start the child in its own process group/session (`start_new_session=True` / `os.setsid`) and kill the group (`os.killpg(pid, SIGKILL)`) on timeout/cancel/shutdown.
2. Explicitly set `stdin=asyncio.subprocess.DEVNULL` (bridge fd 0 is currently `/dev/null` only by inheritance).
3. Track active child process groups on the server and terminate them in `stop()`.
4. Add a regression test with a child that spawns a pipe-inheriting grandchild and hangs; assert both are gone after timeout.
