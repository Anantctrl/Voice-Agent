"""Standalone terminal runner with live T0-T6 latency telemetry.

Usage:
  python -m voice_agent.main            # needs env keys, mic + speakers
  python -m voice_agent.main --debug    # + mic/STT health logs (use when turns go missing)
  python -m voice_agent.main --list-devices
  python -m voice_agent.main --no-audio  # pipeline smoke test (no hardware)
  python -m voice_agent.main --check-mic # 5 s mic self-test (no cloud keys needed)

Latency model (budgets from the blueprint):
  T_speech_end --80ms--> T_endpoint --140ms--> T_first_token --120ms--> T_first_audio
  Total TTFA target: 350-480 ms (assert < 500 ms).
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import time

from voice_agent.audio.device import AudioDeviceManager
from voice_agent.audio.dsp import pcm16_rms
from voice_agent.config import AgentConfig
from voice_agent.observability.metrics import Metrics
from voice_agent.observability.prometheus import (
    MetricsExporterServer,
    render_voice_agent_metrics,
)
from voice_agent.pipeline.session import VoiceSessionCoordinator
from voice_agent.providers.agent_bridge import (
    AgentBackend,
    AgentBridgeLLM,
    DispatchDecision,
)
from voice_agent.providers.chat_store import (
    SavedChat,
    VoiceChatStore,
    default_chat_store_path,
)
from voice_agent.providers.hook_receiver import (
    AntigravityHookReceiver,
    HookResponseEvent,
    install_antigravity_hook,
    uninstall_antigravity_hook,
)
from voice_agent.providers.llm_groq import GroqStreamingLLM
from voice_agent.providers.stt_deepgram import DeepgramPersistentSTT
from voice_agent.providers.tts_cartesia import create_tts_provider
from voice_agent.vad.onnx_vad import SileroVADONNX

try:
    from colorama import Fore, Style
    from colorama import init as color_init
    color_init()
    GREEN, CYAN, YELLOW, DIM = Fore.GREEN, Fore.CYAN, Fore.YELLOW, Style.DIM
    RESET = Style.RESET_ALL
except Exception:
    GREEN = CYAN = YELLOW = DIM = RESET = ""


def print_telemetry(t: dict) -> None:
    def ms(a: str, b: str) -> str:
        if a in t and b in t:
            return f"{(t[b]-t[a])*1000:.0f}ms"
        return "n/a"
    end, aud = t.get("T_turn_end"), t.get("T_first_audio")
    total = f"{(aud-end)*1000:.0f}ms" if end and aud else "n/a"
    flag = f"{GREEN}OK{RESET}" if (end and aud and (aud - end) < 0.5) else f"{YELLOW}OVER{RESET}"
    print(f"{DIM}[telemetry] TTFT {ms('T_turn_end','T_first_token')} | "
          f"CHUNK {ms('T_first_token','T_tts_start')} | "
          f"TTS {ms('T_tts_start','T_first_audio')} | "
          f"LLM {ms('T_first_token','T_llm_done')} | TTFA {total} [{flag}]{RESET}")


async def run_no_audio(cfg: AgentConfig) -> int:
    print(f"{CYAN}voice-agent-v2 smoke test (no audio hardware).{RESET}")
    from voice_agent.pipeline.chunker import AdaptiveClauseChunker
    c = AdaptiveClauseChunker()
    toks = ["Sure,", "I", "can", "help", "with", "that", "today."]
    for i, w in enumerate(toks):
        out = c.push(w + (" " if i < len(toks)-1 else ""))
        for p in out:
            print(f"  chunk -> {p!r}")
    for p in c.flush():
        print(f"  chunk -> {p!r}")
    print(f"{GREEN}chunker OK{RESET} | VAD model: {cfg.vad_model_path} | "
          f"LLM: {cfg.groq_model} | TTS: {cfg.tts_provider}")
    print("Set DEEPGRAM_API_KEY/GROQ_API_KEY + TTS key in .env for a live run.")
    return 0


async def run_check_mic(seconds: float = 5.0) -> int:
    """Mic self-test: no cloud keys needed. Proves capture + VAD locally."""
    print(f"{CYAN}Mic self-test: speak for {seconds:.0f}s — bars should jump with your voice.{RESET}")
    audio = AudioDeviceManager()
    loop = asyncio.get_running_loop()
    try:
        audio.start(loop)
    except Exception as e:
        print(f"Audio start failed: {e}")
        return 1
    try:
        from voice_agent.vad.onnx_vad import SileroVADONNX
        try:
            vad = SileroVADONNX()
        except Exception as e:
            print(f"{YELLOW}VAD unavailable ({e}); showing levels only.{RESET}")
            vad = None
    except Exception:
        vad = None
    deadline = time.monotonic() + seconds
    peak = 0.0
    frames = 0
    try:
        while time.monotonic() < deadline:
            try:
                chunk = await asyncio.wait_for(audio.input_queue.get(), timeout=1.0)
            except TimeoutError:
                print(f"{YELLOW}no mic frames for 1s — wrong device or muted mic. Run --list-devices.{RESET}")
                return 3
            frames += 1
            rms = pcm16_rms(chunk)
            peak = max(peak, rms)
            bar = "#" * min(40, int(rms * 400))
            speech = ""
            if vad is not None:
                with contextlib.suppress(Exception):
                    speech = " SPEECH" if vad.is_speech(chunk) else ""
            print(f"\rrms={rms:.4f} [{bar:<40}] peak={peak:.4f}{speech}   ", end="", flush=True)
    finally:
        print()
        audio.stop()
    print(f"{GREEN}mic OK{RESET}: {frames} frames, peak rms={peak:.4f} "
          f"({'silent — mic too quiet/muted?' if peak < 0.005 else 'levels look healthy'})")
    return 0


async def run_live(cfg: AgentConfig, debug: bool = False,
                   agent_backend: AgentBackend | None = None,
                   workdir: str | None = None,
                   agent_model: str | None = None,
                   buffer_size: int | None = None,
                   buffer_trigger: int | None = None) -> int:
    if not cfg.deepgram_api_key.strip():
        print("Config error: DEEPGRAM_API_KEY is required for live voice mode.")
        print("Set DEEPGRAM_API_KEY in .env, or use --text mode (only needs GROQ_API_KEY).")
        return 2
    audio = AudioDeviceManager(sample_rate=cfg.sample_rate, frame_size=cfg.frame_size,
                               input_device=cfg.input_device, output_device=cfg.output_device)
    if cfg.aec_enabled:
        from voice_agent.audio.aec import create_canceller
        from voice_agent.audio.speaker import SpeakerClassifier
        audio.enable_aec(create_canceller(cfg.aec_backend,
                                          stream_delay_ms=cfg.aec_delay_ms),
                         SpeakerClassifier())
        print(f"{DIM} AEC on ({cfg.aec_backend}): mic cleaned, labels in telemetry.{RESET}")
    vad = SileroVADONNX(model_path=cfg.vad_model_path, threshold=cfg.vad_threshold)
    groq_llm = GroqStreamingLLM(api_key=cfg.groq_api_key, model=cfg.groq_model,
                                system_prompt=cfg.system_prompt,
                                temperature=cfg.llm_temperature, max_tokens=cfg.llm_max_tokens)
    active_backend: AgentBackend = agent_backend or cfg.agent_backend
    active_workdir = workdir if workdir is not None else cfg.agent_workdir

    def show_raw_response(name: str, text: str) -> None:
        print(f"\n{CYAN}[{name} full response]{RESET}\n{text}\n")

    def show_backend_change(name: AgentBackend) -> None:
        print(f"\n{YELLOW}[bridge] active backend -> {name}{RESET}")

    def show_dispatch_decision(name: str, decision: DispatchDecision, text: str) -> None:
        print(
            f"{DIM}[bridge] {name} gate score={decision.score:.2f} "
            f"-> {decision.action} ({decision.reason}): {text[:80]!r}{RESET}"
        )

    def show_model_change(name: AgentBackend, model: str) -> None:
        print(f"\n{YELLOW}[bridge] {name} model -> {model}{RESET}")

    def show_buffer_event(msg: str) -> None:
        print(f"{DIM}[buffer] {msg}{RESET}")

    def show_queue_event(msg: str) -> None:
        print(f"{DIM}[queue] {msg}{RESET}")

    def show_chats_list(chats: list[SavedChat]) -> None:
        print(f"\n{CYAN}[saved chats]{RESET}")
        for idx, c in enumerate(chats, start=1):
            print(f"  {idx}. {c.chat_id} [{c.backend}/{c.model or 'default'}] {c.title}")

    models_cfg = {
        "antigravity": cfg.agent_model_antigravity,
        "claude": cfg.agent_model_claude,
        "opencode": cfg.agent_model_opencode,
    }
    if agent_model and active_backend in models_cfg:
        models_cfg[active_backend] = agent_model

    store_path = cfg.agent_chat_store_path or default_chat_store_path()
    chat_store = VoiceChatStore(path=store_path)

    llm = AgentBridgeLLM(
        groq_llm,
        backend=active_backend,
        summary_prompt_template=cfg.voice_summary_prompt,
        workdir=active_workdir,
        timeout_s=cfg.agent_timeout_s,
        max_summary_chars=cfg.agent_summary_max_chars,
        models=models_cfg,
        buffer_capacity=buffer_size if buffer_size is not None else cfg.agent_buffer_capacity,
        buffer_trigger_count=buffer_trigger if buffer_trigger is not None else cfg.agent_buffer_trigger_count,
        buffer_max_wait_s=cfg.agent_buffer_max_wait_s,
        queue_capacity=cfg.agent_queue_capacity,
        queue_max_attempts=cfg.agent_queue_max_attempts,
        queue_visibility_timeout_s=cfg.agent_queue_visibility_timeout_s,
        use_message_queue=True,
        chat_store=chat_store,
        enable_llm_router=cfg.agent_llm_router,
        auto_fallback_to_groq=cfg.agent_auto_fallback,
        antigravity_output_format=cfg.agent_antigravity_output_format,
        antigravity_service_url=cfg.agent_antigravity_service_url,
        antigravity_service_token=cfg.agent_antigravity_service_token,
        on_raw_response=show_raw_response,
        on_backend_change=show_backend_change,
        on_model_change=show_model_change,
        on_dispatch_decision=show_dispatch_decision,
        on_buffer_event=show_buffer_event,
        on_queue_event=show_queue_event,
        on_chats_list=show_chats_list,
    )
    tts = create_tts_provider(cfg)

    # Debug sink is the logger itself: single lines via logging (the old
    # print wrapper doubled every diagnostic line).
    _dbg = logging.getLogger("voice_agent.session").debug if debug else None

    async def announce(text: str) -> None:
        print(f"{GREEN}assistant:{RESET} {text}")

    # Session-bound callbacks defined before either object exists; they
    # resolve `session` late (at call time, never at definition).
    async def _on_turn(text: str, confidence: float | None = None) -> None:
        await session.on_turn_complete(text, confidence)

    def _on_started() -> None:
        session.note_speech_started()

    stt = DeepgramPersistentSTT(api_key=cfg.deepgram_api_key,
                                 on_turn_complete=_on_turn,
                                 model=cfg.deepgram_model,
                                 endpointing_ms=cfg.deepgram_endpointing_ms,
                                 log_debug=_dbg)
    # interim transcripts: liveness print + text-confirmed barge-in
    async def _interim(text: str) -> None:
        print(f"\r{DIM}... {text[:80]}{RESET}", end="", flush=True)
        await session.on_interim_text(text)
    stt.on_interim = _interim  # type: ignore
    stt.on_speech_started = _on_started  # type: ignore

    session = VoiceSessionCoordinator(audio, vad, stt, llm, tts,
                                     barge_in_frames=cfg.barge_in_frames,
                                     barge_in_frames_speaking=cfg.barge_in_frames_speaking,
                                     barge_in_mic_floor=cfg.barge_in_mic_floor,
                                     barge_in_rise_ratio=cfg.barge_in_rise_ratio,
                                     barge_in_fast_ratio=cfg.barge_in_fast_ratio,
                                     barge_in_blank_s=cfg.barge_in_blank_s,
                                     echo_recency_s=cfg.echo_recency_s,
                                     barge_in_mode=cfg.barge_in_mode,
                                     barge_in_min_novel_words=cfg.barge_in_min_novel_words,
                                     barge_in_min_novel_ratio=cfg.barge_in_min_novel_ratio,
                                     validator_min_confidence=cfg.validator_min_confidence,
                                     validator_barge_window_s=cfg.validator_barge_window_s,
                                     validator_multi_confidence=cfg.validator_multi_confidence,
                                     validator_soup_ratio=cfg.validator_soup_ratio,
                                     log_debug=_dbg,
                                     on_assistant_text=announce,
                                     on_telemetry=print_telemetry)

    print(f"{CYAN}Listening — speak anytime (barge-in enabled). Ctrl+C to quit.{RESET}")
    print(f"{DIM} AGENT={active_backend} MODEL={models_cfg.get(active_backend) or cfg.groq_model} "
          f"LLM={cfg.groq_model} STT={cfg.deepgram_model} "
          f"TTS={cfg.tts_provider} VAD_thr={cfg.vad_threshold} "
          f"AEC={'on' if cfg.aec_enabled else 'off'} "
          f"BUF={llm.response_buffer.trigger_count}/{llm.response_buffer.capacity}{RESET}")
    print(f"{DIM} Voice cmds: 'switch to opencode/claude/antigravity/groq', "
          "'switch model to ...', 'cancel the request', 'delete the chat', "
          "'delete all chats', 'list chats', 'select number N', 'listen to all chats', "
          f"'connection status', 'check buffer', 'queue status'.{RESET}")
    hook_receiver: AntigravityHookReceiver | None = None
    if cfg.agent_hook_enabled:
        def _on_hook(evt: HookResponseEvent) -> None:
            llm.receive_hook_event(evt)

        hook_receiver = AntigravityHookReceiver(
            _on_hook,
            port=cfg.agent_hook_port,
            endpoint_path=cfg.agent_hook_endpoint_path or None,
        )

    metrics_server: MetricsExporterServer | None = None
    live_started = time.monotonic()
    if cfg.metrics_enabled:
        metrics_server = MetricsExporterServer(
            lambda: render_voice_agent_metrics(
                metrics=session.metrics,
                buffer_stats_fn=llm.response_buffer.stats,
                queue_stats_fn=llm.message_queue.stats,
                backend_fn=lambda: llm.backend,
                start_time=live_started,
            ),
            host=cfg.metrics_host,
            port=cfg.metrics_port,
        )

    stop_event = asyncio.Event()

    async def _run_queue_worker() -> None:
        while not stop_event.is_set():
            msg = await llm.message_queue.dequeue(wait_timeout_s=0.5)
            if msg is None:
                continue
            try:
                await session.speak_proactive(
                    llm.stream_queued_message(msg),
                    wait_idle_s=30.0,
                )
            except asyncio.CancelledError:
                llm.nack_message(msg.msg_id, reason="shutdown", requeue=True, delay_s=0.0)
                raise
            except Exception as e:
                llm.nack_message(
                    msg.msg_id,
                    reason=f"{type(e).__name__}: {str(e)[:80]}",
                    requeue=True,
                )
                continue
            outcome = session.last_proactive_result
            if outcome in ("acked", "barge_in"):
                llm.ack_message(msg.msg_id)
            elif outcome == "stopped":
                llm.nack_message(msg.msg_id, reason="stopped", requeue=True, delay_s=0.0)
                break
            else:
                llm.nack_message(msg.msg_id, reason=outcome, requeue=True)

    queue_task: asyncio.Task[None] | None = None
    try:
        if metrics_server is not None:
            metrics_url = await metrics_server.start()
            print(f"{DIM} [metrics] Prometheus exporter listening at {metrics_url}{RESET}")
        if hook_receiver is not None:
            hook_url = await hook_receiver.start()
            llm.hook_listening_url = hook_url
            print(f"{DIM} [hook] listening at {hook_url} (Antigravity Stop hook ready){RESET}")
        await session.start()
        queue_task = asyncio.create_task(_run_queue_worker(), name="message-queue-worker")
        await stop_event.wait()
    except asyncio.CancelledError:
        # Python 3.11+: first Ctrl+C cancels the main task (KeyboardInterrupt
        # is only raised on a second one), so shut down here.
        print("\nShutting down...")
    finally:
        stop_event.set()
        llm.hook_listening_url = ""
        if queue_task is not None:
            queue_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await queue_task
        if hook_receiver is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(hook_receiver.stop(), 2.0)
        if metrics_server is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(metrics_server.stop(), 2.0)
        try:
            await asyncio.wait_for(session.stop(), 3.0)
        except Exception as e:
            logging.getLogger("voice_agent").warning("stop failed: %r", e)
    return 0


async def run_text(
    cfg: AgentConfig,
    *,
    agent_backend: AgentBackend | None = None,
    workdir: str | None = None,
    agent_model: str | None = None,
    buffer_size: int | None = None,
    buffer_trigger: int | None = None,
    input_fn=input,
) -> int:
    """Interactive typed-text mode (works with zero mic/STT/TTS and even when Antigravity is off)."""
    groq_llm = GroqStreamingLLM(
        api_key=cfg.groq_api_key,
        model=cfg.groq_model,
        system_prompt=cfg.system_prompt,
        temperature=cfg.llm_temperature,
        max_tokens=cfg.llm_max_tokens,
    )
    active_backend: AgentBackend = agent_backend or cfg.agent_backend
    active_workdir = workdir if workdir is not None else cfg.agent_workdir
    models_cfg = {
        "antigravity": cfg.agent_model_antigravity,
        "claude": cfg.agent_model_claude,
        "opencode": cfg.agent_model_opencode,
    }
    if agent_model and active_backend in models_cfg:
        models_cfg[active_backend] = agent_model

    store_path = cfg.agent_chat_store_path or default_chat_store_path()
    chat_store = VoiceChatStore(path=store_path)

    def _show_raw(name: str, text: str) -> None:
        print(f"\n{CYAN}[{name} full response]{RESET}\n{text}\n")

    def _show_chats(chats: list[SavedChat]) -> None:
        print(f"\n{CYAN}[saved chats]{RESET}")
        for idx, c in enumerate(chats, start=1):
            print(f"  {idx}. {c.chat_id} [{c.backend}/{c.model or 'default'}] {c.title}")

    llm = AgentBridgeLLM(
        groq_llm,
        backend=active_backend,
        summary_prompt_template=cfg.voice_summary_prompt,
        workdir=active_workdir,
        timeout_s=cfg.agent_timeout_s,
        max_summary_chars=cfg.agent_summary_max_chars,
        models=models_cfg,
        buffer_capacity=buffer_size if buffer_size is not None else cfg.agent_buffer_capacity,
        buffer_trigger_count=buffer_trigger if buffer_trigger is not None else cfg.agent_buffer_trigger_count,
        buffer_max_wait_s=cfg.agent_buffer_max_wait_s,
        queue_capacity=cfg.agent_queue_capacity,
        queue_max_attempts=cfg.agent_queue_max_attempts,
        queue_visibility_timeout_s=cfg.agent_queue_visibility_timeout_s,
        use_message_queue=True,
        chat_store=chat_store,
        enable_llm_router=cfg.agent_llm_router,
        auto_fallback_to_groq=cfg.agent_auto_fallback,
        antigravity_output_format=cfg.agent_antigravity_output_format,
        antigravity_service_url=cfg.agent_antigravity_service_url,
        antigravity_service_token=cfg.agent_antigravity_service_token,
        on_raw_response=_show_raw,
        on_backend_change=lambda name: print(f"{YELLOW}[bridge] active backend -> {name}{RESET}"),
        on_model_change=lambda name, m: print(f"{YELLOW}[bridge] {name} model -> {m}{RESET}"),
        on_buffer_event=lambda msg: print(f"{DIM}[buffer] {msg}{RESET}"),
        on_queue_event=lambda msg: print(f"{DIM}[queue] {msg}{RESET}"),
        on_chats_list=_show_chats,
    )
    text_stop = asyncio.Event()

    async def _run_text_queue_worker() -> None:
        while not text_stop.is_set():
            msg = await llm.message_queue.dequeue(wait_timeout_s=0.25)
            if msg is None:
                continue
            try:
                parts: list[str] = []
                async for tok in llm.stream_queued_message(msg):
                    parts.append(tok)
                text = "".join(parts).strip()
                if text:
                    print(f"\n{GREEN}assistant:{RESET} {text}")
                llm.ack_message(msg.msg_id)
            except asyncio.CancelledError:
                llm.nack_message(msg.msg_id, reason="shutdown", requeue=True, delay_s=0.0)
                raise
            except Exception as e:
                llm.nack_message(
                    msg.msg_id,
                    reason=f"{type(e).__name__}: {str(e)[:80]}",
                    requeue=True,
                )

    hook_receiver: AntigravityHookReceiver | None = None
    if cfg.agent_hook_enabled:
        def _on_hook(evt: HookResponseEvent) -> None:
            llm.receive_hook_event(evt)

        hook_receiver = AntigravityHookReceiver(
            _on_hook,
            port=cfg.agent_hook_port,
            endpoint_path=cfg.agent_hook_endpoint_path or None,
        )
    text_metrics = Metrics()
    text_started = time.monotonic()
    metrics_server: MetricsExporterServer | None = None
    if cfg.metrics_enabled:
        metrics_server = MetricsExporterServer(
            lambda: render_voice_agent_metrics(
                metrics=text_metrics,
                buffer_stats_fn=llm.response_buffer.stats,
                queue_stats_fn=llm.message_queue.stats,
                backend_fn=lambda: llm.backend,
                start_time=text_started,
            ),
            host=cfg.metrics_host,
            port=cfg.metrics_port,
        )
    print(f"{CYAN}Text mode ready (no mic required; Groq answers automatically if Antigravity is off). Type 'quit' to exit.{RESET}")
    queue_task = asyncio.create_task(_run_text_queue_worker(), name="text-message-queue-worker")
    try:
        if metrics_server is not None:
            metrics_url = await metrics_server.start()
            print(f"{DIM} [metrics] Prometheus exporter listening at {metrics_url}{RESET}")
        if hook_receiver is not None:
            hook_url = await hook_receiver.start()
            llm.hook_listening_url = hook_url
            print(f"{DIM} [hook] listening at {hook_url}{RESET}")
        while True:
            try:
                line = await asyncio.to_thread(input_fn, "you> ")
            except (EOFError, KeyboardInterrupt):
                break
            user_text = (line or "").strip()
            if not user_text:
                continue
            if user_text.lower() in {"exit", "quit", ":q"}:
                break
            t0 = time.perf_counter()
            parts: list[str] = []
            async for tok in llm.stream_response(user_text):
                parts.append(tok)
            text_metrics.count("turn_committed")
            text_metrics.sample("turn_duration_ms", (time.perf_counter() - t0) * 1000.0)
            spoken = "".join(parts).strip()
            if spoken:
                print(f"{GREEN}assistant:{RESET} {spoken}")
                llm.commit_assistant(spoken)
    finally:
        text_stop.set()
        llm.hook_listening_url = ""
        queue_task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await queue_task
        if hook_receiver is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(hook_receiver.stop(), 2.0)
        if metrics_server is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(metrics_server.stop(), 2.0)
        with contextlib.suppress(Exception):
            await llm.aclose()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="voice-agent-v2 terminal runner")
    ap.add_argument("--list-devices", action="store_true")
    ap.add_argument("--no-audio", action="store_true")
    ap.add_argument("--text", action="store_true",
                    help="interactive typed-text mode (no mic/STT/TTS needed; auto-falls back to Groq when Antigravity is off)")
    ap.add_argument("--install-hook", action="store_true",
                    help="install/update the Antigravity Stop hook in ~/.gemini/config/hooks.json for this checkout")
    ap.add_argument("--uninstall-hook", action="store_true",
                    help="remove only the voice-agent-bridge Stop hook from ~/.gemini/config/hooks.json")
    ap.add_argument("--debug", action="store_true",
                    help="mic/STT health + drop-reason logs (use when turns go missing)")
    ap.add_argument("--check-mic", action="store_true",
                    help="5 s mic self-test, no cloud keys needed")
    ap.add_argument("--mic-seconds", type=float, default=5.0)
    ap.add_argument("--agent", choices=["groq", "antigravity", "claude", "opencode"],
                    default=None, help="active backend (Groq always handles selective voice summaries)")
    ap.add_argument("--model", default=None,
                    help="initial model override for the active --agent")
    ap.add_argument("--buffer-size", type=int, default=None,
                    help="circular response buffer capacity (default 16)")
    ap.add_argument("--buffer-trigger", type=int, default=None,
                    help="pending responses required before triggering Groq summary (default 1)")
    ap.add_argument("--workdir", default=None,
                    help="working directory for coding agents (opencode/claude/antigravity)")
    args = ap.parse_args()
    if args.install_hook:
        try:
            target, cmd = install_antigravity_hook()
        except FileNotFoundError as e:
            print(f"Hook install failed: {e}")
            return 2
        print(f"{GREEN}Installed Antigravity Stop hook:{RESET} {target}")
        print(f"  command: {cmd}")
        print("Restart/reload Antigravity if hooks are already cached.")
        return 0
    if args.uninstall_hook:
        removed = uninstall_antigravity_hook()
        print("Removed voice-agent-bridge hook." if removed else "Hook was not installed.")
        return 0
    if args.list_devices:
        print(AudioDeviceManager.list_devices())
        return 0
    if args.check_mic:
        return asyncio.run(run_check_mic(args.mic_seconds))
    try:
        cfg = AgentConfig()  # type: ignore[call-arg]  # env provides required keys
    except Exception as e:
        print(f"Config error (.env missing keys?): {e}")
        print("Copy .env.example -> .env and fill DEEPGRAM_API_KEY, GROQ_API_KEY, and a TTS key.")
        return 2
    if args.no_audio:
        return asyncio.run(run_no_audio(cfg))
    if args.text:
        return asyncio.run(run_text(cfg,
                                    agent_backend=args.agent,
                                    workdir=args.workdir,
                                    agent_model=args.model,
                                    buffer_size=args.buffer_size,
                                    buffer_trigger=args.buffer_trigger))
    from voice_agent.observability.logging import configure_logging
    configure_logging(debug=args.debug)
    try:
        return asyncio.run(run_live(cfg, debug=args.debug,
                                    agent_backend=args.agent,
                                    workdir=args.workdir,
                                    agent_model=args.model,
                                    buffer_size=args.buffer_size,
                                    buffer_trigger=args.buffer_trigger))
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
