"""Voice-Agent multi-agent bridge orchestrator.

Composes:
  - Per-agent adapters in :mod:`voice_agent.providers.agents` sharing ``ask()``:
      * :class:`AntigravityAdapter` (``agy -p --output-format json --conversation <id>``)
      * :class:`OpenCodeAdapter` (``opencode run --format json --session/--continue``)
      * :class:`ClaudeAdapter` (``claude -p --output-format json --resume/--continue``)
  - :class:`GroqRouter` (strict ``json_schema`` structured-output routing)
  - :class:`ResponseRingBuffer` (circular buffer triggering Groq summaries)
  - :class:`VoiceChatStore` (persistent saved chats + fuzzy/ordinal selection)
  - Passive ``receive_hook_event()`` for optional Antigravity ``Stop`` hook updates

Groq always stays active for direct chat, structured routing, selective voice
summaries of coding-agent replies, and automatic fallback when a CLI is absent.
"""
from __future__ import annotations

import asyncio
import contextlib
import time
import urllib.error
from collections.abc import AsyncIterator, Callable
from typing import Any

from voice_agent.providers.agents import (
    CONFIRM_NO_RE,
    CONFIRM_SELF_RE,
    CONFIRM_YES_RE,
    DISPATCH_ASK_THRESHOLD,
    DISPATCH_PASS_THRESHOLD,
    MODEL_ALIASES,
    TRIVIAL_DISPATCH_REASONS,
    AgentAdapter,
    AgentBackend,
    AgentUnavailableError,
    AntigravityAdapter,
    BridgeCommand,
    ClaudeAdapter,
    DispatchDecision,
    DispatchIntent,
    GroqRouter,
    OpenCodeAdapter,
    OutputFormat,
    RouteAction,
    RouteDecision,
    classify_agent_intent,
    detect_agent_switch,
    detect_bridge_command,
    detect_model_switch,
    is_suspicious_model_name,
    is_title_worthy,
    normalize_utterance,
    parse_agy_json,
    parse_claude_json,
    parse_opencode_jsonl,
    parse_ordinal_index,
    resolve_model_name,
    score_dispatch,
    strip_leading_fillers,
)
from voice_agent.providers.chat_store import (
    SavedChat,
    VoiceChatStore,
    derive_chat_title,
    fuzzy_match_title,
    make_chat_id,
)
from voice_agent.providers.hook_receiver import HookResponseEvent
from voice_agent.providers.llm_groq import GroqStreamingLLM
from voice_agent.providers.message_queue import (
    AckMessageQueue,
    MessageKind,
    MessageState,
    QueuedMessage,
)
from voice_agent.providers.response_buffer import (
    BufferTrigger,
    ResponseRingBuffer,
    ResponseStatus,
    clip_head_tail,
)

DEFAULT_VOICE_SUMMARY_PROMPT = (
    "You have a feature of a voice AI agent acting as the spoken interface for "
    "a coding AI agent ({agent_name}). Do NOT read the whole response verbatim. "
    "Give selective, crisp, conversational text (1-3 short sentences) meant to "
    "be heard aloud: summarize ONLY what is actually in the provided response, "
    "the key outcome or error, and any question or decision the user needs to "
    "answer. Never invent results or claim success if the text says an action "
    "timed out or failed. Skip code blocks, diffs, stack traces, JSON payloads, "
    "and long file lists. Never use bullet points, markdown, tables, or emojis."
)

_VALID_BACKENDS: tuple[AgentBackend, ...] = ("groq", "antigravity", "claude", "opencode")
_AGY_HOOK_DEDUP_TTL_S = 15.0


def truncate_for_voice_summary(text: str, max_chars: int = 6000) -> str:
    """Smart head+tail slice so huge diffs/logs don't blow Groq context or TTFT."""
    return clip_head_tail(text, max_chars=max_chars)


class AgentBridgeLLM:
    """Drop-in LLM facade: routes turns via Groq structured output to Groq or CLI adapters."""

    def __init__(
        self,
        groq_llm: GroqStreamingLLM,
        *,
        backend: AgentBackend = "groq",
        summary_prompt_template: str = DEFAULT_VOICE_SUMMARY_PROMPT,
        workdir: str = "",
        timeout_s: float = 120.0,
        max_summary_chars: int = 6000,
        models: dict[str, str] | None = None,
        buffer_capacity: int = 16,
        buffer_trigger_count: int = 1,
        buffer_max_wait_s: float = 2.0,
        queue_capacity: int = 32,
        queue_max_attempts: int = 4,
        queue_visibility_timeout_s: float = 45.0,
        use_message_queue: bool = False,
        message_queue: AckMessageQueue | None = None,
        chat_store: VoiceChatStore | None = None,
        enable_llm_router: bool = True,
        auto_fallback_to_groq: bool = True,
        antigravity_output_format: OutputFormat = "json",
        antigravity_service_url: str = "",
        antigravity_service_token: str = "",
        router: GroqRouter | None = None,
        adapters: dict[str, AgentAdapter] | None = None,
        runners: dict[str, Any] | None = None,
        on_raw_response: Callable[[str, str], None] | None = None,
        on_backend_change: Callable[[AgentBackend], None] | None = None,
        on_model_change: Callable[[AgentBackend, str], None] | None = None,
        on_dispatch_skipped: Callable[[str, DispatchIntent, str], None] | None = None,
        on_dispatch_decision: Callable[[str, DispatchDecision, str], None] | None = None,
        on_buffer_event: Callable[[str], None] | None = None,
        on_queue_event: Callable[[str], None] | None = None,
        on_chats_list: Callable[[list[SavedChat]], None] | None = None,
        on_unsolicited_summary: Callable[[AsyncIterator[str]], None] | None = None,
    ):
        self.groq = groq_llm
        self.backend: AgentBackend = backend
        self.summary_prompt_template = summary_prompt_template
        self.max_summary_chars = max_summary_chars
        self.enable_llm_router = enable_llm_router
        self.auto_fallback_to_groq = auto_fallback_to_groq
        self.use_message_queue = use_message_queue
        self.hook_listening_url = ""
        self.on_raw_response = on_raw_response
        self.on_backend_change = on_backend_change
        self.on_model_change = on_model_change
        self.on_dispatch_skipped = on_dispatch_skipped
        self.on_dispatch_decision = on_dispatch_decision
        self.on_buffer_event = on_buffer_event
        self.on_queue_event = on_queue_event
        self.on_chats_list = on_chats_list
        self.on_unsolicited_summary = on_unsolicited_summary

        self._last_task_pending = False
        self._last_turn_used_groq = False
        self._ack_idx = 0
        self._pending_confirm: str | None = None
        self._active_job: asyncio.Task[str] | None = None
        self._active_job_agent: AgentBackend = backend
        self._active_job_prompt = ""
        self._detached_jobs: list[asyncio.Task[str]] = []
        self.max_detached_jobs = 3
        self.selected_antigravity_conv_id = ""
        self.selected_antigravity_conv_title = ""
        self._last_listed_items: list[tuple[str, str, str]] = []
        self._recent_agy_conv_ids: dict[str, float] = {}

        self.models: dict[AgentBackend, str] = {
            "groq": groq_llm.model,
            "antigravity": "",
            "claude": "",
            "opencode": "",
        }
        if models:
            for k, v in models.items():
                if k in self.models and v:
                    self.models[k] = v  # type: ignore[index]

        self.response_buffer = ResponseRingBuffer(
            capacity=buffer_capacity,
            trigger_count=buffer_trigger_count,
            max_wait_s=buffer_max_wait_s,
        )
        self.message_queue = (
            message_queue
            if message_queue is not None
            else AckMessageQueue(
                capacity=queue_capacity,
                max_attempts=queue_max_attempts,
                visibility_timeout_s=queue_visibility_timeout_s,
                on_event=on_queue_event,
            )
        )
        self.chat_store = chat_store if chat_store is not None else VoiceChatStore(path=None)
        self.current_chat_id = make_chat_id()
        self.current_chat_title = ""

        # Dedicated Groq summarizer so normal chat history stays isolated from summaries.
        self.summarizer = GroqStreamingLLM(
            api_key=groq_llm.client.api_key,
            model=groq_llm.model,
            system_prompt=summary_prompt_template.format(agent_name=backend),
            temperature=0.7,
            max_tokens=groq_llm.max_tokens,
            reasoning_effort=groq_llm.reasoning_effort,
        )
        self.router: GroqRouter = (
            router
            if router is not None
            else GroqRouter(
                client=self.summarizer.client,
                model=groq_llm.model,
                reasoning_effort=groq_llm.reasoning_effort or "low",
            )
        )
        provided = adapters if adapters is not None else runners
        self.adapters: dict[str, AgentAdapter] = (
            provided
            if provided is not None
            else {
                "antigravity": AntigravityAdapter(
                    cwd=workdir,
                    timeout_s=timeout_s,
                    model=self.models["antigravity"],
                    output_format=antigravity_output_format,
                    service_url=antigravity_service_url,
                    service_token=antigravity_service_token,
                ),
                "opencode": OpenCodeAdapter(
                    cwd=workdir,
                    timeout_s=timeout_s,
                    model=self.models["opencode"],
                ),
                "claude": ClaudeAdapter(
                    cwd=workdir,
                    timeout_s=timeout_s,
                    model=self.models["claude"],
                ),
            }
        )
        self.runners = self.adapters
        for name, adapter in self.adapters.items():
            if name in self.models and self.models[name]:  # type: ignore[operator]
                adapter.model = self.models[name]  # type: ignore[index]

    def set_backend(self, backend: AgentBackend) -> None:
        self.backend = backend
        if self.on_backend_change is not None:
            with contextlib.suppress(Exception):
                self.on_backend_change(backend)

    def set_model(self, backend: AgentBackend, model_name: str) -> str:
        resolved = resolve_model_name(backend, model_name)
        self.models[backend] = resolved
        if backend == "groq":
            self.groq.model = resolved
            self.summarizer.model = resolved
            self.router.model = resolved
        else:
            adapter = self.adapters.get(backend)
            if adapter is not None:
                adapter.model = resolved
        if self.on_model_change is not None:
            with contextlib.suppress(Exception):
                self.on_model_change(backend, resolved)
        return resolved

    def _emit_buffer(self, msg: str) -> None:
        if self.on_buffer_event is not None:
            with contextlib.suppress(Exception):
                self.on_buffer_event(msg)

    def _emit_decision(self, agent_name: str, decision: DispatchDecision, text: str) -> None:
        if self.on_dispatch_decision is not None:
            with contextlib.suppress(Exception):
                self.on_dispatch_decision(agent_name, decision, text)
        if decision.action != "dispatch" and self.on_dispatch_skipped is not None:
            with contextlib.suppress(Exception):
                self.on_dispatch_skipped(agent_name, decision.action, text)

    def _reset_groq_history(self) -> None:
        sys_msg = self.groq.history[0] if self.groq.history else {"role": "system", "content": ""}
        self.groq.history = [sys_msg]
        self.groq._pending_user = None

    def _snapshot_chat(self, *, title_hint: str = "") -> None:
        if not self.current_chat_title and title_hint and is_title_worthy(title_hint):
            self.current_chat_title = derive_chat_title(title_hint)
        if not self.current_chat_title:
            return
        adapter = self.adapters.get(self.backend)
        ext_id = (
            str(getattr(adapter, "conversation_id", "") or getattr(adapter, "last_conversation_id", "") or "")
            if adapter is not None
            else ""
        )
        self.chat_store.upsert(
            SavedChat(
                chat_id=self.current_chat_id,
                title=self.current_chat_title,
                backend=self.backend,
                model=self.models.get(self.backend, ""),
                external_session_id=ext_id,
                groq_history=list(self.groq.history),
            )
        )

    def _latest_buffer_snapshot(self) -> str:
        st = self.response_buffer.stats()
        pending = self.response_buffer.pending_events()
        items = list(self.response_buffer._ring)
        if not items:
            return f"none (pending={st['pending']}/{st['trigger_count']}, ring=0/{st['capacity']})"
        last = items[-1]
        snippet = clip_head_tail(last.raw_text, max_chars=260).replace("\n", " ")
        return (
            f"agent={last.agent} status={last.status} summarized={last.summarized} "
            f"pending={len(pending)}/{st['trigger_count']} ring={st['size']}/{st['capacity']} "
            f"text={snippet!r}"
        )

    def _is_own_agy_hook(self, event: HookResponseEvent) -> bool:
        """Skip Stop hook events emitted by Voice-Agent's own ``agy -p`` turns."""
        now = time.monotonic()
        if self._recent_agy_conv_ids:
            expired = [cid for cid, exp in self._recent_agy_conv_ids.items() if exp <= now]
            for cid in expired:
                del self._recent_agy_conv_ids[cid]
        if event.conversation_id and event.conversation_id in self._recent_agy_conv_ids:
            return True
        if (
            self._active_job_agent == "antigravity"
            and self._active_job is not None
            and not self._active_job.done()
        ):
            if (
                event.prompt
                and self._active_job_prompt
                and event.prompt.strip() == self._active_job_prompt.strip()
            ):
                return True
            adapter = self.adapters.get("antigravity")
            cur_cid = str(getattr(adapter, "conversation_id", "") or "")
            if cur_cid and event.conversation_id == cur_cid:
                return True
        return False

    def receive_hook_event(self, event: HookResponseEvent) -> bool:
        """Buffer passive Antigravity desktop-app ``Stop`` hook replies."""
        if self._is_own_agy_hook(event):
            self._emit_buffer("hook skipped (handled by active agy CLI turn)")
            return False
        if (
            self.selected_antigravity_conv_id
            and event.conversation_id
            and event.conversation_id != self.selected_antigravity_conv_id
        ):
            self._emit_buffer(
                f"hook ignored (pinned to '{self.selected_antigravity_conv_title}')"
            )
            return False
        self._last_task_pending = False
        if self.on_raw_response is not None:
            with contextlib.suppress(Exception):
                self.on_raw_response("antigravity", event.text)
        self.response_buffer.push(
            "antigravity",
            event.prompt or "(Antigravity app turn)",
            event.text,
            model=event.model or self.models.get("antigravity", ""),
            status=event.status,
            chat_id=self.current_chat_id,
        )
        st = self.response_buffer.stats()
        self._emit_buffer(
            f"hook pushed antigravity ({event.status}) "
            f"pending={st['pending']}/{st['trigger_count']} ring={st['size']}/{st['capacity']}"
        )
        if event.prompt and is_title_worthy(event.prompt):
            self._snapshot_chat(title_hint=event.prompt)
        exclude = self._active_queued_event_ids() if self.use_message_queue else None
        trigger = self.response_buffer.check_trigger(exclude_ids=exclude)
        if trigger.should_trigger:
            if self.use_message_queue:
                kind: MessageKind = "error" if event.status == "error" else "summary"
                self._enqueue_trigger("antigravity", trigger, kind=kind)
            elif self.on_unsolicited_summary is not None:
                # Mark eagerly so concurrent hook events never double-summarize.
                self.response_buffer.mark_summarized(trigger.events)
                with contextlib.suppress(Exception):
                    self.on_unsolicited_summary(self._summarize_trigger(trigger))
        return False

    async def cancel_active_request(self) -> bool:
        job = self._active_job
        if job is None or job.done():
            self._last_task_pending = False
            return False
        agent = self._active_job_agent
        prompt = self._active_job_prompt
        job.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await job
        self._active_job = None
        self._active_job_agent = self.backend
        self._active_job_prompt = ""
        self._last_task_pending = False
        evt = self.response_buffer.push(
            agent,
            prompt or "(cancelled request)",
            f"Cancelled active {agent} request.",
            model=self.models.get(agent, ""),
            status="cancelled",
            chat_id=self.current_chat_id,
        )
        self.response_buffer.mark_summarized([evt])
        self._emit_buffer(f"cancelled {agent} job (event #{evt.event_id})")
        return True

    async def warmup(self) -> bool:
        return await self.groq.warmup()

    async def aclose(self) -> None:
        jobs_to_cancel: list[asyncio.Task[str]] = []
        if self._active_job is not None and not self._active_job.done():
            jobs_to_cancel.append(self._active_job)
        for t in self._detached_jobs:
            if not t.done() and t not in jobs_to_cancel:
                jobs_to_cancel.append(t)
        for t in jobs_to_cancel:
            t.cancel()
        if jobs_to_cancel:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await asyncio.gather(*jobs_to_cancel, return_exceptions=True)
        self._detached_jobs.clear()
        await self.groq.aclose()
        await self.summarizer.aclose()

    def _active_queued_event_ids(self) -> set[int]:
        ids: set[int] = set()
        for msg in (
            *self.message_queue.pending_messages(),
            *self.message_queue.in_flight_messages(),
        ):
            if isinstance(msg.payload, BufferTrigger):
                ids.update(e.event_id for e in msg.payload.events)
        return ids

    def _enqueue_trigger(
        self,
        agent_name: str,
        trigger: BufferTrigger,
        *,
        kind: MessageKind = "summary",
    ) -> QueuedMessage:
        ids = sorted(e.event_id for e in trigger.events)
        dedup_key = f"{kind}:" + ",".join(str(i) for i in ids)
        return self.message_queue.enqueue(
            agent_name,
            trigger,
            kind=kind,
            dedup_key=dedup_key,
        )

    def ack_message(self, msg_id: str) -> bool:
        """Acknowledge delivery of ``msg_id`` and mark linked buffer events summarized."""
        msg = self.message_queue.get(msg_id)
        ok = self.message_queue.ack(msg_id)
        if ok and msg is not None and isinstance(msg.payload, BufferTrigger):
            self.response_buffer.mark_summarized(msg.payload.events)
        return ok

    def nack_message(
        self,
        msg_id: str,
        *,
        reason: str = "",
        requeue: bool = True,
        delay_s: float | None = None,
    ) -> MessageState | None:
        """Negatively acknowledge ``msg_id`` for retry or dead-lettering."""
        return self.message_queue.nack(
            msg_id, reason=reason, requeue=requeue, delay_s=delay_s
        )

    async def stream_queued_message(self, msg: QueuedMessage) -> AsyncIterator[str]:
        """Yield spoken text for a queued message, caching Groq output across retries."""
        cached = msg.metadata.get("summary_text")
        if isinstance(cached, str) and cached:
            yield cached
            return
        if msg.kind == "error":
            text = f"{msg.source} ran into an error. Please check the terminal for details."
            msg.metadata["summary_text"] = text
            yield text
            return
        if isinstance(msg.payload, BufferTrigger):
            parts: list[str] = []
            async for tok in self._summarize_trigger(msg.payload, mark_done=False):
                parts.append(tok)
                yield tok
            summary = "".join(parts).strip()
            if summary:
                msg.metadata["summary_text"] = summary
            return
        if isinstance(msg.payload, str) and msg.payload.strip():
            msg.metadata["summary_text"] = msg.payload
            yield msg.payload

    async def _summarize_trigger(
        self,
        trigger: BufferTrigger,
        *,
        mark_done: bool = True,
    ) -> AsyncIterator[str]:
        if not trigger.events:
            return
        agents = sorted({e.agent for e in trigger.events})
        label = agents[0] if len(agents) == 1 else ", ".join(agents)
        self._emit_buffer(
            f"trigger={trigger.reason} -> summarizing {len(trigger.events)} "
            f"event(s) via Groq ({label})"
        )
        self.summarizer.history = [{
            "role": "system",
            "content": self.summary_prompt_template.format(agent_name=label),
        }]
        self.summarizer._pending_user = None
        prompt = self.response_buffer.format_for_groq(
            trigger.events, max_chars=self.max_summary_chars
        )
        if mark_done:
            self.response_buffer.mark_summarized(trigger.events)
        async for tok in self.summarizer.stream_response(prompt):
            yield tok

    async def _fallback_to_groq(
        self, agent_name: AgentBackend, user_text: str, reason: str
    ) -> AsyncIterator[str]:
        self._last_turn_used_groq = True
        note = (
            f"[Voice bridge fallback: '{agent_name}' is offline/unavailable "
            f"({reason[:120]}). Answer directly and concisely as the voice assistant.]\n"
        )
        try:
            async for tok in self.groq.stream_response(f"{note}{user_text}"):
                yield tok
        finally:
            if self.groq._pending_user is not None:
                self.groq._pending_user = user_text

    def _record_agy_conv_id(self) -> None:
        adapter = self.adapters.get("antigravity")
        conv_id = str(getattr(adapter, "conversation_id", "") or "")
        if conv_id:
            self._recent_agy_conv_ids[conv_id] = time.monotonic() + _AGY_HOOK_DEDUP_TTL_S

    def _finalize_agent_result(
        self,
        agent_name: AgentBackend,
        user_text: str,
        model_used: str,
        raw_reply: str,
        status: ResponseStatus,
        chat_id: str,
        *,
        exclude_ids: set[int] | None = None,
    ) -> tuple[BufferTrigger, dict[str, int]]:
        if agent_name == "antigravity":
            self._record_agy_conv_id()
        if status == "done" and "still working after" in raw_reply.lower():
            status = "timeout"
        self._last_task_pending = status == "timeout"
        if self.on_raw_response is not None:
            with contextlib.suppress(Exception):
                self.on_raw_response(agent_name, raw_reply)
        self.response_buffer.push(
            agent_name,
            user_text,
            raw_reply,
            model=model_used,
            status=status,
            chat_id=chat_id,
        )
        st = self.response_buffer.stats()
        self._emit_buffer(
            f"pushed {agent_name} ({status}) pending={st['pending']}/{st['trigger_count']} "
            f"ring={st['size']}/{st['capacity']}"
        )
        self._snapshot_chat(title_hint=user_text)
        return self.response_buffer.check_trigger(exclude_ids=exclude_ids), st

    def _schedule_detached_completion(
        self,
        job: asyncio.Task[str],
        agent_name: AgentBackend,
        user_text: str,
        model_used: str,
        chat_id: str,
    ) -> None:
        if job in self._detached_jobs:
            self._detached_jobs.remove(job)
        if self._active_job is job:
            self._active_job = None
            self._active_job_agent = self.backend
            self._active_job_prompt = ""
        if job.cancelled():
            return
        exc = job.exception()
        if exc is not None:
            status: ResponseStatus = "error"
            raw_reply = f"{agent_name} hit an error: {type(exc).__name__}: {str(exc)[:180]}"
        else:
            status = "done"
            raw_reply = job.result()
        exclude = self._active_queued_event_ids() if self.use_message_queue else None
        trigger, _ = self._finalize_agent_result(
            agent_name, user_text, model_used, raw_reply, status, chat_id,
            exclude_ids=exclude,
        )
        if not trigger.should_trigger:
            return
        if self.use_message_queue:
            kind: MessageKind = "error" if status == "error" else "summary"
            self._enqueue_trigger(agent_name, trigger, kind=kind)
            return
        if self.on_unsolicited_summary is None:
            return
        if status == "error":
            self.response_buffer.mark_summarized(trigger.events)
            self._emit_buffer(f"trigger={trigger.reason} -> error surfaced immediately")

            async def _err_stream() -> AsyncIterator[str]:
                yield f"{agent_name} ran into an error. Please check the terminal for details."

            with contextlib.suppress(Exception):
                self.on_unsolicited_summary(_err_stream())
            return
        self.response_buffer.mark_summarized(trigger.events)
        with contextlib.suppress(Exception):
            self.on_unsolicited_summary(self._summarize_trigger(trigger))

    async def _run_agent_turn(self, agent_name: AgentBackend, user_text: str) -> AsyncIterator[str]:
        adapter = self.adapters[agent_name]
        model_used = self.models.get(agent_name, "")
        chat_id = self.current_chat_id
        yield f"On it, sending that to {agent_name}. "
        job: asyncio.Task[str] = asyncio.create_task(adapter.ask(user_text))
        self._active_job = job
        self._active_job_agent = agent_name
        self._active_job_prompt = user_text
        status: ResponseStatus = "done"
        raw_reply = ""
        detached = False
        try:
            raw_reply = await asyncio.shield(job)
        except asyncio.CancelledError:
            # Voice barge-in cancels the spoken turn, NOT the running coding agent.
            # Track even if _active_job was replaced concurrently so no task leaks untracked.
            if not job.done() and not job.cancelling():
                detached = True
                if job not in self._detached_jobs:
                    self._detached_jobs = [t for t in self._detached_jobs if not t.done()]
                    while len(self._detached_jobs) >= self.max_detached_jobs:
                        oldest = self._detached_jobs.pop(0)
                        oldest.cancel()
                        self._emit_buffer(
                            f"cancelled oldest detached {agent_name} job "
                            f"(cap={self.max_detached_jobs})"
                        )
                    self._detached_jobs.append(job)
                self._emit_buffer(
                    f"{agent_name} continuing in background after voice barge-in "
                    f"(detached={len(self._detached_jobs)}/{self.max_detached_jobs})"
                )

                def _on_detached_done(t: asyncio.Task[str]) -> None:
                    self._schedule_detached_completion(
                        t, agent_name, user_text, model_used, chat_id
                    )

                job.add_done_callback(_on_detached_done)
            raise
        except AgentUnavailableError as e:
            self._last_task_pending = False
            if self.on_raw_response is not None:
                with contextlib.suppress(Exception):
                    self.on_raw_response(agent_name, str(e))
            if self.auto_fallback_to_groq:
                self._emit_buffer(f"{agent_name} unavailable -> falling back to Groq")
                yield f"{agent_name} looks offline right now, so I'll answer directly with Groq. "
                async for tok in self._fallback_to_groq(agent_name, user_text, str(e)):
                    yield tok
                return
            yield f"{agent_name} is not available right now. {e}"
            return
        except (urllib.error.URLError, ConnectionError, OSError) as e:
            self._last_task_pending = False
            err_msg = f"{type(e).__name__}: {str(e)[:180]}"
            if self.on_raw_response is not None:
                with contextlib.suppress(Exception):
                    self.on_raw_response(agent_name, err_msg)
            if self.auto_fallback_to_groq:
                self._emit_buffer(f"{agent_name} unreachable -> falling back to Groq")
                yield f"I couldn't reach {agent_name}, so I'll answer directly with Groq instead. "
                async for tok in self._fallback_to_groq(agent_name, user_text, err_msg):
                    yield tok
                return
            status = "error"
            raw_reply = f"{agent_name} hit an error: {err_msg}"
        except Exception as e:
            status = "error"
            raw_reply = f"{agent_name} hit an error: {type(e).__name__}: {str(e)[:180]}"
        finally:
            if not detached:
                if agent_name == "antigravity":
                    self._record_agy_conv_id()
                if self._active_job is job:
                    self._active_job = None
                    self._active_job_agent = self.backend
                    self._active_job_prompt = ""

        trigger, st = self._finalize_agent_result(
            agent_name, user_text, model_used, raw_reply, status, chat_id
        )
        if not trigger.should_trigger:
            yield (
                f"Saved {agent_name}'s response in the buffer "
                f"({st['pending']} of {st['trigger_count']} ready). "
                "Say 'check buffer' anytime to hear the summary."
            )
            return
        if status == "error":
            self.response_buffer.mark_summarized(trigger.events)
            self._emit_buffer(f"trigger={trigger.reason} -> error surfaced immediately")
            yield f"{agent_name} ran into an error. Please check the terminal for details."
            return
        async for tok in self._summarize_trigger(trigger):
            yield tok

    def _clear_pin(self) -> None:
        self.selected_antigravity_conv_id = ""
        self.selected_antigravity_conv_title = ""

    async def _delete_remote_if_supported(self, chat: SavedChat | None) -> bool:
        if chat is None or not chat.external_session_id:
            return False
        adapter = self.adapters.get(chat.backend)
        deleter = getattr(adapter, "delete_conversation", None)
        if callable(deleter):
            return bool(await deleter(chat.external_session_id))
        return False

    def _restore_chat(self, chat: SavedChat) -> None:
        self.current_chat_id = chat.chat_id
        self.current_chat_title = chat.title
        if chat.backend in _VALID_BACKENDS:
            self.set_backend(chat.backend)  # type: ignore[arg-type]
        if chat.model and chat.backend in self.models:
            self.set_model(chat.backend, chat.model)  # type: ignore[arg-type]
        if chat.groq_history:
            self.groq.history = list(chat.groq_history)
            self.groq._pending_user = None
        adapter = self.adapters.get(self.backend)
        if adapter is not None:
            if hasattr(adapter, "conversation_id"):
                adapter.conversation_id = chat.external_session_id
            if hasattr(adapter, "last_conversation_id"):
                adapter.last_conversation_id = chat.external_session_id
        if chat.backend == "antigravity" and chat.external_session_id:
            self.selected_antigravity_conv_id = chat.external_session_id
            self.selected_antigravity_conv_title = chat.title

    async def _handle_action(
        self, decision: RouteDecision, user_text: str
    ) -> AsyncIterator[str]:
        act: RouteAction = decision.action
        agent_name = self.backend

        if act == "switch_backend" and decision.backend is not None:
            self.set_backend(decision.backend)
            self._last_task_pending = False
            self._pending_confirm = None
            if decision.backend == "groq":
                yield "Switched back to Groq. What's on your mind?"
            else:
                yield f"Switched to {decision.backend}. Ready whenever you are!"
            return

        if act == "switch_model" and decision.model:
            tb: AgentBackend = decision.backend or agent_name
            resolved = self.set_model(tb, decision.model)
            known = set(MODEL_ALIASES.get(tb, {}).values())
            if tb == "antigravity" and resolved not in known:
                yield (
                    f"Switched {tb} model to {resolved}. "
                    "Heads up, the standard Antigravity tiers are flash, flash lite, and pro."
                )
            else:
                yield f"Switched {tb} model to {resolved}."
            return

        if act in ("cancel_request", "cancel"):
            cancelled = await self.cancel_active_request()
            if cancelled:
                yield "Done — I cancelled that active request."
            elif self._pending_confirm is not None:
                self._pending_confirm = None
                yield "Okay, I cancelled the pending confirmation."
            else:
                yield "There isn't an active request running right now."
            return

        if act == "unpin_chat":
            had = self.selected_antigravity_conv_title
            self._clear_pin()
            yield (
                f"Unpinned '{had}'. I'll listen to all Antigravity replies again."
                if had
                else "No conversation is pinned right now."
            )
            return

        if act == "delete_all_chats":
            removed = self.chat_store.delete_all()
            self.response_buffer.clear()
            self.message_queue.clear()
            self._reset_groq_history()
            self._pending_confirm = None
            self._last_task_pending = False
            self.current_chat_id = make_chat_id()
            self.current_chat_title = ""
            self._clear_pin()
            for chat in removed:
                await self._delete_remote_if_supported(chat)
            for adapter in self.adapters.values():
                adapter.reset_session()
            yield (
                f"Deleted all {len(removed)} saved chats and cleared memory."
                if removed
                else "Cleared the current chat memory — there were no saved chats left."
            )
            return

        if act == "delete_chat":
            target = self.chat_store.delete(self.current_chat_id)
            if target is None:
                target = self.chat_store.latest()
                if target is not None:
                    self.chat_store.delete(target.chat_id)
            self.response_buffer.clear_chat(target.chat_id if target else self.current_chat_id)
            self._reset_groq_history()
            self._pending_confirm = None
            self._last_task_pending = False
            self.current_chat_id = make_chat_id()
            self.current_chat_title = ""
            self._clear_pin()
            del_adapter = self.adapters.get(self.backend)
            if del_adapter is not None:
                del_adapter.reset_session()
            if target is not None:
                await self._delete_remote_if_supported(target)
                yield f"Deleted chat '{target.title}' and started fresh."
            else:
                yield "Cleared the current chat memory and started fresh."
            return

        if act == "new_chat":
            self._snapshot_chat()
            self._reset_groq_history()
            self._pending_confirm = None
            self._last_task_pending = False
            self.current_chat_id = make_chat_id()
            self.current_chat_title = ""
            self._clear_pin()
            new_adapter = self.adapters.get(self.backend)
            if new_adapter is not None:
                new_adapter.reset_session()
            yield f"Started a brand new voice chat in {self.backend} mode."
            return

        if act == "list_chats":
            chats = self.chat_store.list_recent(limit=10)
            self._last_listed_items = [(c.backend, c.chat_id, c.title) for c in chats]
            if self.on_chats_list is not None:
                with contextlib.suppress(Exception):
                    self.on_chats_list(chats)
            if not chats:
                yield "You don't have any saved chats yet."
                return
            names = ", ".join(f"{i}: {c.title}" for i, c in enumerate(chats[:5], start=1))
            extra = f", and {len(chats) - 5} more" if len(chats) > 5 else ""
            yield f"Your saved chats are {names}{extra}. Say 'select number' or the chat name to continue."
            return

        if act == "continue_chat":
            clean_arg = (decision.query or "").strip()
            ord_idx = parse_ordinal_index(clean_arg) if clean_arg else None
            if ord_idx is not None:
                if not self._last_listed_items:
                    self._last_listed_items = [
                        (c.backend, c.chat_id, c.title)
                        for c in self.chat_store.list_recent(limit=10)
                    ]
                if 0 <= ord_idx < len(self._last_listed_items):
                    _, cid, _ = self._last_listed_items[ord_idx]
                    saved = self.chat_store.get(cid)
                    if saved is not None:
                        self._restore_chat(saved)
                        yield f"Resumed '{saved.title}' on {saved.backend}."
                        return
                yield f"I don't have number {ord_idx + 1}. Say 'list chats' to hear the options."
                return
            chosen = self.chat_store.find_by_query(clean_arg) if clean_arg else None
            if chosen is None and clean_arg:
                items = [(c.chat_id, c.title) for c in self.chat_store.list_recent(limit=50)]
                mid = fuzzy_match_title(clean_arg, items)
                chosen = self.chat_store.get(mid) if mid else None
            if chosen is None and clean_arg:
                yield f"I couldn't find a chat matching '{clean_arg}'. Say 'list chats' to pick one."
                return
            if chosen is None:
                chosen = self.chat_store.latest(exclude_id=self.current_chat_id) or self.chat_store.latest()
            if chosen is None:
                yield "I couldn't find a previous chat to continue yet."
                return
            self._restore_chat(chosen)
            yield f"Resumed '{chosen.title}' on {chosen.backend}."
            return

        if act == "flush_buffer":
            trigger = self.response_buffer.check_trigger(force=True)
            if not trigger.should_trigger:
                ring_items = list(self.response_buffer._ring)
                if not ring_items:
                    yield "The response buffer is empty right now — nothing pending."
                    return
                last = ring_items[-1]
                yield f"Nothing new is pending. The last {last.agent} response ({last.status}) was already summarized."
                return
            async for tok in self._summarize_trigger(trigger):
                yield tok
            return

        if act == "queue_status":
            qs = self.message_queue.stats()
            yield (
                f"Message queue has {qs['queued']} queued, {qs['in_flight']} in flight, "
                f"{qs['total_acked']} acknowledged, {qs['total_retried']} retried, "
                f"and {qs['dead_letter']} in the dead-letter queue."
            )
            return

        if act == "model_status":
            cur = self.models.get(self.backend, "") or "default"
            yield f"You're on {self.backend} using the {cur} model."
            return

        if act == "list_models":
            target_b: AgentBackend = decision.backend or self.backend
            aliases = sorted(set(MODEL_ALIASES.get(target_b, {}).values()))
            if aliases:
                yield (
                    f"For {target_b}, known model aliases are {', '.join(aliases)}. "
                    "You can also switch to any custom model name."
                )
            else:
                yield f"{target_b} accepts any model name supported by its CLI."
            return

        if act == "connection_status":
            statuses = {k: v.connection_status() for k, v in self.adapters.items()}
            ag_info = statuses.get("antigravity", {})
            active_path = str(ag_info.get("active_path") or "offline")
            conv_id = str(ag_info.get("conversation_id") or "")
            conv_note = f", conversation {conv_id[:8]}" if conv_id else ""
            hook_state = "listening" if self.hook_listening_url else "off"
            st = self.response_buffer.stats()
            qs = self.message_queue.stats()
            fb = "on" if self.auto_fallback_to_groq else "off"
            yield (
                f"Active backend is {self.backend}. Antigravity CLI is {active_path}"
                f"{conv_note}, Stop hook is {hook_state}, Groq fallback is {fb}, "
                f"buffer holds {st['size']} of {st['capacity']} events, and queue has "
                f"{qs['queued']} queued, {qs['total_acked']} acked, "
                f"and {qs['dead_letter']} dead-lettered."
            )
            return

        if act == "ask_confirm":
            self._pending_confirm = user_text
            short = user_text.strip()[:80].rstrip(".?!")
            yield (
                f"I'm not quite sure — should I send \"{short}\" to {agent_name}, "
                "or should I just answer it myself?"
            )
            return

        if act == "waiting":
            if self._last_task_pending:
                yield (
                    f"I'm right here with you! {agent_name} is still working on that last request — "
                    "you can check its UI for progress, or just give me something new whenever you'd like."
                )
            else:
                yield (
                    f"No worries, I'm right here! I didn't bother {agent_name} with that. "
                    "Whenever you're ready, just let me know what we should work on."
                )
            return

        if act == "ack":
            friendly_acks = (
                "Hey, I'm right here! What can I help you with?",
                f"Sounds good! Let me know anytime you want {agent_name} to jump on something.",
                "All good, I'm listening! What's next?",
                "Sure thing! Take your time and let me know what you'd like to do.",
            )
            reply = friendly_acks[self._ack_idx % len(friendly_acks)]
            self._ack_idx += 1
            yield reply
            return

        if act == "chat":
            self._last_turn_used_groq = True
            if decision.reply:
                self.groq._pending_user = user_text
                yield decision.reply
                return
            note = (
                f"[Voice bridge status: active backend is '{agent_name}', "
                f"model='{self.models.get(agent_name) or 'default'}', "
                f"latest_buffer={self._latest_buffer_snapshot()}. "
                "Answer concisely without launching a coding agent or inventing outputs.]\n"
            )
            try:
                async for tok in self.groq.stream_response(f"{note}{user_text}"):
                    yield tok
            finally:
                if self.groq._pending_user is not None:
                    self.groq._pending_user = user_text
            return

        # act == "dispatch"
        if self.backend == "groq":
            self._last_turn_used_groq = True
            async for tok in self.groq.stream_response(user_text):
                yield tok
            return
        prompt_to_send = decision.query or user_text
        self._pending_confirm = None
        async for tok in self._run_agent_turn(agent_name, prompt_to_send):
            yield tok

    async def stream_response(self, user_text: str) -> AsyncIterator[str]:
        self._last_turn_used_groq = False

        # Tier 1: Deterministic regex fast paths (0 ms, 0 tokens, works offline).
        model_cmd = detect_model_switch(user_text)
        if model_cmd is not None:
            req_backend, raw_model = model_cmd
            tb: AgentBackend = req_backend or self.backend
            async for tok in self._handle_action(
                RouteDecision(action="switch_model", backend=tb, model=raw_model, confidence=1.0, reason="regex:switch_model"),
                user_text,
            ):
                yield tok
            return

        bridge_cmd = detect_bridge_command(user_text)
        if bridge_cmd is not None:
            cmd, arg = bridge_cmd
            async for tok in self._handle_action(
                RouteDecision(action=cmd, query=arg or None, confidence=1.0, reason=f"regex:{cmd}"),
                user_text,
            ):
                yield tok
            return

        target = detect_agent_switch(user_text)
        if target is not None:
            async for tok in self._handle_action(
                RouteDecision(action="switch_backend", backend=target, confidence=1.0, reason="regex:switch_backend"),
                user_text,
            ):
                yield tok
            return

        if not self.current_chat_title and is_title_worthy(user_text):
            self.current_chat_title = derive_chat_title(user_text)

        if self.backend == "groq":
            self._last_turn_used_groq = True
            self._pending_confirm = None
            async for tok in self.groq.stream_response(user_text):
                yield tok
            return

        agent_name = self.backend
        norm = normalize_utterance(user_text)
        stripped = strip_leading_fillers(user_text) or norm

        if self._pending_confirm is not None:
            pending = self._pending_confirm
            if CONFIRM_YES_RE.match(norm) or CONFIRM_YES_RE.match(stripped):
                self._pending_confirm = None
                self._emit_decision(agent_name, DispatchDecision("dispatch", 1.0, "user_confirmed"), pending)
                async for tok in self._run_agent_turn(agent_name, pending):
                    yield tok
                return
            if CONFIRM_SELF_RE.match(norm) or CONFIRM_SELF_RE.match(stripped):
                self._pending_confirm = None
                self._last_turn_used_groq = True
                self._emit_decision(agent_name, DispatchDecision("chat", 0.0, "user_chose_groq"), pending)
                async for tok in self.groq.stream_response(pending):
                    yield tok
                return
            if CONFIRM_NO_RE.match(norm) or CONFIRM_NO_RE.match(stripped):
                self._pending_confirm = None
                self._emit_decision(agent_name, DispatchDecision("cancel", 0.0, "user_declined"), pending)
                yield f"Okay, I won't send that to {agent_name}."
                return
            self._pending_confirm = None

        # Tier 3 score computed up front so trivial utterances skip the network call.
        scored = score_dispatch(user_text)

        # Tier 2: Groq strict json_schema structured-output router.
        if self.enable_llm_router and scored.reason not in TRIVIAL_DISPATCH_REASONS:
            routed = await self.router.route(
                user_text,
                active_backend=agent_name,
                active_model=self.models.get(agent_name, ""),
                buffer_snapshot=self._latest_buffer_snapshot(),
                pending_confirm=self._pending_confirm,
            )
            if routed is not None:
                act: RouteAction = routed.action
                if act == "switch_model" and routed.model:
                    tb = routed.backend or agent_name
                    candidate = resolve_model_name(tb, routed.model)
                    if is_suspicious_model_name(tb, candidate, user_text):
                        self._emit_decision(tb, DispatchDecision("ask_confirm", 0.45, "llm_router:suspicious_model"), user_text)
                        yield (
                            f"I heard '{candidate}' — did you actually want to switch the "
                            f"{tb} model to '{candidate}', or did you mean a backend like {tb}?"
                        )
                        return
                    self._emit_decision(tb, DispatchDecision("chat", 1.0, "llm_router:switch_model"), user_text)
                    async for tok in self._handle_action(routed, user_text):
                        yield tok
                    return
                if act in (
                    "switch_backend",
                    "cancel_request",
                    "delete_chat",
                    "delete_all_chats",
                    "list_chats",
                    "continue_chat",
                    "unpin_chat",
                    "new_chat",
                    "flush_buffer",
                    "queue_status",
                    "model_status",
                    "list_models",
                    "connection_status",
                ):
                    self._emit_decision(agent_name, DispatchDecision("chat", 1.0, f"llm_router:{act}"), user_text)
                    async for tok in self._handle_action(routed, user_text):
                        yield tok
                    return
                if act in ("dispatch", "ask_confirm", "chat", "waiting", "ack", "cancel"):
                    self._emit_decision(
                        agent_name,
                        DispatchDecision(
                            "chat" if act in ("chat", "ack", "waiting", "cancel") else act,
                            routed.confidence or (0.85 if act == "dispatch" else 0.50 if act == "ask_confirm" else 0.15),
                            f"llm_router:{act}",
                        ),
                        user_text,
                    )
                    async for tok in self._handle_action(routed, user_text):
                        yield tok
                    return

        # Tier 3 fallback: deterministic regex/heuristic scored gate.
        self._emit_decision(agent_name, scored, user_text)
        async for tok in self._handle_action(
            RouteDecision(action=scored.action, confidence=scored.score, reason=scored.reason),
            user_text,
        ):
            yield tok

    def commit_assistant(self, text: str) -> None:
        if self._last_turn_used_groq:
            self.groq.commit_assistant(text)
            self._snapshot_chat()


__all__ = [
    "DEFAULT_VOICE_SUMMARY_PROMPT",
    "DISPATCH_ASK_THRESHOLD",
    "DISPATCH_PASS_THRESHOLD",
    "MODEL_ALIASES",
    "AgentAdapter",
    "AgentBackend",
    "AgentBridgeLLM",
    "AgentUnavailableError",
    "AntigravityAdapter",
    "BridgeCommand",
    "ClaudeAdapter",
    "DispatchDecision",
    "DispatchIntent",
    "GroqRouter",
    "OpenCodeAdapter",
    "RouteDecision",
    "classify_agent_intent",
    "detect_agent_switch",
    "detect_bridge_command",
    "detect_model_switch",
    "is_suspicious_model_name",
    "is_title_worthy",
    "parse_agy_json",
    "parse_claude_json",
    "parse_opencode_jsonl",
    "resolve_model_name",
    "score_dispatch",
    "truncate_for_voice_summary",
]
