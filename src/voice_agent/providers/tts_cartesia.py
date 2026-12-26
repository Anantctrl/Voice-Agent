"""Streaming TTS providers (Component 7).

- Cartesia Sonic over WebSocket: first audio in ~90 ms, PCM16 @ 16 kHz.
- ElevenLabs Turbo v2.5 over WebSocket (stream-input).
- ElevenLabs v4 (`eleven_v4`): REST chunked streaming — v4 is NOT accepted
  on the TTS WebSocket (HTTP 400); realtime v4-turbo lives on a different
  Text-to-Dialogue socket. REST gives one POST per phrase, PCM16 @ 16 kHz.
- ``create_tts_provider(cfg)`` factory picks from AgentConfig.tts_provider.

All paths yield raw PCM16 mono bytes ready for the DAC queue.
"""
from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import uuid
from collections.abc import AsyncIterator
from typing import Any

import httpx
import websockets


def _decode_audio_payload(payload: str) -> bytes:
    """Decode base64-encoded PCM16 audio payload from TTS WebSocket frames."""
    s = payload.strip().strip('"')
    if not s:
        return b""
    try:
        # Handle explicit hex prefix if ever encountered; never guess hex on
        # plain base64 (valid base64 can begin with [0-9a-fA-F]).
        if s.startswith(("0x", "0X")):
            return bytes.fromhex(s[2:])
        pad = "=" * (-len(s) % 4)
        return base64.b64decode(s + pad)
    except Exception:
        return b""


class CartesiaStreamingTTS:
    WS_URL = "wss://api.cartesia.ai/tts/websocket"
    WS_VERSION = "2025-04-16"

    def __init__(self, api_key: str, voice_id: str,
                 model_id: str = "sonic-latest", sample_rate: int = 16_000):
        if not api_key:
            raise ValueError("CARTESIA_API_KEY is required for cartesia TTS.")
        self.api_key = api_key
        self.voice_id = voice_id
        self.model_id = model_id
        self.sample_rate = sample_rate
        self._ws: Any = None
        self._ws_lock = asyncio.Lock()

    def _url(self) -> str:
        return f"{self.WS_URL}?api_key={self.api_key}&cartesia_version={self.WS_VERSION}"

    async def _get_ws(self):
        if self._ws is not None:
            closed = getattr(self._ws, "closed", False)
            state = getattr(self._ws, "state", None)
            if not closed and (state is None or str(getattr(state, "name", "")).upper() != "CLOSED"):
                return self._ws
            self._ws = None
        self._ws = await websockets.connect(self._url(), max_size=8 * 1024 * 1024)
        return self._ws

    async def _drop_ws(self) -> None:
        ws, self._ws = self._ws, None
        if ws is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(ws.close(), 1.0)

    async def aclose(self) -> None:
        await self._drop_ws()

    async def warmup(self) -> bool:
        """Background TLS/DNS warmup: keep one persistent socket open."""
        try:
            async with self._ws_lock:
                await self._get_ws()
                return True
        except Exception:
            return False

    async def synthesize_stream(self, text: str) -> AsyncIterator[bytes]:
        text = (text or "").strip()
        if not text:
            return
        max_attempts = 2
        for attempt in range(max_attempts):
            ctx_id = uuid.uuid4().hex
            completed = False
            yielded_any = False
            async with self._ws_lock:
                ws = await self._get_ws()
                try:
                    await ws.send(json.dumps({
                        "context_id": ctx_id,
                        "model_id": self.model_id,
                        "transcript": text,
                        "voice": {"mode": "id", "id": self.voice_id},
                        "output_format": {"container": "raw", "encoding": "pcm_s16le",
                                          "sample_rate": self.sample_rate},
                        "language": "en",
                    }))
                    async for message in ws:
                        try:
                            data = json.loads(message)
                        except Exception:
                            continue
                        msg_ctx = data.get("context_id")
                        if msg_ctx is not None and msg_ctx != ctx_id:
                            continue  # stale frame from an earlier cancelled context
                        if data.get("type") == "error" or data.get("error"):
                            raise RuntimeError(
                                f"cartesia error ({data.get('status_code', '?')}): "
                                f"{data.get('error') or data}"
                            )
                        chunk_b64 = data.get("data") or data.get("audio") or ""
                        if chunk_b64:
                            raw = _decode_audio_payload(chunk_b64)
                            if raw:
                                yielded_any = True
                                yield raw
                        if data.get("done", False) or data.get("status") == "done":
                            completed = True
                            break
                    return
                except asyncio.CancelledError:
                    with contextlib.suppress(Exception):
                        await ws.send(json.dumps({"context_id": ctx_id, "cancel": True}))
                    await self._drop_ws()
                    raise
                except (websockets.ConnectionClosed, OSError):
                    await self._drop_ws()
                    if yielded_any or attempt + 1 >= max_attempts:
                        raise
                except Exception:
                    await self._drop_ws()
                    raise
                finally:
                    if not completed:
                        await self._drop_ws()


class ElevenLabsStreamingTTS:
    def __init__(self, api_key: str, voice_id: str = "21m00Tcm4TlvDq8ikWAM",
                 model_id: str = "eleven_turbo_v2_5", sample_rate: int = 16_000):
        if not api_key:
            raise ValueError("ELEVENLABS_API_KEY is required for elevenlabs TTS.")
        self.api_key = api_key
        self.voice_id = voice_id
        self.model_id = model_id
        self.sample_rate = sample_rate
        self._client: httpx.AsyncClient | None = None

    def _http(self) -> httpx.AsyncClient:
        """One pooled client per session: keep-alive avoids a TLS handshake per phrase."""
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=30.0)
        return self._client

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def _connect(self, url: str):
        try:
            return websockets.connect(url, max_size=8 * 1024 * 1024,
                                      additional_headers={"xi-api-key": self.api_key})
        except TypeError:
            return websockets.connect(url, max_size=8 * 1024 * 1024,
                                      extra_headers={"xi-api-key": self.api_key})  # type: ignore

    def _is_v4(self) -> bool:
        return (self.model_id or "").lower().startswith("eleven_v4")

    def _output_format(self) -> str:
        return f"pcm_{self.sample_rate}"

    async def _synthesize_rest(self, text: str) -> AsyncIterator[bytes]:
        """Eleven v4 path: chunked-REST streaming (no TTS WebSocket)."""
        url = (f"https://api.elevenlabs.io/v1/text-to-speech/{self.voice_id}/stream"
               f"?output_format={self._output_format()}")
        async with self._http().stream(
            "POST", url,
            headers={"xi-api-key": self.api_key, "Content-Type": "application/json"},
            json={"text": text, "model_id": self.model_id,
                  "voice_settings": {"stability": 0.5, "similarity_boost": 0.75}},
        ) as resp:
            if resp.status_code != 200:
                body = (await resp.aread())[:200]
                raise RuntimeError(f"elevenlabs HTTP {resp.status_code}: {body!r}")
            async for chunk in resp.aiter_bytes(4096):
                if chunk:
                    yield bytes(chunk)

    async def warmup(self) -> bool:
        """Background TLS/DNS warmup: handshake then close, no audio."""
        if self._is_v4():
            try:
                # Any HTTP response proves DNS+TLS are warm in the pooled client;
                # restricted keys get 401 on /v1/user, which must not fail warmup.
                await self._http().get("https://api.elevenlabs.io/v1/models",
                                       headers={"xi-api-key": self.api_key}, timeout=10.0)
                return True
            except Exception:
                return False
        try:
            url = (f"wss://api.elevenlabs.io/v1/text-to-speech/{self.voice_id}/stream-input"
                   f"?model_id={self.model_id}&output_format={self._output_format()}")
            async with self._connect(url):
                return True
        except Exception:
            return False

    async def synthesize_stream(self, text: str) -> AsyncIterator[bytes]:
        text = (text or "").strip()
        if not text:
            return
        if self._is_v4():
            async for chunk in self._synthesize_rest(text):
                yield chunk
            return
        url = (f"wss://api.elevenlabs.io/v1/text-to-speech/{self.voice_id}/stream-input"
               f"?model_id={self.model_id}&output_format={self._output_format()}")
        async with self._connect(url) as ws:
            await ws.send(json.dumps({"text": text, "voice_settings": {"stability": 0.5}}))
            await ws.send(json.dumps({"text": ""}))  # flush / EOS marker
            async for message in ws:
                if isinstance(message, bytes):
                    yield message
                else:
                    try:
                        data = json.loads(message)
                    except Exception:
                        continue
                    audio_b64 = data.get("audio") or ""
                    if audio_b64:
                        with contextlib.suppress(Exception):
                            yield base64.b64decode(audio_b64)
                    if data.get("isFinal") or data.get("is_final"):
                        break


def create_tts_provider(cfg):  # -> CartesiaStreamingTTS | ElevenLabsStreamingTTS
    provider = (cfg.tts_provider or "cartesia").lower()
    if provider == "elevenlabs":
        return ElevenLabsStreamingTTS(api_key=cfg.elevenlabs_api_key,
                                      voice_id=cfg.elevenlabs_voice_id,
                                      model_id=cfg.elevenlabs_model,
                                      sample_rate=cfg.sample_rate)
    return CartesiaStreamingTTS(api_key=cfg.cartesia_api_key,
                                voice_id=cfg.cartesia_voice_id,
                                model_id=cfg.cartesia_model,
                                sample_rate=cfg.sample_rate)
