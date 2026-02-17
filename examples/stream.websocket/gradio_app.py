"""
Gradio client for the stream_cl real-time ASR WebSocket server.

Streams microphone audio (PCM-16, 16 kHz, mono) to
ws://localhost:8080/realtime and prepends transcribed text
at the TOP of the text area.

Usage:
    pip install -r requirements.txt
    python gradio_app.py                            # default ws://localhost:8080/realtime
    python gradio_app.py --uri ws://host:port/realtime
"""

# Disable Gradio / HuggingFace telemetry — must be set before importing gradio
import os
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["DO_NOT_TRACK"] = "1"

import argparse
import asyncio
import logging

import gradio as gr
import numpy as np
import websockets

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# WebSocket client wrapper
# ---------------------------------------------------------------------------
class ASRClient:
    """Manages a persistent WebSocket connection to the stream_cl server."""

    def __init__(self, uri: str):
        self.uri = uri
        self.ws = None
        self.lines: list[str] = []       # newest first
        self.status = "Disconnected"

    # -- connection management -----------------------------------------------

    async def connect(self) -> bool:
        try:
            logger.info("Connecting to %s …", self.uri)
            self.ws = await websockets.connect(self.uri)
            self.status = "✅ Connected"
            logger.info("Connected")
            return True
        except Exception as exc:
            self.status = f"❌ Connection error: {exc}"
            logger.error("Connection failed: %s", exc)
            self.ws = None
            return False

    async def _ensure_connected(self) -> bool:
        if self.ws is not None:
            return True
        return await self.connect()

    # -- send / receive ------------------------------------------------------

    async def send_audio(self, pcm_bytes: bytes) -> str:
        if not await self._ensure_connected():
            return self._text()

        # Send audio
        try:
            await self.ws.send(pcm_bytes)
        except Exception as exc:
            logger.error("Send error: %s — reconnecting …", exc)
            self.ws = None
            self.status = f"⚠️ Reconnecting ({exc})"
            if await self.connect():
                try:
                    await self.ws.send(pcm_bytes)
                except Exception:
                    pass
            return self._text()

        # Drain all pending replies (non-blocking)
        try:
            while True:
                msg = await asyncio.wait_for(self.ws.recv(), timeout=0.01)
                stripped = msg.strip()
                if stripped and not self._is_junk(stripped):
                    # Prepend newest text at the TOP
                    self.lines.insert(0, stripped)
        except asyncio.TimeoutError:
            pass
        except websockets.exceptions.ConnectionClosed:
            self.status = "🔌 Connection closed by server"
            self.ws = None
        except Exception as exc:
            logger.error("Receive error: %s", exc)

        return self._text()

    @staticmethod
    def _is_junk(text: str) -> bool:
        """Filter out whisper special/hallucinated tokens."""
        t = text.strip().lower()
        if t.startswith("[") and t.endswith("]"):
            return True                       # [BLANK_AUDIO], [MUSIC], etc.
        if t.startswith("(") and t.endswith(")"):
            return True                       # (growling), (silence), etc.
        return False

    # -- helpers -------------------------------------------------------------

    def _text(self) -> str:
        return "\n".join(self.lines)

    def clear(self) -> tuple[str, str]:
        self.lines.clear()
        return "", self.status


# ---------------------------------------------------------------------------
# CLI args → default URI
# ---------------------------------------------------------------------------
_parser = argparse.ArgumentParser()
_parser.add_argument(
    "--uri",
    default="ws://localhost:8080/realtime",
    help="WebSocket URI of the stream_cl server",
)
_args, _ = _parser.parse_known_args()

client = ASRClient(_args.uri)


TARGET_SR = 16_000  # whisper expects 16 kHz


def _resample(y: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Resample audio from sr_in to sr_out using linear interpolation."""
    if sr_in == sr_out:
        return y
    ratio = sr_out / sr_in
    n_out = int(len(y) * ratio)
    indices = np.arange(n_out) / ratio
    indices = np.clip(indices, 0, len(y) - 1)
    idx_floor = indices.astype(np.int64)
    idx_ceil = np.minimum(idx_floor + 1, len(y) - 1)
    frac = indices - idx_floor
    return y[idx_floor] * (1 - frac) + y[idx_ceil] * frac


# ---------------------------------------------------------------------------
# Audio processing callback
# ---------------------------------------------------------------------------
async def process_audio(audio):
    """Gradio streaming callback — converts audio chunk & sends to server."""
    if audio is None:
        return client._text(), client.status

    sr, y = audio

    # Ensure float64 for resampling
    if y.dtype.kind == "i":
        y = y.astype(np.float64) / 32768.0
    else:
        y = y.astype(np.float64)

    # Ensure mono
    if y.ndim > 1:
        y = y.mean(axis=1)

    # Resample to 16 kHz (whisper's expected rate)
    if sr != TARGET_SR:
        y = _resample(y, sr, TARGET_SR)

    # Convert to PCM-16
    y_int16 = (np.clip(y, -1.0, 1.0) * 32767).astype(np.int16)

    text = await client.send_audio(y_int16.tobytes())
    return text, client.status


def clear_transcription():
    text, status = client.clear()
    return text, status


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------
with gr.Blocks(
    title="Whisper Realtime ASR",
) as demo:
    gr.Markdown(
        "## 🎙️ Realtime Whisper ASR\n"
        "Stream your microphone to a `stream_cl` WebSocket server and see "
        "transcribed text appear in real-time (newest on top)."
    )

    with gr.Row():
        status_box = gr.Textbox(
            label="Server status",
            value="Ready — press record to start",
            interactive=False,
            scale=3,
        )

    with gr.Row():
        with gr.Column(scale=1):
            mic = gr.Audio(
                sources=["microphone"],
                type="numpy",
                streaming=True,
                label="🎤 Microphone",
            )
            clear_btn = gr.Button("🗑️  Clear transcription", variant="secondary")

        with gr.Column(scale=2):
            transcript = gr.Textbox(
                label="📝 Transcription (newest on top)",
                lines=18,
                max_lines=40,
                interactive=False,
            )

    # Wire up events
    mic.stream(
        process_audio,
        inputs=[mic],
        outputs=[transcript, status_box],
        time_limit=60_000,
    )
    clear_btn.click(
        clear_transcription,
        outputs=[transcript, status_box],
    )

if __name__ == "__main__":
    logger.info("Starting Gradio app (server URI: %s) …", _args.uri)
    demo.launch(theme=gr.themes.Soft())
