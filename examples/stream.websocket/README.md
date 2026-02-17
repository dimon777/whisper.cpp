# stream.websocket — Realtime ASR over WebSocket

WebSocket server wrapping the core `stream.cpp` transcription logic.
Receives raw PCM-16 audio via WebSocket and broadcasts transcribed text
back to all connected clients.

## Build

```bash
# From the repo root (ensure you already ran cmake once):
cmake --build build --target stream-websocket
```

The build will automatically fetch **Crow** (C++ web framework) and
**Asio** (networking) as dependencies.

## Run the server

```bash
./build/bin/stream-websocket \
    -m models/ggml-base.en.bin \
    --port 8080 \
    -t 4 \
    --step 500 \
    --length 5000
```

All the same flags from `stream` are supported (`--step`, `--length`,
`--keep`, `--vad-thold`, …) — plus `--port` to choose the WebSocket
listening port.

## Run the Gradio client

```bash
pip install -r examples/stream.websocket/requirements.txt
python examples/stream.websocket/gradio_app.py
# optionally:  --uri ws://host:port/realtime
```

Open the printed URL in your browser, click the microphone, and start
speaking. Transcribed text appears at the **top** of the text area
(newest first).

## WebSocket protocol

| Direction      | Format                         |
| -------------- | ------------------------------ |
| Client → Server | Binary frames: PCM 16-bit LE, 16 kHz, mono |
| Server → Client | Text frames: transcribed text segments |

Endpoint: `ws://<host>:<port>/realtime`
