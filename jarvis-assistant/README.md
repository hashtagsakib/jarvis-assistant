# 🤖 Jarvis — Always-On Local Voice Assistant

A **100% offline, fully local, hands-free voice assistant** for consumer laptops.
No cloud APIs. No telemetry. No paid services. Just a microphone, your CPU,
and a small local LLM.

```
🎤 Mic ─► VAD (Silero) ─► Wake Word (openWakeWord) ─► Whisper STT ─► Ollama LLM ─► Piper TTS ─► 🔊 Speaker
```

---

## ✨ Features

- **3-tier hierarchical audio pipeline** that keeps idle CPU usage under ~15%
  on a 4-core laptop.
- **Silero-VAD** gate so the wake-word model only runs on actual speech.
- **openWakeWord** with the default *"Hey Jarvis"* model.
- **faster-whisper** (int8 quantized) for low-latency on-device transcription.
- **Ollama** for local LLM inference (phi3, llama3.2, qwen2.5, …).
- **Piper TTS** for natural-sounding offline speech, with automatic
  `pyttsx3` fallback.
- **Multi-threaded, non-blocking**: never drops audio frames during inference.
- **Self-wake prevention** — Jarvis won't trigger himself when speaking.
- **Graceful Ctrl+C shutdown**, exponential-backoff device reconnect,
  rolling conversation memory.

---

## 📦 Project Structure

```
jarvis-assistant/
├── jarvis.py             # Main program (single-file implementation)
├── requirements.txt      # Python dependencies
├── config.example.yaml   # Example configuration (copy → config.yaml)
├── README.md             # You are here
└── voices/               # Put Piper .onnx voice files here
```

---

## 🛠️ Setup

### 1. System prerequisites

| OS | Command |
|---|---|
| **Linux (Debian/Ubuntu)** | `sudo apt install portaudio19-dev alsa-utils python3-venv` |
| **macOS** | `brew install portaudio sox` |
| **Windows** | Install **Microsoft Visual C++ Build Tools** (for PyAudio) |

### 2. Python environment

```bash
git clone <your-repo> jarvis-assistant
cd jarvis-assistant

python -m venv .venv
source .venv/bin/activate          # Linux/macOS
# .venv\Scripts\activate           # Windows

pip install --upgrade pip
pip install -r requirements.txt

# (Optional, smaller download) CPU-only PyTorch wheels:
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
```

### 3. Install & start Ollama

```bash
# Install: https://ollama.com/download
ollama serve &                     # run the daemon
ollama pull phi3                   # ~2.3 GB, recommended for laptops
# or: ollama pull llama3.2:3b
```

### 4. Install Piper TTS (optional but recommended)

```bash
# Download a release for your OS:
#   https://github.com/rhasspy/piper/releases
# Then move the `piper` binary somewhere on your PATH, e.g.:
sudo mv piper /usr/local/bin/

# Download a voice (en_US-lessac-medium is a great default):
mkdir -p voices && cd voices
wget https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx
wget https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json
cd ..
```

If Piper is missing, Jarvis will automatically fall back to `pyttsx3`
(uses your OS's built-in voice).

### 5. Configuration (optional)

```bash
cp config.example.yaml config.yaml   # edit as desired
```

The current `jarvis.py` reads its tunables from CLI args / env vars rather
than the YAML file directly — the YAML is provided as a single canonical
reference for every knob you can turn. Wire it up via PyYAML if you'd like
file-based config.

---

## 🚀 Running

```bash
# Simplest launch:
python jarvis.py

# Pick a different model & be verbose:
python jarvis.py --ollama-model llama3.2:3b --whisper-model small --verbose

# Custom Piper voice:
python jarvis.py --piper-voice voices/en_US-amy-low.onnx
```

You should see something like:

```
[14:21:08.043] [INFO] [MainThread]       🚀 Jarvis booting up…
[14:21:08.221] [INFO] [AudioProducer]    🎤 Microphone stream opened (16000 Hz, 512-sample chunks)
[14:21:10.514] [INFO] [WakeWordListener] ✅ Wake-word stack ready
[14:21:10.515] [INFO] [WakeWordListener] 💤 [IDLE]     Listening for speech…
[14:21:18.902] [INFO] [WakeWordListener] ✨ [WAKE]     'Hey Jarvis' detected (score=0.73)
[14:21:18.903] [INFO] [WakeWordListener] 🎙️  [RECORD]   Capturing command…
[14:21:21.610] [INFO] [WakeWordListener] 📼 [RECORD]   Captured 2.71s of audio
[14:21:21.611] [INFO] [InferenceWorker]  🧠 [STT]      Transcribing (2.71s of audio)
[14:21:22.402] [INFO] [InferenceWorker]  📝 [STT]      → 'what time is it'
[14:21:22.403] [INFO] [InferenceWorker]  🤖 [LLM]      Querying phi3…
[14:21:23.881] [INFO] [InferenceWorker]  💬 [LLM]      → "I don't have a clock, but..."
[14:21:23.882] [INFO] [InferenceWorker]  🔈 [TTS]      Speaking response
```

Press **Ctrl+C** to exit cleanly.

---

## ⚙️ CLI Options

| Flag | Default | Description |
|---|---|---|
| `--whisper-model` | `base` | `tiny`, `base`, `small`, `medium`, `large-v3` |
| `--ollama-model` | `phi3` | Any tag you've `ollama pull`-ed |
| `--piper-voice` | `voices/en_US-lessac-medium.onnx` | Path to a `.onnx` voice |
| `--wake-threshold` | `0.5` | 0–1; raise if Jarvis triggers too easily |
| `--verbose`, `-v` | off | DEBUG-level logs |

Each flag also has an environment variable: `JARVIS_WHISPER`, `JARVIS_OLLAMA`,
`JARVIS_PIPER`.

---

## 🩺 Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `OSError: PortAudio library not found` | Missing system lib | Linux: `sudo apt install portaudio19-dev` &nbsp;•&nbsp; macOS: `brew install portaudio` |
| `httpx.ConnectError: [Errno 111]` to `127.0.0.1:11434` | Ollama daemon not running | `ollama serve` in another terminal |
| `model "phi3" not found` | Model not pulled | `ollama pull phi3` |
| Jarvis never wakes up | Threshold too high / mic too quiet | Lower `--wake-threshold 0.4`, check input gain |
| Jarvis wakes constantly | Threshold too low / noisy room | Raise `--wake-threshold 0.6` |
| Repeatedly transcribes `"you"` or `"thank you"` | Silero VAD opening on faint noise | Increase `VAD_THRESHOLD` or `VAD_SPEECH_SMOOTH_CHUNKS` in `jarvis.py` |
| `piper: command not found` | Binary not in PATH | Move `piper` to `/usr/local/bin` (or any PATH dir). Falls back to `pyttsx3` automatically. |
| `Audio queue backpressure` warnings | Inference is slower than capture | Use a smaller Whisper model (`tiny`) or LLM (`phi3`) |
| CPU sits at 100% | You're on a `large-v3` Whisper model | Switch to `base` or `small` |
| Jarvis "talks to himself" | Self-wake during TTS | Already mitigated — verify `is_speaking` flag is being set (DEBUG logs) |

---

## 🧠 How It Works (Architecture)

```
┌─────────────────┐      ┌──────────────────┐      ┌────────────────────┐
│ AudioProducer   │ ───► │ WakeWordListener │ ───► │ InferenceWorker    │
│ (PyAudio CB)    │ q1   │  • Silero-VAD    │ q2   │  • faster-whisper  │
│                 │      │  • openWakeWord  │      │  • Ollama (HTTP)   │
│  daemon thread  │      │  • Cmd capture   │      │  • Piper / pyttsx3 │
└─────────────────┘      └──────────────────┘      └────────────────────┘
                                   ▲                          │
                                   │   is_speaking event      │
                                   └──────────────────────────┘
                                       (mutes mic during TTS)
```

- **Tier 0** captures audio in a PyAudio callback — *never blocks*.
- **Tier 1 (VAD)** rejects silent chunks before any heavy ML runs.
- **Tier 2 (Wake word)** runs *only* when speech is present.
- **Tier 3 (Capture)** records until 1.5 s of silence (or 15 s ceiling).
- **Inference worker** runs in its own thread so STT/LLM/TTS latency
  never causes microphone backpressure.

---

## 📝 License

MIT — do what you want, but please don't use it to build something creepy.

## 🙏 Credits

- [Silero VAD](https://github.com/snakers4/silero-vad)
- [openWakeWord](https://github.com/dscripka/openWakeWord)
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
- [Ollama](https://ollama.com/)
- [Piper TTS](https://github.com/rhasspy/piper)
