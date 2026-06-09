#!/usr/bin/env python3
# ============================================================================
# Jarvis — Always-On, Hands-Free, Fully Local Voice Assistant
# ----------------------------------------------------------------------------
# A production-grade Python implementation of a hierarchical, 3-tier
# audio pipeline (VAD → Wake Word → Command Capture) driving a local
# STT (faster-whisper) → LLM (Ollama) → TTS (Piper) inference chain.
#
# INSTALLATION (Python 3.10+ recommended)
# ----------------------------------------------------------------------------
#   python -m venv .venv && source .venv/bin/activate     # Linux/macOS
#   python -m venv .venv && .venv\Scripts\activate        # Windows
#
#   pip install --upgrade pip
#   pip install -r requirements.txt
#
# SYSTEM PREREQUISITES
# ----------------------------------------------------------------------------
#   1. Ollama daemon running:        `ollama serve`
#   2. Pull a small model:           `ollama pull phi3`  (or llama3.2:3b)
#   3. Piper TTS binary in PATH + a downloaded voice (.onnx + .onnx.json)
#      Download: https://github.com/rhasspy/piper/releases
#   4. Linux only: `sudo apt install portaudio19-dev` before pip install pyaudio
#   5. macOS: `brew install portaudio`
#
# USAGE
# ----------------------------------------------------------------------------
#   python jarvis.py
#   python jarvis.py --ollama-model llama3.2:3b --whisper-model small --verbose
# ============================================================================

from __future__ import annotations

import argparse
import logging
import os
import platform
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, List, Optional

import numpy as np

# ----------------------------------------------------------------------------
# Constants & Tunables
# ----------------------------------------------------------------------------
SAMPLE_RATE: int = 16_000
CHUNK_SAMPLES: int = 512          # 32 ms @ 16 kHz — required by Silero-VAD
CHANNELS: int = 1
SAMPLE_WIDTH_BYTES: int = 2       # int16

# VAD
VAD_THRESHOLD: float = 0.5
VAD_SPEECH_SMOOTH_CHUNKS: int = 3    # consecutive speech chunks to "open the gate"
PREROLL_MS: int = 300                # audio prepended when speech starts
SILENCE_TAIL_SEC: float = 1.5        # end-of-command silence
HARD_RECORD_CEILING_SEC: float = 15  # safety cap on command length

# Wake word
WAKE_WORD_NAME: str = "hey_jarvis"
WAKE_THRESHOLD: float = 0.5
WAKE_COOLDOWN_SEC: float = 1.0

# Queues
AUDIO_QUEUE_MAX: int = 100
COMMAND_QUEUE_MAX: int = 4

# LLM
LLM_TIMEOUT_SEC: float = 20.0
HISTORY_TURNS: int = 6
SYSTEM_PROMPT: str = (
    "You are Jarvis, a witty and concise AI assistant. "
    "Respond conversationally in 2-3 sentences maximum. "
    "Never use markdown, bullet points, code blocks, or emojis — "
    "your output will be spoken aloud."
)

# STT
WHISPER_MIN_CHARS: int = 2
STT_FALSE_POSITIVES = {"", ".", "you", "thank you", "thanks", "bye", "okay"}

DEFAULT_PIPER_VOICE = Path("voices/en_US-lessac-medium.onnx")

# ----------------------------------------------------------------------------
# Logging
# ----------------------------------------------------------------------------
LOG_FORMAT = "[%(asctime)s.%(msecs)03d] [%(levelname)s] [%(threadName)s] %(message)s"
DATE_FORMAT = "%H:%M:%S"


def setup_logging(verbose: bool) -> logging.Logger:
    """Configure root logger with a clean, threaded format."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format=LOG_FORMAT, datefmt=DATE_FORMAT)
    # Tame noisy third-party loggers
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    return logging.getLogger("jarvis")


log = logging.getLogger("jarvis")


# ----------------------------------------------------------------------------
# Shared state / coordination primitives
# ----------------------------------------------------------------------------
@dataclass
class JarvisState:
    """Cross-thread coordination flags + queues."""
    shutdown: threading.Event = field(default_factory=threading.Event)
    is_speaking: threading.Event = field(default_factory=threading.Event)
    audio_q: "queue.Queue[np.ndarray]" = field(
        default_factory=lambda: queue.Queue(maxsize=AUDIO_QUEUE_MAX)
    )
    command_q: "queue.Queue[np.ndarray]" = field(
        default_factory=lambda: queue.Queue(maxsize=COMMAND_QUEUE_MAX)
    )


# ============================================================================
# Tier 0 — Audio Producer
# ============================================================================
class AudioProducer(threading.Thread):
    """
    Continuously captures 16 kHz / 16-bit mono audio from the default input
    device via PyAudio (callback mode) and pushes int16 numpy chunks onto
    state.audio_q. Auto-reconnects on device errors.
    """

    def __init__(self, state: JarvisState) -> None:
        super().__init__(name="AudioProducer", daemon=True)
        self.state = state
        self._pa = None
        self._stream = None
        self._dropped = 0

    def _open_stream(self) -> None:
        import pyaudio
        self._pa = pyaudio.PyAudio()
        self._stream = self._pa.open(
            format=pyaudio.paInt16,
            channels=CHANNELS,
            rate=SAMPLE_RATE,
            input=True,
            frames_per_buffer=CHUNK_SAMPLES,
            stream_callback=self._callback,
        )
        self._stream.start_stream()
        log.info("🎤 Microphone stream opened (%d Hz, %d-sample chunks)",
                 SAMPLE_RATE, CHUNK_SAMPLES)

    def _callback(self, in_data, frame_count, time_info, status):
        import pyaudio
        if status:
            log.debug("PyAudio status flag: %s", status)
        # If Jarvis is speaking, do not push audio (prevents self-wake).
        if not self.state.is_speaking.is_set():
            chunk = np.frombuffer(in_data, dtype=np.int16)
            try:
                self.state.audio_q.put_nowait(chunk)
            except queue.Full:
                # Backpressure: drop oldest, push newest
                try:
                    self.state.audio_q.get_nowait()
                    self.state.audio_q.put_nowait(chunk)
                except queue.Empty:
                    pass
                self._dropped += 1
                if self._dropped % 50 == 1:
                    log.warning("Audio queue backpressure (dropped %d frames)",
                                self._dropped)
        return (None, pyaudio.paContinue)

    def run(self) -> None:
        retries = 0
        while not self.state.shutdown.is_set():
            try:
                self._open_stream()
                while not self.state.shutdown.is_set():
                    time.sleep(0.1)
                break
            except Exception as exc:
                retries += 1
                wait = min(2 ** retries, 10)
                log.error("AudioProducer error (%s). Reconnecting in %ds…",
                          exc, wait)
                time.sleep(wait)
                if retries > 3:
                    log.critical("Microphone unavailable. Shutting down.")
                    self.state.shutdown.set()
                    return
            finally:
                self._cleanup()

    def _cleanup(self) -> None:
        try:
            if self._stream is not None:
                self._stream.stop_stream()
                self._stream.close()
        except Exception:
            pass
        try:
            if self._pa is not None:
                self._pa.terminate()
        except Exception:
            pass
        self._stream = None
        self._pa = None


# ============================================================================
# Tier 1 + 2 — VAD Gate & Wake Word Detector
# ============================================================================
class WakeWordListener(threading.Thread):
    """
    Consumes raw audio chunks. Runs Silero-VAD first; only when speech is
    detected does it feed audio into openWakeWord. On wake detection, it
    captures the full command (until ≥SILENCE_TAIL_SEC of silence) and
    enqueues it for inference.
    """

    def __init__(self, state: JarvisState, wake_threshold: float) -> None:
        super().__init__(name="WakeWordListener", daemon=True)
        self.state = state
        self.wake_threshold = wake_threshold

        self._vad_model = None
        self._oww_model = None

        # Rolling pre-roll buffer (PREROLL_MS of audio) so we don't clip
        # the beginning of "Hey Jarvis".
        preroll_chunks = max(1, int((PREROLL_MS / 1000) * SAMPLE_RATE / CHUNK_SAMPLES))
        self._preroll: Deque[np.ndarray] = deque(maxlen=preroll_chunks)

        self._speech_run = 0
        self._last_wake_time = 0.0

    # ---------------- model loading ----------------
    def _load_models(self) -> None:
        import torch
        log.info("Loading Silero-VAD…")
        self._vad_model, _ = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            trust_repo=True,
            verbose=False,
        )
        self._vad_model.eval()

        log.info("Loading openWakeWord ('%s')…", WAKE_WORD_NAME)
        from openwakeword.model import Model as OWWModel
        # Download default models on first run
        try:
            from openwakeword.utils import download_models
            download_models()
        except Exception as exc:
            log.debug("openWakeWord download skipped: %s", exc)

        self._oww_model = OWWModel(
            wakeword_models=[WAKE_WORD_NAME],
            inference_framework="onnx",
        )
        log.info("✅ Wake-word stack ready")

    # ---------------- inference helpers ----------------
    def _vad_prob(self, chunk_int16: np.ndarray) -> float:
        import torch
        f32 = chunk_int16.astype(np.float32) / 32768.0
        with torch.no_grad():
            prob = self._vad_model(torch.from_numpy(f32), SAMPLE_RATE).item()
        return float(prob)

    def _wake_score(self, chunk_int16: np.ndarray) -> float:
        scores = self._oww_model.predict(chunk_int16)
        return float(scores.get(WAKE_WORD_NAME, 0.0))

    # ---------------- command capture (Tier 3) ----------------
    def _capture_command(self, primer_chunks: List[np.ndarray]) -> np.ndarray:
        """
        Record audio into a buffer until SILENCE_TAIL_SEC of continuous
        silence is observed or HARD_RECORD_CEILING_SEC is reached.
        """
        log.info("🎙️  [RECORD]   Capturing command…")
        # Audible beep so user knows we're listening
        try:
            print("\a", end="", flush=True)
        except Exception:
            pass

        buffer: List[np.ndarray] = list(primer_chunks)
        silence_chunks_needed = int(SILENCE_TAIL_SEC * SAMPLE_RATE / CHUNK_SAMPLES)
        ceiling_chunks = int(HARD_RECORD_CEILING_SEC * SAMPLE_RATE / CHUNK_SAMPLES)
        silent_run = 0

        while not self.state.shutdown.is_set():
            try:
                chunk = self.state.audio_q.get(timeout=0.5)
            except queue.Empty:
                continue
            buffer.append(chunk)
            prob = self._vad_prob(chunk)
            if prob < VAD_THRESHOLD:
                silent_run += 1
            else:
                silent_run = 0
            if silent_run >= silence_chunks_needed:
                break
            if len(buffer) >= ceiling_chunks:
                log.warning("Hit hard recording ceiling (%ds)",
                            HARD_RECORD_CEILING_SEC)
                break

        audio = np.concatenate(buffer).astype(np.float32) / 32768.0
        duration = len(audio) / SAMPLE_RATE
        log.info("📼 [RECORD]   Captured %.2fs of audio", duration)
        return audio

    # ---------------- main loop ----------------
    def run(self) -> None:
        try:
            self._load_models()
        except Exception as exc:
            log.critical("Failed to load wake/VAD models: %s", exc)
            log.debug(traceback.format_exc())
            self.state.shutdown.set()
            return

        log.info("💤 [IDLE]     Listening for speech…")

        while not self.state.shutdown.is_set():
            try:
                chunk = self.state.audio_q.get(timeout=0.5)
            except queue.Empty:
                continue

            self._preroll.append(chunk)

            # ---- Tier 1: VAD gate ----
            vad_p = self._vad_prob(chunk)
            if vad_p < VAD_THRESHOLD:
                self._speech_run = 0
                continue

            self._speech_run += 1
            if self._speech_run < VAD_SPEECH_SMOOTH_CHUNKS:
                continue

            # ---- Tier 2: wake word ----
            score = self._wake_score(chunk)
            log.debug("VAD=%.2f Wake=%.2f", vad_p, score)

            now = time.monotonic()
            if score >= self.wake_threshold and (now - self._last_wake_time) > WAKE_COOLDOWN_SEC:
                self._last_wake_time = now
                log.info("✨ [WAKE]     'Hey Jarvis' detected (score=%.2f)", score)

                # ---- Tier 3: command capture ----
                primer = list(self._preroll)
                self._preroll.clear()
                command_audio = self._capture_command(primer_chunks=primer)

                try:
                    self.state.command_q.put_nowait(command_audio)
                except queue.Full:
                    log.warning("Command queue full — dropping this command")

                self._speech_run = 0
                log.info("💤 [IDLE]     Returning to wake-word watch")


# ============================================================================
# Inference Worker — STT → LLM → TTS
# ============================================================================
class InferenceWorker(threading.Thread):
    """Consumes captured commands and runs the STT→LLM→TTS pipeline."""

    def __init__(
        self,
        state: JarvisState,
        whisper_model_name: str,
        ollama_model_name: str,
        piper_voice: Path,
    ) -> None:
        super().__init__(name="InferenceWorker", daemon=True)
        self.state = state
        self.whisper_model_name = whisper_model_name
        self.ollama_model_name = ollama_model_name
        self.piper_voice = piper_voice

        self._whisper = None
        self._history: List[dict] = []
        self._tts_engine = self._detect_tts_engine()

    # ---------------- model loading ----------------
    def _load_whisper(self) -> None:
        from faster_whisper import WhisperModel
        log.info("Loading faster-whisper '%s' (CPU/int8)…", self.whisper_model_name)
        self._whisper = WhisperModel(
            self.whisper_model_name, device="cpu", compute_type="int8"
        )
        log.info("✅ Whisper ready")

    def _detect_tts_engine(self) -> str:
        if shutil.which("piper") and self.piper_voice.exists():
            log.info("🔊 Using Piper TTS (voice=%s)", self.piper_voice.name)
            return "piper"
        log.warning(
            "Piper binary or voice file not found — falling back to pyttsx3"
        )
        return "pyttsx3"

    # ---------------- pipeline steps ----------------
    def _transcribe(self, audio_f32: np.ndarray) -> str:
        if self._whisper is None:
            self._load_whisper()

        log.info("🧠 [STT]      Transcribing (%.2fs of audio)",
                 len(audio_f32) / SAMPLE_RATE)
        segments, _ = self._whisper.transcribe(
            audio_f32,
            language="en",
            beam_size=1,
            vad_filter=True,
        )
        text = " ".join(seg.text.strip() for seg in segments).strip()
        log.info("📝 [STT]      → %r", text)
        return text

    def _query_llm(self, user_text: str) -> str:
        import ollama
        # Rolling history
        self._history.append({"role": "user", "content": user_text})
        self._history = self._history[-HISTORY_TURNS * 2:]

        messages = [{"role": "system", "content": SYSTEM_PROMPT}] + self._history

        log.info("🤖 [LLM]      Querying %s…", self.ollama_model_name)
        try:
            resp = ollama.chat(
                model=self.ollama_model_name,
                messages=messages,
                options={"num_predict": 200, "temperature": 0.7},
            )
            reply = resp["message"]["content"].strip()
        except Exception as exc:
            log.error("Ollama error: %s", exc)
            return "I can't reach my brain right now. Is Ollama running?"

        self._history.append({"role": "assistant", "content": reply})
        log.info("💬 [LLM]      → %r", reply)
        return reply

    def _speak(self, text: str) -> None:
        if not text:
            return
        self.state.is_speaking.set()
        try:
            log.info("🔈 [TTS]      Speaking response")
            if self._tts_engine == "piper":
                self._speak_piper(text)
            else:
                self._speak_pyttsx3(text)
        except Exception as exc:
            log.error("TTS error: %s", exc)
        finally:
            # Drain any audio that crept into the queue during playback
            self._drain_audio_queue()
            self.state.is_speaking.clear()

    def _speak_piper(self, text: str) -> None:
        """Pipe text through Piper, then play raw PCM via the OS player."""
        system = platform.system()
        if system == "Linux":
            player_cmd = ["aplay", "-q", "-r", "22050", "-f", "S16_LE", "-t", "raw", "-"]
        elif system == "Darwin":
            # macOS: use sox `play` if available, else write a temp wav
            if shutil.which("play"):
                player_cmd = ["play", "-q", "-t", "raw", "-r", "22050",
                              "-b", "16", "-c", "1", "-e", "signed-integer", "-"]
            else:
                return self._speak_pyttsx3(text)
        else:
            # Windows: fall back to pyttsx3 (Piper-on-Windows pipe playback
            # requires extra tooling)
            return self._speak_pyttsx3(text)

        piper_cmd = ["piper", "--model", str(self.piper_voice), "--output-raw"]
        piper = subprocess.Popen(
            piper_cmd, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        )
        player = subprocess.Popen(
            player_cmd, stdin=piper.stdout, stderr=subprocess.DEVNULL,
        )
        assert piper.stdin is not None
        piper.stdin.write(text.encode("utf-8"))
        piper.stdin.close()
        player.wait()
        piper.wait()

    def _speak_pyttsx3(self, text: str) -> None:
        try:
            import pyttsx3
        except ImportError:
            log.error("pyttsx3 not installed; cannot speak.")
            return
        engine = pyttsx3.init()
        engine.setProperty("rate", 180)
        engine.say(text)
        engine.runAndWait()
        engine.stop()

    def _drain_audio_queue(self) -> None:
        drained = 0
        while True:
            try:
                self.state.audio_q.get_nowait()
                drained += 1
            except queue.Empty:
                break
        if drained:
            log.debug("Drained %d audio chunks post-TTS", drained)

    # ---------------- main loop ----------------
    def run(self) -> None:
        while not self.state.shutdown.is_set():
            try:
                audio = self.state.command_q.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                text = self._transcribe(audio)
                lowered = text.lower().strip(" .,!?")
                if len(lowered) < WHISPER_MIN_CHARS or lowered in STT_FALSE_POSITIVES:
                    log.info("🙉 Ignoring noise/false positive: %r", text)
                    continue
                reply = self._query_llm(text)
                self._speak(reply)
            except Exception as exc:
                log.error("InferenceWorker error: %s", exc)
                log.debug(traceback.format_exc())


# ============================================================================
# Orchestrator
# ============================================================================
class JarvisAssistant:
    """Top-level façade. Wires threads together and manages lifecycle."""

    def __init__(
        self,
        whisper_model: str = "base",
        ollama_model: str = "phi3",
        piper_voice: Path = DEFAULT_PIPER_VOICE,
        wake_threshold: float = WAKE_THRESHOLD,
    ) -> None:
        self.state = JarvisState()
        self.producer = AudioProducer(self.state)
        self.listener = WakeWordListener(self.state, wake_threshold)
        self.worker = InferenceWorker(
            self.state, whisper_model, ollama_model, piper_voice
        )

    def start(self) -> None:
        log.info("=" * 60)
        log.info("🚀 Jarvis booting up…")
        log.info("=" * 60)
        self.producer.start()
        self.listener.start()
        self.worker.start()

        try:
            while not self.state.shutdown.is_set():
                time.sleep(0.5)
        except KeyboardInterrupt:
            log.info("⌨️  Ctrl+C received")
        finally:
            self.stop()

    def stop(self) -> None:
        log.info("🛑 Shutting down…")
        self.state.shutdown.set()
        for t in (self.producer, self.listener, self.worker):
            t.join(timeout=5)
            if t.is_alive():
                log.warning("Thread %s did not exit cleanly", t.name)
        log.info("👋 Goodbye.")


# ============================================================================
# CLI / main entrypoint
# ============================================================================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Jarvis — always-on local voice assistant"
    )
    p.add_argument("--whisper-model", default=os.getenv("JARVIS_WHISPER", "base"),
                   help="faster-whisper model size (tiny/base/small/medium)")
    p.add_argument("--ollama-model", default=os.getenv("JARVIS_OLLAMA", "phi3"),
                   help="Ollama model tag (e.g. phi3, llama3.2:3b)")
    p.add_argument("--piper-voice", default=os.getenv("JARVIS_PIPER", str(DEFAULT_PIPER_VOICE)),
                   help="Path to a Piper .onnx voice file")
    p.add_argument("--wake-threshold", type=float, default=WAKE_THRESHOLD,
                   help="openWakeWord activation threshold (0–1)")
    p.add_argument("--verbose", "-v", action="store_true",
                   help="Enable DEBUG logging")
    return p.parse_args()


def install_signal_handlers(assistant: JarvisAssistant) -> None:
    def _handler(signum, _frame):
        log.info("Received signal %s", signum)
        assistant.state.shutdown.set()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _handler)
        except (ValueError, OSError):
            # SIGTERM is not available on Windows
            pass


def main() -> int:
    args = parse_args()
    global log
    log = setup_logging(args.verbose)

    assistant = JarvisAssistant(
        whisper_model=args.whisper_model,
        ollama_model=args.ollama_model,
        piper_voice=Path(args.piper_voice),
        wake_threshold=args.wake_threshold,
    )
    install_signal_handlers(assistant)
    try:
        assistant.start()
    except Exception as exc:
        log.critical("Fatal error: %s", exc)
        log.debug(traceback.format_exc())
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
