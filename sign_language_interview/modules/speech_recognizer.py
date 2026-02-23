"""
modules/speech_recognizer.py
─────────────────────────────
Offline speech-to-text using Vosk.

Model download (run once):
  python -c "from modules.speech_recognizer import download_vosk_model; download_vosk_model()"

Or manually: https://alphacephei.com/vosk/models
  → vosk-model-small-en-us-0.15  (40 MB, fast)
  → vosk-model-en-us-0.22        (1.8 GB, accurate)
"""

import os
import sys
import json
import queue
import threading
import urllib.request
import zipfile
import time

# ── Optional imports (graceful failure) ──────────────────────────────────────
try:
    import pyaudio
    PYAUDIO_OK = True
except ImportError:
    PYAUDIO_OK = False
    print("[SpeechRecognizer] pyaudio not installed — mic disabled.")

try:
    from vosk import Model, KaldiRecognizer
    VOSK_OK = True
except ImportError:
    VOSK_OK = False
    print("[SpeechRecognizer] vosk not installed — speech disabled.")


# ─── Vosk model path ──────────────────────────────────────────────────────────
BASE_DIR   = os.path.join(os.path.dirname(__file__), "..", "models")
MODEL_NAME = "vosk-model-small-en-us-0.15"
MODEL_DIR  = os.path.join(BASE_DIR, MODEL_NAME)
MODEL_URL  = (
    "https://alphacephei.com/vosk/models/"
    "vosk-model-small-en-us-0.15.zip"
)


def download_vosk_model():
    """Download & unzip the Vosk small English model (≈ 40 MB)."""
    if os.path.exists(MODEL_DIR):
        print(f"[Vosk] Model already at {MODEL_DIR}")
        return True
    os.makedirs(BASE_DIR, exist_ok=True)
    zip_path = os.path.join(BASE_DIR, MODEL_NAME + ".zip")
    print(f"[Vosk] Downloading model (~40 MB) from {MODEL_URL} ...")
    try:
        urllib.request.urlretrieve(MODEL_URL, zip_path)
        print("[Vosk] Extracting ...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(BASE_DIR)
        os.remove(zip_path)
        print(f"[Vosk] Model ready at {MODEL_DIR}")
        return True
    except Exception as e:
        print(f"[Vosk] Download failed: {e}")
        return False


# ─── SpeechRecognizer ─────────────────────────────────────────────────────────
class SpeechRecognizer:
    """
    Runs continuous microphone capture + Vosk recognition in a background thread.
    Recognised sentences are pushed to `self.transcript_queue`.

    Usage:
        sr = SpeechRecognizer()
        sr.start()
        ...
        text = sr.get_latest()   # non-blocking
        ...
        sr.stop()
    """

    SAMPLE_RATE = 16_000      # Hz — Vosk expects 16 kHz mono
    CHUNK_SIZE  = 4_096       # samples per callback

    def __init__(self):
        self.available        = False
        self.running          = False
        self.transcript_queue: queue.Queue[str] = queue.Queue(maxsize=100)
        self.partial_text     = ""
        self._thread: threading.Thread | None = None
        self._audio: "pyaudio.PyAudio | None"  = None
        self._stream: "pyaudio.Stream | None"  = None
        self._recognizer: "KaldiRecognizer | None" = None

        if not PYAUDIO_OK or not VOSK_OK:
            print("[SpeechRecognizer] Dependencies missing — disabled.")
            return

        # Load Vosk model
        if not os.path.exists(MODEL_DIR):
            print(f"[SpeechRecognizer] Model not found at {MODEL_DIR}")
            print("  Run: python -c \"from modules.speech_recognizer import "
                  "download_vosk_model; download_vosk_model()\"")
            return

        try:
            model              = Model(MODEL_DIR)
            self._recognizer   = KaldiRecognizer(model, self.SAMPLE_RATE)
            self._recognizer.SetWords(True)
            self.available     = True
            print("[SpeechRecognizer] Vosk model loaded successfully.")
        except Exception as e:
            print(f"[SpeechRecognizer] Model load error: {e}")

    # ── Public API ──────────────────────────────────────────────────────────────
    def start(self):
        """Open mic and start background recognition thread."""
        if not self.available or self.running:
            return
        try:
            self._audio  = pyaudio.PyAudio()
            self._stream = self._audio.open(
                format            = pyaudio.paInt16,
                channels          = 1,
                rate              = self.SAMPLE_RATE,
                input             = True,
                frames_per_buffer = self.CHUNK_SIZE
            )
            self.running  = True
            self._thread  = threading.Thread(
                target=self._recognition_loop, daemon=True
            )
            self._thread.start()
            print("[SpeechRecognizer] Microphone capture started.")
        except Exception as e:
            print(f"[SpeechRecognizer] Could not open mic: {e}")
            self.available = False

    def stop(self):
        """Stop recognition and release audio resources."""
        self.running = False
        if self._stream:
            try:
                self._stream.stop_stream()
                self._stream.close()
            except Exception:
                pass
        if self._audio:
            try:
                self._audio.terminate()
            except Exception:
                pass
        if self._thread:
            self._thread.join(timeout=2)
        print("[SpeechRecognizer] Stopped.")

    def get_latest(self) -> str | None:
        """Return the oldest completed transcript sentence, or None."""
        try:
            return self.transcript_queue.get_nowait()
        except queue.Empty:
            return None

    def get_all_pending(self) -> list[str]:
        """Drain all pending complete sentences."""
        results = []
        while True:
            item = self.get_latest()
            if item is None:
                break
            results.append(item)
        return results

    @property
    def partial(self) -> str:
        """Most recent partial transcript (in-progress speech)."""
        return self.partial_text

    # ── Internal loop ───────────────────────────────────────────────────────────
    def _recognition_loop(self):
        """Background thread: reads mic chunks, feeds to Vosk."""
        while self.running:
            try:
                data = self._stream.read(self.CHUNK_SIZE, exception_on_overflow=False)
            except Exception:
                time.sleep(0.05)
                continue

            if self._recognizer.AcceptWaveform(data):
                result_json = json.loads(self._recognizer.Result())
                text        = result_json.get("text", "").strip()
                if text:
                    if not self.transcript_queue.full():
                        self.transcript_queue.put(text)
                    self.partial_text = ""
            else:
                partial_json      = json.loads(self._recognizer.PartialResult())
                self.partial_text = partial_json.get("partial", "")
