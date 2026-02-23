"""
modules/tts_engine.py
──────────────────────
Offline Text-to-Speech using pyttsx3.
Runs speech in a background thread so it never blocks the main loop.
"""

import threading
import queue
import time

try:
    import pyttsx3
    PYTTSX3_OK = True
except ImportError:
    PYTTSX3_OK = False
    print("[TTS] pyttsx3 not installed — TTS disabled.")


class TTSEngine:
    """
    Thread-safe TTS wrapper.

    Usage:
        tts = TTSEngine()
        tts.speak("Hello, welcome to the interview.")
        tts.stop()
    """

    def __init__(self, rate: int = 165, volume: float = 0.9):
        self.available  = False
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._running   = False
        self._engine    = None
        self.rate       = rate
        self.volume     = volume

        if not PYTTSX3_OK:
            return

        try:
            # We initialise the engine inside the worker thread because
            # some platforms require the engine to live on the same thread
            # that created it.
            self.available = True
            self._running  = True
            self._thread   = threading.Thread(
                target=self._worker, daemon=True, name="TTS-Worker"
            )
            self._thread.start()
            print(f"[TTS] Engine ready  rate={rate}  volume={volume}")
        except Exception as e:
            print(f"[TTS] Init error: {e}")
            self.available = False

    # ── Public API ──────────────────────────────────────────────────────────────
    def speak(self, text: str):
        """Queue text for speaking (non-blocking)."""
        if self.available and text.strip():
            self._queue.put(text.strip())

    def stop(self):
        """Stop TTS and clean up."""
        self._running = False
        self._queue.put(None)          # sentinel to unblock worker
        if self._thread:
            self._thread.join(timeout=3)

    # ── Internal ────────────────────────────────────────────────────────────────
    def _worker(self):
        """Background thread: initialise engine and process the queue."""
        try:
            engine = pyttsx3.init()
            engine.setProperty("rate",   self.rate)
            engine.setProperty("volume", self.volume)

            # Prefer a clear voice if available
            voices = engine.getProperty("voices")
            for v in voices:
                if "english" in v.name.lower() or "zira" in v.name.lower():
                    engine.setProperty("voice", v.id)
                    break

            self._engine = engine

            while self._running:
                try:
                    text = self._queue.get(timeout=0.5)
                except queue.Empty:
                    continue

                if text is None:          # sentinel
                    break

                try:
                    engine.say(text)
                    engine.runAndWait()
                except Exception as e:
                    print(f"[TTS] Speak error: {e}")

        except Exception as e:
            print(f"[TTS] Worker init error: {e}")
            self.available = False
