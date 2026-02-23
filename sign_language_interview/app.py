"""
app.py  —  Sign Language Interview Assistant
════════════════════════════════════════════
Start:   python app.py
Open:    http://127.0.0.1:5000
"""

import os
import sys
import time
import threading
import json
from collections import deque

import cv2
import numpy as np
from flask import Flask, Response, render_template, jsonify, request
from flask_socketio import SocketIO, emit
from flask_cors import CORS

sys.path.insert(0, os.path.dirname(__file__))
from modules.sign_detector     import SignDetector
from modules.speech_recognizer import SpeechRecognizer
from modules.tts_engine        import TTSEngine

# ── Flask / SocketIO ──────────────────────────────────────────────────────────
app = Flask(__name__)
app.config["SECRET_KEY"] = "sign-lang-interview-key-2024"
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

# ── Globals ───────────────────────────────────────────────────────────────────
sign_detector = SignDetector()
speech_recog  = SpeechRecognizer()
tts_engine    = TTSEngine(rate=160, volume=0.9)

MAX_HISTORY          = 100
sign_history: deque  = deque(maxlen=MAX_HISTORY)
trans_history: deque = deque(maxlen=MAX_HISTORY)

_shutdown_event  = threading.Event()
_cap_lock        = threading.Lock()
_cap: "cv2.VideoCapture | None" = None


# ── Camera helpers ────────────────────────────────────────────────────────────
def _open_camera():
    for idx in range(4):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW if sys.platform == "win32" else 0)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS,          30)
            print(f"[App] Camera opened at index {idx}")
            return cap
    return None


def _generate_frames():
    """MJPEG generator — one request thread per browser tab."""
    global _cap

    with _cap_lock:
        if _cap is None or not _cap.isOpened():
            _cap = _open_camera()

    if _cap is None:
        # Yield a plain error JPEG so the <img> tag shows something
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(blank, "Camera not found", (120, 240),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 80, 220), 2)
        _, buf = cv2.imencode(".jpg", blank)
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
               + buf.tobytes() + b"\r\n")
        return

    try:
        while not _shutdown_event.is_set():
            with _cap_lock:
                if _cap is None or not _cap.isOpened():
                    break
                ret, raw = _cap.read()

            if not ret:
                time.sleep(0.05)
                continue

            # ── Sign detection (crash-safe — detector has its own guard) ──────
            frame, emitted_sign, confidence = sign_detector.process_frame(raw)

            if emitted_sign:
                entry = {
                    "sign":       emitted_sign,
                    "confidence": round(confidence, 3),
                    "timestamp":  time.strftime("%H:%M:%S"),
                }
                sign_history.append(entry)
                socketio.emit("new_sign", entry)
                tts_engine.speak(emitted_sign.replace("_", " "))

            _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                   + buf.tobytes() + b"\r\n")

    except GeneratorExit:
        pass
    except Exception as e:
        print(f"[App] Frame generator error: {e}")


# ── Speech polling thread ─────────────────────────────────────────────────────
def _speech_thread():
    while not _shutdown_event.is_set():
        for sentence in speech_recog.get_all_pending():
            entry = {"text": sentence, "timestamp": time.strftime("%H:%M:%S")}
            trans_history.append(entry)
            socketio.emit("new_transcript", entry)

        partial = speech_recog.partial
        if partial:
            socketio.emit("partial_transcript", {"text": partial})

        time.sleep(0.10)


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    return Response(_generate_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/status")
def api_status():
    return jsonify({
        "status":           "ok",
        "speech_available": speech_recog.available,
        "tts_available":    tts_engine.available,
        "model_mode":       "LSTM" if sign_detector.use_lstm else "rule-based",
        "labels":           sign_detector.labels,
        "label_count":      len(sign_detector.labels),
        "camera_active":    _cap is not None and _cap.isOpened(),
        "time":             time.strftime("%H:%M:%S"),
    })


@app.route("/api/signs")
def api_signs():
    n = request.args.get("n", 20, type=int)
    return jsonify(list(sign_history)[-n:])


@app.route("/api/transcript")
def api_transcript():
    n = request.args.get("n", 20, type=int)
    return jsonify(list(trans_history)[-n:])


@app.route("/api/tts", methods=["POST"])
def api_tts():
    data = request.get_json(silent=True) or {}
    text = str(data.get("text", "")).strip()
    if not text:
        return jsonify({"error": "No text"}), 400
    tts_engine.speak(text)
    return jsonify({"status": "queued", "text": text})


@app.route("/api/clear", methods=["POST"])
def api_clear():
    sign_history.clear()
    trans_history.clear()
    return jsonify({"status": "cleared"})


# ── SocketIO events ───────────────────────────────────────────────────────────
@socketio.on("connect")
def on_connect():
    emit("status", {
        "speech_available": speech_recog.available,
        "tts_available":    tts_engine.available,
        "model_mode":       "LSTM" if sign_detector.use_lstm else "rule-based",
        "label_count":      len(sign_detector.labels),
    })


@socketio.on("speak_text")
def on_speak(data):
    text = str(data.get("text", "")).strip()
    if text:
        tts_engine.speak(text)
        emit("tts_queued", {"text": text})


@socketio.on("request_status")
def on_status():
    emit("status", {
        "speech_available": speech_recog.available,
        "tts_available":    tts_engine.available,
        "model_mode":       "LSTM" if sign_detector.use_lstm else "rule-based",
        "labels":           sign_detector.labels,
        "label_count":      len(sign_detector.labels),
    })


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "=" * 58)
    print("  Sign Language Interview Assistant")
    print(f"  Signs: {len(sign_detector.labels)} total "
          f"(A-Z, 0-9, + interview vocabulary)")
    print("=" * 58)

    speech_recog.start()
    threading.Thread(target=_speech_thread, daemon=True).start()

    print("[App] Open browser at  http://127.0.0.1:5000\n")

    try:
        socketio.run(app, host="127.0.0.1", port=5000,
                     debug=False, use_reloader=False, log_output=False)
    finally:
        print("\n[App] Shutting down ...")
        _shutdown_event.set()
        time.sleep(0.3)          # let generator thread notice shutdown

        speech_recog.stop()
        tts_engine.stop()
        sign_detector.release()  # now thread-safe with _closed flag

        with _cap_lock:
            if _cap and _cap.isOpened():
                _cap.release()

        print("[App] Goodbye.")
