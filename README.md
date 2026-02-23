# 🤟 Sign Language Interview Assistant

A **fully local, free, open-source** bi-directional communication tool for deaf and speech-impaired candidates in job interviews.

No cloud APIs. No paid services. Everything runs on `localhost`.

---

## ✨ Features

| Feature | Technology | Notes |
|---------|-----------|-------|
| Sign Language → Text | MediaPipe Hands + LSTM | 14 built-in rule-based signs; 20 signs after training |
| Speech → Text | Vosk (offline) | 40 MB model, fully offline |
| Text-to-Speech | pyttsx3 | System voices, no internet |
| Real-time webcam | OpenCV + MJPEG | 30 fps |
| Web interface | Flask + SocketIO | Split-screen, dark UI |
| Confidence score | Displayed live | Bar + percentage |

---

## 🖥️ System Requirements

- **OS:** Windows 10/11, Linux (Ubuntu 20.04+), macOS 11+
- **Python:** 3.9 – 3.11 (TensorFlow limitation)
- **RAM:** 4 GB minimum, 8 GB recommended
- **Webcam:** Any USB or built-in camera
- **Microphone:** For speech recognition

---

## 🚀 Quick Start

### Option A — Automated Setup (recommended)

```bash
git clone <this-repo>
cd sign_language_interview
python setup.py
```

### Option B — Manual Setup

#### 1. Create virtual environment

```bash
python -m venv venv

# Windows:
venv\Scripts\activate

# Linux / macOS:
source venv/bin/activate
```

#### 2. Install Python dependencies

**Windows:**
```bash
pip install --upgrade pip
pip install pipwin
pipwin install pyaudio
pip install -r requirements.txt
```

**Linux:**
```bash
sudo apt-get install -y portaudio19-dev python3-dev
pip install --upgrade pip
pip install -r requirements.txt
```

**macOS:**
```bash
brew install portaudio
pip install --upgrade pip
pip install -r requirements.txt
```

#### 3. Download Vosk speech model (~40 MB)

```bash
python -c "from modules.speech_recognizer import download_vosk_model; download_vosk_model()"
```

Or download manually from https://alphacephei.com/vosk/models → `vosk-model-small-en-us-0.15`  
Extract to: `models/vosk-model-small-en-us-0.15/`

#### 4. Run the app

```bash
python app.py
```

Open: **http://127.0.0.1:5000**

---

## 🧠 Training a Custom LSTM Model (for higher accuracy)

The app works out of the box with rule-based detection. For better accuracy with 20 signs, train the LSTM model:

### Step 1 — Collect training data

```bash
python training/collect_data.py
```

- Select a sign number (or `all`)
- Press **SPACE** to begin a 3-second countdown, then perform the sign
- Aim for **30–50 samples per sign**
- Repeat for each sign you want to recognise

### Step 2 — Train the model

```bash
python training/train_model.py
```

Training takes 2–10 minutes depending on your hardware.  
The model is saved to `models/sign_lstm.h5`.

### Step 3 — Restart the app

```bash
python app.py
```

The app automatically loads `sign_lstm.h5` if it exists.

---

## 📁 Project Structure

```
sign_language_interview/
│
├── app.py                        # Main Flask + SocketIO application
├── requirements.txt              # Python dependencies
├── setup.py                      # Automated setup script
├── README.md                     # This file
│
├── models/
│   ├── __init__.py
│   ├── lstm_model.py             # LSTM architecture + label list
│   ├── sign_lstm.h5              # Trained model (created after training)
│   └── labels.json               # Saved sign labels
│   └── vosk-model-small-en-us-0.15/  # Vosk speech model (downloaded)
│
├── modules/
│   ├── __init__.py
│   ├── sign_detector.py          # MediaPipe + LSTM/rule-based detector
│   ├── speech_recognizer.py      # Vosk offline STT
│   └── tts_engine.py             # pyttsx3 TTS engine
│
├── training/
│   ├── collect_data.py           # Webcam data collection tool
│   ├── train_model.py            # LSTM training script
│   └── data/                     # Collected landmark sequences (npy files)
│       ├── hello/
│       │   ├── 0000.npy
│       │   └── ...
│       └── ...
│
├── static/
│   ├── css/style.css             # Dark split-screen UI
│   └── js/app.js                 # SocketIO client + UI logic
│
└── templates/
    └── index.html                # Main web template
```

---

## 🔤 Supported Signs (Rule-based, no training required)

| Sign | Gesture |
|------|---------|
| hello | Open hand (all fingers up) |
| no | Fist (all fingers down) |
| yes | Thumbs-up |
| bad | Thumbs-down |
| question | Index finger only pointing |
| skills | Peace sign (index + middle) |
| work | Three fingers (index + middle + ring) |
| finish | Pinky finger only |
| please | All fingers except thumb extended |
| help | Thumb + pinky (ILY sign) |
| understand | OK circle (thumb + index) |
| ready | Thumb + index pinch |
| answer | Three fingers no thumb |

After training: all 20 signs from `models/lstm_model.py → SIGN_LABELS`

---

## 🎛️ Interface Guide

```
┌────────────────────────────────────────────────────────┐
│  🤟 Sign Language Interview Assistant    [status badges]│
├────────────────────────────────────┬───────────────────┤
│  📷 Sign Language → Text           │  🎙 Speech → Text │
│  (Candidate panel)                 │  (Interviewer)    │
│                                    │                   │
│  ┌──────────────────────────────┐  │  ┌─────────────┐ │
│  │     WEBCAM FEED + OVERLAYS   │  │  │ Live speech │ │
│  └──────────────────────────────┘  │  │ transcript  │ │
│                                    │  └─────────────┘ │
│  Current: HELLO  (88%)  ████████   │                   │
│                                    │  Transcript log   │
│  Sign Log                          │                   │
│  ┌──────────────────────────────┐  │  ┌─────────────┐ │
│  │ hello    88%  14:23:10       │  │  │ "Tell me    │ │
│  │ yes      85%  14:23:05       │  │  │  about your │ │
│  └──────────────────────────────┘  │  │  experience"│ │
│                                    │  └─────────────┘ │
│  Quick Phrases: [hello] [yes] ...  │                   │
│                                    │  🔊 TTS Box       │
│                                    │  [type + Speak]   │
└────────────────────────────────────┴───────────────────┘
```

---

## 🔧 Troubleshooting

| Problem | Solution |
|---------|----------|
| Camera not found | Check webcam is connected; allow browser camera permission |
| Speech badge shows OFF | Download Vosk model (see Step 3 above) |
| pyaudio install fails on Windows | Run `pipwin install pyaudio` |
| TensorFlow install fails | Use Python 3.9–3.11; avoid 3.12 |
| Signs not detected | Ensure good lighting; keep hand within webcam view |
| App crashes on start | Check all requirements installed in correct venv |

---

## 🔌 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Web interface |
| `/video_feed` | GET | MJPEG webcam stream |
| `/api/status` | GET | App health + config JSON |
| `/api/signs?n=20` | GET | Last N detected signs |
| `/api/transcript?n=20` | GET | Last N speech lines |
| `/api/tts` | POST | Speak `{"text": "..."}` |
| `/api/clear` | POST | Clear all logs |

---

## 📜 License

MIT — free for personal and commercial use.

---

## 🙏 Credits

- [MediaPipe](https://mediapipe.dev/) — hand landmark detection
- [Vosk](https://alphacephei.com/vosk/) — offline speech recognition
- [pyttsx3](https://pyttsx3.readthedocs.io/) — offline TTS
- [TensorFlow](https://tensorflow.org/) — LSTM model training
- [Flask-SocketIO](https://flask-socketio.readthedocs.io/) — real-time web server
