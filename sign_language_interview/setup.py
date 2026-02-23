"""
setup.py
─────────
One-click setup script for Windows / Linux / macOS.
Run once after cloning the repo:
  python setup.py
"""

import os
import sys
import subprocess
import urllib.request
import zipfile
import shutil

BASE  = os.path.dirname(os.path.abspath(__file__))
VENV  = os.path.join(BASE, "venv")

# ─── Helper ───────────────────────────────────────────────────────────────────
def run(cmd, **kw):
    print(f"\n$ {' '.join(cmd) if isinstance(cmd, list) else cmd}")
    result = subprocess.run(cmd, shell=isinstance(cmd, str), **kw)
    if result.returncode != 0:
        print(f"[!] Command failed with code {result.returncode}")
    return result.returncode == 0

# ─── 1. Check Python ──────────────────────────────────────────────────────────
def check_python():
    ver = sys.version_info
    print(f"[Setup] Python {ver.major}.{ver.minor}.{ver.micro}")
    if ver.major < 3 or (ver.major == 3 and ver.minor < 9):
        print("[!] Python 3.9+ required.")
        sys.exit(1)

# ─── 2. Create virtual environment ───────────────────────────────────────────
def create_venv():
    if os.path.exists(VENV):
        print("[Setup] venv already exists — skipping creation.")
        return
    print("[Setup] Creating virtual environment ...")
    run([sys.executable, "-m", "venv", VENV])

def venv_python():
    if sys.platform == "win32":
        return os.path.join(VENV, "Scripts", "python.exe")
    return os.path.join(VENV, "bin", "python")

def venv_pip():
    if sys.platform == "win32":
        return os.path.join(VENV, "Scripts", "pip.exe")
    return os.path.join(VENV, "bin", "pip")

# ─── 3. Install dependencies ──────────────────────────────────────────────────
def install_deps():
    pip = venv_pip()
    req = os.path.join(BASE, "requirements.txt")

    print("[Setup] Upgrading pip ...")
    run([pip, "install", "--upgrade", "pip"])

    print("[Setup] Installing requirements ...")

    # Windows: PyAudio needs a wheel, not the source
    if sys.platform == "win32":
        run([pip, "install",
             "pipwin"], capture_output=True)
        run([venv_python(), "-m", "pipwin", "install", "pyaudio"])
    else:
        # Linux: apt-get portaudio
        print("[Setup] On Linux, ensure libportaudio2 is installed:")
        print("  sudo apt-get install -y portaudio19-dev")

    run([pip, "install", "-r", req])

# ─── 4. Download Vosk model ───────────────────────────────────────────────────
VOSK_MODEL_NAME = "vosk-model-small-en-us-0.15"
VOSK_MODEL_URL  = (
    "https://alphacephei.com/vosk/models/"
    "vosk-model-small-en-us-0.15.zip"
)
VOSK_MODEL_DIR  = os.path.join(BASE, "models", VOSK_MODEL_NAME)

def download_vosk():
    if os.path.exists(VOSK_MODEL_DIR):
        print("[Setup] Vosk model already downloaded.")
        return

    os.makedirs(os.path.join(BASE, "models"), exist_ok=True)
    zip_path = VOSK_MODEL_DIR + ".zip"

    print(f"[Setup] Downloading Vosk model (~40 MB) ...")
    try:
        def reporthook(count, block, total):
            pct = count * block * 100 // max(total, 1)
            print(f"\r  {pct}% ", end="", flush=True)

        urllib.request.urlretrieve(VOSK_MODEL_URL, zip_path, reporthook)
        print()  # newline after progress
        print("[Setup] Extracting Vosk model ...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(os.path.join(BASE, "models"))
        os.remove(zip_path)
        print(f"[Setup] Vosk model ready at {VOSK_MODEL_DIR}")
    except Exception as e:
        print(f"[!] Vosk download failed: {e}")
        print("    Download manually from:", VOSK_MODEL_URL)
        print(f"    Extract to: {os.path.join(BASE, 'models')}")

# ─── 5. Create data dirs ──────────────────────────────────────────────────────
def create_dirs():
    for d in ["models", "training/data", "static/css", "static/js", "templates"]:
        os.makedirs(os.path.join(BASE, d), exist_ok=True)
    print("[Setup] Directory structure verified.")

# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    print("=" * 55)
    print("  Sign Language Interview Assistant — Setup")
    print("=" * 55)

    check_python()
    create_dirs()
    create_venv()
    install_deps()
    download_vosk()

    py = venv_python()

    print("\n" + "=" * 55)
    print("  ✅  Setup complete!")
    print("=" * 55)
    print(f"""
Next steps:
──────────
1. (Optional) Collect training data for better sign accuracy:
   {py} training/collect_data.py

2. (Optional) Train the LSTM model on collected data:
   {py} training/train_model.py

3. Start the application:
   {py} app.py

4. Open in your browser:
   http://127.0.0.1:5000

Without training, the app uses rule-based detection for 14 signs.
Training improves accuracy to 20 signs and above.
""")


if __name__ == "__main__":
    main()
