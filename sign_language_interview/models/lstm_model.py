"""
models/lstm_model.py
─────────────────────
LSTM model for Sign Language Recognition.
Input : Sequence of 30 frames × 63 features (21 landmarks × x,y,z)
Output: Softmax probability over all sign classes.

Label set covers:
  • ASL alphabet  : a–z  (26 static hand shapes)
  • Numbers       : 0–9  (10 signs)
  • Interview words: hello, thank_you, yes, no, please, … (30+ signs)
"""

import os
import json
import numpy as np

# ── TensorFlow (optional — app works rule-based without it) ───────────────────
try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential, load_model
    from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    print("[Model] TensorFlow not available — rule-based detection only.")


# ═══════════════════════════════════════════════════════════════════════════════
#  Label definitions
# ═══════════════════════════════════════════════════════════════════════════════

# ASL alphabet (a–z)
ASL_ALPHABET = [
    "a", "b", "c", "d", "e", "f", "g", "h", "i", "j",
    "k", "l", "m", "n", "o", "p", "q", "r", "s", "t",
    "u", "v", "w", "x", "y", "z"
]

# Digits 0–9
ASL_NUMBERS = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]

# Common interview / conversational signs
INTERVIEW_SIGNS = [
    # Greetings & courtesy
    "hello", "goodbye", "thank_you", "please", "sorry", "welcome",
    # Core yes/no
    "yes", "no", "maybe", "not_sure",
    # Interview vocabulary
    "experience", "skills", "work", "job", "help", "question",
    "answer", "understand", "explain", "more", "finish",
    "name", "ready", "good", "bad", "great", "problem",
    "team", "learn", "know", "interview", "company",
    "money", "time", "agree", "disagree",
]

# Master label list  (alphabet -> numbers -> interview signs)
SIGN_LABELS = ASL_ALPHABET + ASL_NUMBERS + INTERVIEW_SIGNS

# ── Model constants ────────────────────────────────────────────────────────────
SEQUENCE_LENGTH = 30           # frames per prediction window
NUM_LANDMARKS   = 21           # MediaPipe hand landmarks
COORDS_PER_LM   = 3            # x, y, z
FEATURE_SIZE    = NUM_LANDMARKS * COORDS_PER_LM  # 63

MODEL_PATH  = os.path.join(os.path.dirname(__file__), "sign_lstm.h5")
LABELS_PATH = os.path.join(os.path.dirname(__file__), "labels.json")


# ═══════════════════════════════════════════════════════════════════════════════
#  Model factory
# ═══════════════════════════════════════════════════════════════════════════════

def build_model(num_classes=None):
    """Build and compile the LSTM sign-recognition model."""
    if num_classes is None:
        num_classes = len(SIGN_LABELS)
    if not TF_AVAILABLE:
        raise RuntimeError("TensorFlow required to build the model.")

    model = Sequential([
        LSTM(256, return_sequences=True,
             input_shape=(SEQUENCE_LENGTH, FEATURE_SIZE),
             name="lstm_1"),
        BatchNormalization(),
        Dropout(0.35),

        LSTM(128, return_sequences=True, name="lstm_2"),
        BatchNormalization(),
        Dropout(0.35),

        LSTM(64, return_sequences=False, name="lstm_3"),
        BatchNormalization(),
        Dropout(0.30),

        Dense(128, activation="relu", name="dense_1"),
        Dropout(0.25),
        Dense(64,  activation="relu", name="dense_2"),
        Dense(num_classes, activation="softmax", name="output"),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=5e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def load_sign_model():
    """
    Load trained Keras model + label list.
    Returns (model_or_None, labels_list).
    """
    if os.path.exists(LABELS_PATH):
        with open(LABELS_PATH) as f:
            labels = json.load(f)
    else:
        labels = SIGN_LABELS[:]

    if TF_AVAILABLE and os.path.exists(MODEL_PATH):
        try:
            model = load_model(MODEL_PATH)
            print(f"[Model] LSTM loaded — {len(labels)} classes")
            return model, labels
        except Exception as e:
            print(f"[Model] Cannot load model ({e}) — falling back to rule-based.")

    print(f"[Model] Rule-based mode — {len(labels)} sign labels defined.")
    return None, labels


def save_model_and_labels(model, labels):
    model.save(MODEL_PATH)
    with open(LABELS_PATH, "w") as f:
        json.dump(labels, f, indent=2)
    print(f"[Model] Saved -> {MODEL_PATH}  ({len(labels)} classes)")


def get_training_callbacks():
    return [
        EarlyStopping(monitor="val_loss", patience=20,
                      restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.4,
                          patience=8, min_lr=1e-6, verbose=1),
    ]
