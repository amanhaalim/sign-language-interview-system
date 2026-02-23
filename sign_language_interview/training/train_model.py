"""
training/train_model.py
────────────────────────
Train the LSTM sign recognition model on collected data.

Usage:
  cd sign_language_interview
  python training/train_model.py

Prerequisites:
  1. Run training/collect_data.py to gather at least 20 samples per sign.
  2. Install dependencies: pip install -r requirements.txt

The trained model is saved to models/sign_lstm.h5
"""

import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# ── Check TF ──────────────────────────────────────────────────────────────────
try:
    import tensorflow as tf
    print(f"[Train] TensorFlow {tf.__version__}")
except ImportError:
    print("[Train] TensorFlow is not installed.  Run: pip install tensorflow")
    sys.exit(1)

from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical

from models.lstm_model import (
    SIGN_LABELS, SEQUENCE_LENGTH, FEATURE_SIZE,
    build_model, save_model_and_labels, get_training_callbacks
)

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


# ─── Data loading ─────────────────────────────────────────────────────────────
def load_dataset():
    """
    Scan DATA_DIR/<label>/*.npy and build X, y arrays.
    Returns X (N, 30, 63), y_int (N,), labels (list of str present in data).
    """
    present_labels = []
    sequences      = []
    int_labels     = []

    for label in SIGN_LABELS:
        label_dir = os.path.join(DATA_DIR, label)
        if not os.path.exists(label_dir):
            continue

        files = sorted(
            f for f in os.listdir(label_dir) if f.endswith(".npy")
        )
        if not files:
            continue

        label_idx = len(present_labels)
        present_labels.append(label)

        for fname in files:
            arr = np.load(os.path.join(label_dir, fname))   # (30, 63)
            if arr.shape == (SEQUENCE_LENGTH, FEATURE_SIZE):
                sequences.append(arr)
                int_labels.append(label_idx)

    if not sequences:
        raise ValueError(
            f"No training data found in {DATA_DIR}.\n"
            "Run training/collect_data.py first."
        )

    X = np.array(sequences, dtype=np.float32)       # (N, 30, 63)
    y = np.array(int_labels, dtype=np.int32)         # (N,)
    print(f"[Train] Loaded {len(X)} sequences across {len(present_labels)} signs.")
    for i, lbl in enumerate(present_labels):
        count = np.sum(y == i)
        print(f"  {lbl:<15}: {count} samples")

    return X, y, present_labels


# ─── Training ─────────────────────────────────────────────────────────────────
def train():
    X, y_int, labels = load_dataset()
    num_classes = len(labels)

    # One-hot encode
    y_cat = to_categorical(y_int, num_classes=num_classes)

    # Train / val split (stratified)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y_cat, test_size=0.15, random_state=42, stratify=y_int
    )
    print(f"\n[Train] Train: {len(X_train)}  Val: {len(X_val)}")

    # Build model
    model = build_model(num_classes=num_classes)
    model.summary()

    # Fit
    history = model.fit(
        X_train, y_train,
        validation_data  = (X_val, y_val),
        epochs           = 200,
        batch_size       = 32,
        callbacks        = get_training_callbacks(),
        verbose          = 1
    )

    # Evaluate
    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    print(f"\n[Train] Final val accuracy: {val_acc:.2%}  val loss: {val_loss:.4f}")

    # Save
    save_model_and_labels(model, labels)
    print("[Train] Done.  Restart app.py to use the new model.")

    return history


# ─── Augmentation (optional, call to double your data) ────────────────────────
def augment_sequences(X: np.ndarray, y: np.ndarray, factor: int = 2):
    """
    Simple augmentation: add small Gaussian noise and slight time-warp.
    Returns augmented arrays concatenated with originals.
    """
    aug_X, aug_y = [X], [y]
    rng = np.random.default_rng(0)

    for _ in range(factor - 1):
        noise   = rng.normal(0, 0.005, size=X.shape).astype(np.float32)
        aug_X.append(X + noise)
        aug_y.append(y)

    return np.concatenate(aug_X), np.concatenate(aug_y)


if __name__ == "__main__":
    train()
