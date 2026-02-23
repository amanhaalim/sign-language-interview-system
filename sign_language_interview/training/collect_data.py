"""
training/collect_data.py
─────────────────────────
Interactive webcam tool to record hand landmark sequences.
Supports the full sign set: ASL A-Z, 0-9, + interview signs.

Usage:
  cd sign_language_interview
  python training/collect_data.py
"""

import os
import sys
import time
import numpy as np
import cv2
import mediapipe as mp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from models.lstm_model import SIGN_LABELS, SEQUENCE_LENGTH, FEATURE_SIZE, ASL_ALPHABET, ASL_NUMBERS, INTERVIEW_SIGNS

DATA_DIR  = os.path.join(os.path.dirname(__file__), "data")
N_SAMPLES = 40
COUNTDOWN = 3

mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils


def extract_landmarks(hand_landmarks):
    coords = []
    for lm in hand_landmarks.landmark:
        coords.extend([lm.x, lm.y, lm.z])
    return np.array(coords, dtype=np.float32)


def sample_count(label):
    d = os.path.join(DATA_DIR, label)
    if not os.path.exists(d):
        return 0
    return len([f for f in os.listdir(d) if f.endswith(".npy")])


def record_sign(label, n_samples=N_SAMPLES):
    label_dir = os.path.join(DATA_DIR, label)
    os.makedirs(label_dir, exist_ok=True)
    existing  = sample_count(label)
    target    = existing + n_samples
    print(f"\n[Data] Recording '{label}'  existing={existing}  target={target}")
    print("  SPACE = start recording    Q = skip to next\n")

    cap   = cv2.VideoCapture(0)
    hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
    idx   = existing

    while idx < target:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        h, w  = frame.shape[:2]
        cv2.putText(frame, f"Sign: {label}  sample {idx-existing+1}/{n_samples}",
                    (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0,220,255), 2)
        cv2.putText(frame, "SPACE=record  Q=skip",
                    (16, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (170,170,170), 1)
        cv2.imshow("Data Collector", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key != ord(" "):
            continue

        for t in range(COUNTDOWN, 0, -1):
            ret, frame = cap.read()
            frame = cv2.flip(frame, 1)
            cv2.putText(frame, str(t), (w//2-40, h//2),
                        cv2.FONT_HERSHEY_SIMPLEX, 3, (0,0,255), 5)
            cv2.imshow("Data Collector", frame)
            cv2.waitKey(1)
            time.sleep(1)

        sequence = []
        while len(sequence) < SEQUENCE_LENGTH:
            ret, frame = cap.read()
            if not ret:
                break
            frame  = cv2.flip(frame, 1)
            rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            res    = hands.process(rgb)
            rgb.flags.writeable = True

            if res.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, res.multi_hand_landmarks[0],
                                          mp_hands.HAND_CONNECTIONS)
                sequence.append(extract_landmarks(res.multi_hand_landmarks[0]))

            prog = len(sequence)/SEQUENCE_LENGTH
            cv2.rectangle(frame, (16, h-28), (16+int((w-32)*prog), h-10),
                          (0,255,80), -1)
            cv2.putText(frame, f"Recording {len(sequence)}/{SEQUENCE_LENGTH}",
                        (16, h-38), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,80), 2)
            cv2.imshow("Data Collector", frame)
            cv2.waitKey(1)

        if len(sequence) == SEQUENCE_LENGTH:
            arr  = np.array(sequence)
            path = os.path.join(label_dir, f"{idx:04d}.npy")
            np.save(path, arr)
            print(f"  saved {path}")
            idx += 1
        else:
            print(f"  incomplete ({len(sequence)} frames) — retry")

    cap.release()
    hands.close()
    cv2.destroyAllWindows()


def print_status():
    print(f"\n{'Label':<18} {'Samples':>8}  {'Bar'}")
    print("─" * 50)
    for label in SIGN_LABELS:
        n   = sample_count(label)
        bar = "█" * min(n, 40) + ("░" * max(0, 40-n))[:10]
        tag = " ✓" if n >= 20 else (" ~" if n > 0 else "")
        print(f"  {label:<16} {n:>6}  {bar}{tag}")
    print()


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    print("=" * 55)
    print("  Sign Language Data Collection")
    print(f"  Total signs: {len(SIGN_LABELS)} (A-Z + 0-9 + interview)")
    print("=" * 55)

    CATEGORIES = {
        "1": ("ASL Alphabet (A-Z)", ASL_ALPHABET),
        "2": ("Numbers (0-9)",      ASL_NUMBERS),
        "3": ("Interview Signs",    INTERVIEW_SIGNS),
        "4": ("All signs",          SIGN_LABELS),
        "5": ("Single sign",        None),
    }

    print_status()
    print("Select category:")
    for k, (name, _) in CATEGORIES.items():
        print(f"  {k}. {name}")

    choice = input("\n> ").strip()

    if choice in CATEGORIES:
        name, labels = CATEGORIES[choice]
        if labels is None:
            # Single sign
            print("\nAvailable signs:")
            for i, s in enumerate(SIGN_LABELS):
                print(f"  [{i:3d}] {s}  ({sample_count(s)} samples)")
            idx = input("Enter sign number: ").strip()
            if idx.isdigit() and 0 <= int(idx) < len(SIGN_LABELS):
                record_sign(SIGN_LABELS[int(idx)])
        else:
            for label in labels:
                record_sign(label)
    else:
        print("Invalid choice.")


if __name__ == "__main__":
    main()
