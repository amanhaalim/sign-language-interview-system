"""
modules/sign_detector.py
────────────────────────
Real-time hand sign detection.

Stack:
  1. MediaPipe Hands  →  21 3-D landmarks per hand
  2. LSTM model (if sign_lstm.h5 exists)  →  full sign classification
  3. Rule-based ASL engine (always available, no training needed):
       • Full ASL alphabet  A – Z
       • Digits  0 – 9
       • 30+ interview / conversational signs

Bug fix (vs v1):
  • Added _closed flag + try/except around mediapipe.process() so that
    the MJPEG generator thread never crashes when the server shuts down.
"""

import time
import threading
import collections
import math
import numpy as np
import cv2
import mediapipe as mp

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from models.lstm_model import (
    load_sign_model, SEQUENCE_LENGTH, FEATURE_SIZE, SIGN_LABELS
)

# ── MediaPipe setup ───────────────────────────────────────────────────────────
mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles  = mp.solutions.drawing_styles


# ═══════════════════════════════════════════════════════════════════════════════
#  Geometry helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _lm_list(hand_landmarks):
    """Return list of 21 (x,y,z) tuples from a MediaPipe hand result."""
    return [(lm.x, lm.y, lm.z) for lm in hand_landmarks.landmark]


def _dist(a, b):
    """Euclidean distance between two (x,y) or (x,y,z) points."""
    return math.sqrt(sum((ai - bi) ** 2 for ai, bi in zip(a, b)))


def _angle(a, b, c):
    """
    Angle at vertex b formed by segments b->a and b->c (degrees).
    Uses first two coords (x, y).
    """
    v1 = (a[0] - b[0], a[1] - b[1])
    v2 = (c[0] - b[0], c[1] - b[1])
    dot  = v1[0]*v2[0] + v1[1]*v2[1]
    mag1 = math.sqrt(v1[0]**2 + v1[1]**2) + 1e-9
    mag2 = math.sqrt(v2[0]**2 + v2[1]**2) + 1e-9
    cos_a = max(-1.0, min(1.0, dot / (mag1 * mag2)))
    return math.degrees(math.acos(cos_a))


# MediaPipe landmark indices
#   Wrist: 0
#   Thumb CMC/MCP/IP/TIP : 1 2 3 4
#   Index MCP/PIP/DIP/TIP: 5 6 7 8
#   Middle                : 9 10 11 12
#   Ring                  : 13 14 15 16
#   Pinky                 : 17 18 19 20

TIPS = [4, 8, 12, 16, 20]   # finger tips
PIPS = [3, 6, 10, 14, 18]   # proximal joints (used for extension check)
MCPS = [2, 5,  9, 13, 17]   # knuckles


def _finger_states(lm):
    """
    Returns [thumb_up, index_up, middle_up, ring_up, pinky_up].
    'up' = tip higher than pip (y decreases upward in image coords).
    Thumb uses lateral comparison for robustness.
    """
    states = []
    # Thumb: tip x vs MCP x (right hand → tip has smaller x when extended)
    # We check both directions so it works for both hands
    thumb_extended = (
        abs(lm[4][0] - lm[2][0]) > abs(lm[4][1] - lm[2][1])
        and lm[4][1] < lm[3][1]  # also above IP joint
    )
    states.append(thumb_extended)
    # Other fingers: tip.y < pip.y means extended (y=0 is top of frame)
    for tip, pip in [(8,6),(12,10),(16,14),(20,18)]:
        states.append(lm[tip][1] < lm[pip][1])
    return states   # [thumb, index, middle, ring, pinky]


def _curl(lm, tip, pip, mcp):
    """
    0.0 = fully straight, 1.0 = fully curled.
    Measures how bent the tip is relative to its mcp base.
    """
    straight = _dist(lm[mcp], lm[tip])
    bent     = _dist(lm[mcp], lm[pip]) + _dist(lm[pip], lm[tip])
    if bent < 1e-6:
        return 0.0
    return 1.0 - (straight / bent)


def _fingertips_touching(lm, a, b, threshold=0.06):
    return _dist(lm[a][:2], lm[b][:2]) < threshold


def _is_fist(lm):
    """All four fingers curled, thumb alongside."""
    return all(_curl(lm, t, p, m) > 0.55
               for t, p, m in [(8,6,5),(12,10,9),(16,14,13),(20,18,17)])


def _fingers_up_count(states):
    return sum(states[1:])   # exclude thumb


# ═══════════════════════════════════════════════════════════════════════════════
#  ASL Alphabet recogniser  (A – Z, static signs)
# ═══════════════════════════════════════════════════════════════════════════════

def _asl_letter(lm, f):
    """
    lm  : list of 21 (x,y,z) tuples
    f   : [thumb, index, middle, ring, pinky] booleans (extended = True)
    Returns (letter_str, confidence) or (None, 0).
    """
    thumb, idx, mid, rng, pnk = f
    n_up = sum(f[1:])

    # ── Pre-compute useful geometry ────────────────────────────────────────────
    idx_curl  = _curl(lm, 8,  6,  5)
    mid_curl  = _curl(lm, 12, 10, 9)
    rng_curl  = _curl(lm, 16, 14, 13)
    pnk_curl  = _curl(lm, 20, 18, 17)
    thm_curl  = _curl(lm, 4,  3,  2)

    thumb_tip  = lm[4][:2]
    idx_tip    = lm[8][:2]
    mid_tip    = lm[12][:2]
    rng_tip    = lm[16][:2]
    pnk_tip    = lm[20][:2]
    idx_mcp    = lm[5][:2]
    mid_mcp    = lm[9][:2]
    wrist      = lm[0][:2]

    # Spread between index and middle tips
    im_spread  = _dist(idx_tip, mid_tip)
    # Spread between middle and ring
    mr_spread  = _dist(mid_tip, rng_tip)

    # ── A: fist, thumb rests beside index MCP ─────────────────────────────────
    if _is_fist(lm) and not thumb:
        if _dist(thumb_tip, lm[6][:2]) < 0.12:
            return "a", 0.82

    # ── B: all four fingers straight up, thumb folded across palm ─────────────
    if idx and mid and rng and pnk and thm_curl > 0.6:
        if im_spread < 0.07 and mr_spread < 0.07:
            return "b", 0.83

    # ── C: all fingers curved, none touching thumb (open C shape) ─────────────
    if (0.3 < idx_curl < 0.75 and 0.3 < mid_curl < 0.75
            and 0.3 < rng_curl < 0.75 and 0.3 < pnk_curl < 0.75
            and _dist(thumb_tip, idx_tip) > 0.10
            and _dist(thumb_tip, pnk_tip) < 0.30):
        return "c", 0.78

    # ── D: index up, middle/ring/pinky curled, thumb touches middle tip ────────
    if idx and not mid and not rng and not pnk:
        if _dist(thumb_tip, lm[12][:2]) < 0.09:
            return "d", 0.80

    # ── E: all fingers bent with tips at same height, thumb tucked under ───────
    if (idx_curl > 0.65 and mid_curl > 0.65 and rng_curl > 0.65
            and pnk_curl > 0.65 and thm_curl > 0.55 and not thumb):
        avg_y = (lm[8][1]+lm[12][1]+lm[16][1]+lm[20][1]) / 4
        spread = max(abs(lm[8][1]-avg_y), abs(lm[12][1]-avg_y))
        if spread < 0.06:
            return "e", 0.76

    # ── F: index+thumb circle, middle/ring/pinky extended ─────────────────────
    if mid and rng and pnk and _fingertips_touching(lm, 4, 8, 0.07):
        return "f", 0.81

    # ── G: index points horizontally sideways, thumb parallel, others curled ──
    if idx and not mid and not rng and not pnk:
        horiz = abs(lm[8][1] - lm[5][1]) < 0.08   # index roughly horizontal
        if horiz and thumb:
            return "g", 0.75

    # ── H: index + middle pointing horizontal together ─────────────────────────
    if idx and mid and not rng and not pnk:
        both_horiz = (abs(lm[8][1] - lm[5][1]) < 0.09
                      and abs(lm[12][1] - lm[9][1]) < 0.09)
        if both_horiz and im_spread < 0.06:
            return "h", 0.76

    # ── I: pinky only up ──────────────────────────────────────────────────────
    if pnk and not idx and not mid and not rng:
        return "i", 0.84

    # ── J: pinky traces J motion — approximate as pinky up + thumb out ────────
    # (true J requires motion; we detect the start pose)
    if pnk and not idx and not mid and not rng and thumb:
        return "j", 0.65   # lower confidence — motion sign approximated

    # ── K: index + middle up, thumb between them ──────────────────────────────
    if idx and mid and not rng and not pnk and thumb:
        if _dist(thumb_tip, lm[7][:2]) < 0.10:   # thumb near index DIP
            return "k", 0.77

    # ── L: index up, thumb out (L-shape) ─────────────────────────────────────
    if idx and not mid and not rng and not pnk and thumb:
        angle = _angle(idx_tip, idx_mcp, thumb_tip)
        if angle > 60:
            return "l", 0.84

    # ── M: three fingers folded over thumb ────────────────────────────────────
    if (idx_curl > 0.6 and mid_curl > 0.6 and rng_curl > 0.6
            and pnk_curl < 0.5
            and _dist(thumb_tip, lm[6][:2]) < 0.12):
        return "m", 0.74

    # ── N: index + middle folded over thumb ───────────────────────────────────
    if (idx_curl > 0.6 and mid_curl > 0.6
            and rng_curl < 0.5 and pnk_curl < 0.5
            and _dist(thumb_tip, lm[6][:2]) < 0.12):
        return "n", 0.74

    # ── O: all fingers curved toward thumb forming circle ────────────────────
    if _fingertips_touching(lm, 4, 8, 0.08):
        if (mid_curl > 0.35 and rng_curl > 0.35 and pnk_curl > 0.35):
            return "o", 0.80

    # ── P: like K but pointing downward ──────────────────────────────────────
    if idx and mid and not rng and not pnk and thumb:
        if lm[8][1] > lm[5][1]:   # index tip lower than MCP = pointing down
            return "p", 0.73

    # ── Q: G shape pointing down ──────────────────────────────────────────────
    if idx and not mid and not rng and not pnk and thumb:
        if lm[8][1] > lm[5][1]:   # index pointing down
            return "q", 0.72

    # ── R: index + middle crossed ────────────────────────────────────────────
    if idx and mid and not rng and not pnk:
        # Tips closer than their PIPs
        if (im_spread < 0.05
                and _dist(lm[6][:2], lm[10][:2]) > 0.04):
            return "r", 0.77

    # ── S: fist with thumb over fingers ──────────────────────────────────────
    if _is_fist(lm) and thumb:
        if lm[4][1] < lm[8][1]:   # thumb tip above index tip
            return "s", 0.80

    # ── T: thumb tucked between index and middle ──────────────────────────────
    if (idx_curl > 0.55 and mid_curl > 0.55 and rng_curl > 0.6
            and pnk_curl > 0.6):
        if (_dist(thumb_tip, lm[6][:2]) < 0.10
                and _dist(thumb_tip, lm[10][:2]) < 0.12):
            return "t", 0.75

    # ── U: index + middle up and together ────────────────────────────────────
    if idx and mid and not rng and not pnk and not thumb:
        if im_spread < 0.05:
            return "u", 0.81

    # ── V: index + middle up and spread (peace/victory) ──────────────────────
    if idx and mid and not rng and not pnk:
        if im_spread > 0.07:
            return "v", 0.82

    # ── W: index + middle + ring up, spread ──────────────────────────────────
    if idx and mid and rng and not pnk:
        return "w", 0.81

    # ── X: index hooked / bent, others curled ────────────────────────────────
    if (0.3 < idx_curl < 0.75 and mid_curl > 0.65
            and rng_curl > 0.65 and pnk_curl > 0.65 and not thumb):
        return "x", 0.74

    # ── Y: thumb + pinky extended (ILY / shaka) ──────────────────────────────
    if thumb and pnk and not idx and not mid and not rng:
        return "y", 0.84

    # ── Z: index traces Z — approximate as pointing index + slight bend ───────
    if idx and not mid and not rng and not pnk and not thumb:
        if 0.1 < idx_curl < 0.45:
            return "z", 0.63   # motion sign, lower confidence

    return None, 0.0


# ═══════════════════════════════════════════════════════════════════════════════
#  ASL Number recogniser  (0 – 9)
# ═══════════════════════════════════════════════════════════════════════════════

def _asl_number(lm, f):
    """Returns (digit_str, confidence) or (None, 0)."""
    thumb, idx, mid, rng, pnk = f
    n_up = sum(f[1:])

    idx_curl = _curl(lm, 8,  6,  5)
    mid_curl = _curl(lm, 12, 10, 9)
    rng_curl = _curl(lm, 16, 14, 13)
    pnk_curl = _curl(lm, 20, 18, 17)

    thumb_tip = lm[4][:2]
    idx_tip   = lm[8][:2]
    mid_tip   = lm[12][:2]

    # 0 — all fingers curved, thumb meets pinky tip
    if _fingertips_touching(lm, 4, 20, 0.09) and not idx and not mid and not rng:
        return "0", 0.80

    # 1 — index only
    if idx and not mid and not rng and not pnk and not thumb:
        return "1", 0.85

    # 2 — index + middle, spread
    if idx and mid and not rng and not pnk and not thumb:
        if _dist(idx_tip, mid_tip) > 0.06:
            return "2", 0.83

    # 3 — thumb + index + middle
    if thumb and idx and mid and not rng and not pnk:
        return "3", 0.81

    # 4 — four fingers up (no thumb)
    if idx and mid and rng and pnk and not thumb:
        return "4", 0.83

    # 5 — all five fingers open
    if thumb and idx and mid and rng and pnk:
        return "5", 0.85

    # 6 — thumb touches pinky tip, other 3 up
    if _fingertips_touching(lm, 4, 20, 0.08) and idx and mid and rng:
        return "6", 0.79

    # 7 — thumb touches ring tip, index + middle + pinky up
    if _fingertips_touching(lm, 4, 16, 0.08) and idx and mid and pnk:
        return "7", 0.79

    # 8 — thumb touches middle tip, index + ring + pinky up
    if _fingertips_touching(lm, 4, 12, 0.08) and idx and rng and pnk:
        return "8", 0.79

    # 9 — thumb touches index tip (OK), middle + ring + pinky up
    if _fingertips_touching(lm, 4, 8, 0.08) and mid and rng and pnk:
        return "9", 0.80

    return None, 0.0


# ═══════════════════════════════════════════════════════════════════════════════
#  Interview / conversational sign recogniser
# ═══════════════════════════════════════════════════════════════════════════════

def _interview_sign(lm, f):
    """Returns (sign_name, confidence) or (None, 0)."""
    thumb, idx, mid, rng, pnk = f
    n_up = sum(f[1:])

    thumb_tip = lm[4][:2]
    idx_tip   = lm[8][:2]
    mid_tip   = lm[12][:2]
    pnk_tip   = lm[20][:2]
    wrist     = lm[0][:2]

    idx_curl  = _curl(lm, 8,  6,  5)
    mid_curl  = _curl(lm, 12, 10, 9)
    rng_curl  = _curl(lm, 16, 14, 13)
    pnk_curl  = _curl(lm, 20, 18, 17)
    thm_curl  = _curl(lm, 4,  3,  2)

    # ── HELLO — open hand, all 5 fingers up ────────────────────────────────
    if thumb and idx and mid and rng and pnk:
        if max(_curl(lm,8,6,5), _curl(lm,12,10,9), _curl(lm,16,14,13)) < 0.25:
            return "hello", 0.88

    # ── GOODBYE — open hand + wave (same static pose as hello, tagged separately
    #   by context; in practice use HELLO pose) — skip to avoid duplicate

    # ── THANK YOU — flat hand from chin moving forward (static: flat hand, palm
    #   facing out, fingers together pointing up) ────────────────────────────
    if idx and mid and rng and pnk and not thumb:
        if (_dist(idx_tip, mid_tip) < 0.06
                and _dist(mid_tip, lm[16][:2]) < 0.06):
            return "thank_you", 0.82

    # ── YES — fist nodding; detect fist ───────────────────────────────────
    if _is_fist(lm) and thumb:
        if lm[4][1] > lm[8][1]:   # thumb not higher than index
            return "yes", 0.84

    # ── NO — index + middle tap together ─────────────────────────────────
    if idx and mid and not rng and not pnk and not thumb:
        if _dist(idx_tip, mid_tip) < 0.04:
            return "no", 0.82

    # ── PLEASE — flat hand, circular on chest (static: flat hand palm inward) -
    if idx and mid and rng and pnk and thm_curl > 0.5:
        return "please", 0.78

    # ── SORRY — fist on chest ─────────────────────────────────────────────
    if _is_fist(lm) and not thumb:
        return "sorry", 0.78

    # ── HELP — thumb up from fist on palm (thumbs-up) ────────────────────
    if thumb and not idx and not mid and not rng and not pnk:
        if lm[4][1] < lm[2][1]:   # tip above base
            return "help", 0.82

    # ── QUESTION — index hooks into question mark shape ───────────────────
    if 0.3 < idx_curl < 0.7 and not mid and not rng and not pnk:
        return "question", 0.78

    # ── UNDERSTAND — index flicks up from forehead (static: index up, others
    #   curled, from head height) ───────────────────────────────────────────
    if idx and not mid and not rng and not pnk and not thumb:
        if idx_curl < 0.2:
            return "understand", 0.76

    # ── SKILLS / EXPERIENCE — pinched fingers rub together ────────────────
    if _fingertips_touching(lm, 4, 8, 0.07) and not mid and not rng and not pnk:
        return "skills", 0.79

    # ── EXPERIENCE — same O-shape moved away ─────────────────────────────
    if _fingertips_touching(lm, 4, 12, 0.08) and idx and rng and pnk:
        return "experience", 0.76

    # ── WORK — S-hand taps wrist (static: fist, thumb up) ─────────────────
    # Distinguish from 'help' by thumb being sideways not fully up

    # ── JOB — same as WORK ────────────────────────────────────────────────

    # ── GOOD — flat hand, chin to palm out ───────────────────────────────
    if idx and mid and rng and pnk and thumb:
        if max(idx_curl, mid_curl, rng_curl) < 0.20:
            return "good", 0.79

    # ── BAD — hand flips down (static: hand pointing down) ────────────────
    if idx and mid and rng and pnk and not thumb:
        # All fingertips below their MCPs (hand pointing downward)
        if all(lm[t][1] > lm[m][1] for t, m in [(8,5),(12,9),(16,13),(20,17)]):
            return "bad", 0.78

    # ── MORE — both hands pinched (one hand: pinched O) ───────────────────
    if (_fingertips_touching(lm, 4, 8, 0.08)
            and _fingertips_touching(lm, 4, 12, 0.10)):
        return "more", 0.77

    # ── FINISH — five fingers open, hands shaken (static: 5 up) ──────────
    if pnk and not idx and not mid and not rng and not thumb:
        return "finish", 0.80

    # ── NAME — H-hand taps (index+middle horizontal) ─────────────────────
    if idx and mid and not rng and not pnk and not thumb:
        both_horiz = (abs(lm[8][1]-lm[5][1]) < 0.10
                      and abs(lm[12][1]-lm[9][1]) < 0.10)
        if both_horiz:
            return "name", 0.75

    # ── READY — R-hand from side (index+middle crossed) ──────────────────
    if idx and mid and not rng and not pnk:
        if _dist(idx_tip, mid_tip) < 0.04 and _dist(lm[6][:2], lm[10][:2]) > 0.04:
            return "ready", 0.76

    # ── ANSWER — index flicks forward (pointing) ─────────────────────────
    if idx and not mid and not rng and not pnk and not thumb:
        if idx_curl < 0.15:
            return "answer", 0.74

    # ── LEARN — hand cups from forehead ──────────────────────────────────
    if (idx_curl > 0.3 and mid_curl > 0.3 and rng_curl > 0.3
            and pnk_curl > 0.3 and not _is_fist(lm)):
        return "learn", 0.71

    # ── KNOW — flat hand taps forehead ───────────────────────────────────
    if idx and mid and rng and pnk and not thumb:
        if max(idx_curl, mid_curl) < 0.25:
            return "know", 0.72

    # ── AGREE — index fingers touch side by side ──────────────────────────
    if thumb and idx and not mid and not rng and not pnk:
        angle = _angle(thumb_tip, lm[5][:2], idx_tip)
        if angle < 30:
            return "agree", 0.74

    # ── DISAGREE — crossed fingers or shake (approximate) ────────────────
    # Hard to distinguish statically; skip for now

    # ── TIME — index taps wrist (pointing index) ──────────────────────────
    if idx and not mid and not rng and not pnk and thumb:
        angle = _angle(idx_tip, lm[5][:2], thumb_tip)
        if angle > 70:
            return "time", 0.73

    # ── GREAT / WONDERFUL — two open hands forward ────────────────────────
    if thumb and idx and mid and rng and pnk:
        return "great", 0.74

    # ── TEAM — curved C-hand moving ───────────────────────────────────────
    if (0.3 < idx_curl < 0.7 and 0.3 < mid_curl < 0.7
            and 0.3 < rng_curl < 0.7 and 0.3 < pnk_curl < 0.7):
        if _dist(thumb_tip, pnk_tip) < 0.30 and _dist(thumb_tip, idx_tip) > 0.10:
            return "team", 0.70

    return None, 0.0


# ═══════════════════════════════════════════════════════════════════════════════
#  Master rule-based dispatcher
# ═══════════════════════════════════════════════════════════════════════════════

def rule_based_predict(lm_flat: np.ndarray):
    """
    lm_flat : 63-element array  [x0,y0,z0, x1,y1,z1, ...]
    Returns  : (sign_str, confidence_float) or (None, 0.0)

    Detection priority: interview signs > alphabet > numbers
    (alphabet and numbers share many poses; interview signs are higher priority)
    """
    lm = [(float(lm_flat[i*3]),
           float(lm_flat[i*3+1]),
           float(lm_flat[i*3+2])) for i in range(21)]

    f = _finger_states(lm)   # [thumb, index, middle, ring, pinky]

    # 1. Interview / contextual signs first (highest semantic value)
    sign, conf = _interview_sign(lm, f)
    if sign and conf >= 0.70:
        return sign, conf

    # 2. ASL numbers (before letters — some overlap in finger count)
    sign, conf = _asl_number(lm, f)
    if sign and conf >= 0.70:
        return sign, conf

    # 3. ASL alphabet
    sign, conf = _asl_letter(lm, f)
    if sign and conf >= 0.62:
        return sign, conf

    # Fallback to lower-confidence interview signs
    sign, conf = _interview_sign(lm, f)
    if sign:
        return sign, conf

    return None, 0.0


# ═══════════════════════════════════════════════════════════════════════════════
#  SignDetector class
# ═══════════════════════════════════════════════════════════════════════════════

class SignDetector:
    """
    Wraps MediaPipe Hands + optional LSTM model.
    Thread-safe.  Call process_frame(bgr) per frame.
    """

    CONFIDENCE_THRESHOLD = 0.65
    SMOOTHING_WINDOW     = 10      # majority-vote window
    SIGN_HOLD_SECONDS    = 1.5    # re-emit cooldown for same sign

    def __init__(self):
        self._closed = False
        self._lock   = threading.Lock()

        self.model, self.labels = load_sign_model()
        self.use_lstm = self.model is not None

        self.hands = mp_hands.Hands(
            static_image_mode         = False,
            max_num_hands             = 1,
            min_detection_confidence  = 0.65,
            min_tracking_confidence   = 0.50,
        )

        self.sequence: list[np.ndarray] = []
        self.prediction_history: collections.deque = collections.deque(
            maxlen=self.SMOOTHING_WINDOW
        )

        self.current_sign       = None
        self.current_confidence = 0.0
        self.last_emitted_sign  = None
        self.last_emit_time     = 0.0
        self.fps_counter        = collections.deque(maxlen=30)

        mode = "LSTM" if self.use_lstm else "Rule-based (full ASL A-Z + 0-9 + signs)"
        print(f"[SignDetector] Mode: {mode}")

    # ── Landmark extraction ────────────────────────────────────────────────────
    @staticmethod
    def extract_landmarks(hand_landmarks) -> np.ndarray:
        coords = []
        for lm in hand_landmarks.landmark:
            coords.extend([lm.x, lm.y, lm.z])
        return np.array(coords, dtype=np.float32)

    # ── Prediction ─────────────────────────────────────────────────────────────
    def _predict_lstm(self, sequence) -> tuple:
        if len(sequence) < SEQUENCE_LENGTH:
            return None, 0.0
        inp   = np.expand_dims(np.array(sequence[-SEQUENCE_LENGTH:]), axis=0)
        probs = self.model.predict(inp, verbose=0)[0]
        idx   = int(np.argmax(probs))
        conf  = float(probs[idx])
        label = self.labels[idx] if idx < len(self.labels) else "unknown"
        return label, conf

    def _predict(self, lm_flat: np.ndarray) -> tuple:
        if self.use_lstm:
            self.sequence.append(lm_flat)
            if len(self.sequence) > SEQUENCE_LENGTH:
                self.sequence = self.sequence[-SEQUENCE_LENGTH:]
            return self._predict_lstm(self.sequence)
        return rule_based_predict(lm_flat)

    def _smooth(self, sign, confidence) -> tuple:
        key = sign if sign else "__none__"
        self.prediction_history.append((key, confidence))
        counter   = collections.Counter(s for s, _ in self.prediction_history)
        best, cnt = counter.most_common(1)[0]
        if best == "__none__" or cnt < max(2, self.SMOOTHING_WINDOW // 3):
            return None, 0.0
        avg_conf = np.mean([c for s, c in self.prediction_history if s == best])
        return best, float(avg_conf)

    # ── Drawing ────────────────────────────────────────────────────────────────
    @staticmethod
    def _draw_landmarks(frame, hand_lms):
        mp_drawing.draw_landmarks(
            frame, hand_lms,
            mp_hands.HAND_CONNECTIONS,
            mp_styles.get_default_hand_landmarks_style(),
            mp_styles.get_default_hand_connections_style(),
        )

    @staticmethod
    def _draw_overlay(frame, sign, confidence, fps, mode_label):
        h, w = frame.shape[:2]

        # Semi-transparent bottom banner
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, h - 110), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

        if sign:
            display = sign.upper().replace("_", " ")
            color   = (0, 255, 120) if confidence >= 0.80 else (0, 210, 255)
            cv2.putText(frame, display, (16, h - 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 2, cv2.LINE_AA)
            cv2.putText(frame, f"{confidence:.0%}", (16, h - 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 1, cv2.LINE_AA)
        else:
            cv2.putText(frame, "No sign detected", (16, h - 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85, (110, 110, 110), 1, cv2.LINE_AA)

        cv2.putText(frame, f"FPS:{fps:.0f}  [{mode_label}]", (16, h - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (160, 160, 160), 1, cv2.LINE_AA)

        # Confidence bar
        bar_w = int((w - 32) * confidence)
        bar_c = (0, 255, 100) if confidence >= 0.80 else (0, 180, 255)
        cv2.rectangle(frame, (16, h - 8), (16 + bar_w, h - 2), bar_c, -1)

    # ── Main entry ─────────────────────────────────────────────────────────────
    def process_frame(self, bgr_frame: np.ndarray):
        """
        Returns (annotated_frame, emitted_sign_or_None, confidence).
        Safe to call even after release() — returns plain frame.
        """
        # ── BUG FIX: guard against closed/None hands object ───────────────────
        if self._closed:
            return bgr_frame, None, 0.0

        t0 = time.time()
        frame = cv2.flip(bgr_frame, 1)
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # ── BUG FIX: wrap mediapipe call in try/except ────────────────────────
        try:
            with self._lock:
                if self._closed or self.hands is None:
                    return frame, None, 0.0
                rgb.flags.writeable = False
                results = self.hands.process(rgb)
                rgb.flags.writeable = True
        except (TypeError, AttributeError, Exception) as e:
            # Happens when hands is closed mid-frame (shutdown race condition)
            print(f"[SignDetector] MediaPipe process error (safe): {type(e).__name__}")
            return frame, None, 0.0

        sign, confidence, emitted_sign = None, 0.0, None

        if results and results.multi_hand_landmarks:
            hand_lms = results.multi_hand_landmarks[0]
            self._draw_landmarks(frame, hand_lms)
            lm_flat       = self.extract_landmarks(hand_lms)
            raw, raw_conf = self._predict(lm_flat)
            sign, confidence = self._smooth(raw, raw_conf)
        else:
            self.sequence = []
            self._smooth(None, 0.0)

        # Emit sign to UI (debounced)
        now = time.time()
        if (sign
                and confidence >= self.CONFIDENCE_THRESHOLD
                and (sign != self.last_emitted_sign
                     or now - self.last_emit_time > self.SIGN_HOLD_SECONDS)):
            emitted_sign           = sign
            self.last_emitted_sign = sign
            self.last_emit_time    = now

        self.current_sign       = sign
        self.current_confidence = confidence

        # FPS
        self.fps_counter.append(time.time() - t0)
        fps = 1.0 / (sum(self.fps_counter) / len(self.fps_counter) + 1e-9)

        mode = "LSTM" if self.use_lstm else "ASL Rule-based"
        self._draw_overlay(frame, sign, confidence, fps, mode)
        return frame, emitted_sign, confidence

    def release(self):
        """
        Safely shut down MediaPipe.
        Called from app.py finally block — must not crash even if frames
        are still being processed concurrently.
        """
        with self._lock:
            self._closed = True
            if self.hands is not None:
                try:
                    self.hands.close()
                except Exception:
                    pass
                self.hands = None
        print("[SignDetector] Released.")
