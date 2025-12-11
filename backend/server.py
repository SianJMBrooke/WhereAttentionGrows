#!/usr/bin/env python3
"""
Python backend for a semantic 3D word tree.

- Uses a stochastic L-system to generate a 3D branching structure.
- The trunk is long and the crown spreads like an old oak.
- Branch directions are fully 3D and include a simple collision-avoidance heuristic
  to reduce branches growing through each other.
- Each segment gets an associated word from a seed word (using GloVe if available).
- Exposes POST /tree which returns the full tree for the frontend.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple
import math
import os
import random

import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS

# -------------------------------------------------------
# CONFIG
# -------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EMBEDDINGS_PATH = os.path.join(BASE_DIR, "glove.6B.100d.txt")
VOCAB_LIMIT = 10000

# Neurodivergence-related seed words
SEED_WORDS: List[str] = [
    "autism", "adhd", "hyperfocus", "sensory",
    "masking", "routine", "overwhelm", "stimming",
    "pattern", "attention", "focus", "insight",
    "divergent", "inattentive", "impulsive", "creativity",
    "memory", "processing", "perception", "emotion",
    "regulation", "burnout", "monotropism", "connection",
    "identity", "energy", "rhythm", "expression",
]

LSYS_CONFIG = {
    "axiom": "T",
    "rules": {
        # trunk symbol
        "T": [
            "F[+F][-F]F",
            "F[+F][-F]F[+F]",
            "F[+F][-F]F",
        ],
        # branch symbol
        "F": [
            "F[+F]F[-F]F",
            "F[+F][-F]F",
            "F[+F]",
            "F[-F]",
            "F[+F][-F]",
            "F", "F", "F",
        ],
    },
    "iterations": 5,
    "max_segments": 420,        # keep it rich but not crazy dense
    "max_string_length": 12000,
    # how many depth steps we treat as "trunk region"
    "trunk_min_depth": 5,
}

# -------------------------------------------------------
# OPTIONAL GLOVE EMBEDDINGS
# -------------------------------------------------------

WORD2IDX: Dict[str, int] = {}
IDX2WORD: List[str] = []
EMB: Optional[np.ndarray] = None


def load_glove(path: str, limit: int) -> None:
    """Load GloVe embeddings for semantic associations (optional)."""
    global WORD2IDX, IDX2WORD, EMB

    print(f"Loading GloVe from {path} (limit {limit})...")
    words: List[str] = []
    vecs: List[np.ndarray] = []

    with open(path, "r", encoding="utf8") as f:
        for i, line in enumerate(f):
            if i >= limit:
                break
            parts = line.split()
            if len(parts) != 101:
                continue
            words.append(parts[0])
            vecs.append(np.asarray(parts[1:], dtype=float))

    if not vecs:
        print("No vectors loaded, leaving embeddings empty.")
        WORD2IDX = {}
        IDX2WORD = []
        EMB = None
        return

    M = np.vstack(vecs)
    M /= np.linalg.norm(M, axis=1, keepdims=True)
    WORD2IDX = {w: i for i, w in enumerate(words)}
    IDX2WORD = words
    EMB = M
    print("Loaded GloVe.\n")


try:
    load_glove(EMBEDDINGS_PATH, VOCAB_LIMIT)
except FileNotFoundError:
    print("WARNING: GloVe file not found. Falling back to simple ND word associations.")
    WORD2IDX = {}
    IDX2WORD = [
        "autism", "adhd", "hyperfocus", "sensory", "masking", "routine",
        "overwhelm", "stimming", "pattern", "attention", "focus", "insight",
        "divergent", "inattentive", "impulsive", "creativity", "memory",
        "processing", "perception", "emotion", "regulation", "burnout",
        "monotropism", "connection", "identity", "energy", "rhythm",
        "expression", "fatigue", "meltdown", "shutdown", "comfort",
        "safe", "stimulus", "noise", "texture", "social", "rest",
    ]
    EMB = None


# -------------------------------------------------------
# SEMANTIC ASSOCIATION
# -------------------------------------------------------

def get_associated_word(history: List[str]) -> str:
    """
    Given the history of words along the path,
    return a new semantically associated word.

    If GloVe is available:
      - use cosine similarity to find a near neighbor not used in this path.
    Otherwise:
      - pick a random word from IDX2WORD (excluding history when possible).
    """
    if not history:
        if IDX2WORD:
            return random.choice(IDX2WORD)
        return random.choice(SEED_WORDS)

    last = history[-1].lower()

    if EMB is None or last not in WORD2IDX:
        used = {w.lower() for w in history}
        candidates = [w for w in IDX2WORD if w.lower() not in used] if IDX2WORD else []
        if candidates:
            return random.choice(candidates)
        if IDX2WORD:
            return random.choice(IDX2WORD)
        return random.choice(SEED_WORDS)

    idx = WORD2IDX[last]
    vec = EMB[idx]
    sims = EMB @ vec

    used = {w.lower() for w in history}
    for w in used:
        if w in WORD2IDX:
            sims[WORD2IDX[w]] = -1.0

    best_idx = int(np.argmax(sims))
    return IDX2WORD[best_idx]


# -------------------------------------------------------
# GEOMETRY HELPERS
# -------------------------------------------------------

def radius_for_depth(depth: int) -> float:
    """
    Approximate branch radius used for collision avoidance.
    Matches the frontend's radiusForDepth.
    """
    base = 1.3
    r = base * (0.78 ** depth)
    return max(0.08, r)


@dataclass
class Segment:
    start: np.ndarray
    end: np.ndarray
    depth: int
    parent: int  # -1 for root
    word: Optional[str] = None


# -------------------------------------------------------
# L-SYSTEM & 3D TURTLE
# -------------------------------------------------------

def expand_lsystem() -> str:
    """Expand the stochastic L-system into a string of symbols."""
    rng = random.Random()
    axiom = LSYS_CONFIG["axiom"]
    rules = LSYS_CONFIG["rules"]
    s = axiom

    for _ in range(LSYS_CONFIG["iterations"]):
        out: List[str] = []
        for ch in s:
            if ch in rules:
                out.append(rng.choice(rules[ch]))
            else:
                out.append(ch)
            if sum(len(x) for x in out) > LSYS_CONFIG["max_string_length"]:
                break
        s = "".join(out)

    return s


def rotation_matrix(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """Rodrigues' rotation formula around unit axis by angle."""
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    C = 1 - c
    return np.array([
        [c + x * x * C,     x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, c + y * y * C,     y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
    ])


def interpret_lsystem(code: str) -> List[Segment]:
    """
    Interpret the L-system string into 3D segments.

    - y axis is vertical (ground plane is y = 0).
    - Trunk starts at (0,0,0) and grows up along +Y.
    - Rotations (+ - & ^ \ /) use the turtle's LOCAL axes, so branches
      can spread in any 3D direction around the trunk.
    - A simple collision-avoidance heuristic tries to stop new segments
      from growing too close to existing ones.
    - Ground constraint: when near the ground plane, the turtle is never
      allowed to point downward, so no segment can go below y = 0.
    """
    trunk_min_depth = LSYS_CONFIG.get("trunk_min_depth", 5)

    # Ground plane parameters
    GROUND_Y = 0.0
    GROUND_MARGIN = 0.5  # "near ground" threshold

    # Position and local basis
    pos = np.array([0.0, 0.0, 0.0])
    fwd = np.array([0.0, 1.0, 0.0])   # initial trunk direction: up
    up = np.array([0.0, 0.0, 1.0])    # arbitrary perpendicular
    left = np.cross(up, fwd)

    segments: List[Segment] = []
    depth = 0

    # for basic collision avoidance
    midpoints: List[np.ndarray] = []
    radii: List[float] = []

    # stack holds (pos, fwd, up, left, depth)
    stack: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]] = []

    def orthonormalize():
        """Keep fwd, up, left orthonormal and right-handed."""
        nonlocal fwd, up, left
        fwd[:] = fwd / np.linalg.norm(fwd)
        # make up orthogonal to fwd
        up[:] = up - np.dot(up, fwd) * fwd
        if np.linalg.norm(up) < 1e-6:
            # pick some fallback up if we got too parallel
            up[:] = np.array([0.0, 0.0, 1.0])
            up[:] = up - np.dot(up, fwd) * fwd
        up[:] = up / np.linalg.norm(up)
        left[:] = np.cross(up, fwd)
        left[:] = left / np.linalg.norm(left)

    def collides(mid: np.ndarray, r_new: float) -> bool:
        """Check if a new segment (with midpoint mid and radius r_new)
        is too close to existing segment midpoints."""
        for m, r in zip(midpoints, radii):
            if np.linalg.norm(mid - m) < (r_new + r) * 1.5:
                return True
        return False

    for ch in code:
        if len(segments) >= LSYS_CONFIG["max_segments"]:
            break

        is_trunk_region = depth < trunk_min_depth

        if ch in ("F", "T"):
            # Longer trunk, reasonably long branches
            if is_trunk_region:
                base_len = (6.5, 9.0)  # long, straight-ish trunk
            else:
                base_len = (3.5, 6.0)  # branch length, oak-like

            length = random.uniform(*base_len) * (0.96 ** max(depth, 0))
            r_new = radius_for_depth(depth)

            # --- Ground constraint on direction (Option 2) ---
            # If we are close to the ground and pointing downward,
            # project the forward vector onto the horizontal plane and renormalize.
            if pos[1] <= GROUND_Y + GROUND_MARGIN and fwd[1] < 0.0:
                fwd[1] = 0.0
                if np.linalg.norm(fwd) < 1e-6:
                    # fallback if we accidentally zeroed it out
                    fwd[:] = np.array([0.0, 1.0, 0.0])
                else:
                    fwd[:] = fwd / np.linalg.norm(fwd)
                orthonormalize()

            # Try a few small orientation variations to avoid collisions
            attempts = 0
            while attempts < 8:
                start = pos.copy()
                end = pos + fwd * length

                # As a final precaution, clamp to ground if necessary for testing
                if end[1] < GROUND_Y:
                    end[1] = GROUND_Y

                mid = (start + end) / 2.0

                if not collides(mid, r_new):
                    break

                # If collision likely, nudge direction a bit
                yaw = math.radians(random.uniform(-25, 25))
                pitch = math.radians(random.uniform(-25, 25))
                R_yaw = rotation_matrix(up, yaw)
                R_pitch = rotation_matrix(left, pitch)
                fwd[:] = R_pitch @ (R_yaw @ fwd)
                orthonormalize()
                attempts += 1

            # Commit segment
            start = pos.copy()
            end = pos + fwd * length

            # Final clamp so y never goes below ground
            if end[1] < GROUND_Y:
                end[1] = GROUND_Y

            parent = len(segments) - 1 if segments else -1
            segments.append(Segment(start, end, depth, parent))
            pos = end
            depth += 1

            midpoints.append((start + end) / 2.0)
            radii.append(r_new)

            # Small random twist around branch axis so child branches
            # fan out around the limb instead of staying planar.
            twist_axis = fwd.copy()
            if is_trunk_region:
                twist_angle = math.radians(random.uniform(-5, 5))
            else:
                twist_angle = math.radians(random.uniform(-30, 30))
            R_twist = rotation_matrix(twist_axis, twist_angle)
            up[:] = R_twist @ up
            left[:] = R_twist @ left
            orthonormalize()

            # Slight bias to keep the overall tree upward (like an oak)
            if fwd[1] < 0.25:
                fwd[:] = 0.7 * fwd + 0.3 * np.array([0.0, 1.0, 0.0])
                orthonormalize()

        elif ch == "+":
            # Yaw left around local up
            if is_trunk_region:
                angle = math.radians(random.uniform(0, 6))
            else:
                angle = math.radians(random.uniform(45, 75))
            R = rotation_matrix(up, angle)
            fwd[:] = R @ fwd
            left[:] = R @ left
            orthonormalize()

        elif ch == "-":
            # Yaw right around local up
            if is_trunk_region:
                angle = math.radians(random.uniform(-6, 0))
            else:
                angle = math.radians(random.uniform(-75, -45))
            R = rotation_matrix(up, angle)
            fwd[:] = R @ fwd
            left[:] = R @ left
            orthonormalize()

        elif ch == "&":
            # Pitch down around local left (sagging limbs)
            if is_trunk_region:
                angle = math.radians(random.uniform(-6, -2))
            else:
                angle = math.radians(random.uniform(-45, -20))
            R = rotation_matrix(left, angle)
            fwd[:] = R @ fwd
            up[:] = R @ up
            orthonormalize()

        elif ch == "^":
            # Pitch up around local left
            if is_trunk_region:
                angle = math.radians(random.uniform(2, 6))
            else:
                angle = math.radians(random.uniform(20, 40))
            R = rotation_matrix(left, angle)
            fwd[:] = R @ fwd
            up[:] = R @ up
            orthonormalize()

        elif ch == "\\":
            # Roll around local forward (one way)
            if is_trunk_region:
                angle = math.radians(random.uniform(-4, -1))
            else:
                angle = math.radians(random.uniform(-25, -10))
            R = rotation_matrix(fwd, angle)
            up[:] = R @ up
            left[:] = R @ left
            orthonormalize()

        elif ch == "/":
            # Roll around local forward (other way)
            if is_trunk_region:
                angle = math.radians(random.uniform(1, 4))
            else:
                angle = math.radians(random.uniform(10, 25))
            R = rotation_matrix(fwd, angle)
            up[:] = R @ up
            left[:] = R @ left
            orthonormalize()

        elif ch == "[":
            stack.append((pos.copy(), fwd.copy(), up.copy(), left.copy(), depth))

        elif ch == "]":
            pos, fwd, up, left, depth = stack.pop()
            orthonormalize()

    return segments


# -------------------------------------------------------
# WORD ASSIGNMENT
# -------------------------------------------------------

def assign_words(segments: List[Segment], seed_word: str, max_words: int) -> None:
    """
    Assign words along the tree:

    - The root segment gets seed_word.
    - Every other segment gets a new associated word, up to max_words.
    - We never repeat the seed word on any other segment.
    """
    if not segments:
        return

    seed_lower = seed_word.lower()
    histories: List[List[str]] = [[] for _ in segments]

    # Root
    segments[0].word = seed_word
    histories[0] = [seed_word]
    used = 1

    for i in range(1, len(segments)):
        if used >= max_words:
            break

        parent = segments[i].parent
        if parent >= 0:
            histories[i] = histories[parent].copy()
        else:
            histories[i] = [seed_word]

        w = get_associated_word(histories[i])

        # Hard block: never reuse the seed word
        if w.lower() == seed_lower:
            candidates = [
                x for x in (IDX2WORD or SEED_WORDS)
                if x.lower() != seed_lower
            ]
            if candidates:
                w = random.choice(candidates)

        segments[i].word = w
        histories[i].append(w)
        used += 1


# -------------------------------------------------------
# JSON PACKING
# -------------------------------------------------------

def generate_tree(seed_word: str, max_words: int = 200) -> Dict:
    """Generate an L-system tree with word associations, JSON-ready."""
    code = expand_lsystem()
    segs = interpret_lsystem(code)
    assign_words(segs, seed_word, max_words)

    out_segments = []
    for i, seg in enumerate(segs):
        out_segments.append({
            "id": i,
            "parent": seg.parent if seg.parent >= 0 else None,
            "start": seg.start.tolist(),
            "end":   seg.end.tolist(),
            "depth": seg.depth,
            "word":  seg.word,
        })
    return {"seed": seed_word, "segments": out_segments}


# -------------------------------------------------------
# FLASK APP
# -------------------------------------------------------

app = Flask(__name__)
CORS(app)


@app.post("/tree")
def tree_endpoint():
    """
    POST /tree
    body: { "max_words": int }

    Seed word is chosen randomly from SEED_WORDS each time.
    """
    data = request.get_json(silent=True) or {}
    max_words = int(data.get("max_words", 200))

    seed = random.choice(SEED_WORDS)
    tree = generate_tree(seed, max_words=max_words)
    return jsonify(tree)


if __name__ == "__main__":
    # Development server only
    app.run(host="0.0.0.0", port=5000, debug=True)