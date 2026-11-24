"""Pre-built recording playlists. `python record.py session <name>` walks through one, skipping what's already recorded."""
from __future__ import annotations

from labels import FINGERS, PATHS, SPEEDS, Spec

HAND_MOTIONS = ("wrist-flex", "wrist-rotate", "arm-swing", "translate", "walk")
GESTURES = ("snap", "clap", "tap-table", "fist-pump")
COMBOS = (
    ("thumb", "index"), ("index", "middle"), ("middle", "ring"), ("ring", "pinky"),
    ("index", "middle", "ring"), ("middle", "ring", "pinky"), ("thumb", "pinky"),
)
MIXED = (  # one finger curls while another opens
    {"index": "50-0-50", "middle": "50-100-50"},
    {"thumb": "50-0-50", "pinky": "50-100-50"},
)


def _fp(fingers, path):
    return {f: path for f in fingers}


def build(name: str, subject: str, speeds: list[str], reps: int, tag: str | None) -> list[Spec]:
    def S(default_tag="main", **kw):
        return Spec(subject=subject, tag=tag or default_tag, **kw)

    out: list[Spec] = []
    if name == "single":      # every finger alone x 3 paths x speeds
        for f in FINGERS:
            for p in PATHS:
                for sp in speeds:
                    out.append(S(fingers=_fp([f], p), reps=reps, speed=sp))
    elif name == "all":       # all fingers together
        for p in PATHS:
            for sp in speeds:
                out.append(S(fingers=_fp(FINGERS, p), reps=reps, speed=sp))
    elif name == "combos":
        for combo in COMBOS:
            for p in PATHS:
                for sp in speeds:
                    out.append(S(fingers=_fp(combo, p), reps=reps, speed=sp))
        for mix in MIXED:
            for sp in speeds:
                out.append(S(fingers=dict(mix), reps=reps, speed=sp))
    elif name == "hand":      # negatives (still / hand only) + finger movement while the hand moves
        out.append(S(hand="still", reps=30, speed="med"))
        for h in HAND_MOTIONS:
            out.append(S(hand=h, reps=reps, speed="med"))
        for h in HAND_MOTIONS:
            for fingers in (["index"], list(FINGERS)):
                out.append(S(fingers=_fp(fingers, "50-0-50"), hand=h, reps=reps, speed="med"))
    elif name == "gesture":
        for g in GESTURES:
            for sp in speeds:
                out.append(S(gesture=g, reps=reps, speed=sp))
    elif name == "calib":     # short per-user calibration: each finger, curl and open, 3 reps, medium speed
        for f in FINGERS:
            for p in ("50-0-50", "50-100-50"):
                out.append(S(fingers=_fp([f], p), reps=3, speed="med", default_tag="calib"))
    else:
        raise SystemExit(f"unknown protocol '{name}'. Choose from: {', '.join(PROTOCOL_NAMES)}")
    return out


PROTOCOL_NAMES = ("single", "all", "combos", "hand", "gesture", "calib")
