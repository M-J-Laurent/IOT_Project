"""Label vocabulary, filename scheme and nominal finger-position trajectory.

Finger position convention: 0 = fully curled, 0.5 = resting, 1 = fully open.
A "path" is a loop of positions written in percent joined by '-', e.g. "50-0-50" = rest -> curl -> rest.
One repetition = one trip around the path. Every move between two waypoints takes one "segment",
whose length is set by the speed name; the recorder plays a metronome tick on every waypoint so the
performer arrives at each waypoint on the beat.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
REST = 0.5
SPEEDS = {"slow": 1.0, "med": 0.5, "fast": 0.25}  # seconds per segment (waypoint -> next waypoint)
PRE_REST_S = 3.0   # still baseline recorded before the movement starts
POST_REST_S = 2.0  # still tail recorded after the movement ends
PATHS = ("50-0-50", "50-100-50", "0-100-0")


def parse_path(code: str) -> list[float]:
    try:
        vals = [int(v) for v in code.split("-")]
    except ValueError:
        raise ValueError(f"bad path '{code}' (expected e.g. 50-0-50)") from None
    if len(vals) < 2 or any(not 0 <= v <= 100 for v in vals):
        raise ValueError(f"bad path '{code}' (need >=2 waypoints, each 0..100)")
    return [v / 100 for v in vals]


def build_waypoints(code: str, reps: int) -> tuple[list[float], list[int]]:
    """Full waypoint list for one finger: rest -> (lead-in) -> reps x path -> rest. Also rep-start indices."""
    p = parse_path(code)
    wps, starts = [REST], [0]
    if p[0] != REST:
        wps.append(p[0])
    for _ in range(reps):
        starts.append(len(wps) - 1)
        wps += p[1:] if wps[-1] == p[0] else p
    if wps[-1] != REST:
        wps.append(REST)
    return wps, starts


def parse_fingers(text: str, default_path: str) -> dict[str, str]:
    """'index' | 'index+middle' | 'all' | 'none' | 'index@50-0-50+middle@50-100-50' -> {finger: path}"""
    text = text.strip().lower()
    if text in ("", "none"):
        return {}
    out: dict[str, str] = {}
    for part in text.split("+"):
        name, _, path = part.partition("@")
        names = FINGERS if name == "all" else (name,)
        for n in names:
            if n not in FINGERS:
                raise ValueError(f"unknown finger '{n}' (choose from {', '.join(FINGERS)}, all, none)")
            out[n] = path or default_path
    for p in out.values():
        parse_path(p)
    return out


def clean(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", s).strip("-") or "none"


@dataclass
class Spec:
    subject: str
    fingers: dict = field(default_factory=dict)  # finger -> path code ({} = no finger movement)
    reps: int = 10        # for hand == "still": number of 2-segment beats (length of the recording)
    speed: str = "med"
    hand: str = "none"    # none | still | wrist-flex | wrist-rotate | arm-swing | translate | walk | ...
    gesture: str = "none" # none | snap | clap | ...
    tag: str = "main"     # session/set tag, becomes a sub-folder (e.g. main, calib, day2) -> split by this later
    notes: str = ""

    def __post_init__(self):
        self.subject, self.hand, self.gesture, self.tag = map(clean, (self.subject, self.hand, self.gesture, self.tag))
        if self.speed not in SPEEDS:
            raise ValueError(f"speed must be one of {list(SPEEDS)}")

    @property
    def kind(self) -> str:
        if self.fingers:
            return "finger+hand" if self.hand not in ("none", "still") else "finger"
        if self.gesture != "none":
            return "gesture"
        return "rest" if self.hand == "still" else "hand"

    def _tokens(self) -> tuple[str, str]:
        if not self.fingers:
            return "none", "none"
        names = [f for f in FINGERS if f in self.fingers]
        paths = {self.fingers[f] for f in names}
        if len(paths) == 1:
            return ("all" if len(names) == 5 else "+".join(names)), f"p{paths.pop()}"
        return "+".join(f"{n}.{self.fingers[n]}" for n in names), "mix"

    def stem(self) -> str:
        """Identifies the recording *type* (no timestamp). Used to detect what's already recorded."""
        f, p = self._tokens()
        return f"{self.subject}_{f}_{p}_x{self.reps}_{self.speed}_hand-{self.hand}_gest-{self.gesture}"

    def filename(self, stamp: str) -> str:
        return f"{self.stem()}_{stamp}.csv"


class Timeline:
    """Metronome schedule + nominal finger positions for a Spec (times relative to movement start)."""

    def __init__(self, spec: Spec):
        self.seg = SPEEDS[spec.speed]
        self.audible = spec.hand != "still"
        names = [f for f in FINGERS if f in spec.fingers]
        if names:
            built = {f: build_waypoints(spec.fingers[f], spec.reps) for f in names}
            n = max(len(w) for w, _ in built.values())
            self.wps = {f: w + [REST] * (n - len(w)) for f, (w, _) in built.items()}
            accent = set().union(*[set(s) for _, s in built.values()])
        else:
            n = 2 * spec.reps + 1
            self.wps = {}
            accent = set(range(0, n, 2))
        self.n = n
        self.tick_times = np.arange(n) * self.seg
        self.accent = np.array([i in accent for i in range(n)])
        self.duration = (n - 1) * self.seg

    def nominal(self, rel_t: np.ndarray) -> np.ndarray:
        """(len(rel_t), 5) nominal finger positions assuming the performer followed the metronome."""
        out = np.full((len(rel_t), len(FINGERS)), REST)
        for j, f in enumerate(FINGERS):
            if f in self.wps:
                out[:, j] = np.interp(rel_t, self.tick_times, self.wps[f])
        return out
