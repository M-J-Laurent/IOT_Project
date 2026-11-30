#!/usr/bin/env python
"""Follow-up to run.py (designed after seeing its results): keep the current model's own decision and only let the
slow-feature "only the hand is moving" classifier BLOCK a finger detection (so it cannot add false ones). Fixed cut-off
0.5, nothing tuned on test data. Compared with the control at the same hand-only false rate (current model asked to be
more sure). Writes block_only.md. Run with the fingerMotion venv."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run as x9  # noqa: E402

CUT = 0.5
COLS = ("hand", "finger", "finger+hand", "gesture", "still")


def predictions(train, test):
    """(current yes/no, blocker's P(only the hand), current P(finger), group) on the late test windows."""
    cat = lambda takes, k: np.concatenate([t[k] for t in takes])
    F, S, y1, g = (cat(train, k) for k in ("F", "S", "y1", "group"))
    late = cat(test, "late")
    Ft, St = cat(test, "F")[late], cat(test, "S")[late]
    base = x9.forest().fit(F, y1)
    keep = g != "gesture"
    blocker = x9.forest().fit(S[keep], (g[keep] == "hand").astype(int))
    return (base.predict(Ft) == 1, blocker.predict_proba(St)[:, 1],
            base.predict_proba(Ft)[:, list(base.classes_).index(1)], cat(test, "group")[late])


def rows(parts):
    now, p_hand, score, group = (np.concatenate([p[i] for p in parts]) for i in range(4))
    blocked = now & (p_hand < CUT)
    rate = blocked[group == "hand"].mean()
    control = score > np.quantile(score[group == "hand"], 1 - rate)
    control &= True
    out = {}
    for name, d in (("current model, as it decides now", now), (f"+ block when P(only the hand) >= {CUT:g}", blocked),
                    ("control: current model made stricter, same hand-only rate", control)):
        out[name] = {g: float(d[group == g].mean()) for g in COLS if (group == g).any()}
    return out


def table(per):
    L = ["| flagged as finger movement | " + " | ".join(
        {"hand": "hand-only (want LOW)", "finger": "finger (want high)", "finger+hand": "finger while hand moves (want high)",
         "gesture": "gestures", "still": "still (want low)"}[c] for c in COLS) + " |", "|---|" + "---|" * len(COLS)]
    for name, m in per.items():
        L.append(f"| {name} | " + " | ".join(f"{m[c]:.0%}" if c in m else "-" for c in COLS) + " |")
    return L + [""]


def main():
    def sess(subject, root, tag, only_usable):
        recs = x9.load_all(root, [subject], [tag])
        return [x9.take_data(r) for r in (x9.quality.usable(recs)[0] if only_usable else recs)]

    L = ["# 09 follow-up: a blocker that can only remove detections", "",
         f"Designed after seeing results.md. Cut-off fixed at {CUT:g} in advance of this run.", ""]
    for title, only_usable in (("jay main <-> day2, usable takes (mean of both directions)", True),
                               ("same, every take", False)):
        s = {t: sess("jay", x9.DATA, t, only_usable) for t in ("main", "day2")}
        both = [rows([predictions(s[a], s[b])]) for a, b in (("main", "day2"), ("day2", "main"))]
        mean = {n: {c: float(np.mean([r[n][c] for r in both if c in r[n]])) for c in COLS if any(c in r[n] for r in both)}
                for n in both[0]}
        L += [f"## {title}", ""] + table(mean)
        for tag, r in zip(("day2", "main"), both):
            L += [f"Tested on `{tag}` alone:", ""] + table(r)
    root = x9.ROOT / "shared" / "gavin" / "data"
    hand = sess("gavin", root, "hand-1", False)
    extra = [t for tag in ("mount-bare-1", "mount-bare-2", "mount-cloth-1") for t in sess("gavin", root, tag, True)]
    parts = [predictions(extra + hand[:i] + hand[i + 1:], [h]) for i, h in enumerate(hand)]
    L += ["## gavin, leave one hand-1 take out (mount already seen)", ""] + table(rows(parts))
    (x9.HERE / "block_only.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
