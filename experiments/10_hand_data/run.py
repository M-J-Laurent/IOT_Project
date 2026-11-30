#!/usr/bin/env python
"""Experiment 10: day4 and day5 (hand set, board re-mounted between them), recorded AFTER experiment 09 was designed.

1. Fresh test of experiment 09: same methods, trained only on the older sessions, tested on day4 and day5.
2. Does MORE HAND DATA help? Same test day, with the other new day added to training.
3. Does the added hand data hurt "which finger"? Train with and without day4+day5, test on day3 (never in training here).

Run with the fingerMotion venv:  python experiments/10_hand_data/run.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "09_hand_rejection"))
import run as x9  # noqa: E402

OLD = ("main", "day2", "day3")
CUT = 0.5
SHOWN = ("hand", "finger+hand", "still")


def cat(takes, key, late=False):
    return np.concatenate([t[key][t["late"]] if late else t[key] for t in takes])


def yes_no(train, test):
    """Decisions each model makes by itself (no threshold chosen on test data), plus which fingers it names."""
    F, S, y1, A, g = (cat(train, k) for k in ("F", "S", "y1", "A", "group"))
    Ft, St = cat(test, "F", True), cat(test, "S", True)
    fin = y1 == 1

    def fingers(X, Xt, first_says):
        prob = np.stack([x9.forest().fit(X[fin], A[fin, j]).predict_proba(Xt)[:, 1] for j in range(5)], axis=1)
        act = (prob > 0.5) & first_says[:, None]
        none = first_says & ~act.any(axis=1)             # the app's rule: always name the likeliest finger
        act[none, prob[none].argmax(axis=1)] = True
        return act

    base = x9.forest().fit(F, y1)
    current = base.predict(Ft) == 1
    added = x9.forest().fit(np.hstack([F, S]), y1).predict(np.hstack([Ft, St])) == 1
    keep = g != "gesture"
    p_only_hand = x9.forest().fit(S[keep], (g[keep] == "hand").astype(int)).predict_proba(St)[:, 1]
    return {"app model design": current, "+ slow features in stage 1": added,
            f"+ block when P(only the hand) >= {CUT:g}": current & (p_only_hand < CUT)}, \
        fingers(F, Ft, current), cat(test, "A", True).astype(bool), cat(test, "y1", True), cat(test, "group", True)


def rate_row(label, decision, group):
    return f"| {label} | " + " | ".join(f"{decision[group == g].mean():.0%}" if (group == g).any() else "-" for g in SHOWN) + " |"


RATE_HEAD = ["| model | hand-only flagged (want LOW) | finger while hand moves detected (want high) | still flagged (want low) |",
             "|---|---|---|---|"]


def main():
    def sess(tag):
        recs = x9.quality.usable(x9.load_all(x9.DATA, ["jay"], [tag]))[0]
        out = [x9.take_data(r) for r in recs]
        for t, r in zip(out, recs):
            t["A"] = x9.build_dataset([r], 0.5, 0.1, "cam", 0.15, rich=False).A
        return out

    s = {t: sess(t) for t in OLD + ("day4", "day5")}
    old = [t for tag in OLD for t in s[tag]]
    new = ("day4", "day5")
    other = {"day4": "day5", "day5": "day4"}
    L = ["# 10: more hand-movement data (day4, day5)", "",
         "All 32 new takes rated good. Windows from 3 s into each test take. Models: 100 extra trees (the app's design). "
         "Finger-while-hand-moves labels come from the beeps (no camera on these takes). Regenerate: "
         "`python experiments/10_hand_data/run.py`.", "", "## Test windows", ""]
    L += [f"- `{t}`: {x9.describe(s[t])}" for t in new]

    # ---- 1 + 2: yes/no decisions, mean of the two new days
    results = {}
    for name, train_for in (("older sessions only", lambda day: old),
                            ("older sessions + the other new day", lambda day: old + s[other[day]])):
        results[name] = {day: yes_no(train_for(day), s[day]) for day in new}
        print(name, "done", flush=True)
    L += ["", "## Decisions each model makes by itself (mean of day4 and day5)", ""]
    for name, by_day in results.items():
        L += [f"### Trained on {name}", ""] + RATE_HEAD
        for model in by_day["day4"][0]:
            vals = []
            for g in SHOWN:
                vals.append(np.mean([r[0][model][r[4] == g].mean() for r in by_day.values()]))
            L.append(f"| {model} | " + " | ".join(f"{v:.0%}" for v in vals) + " |")
        L.append("")
    L += ["### Each day separately (app model design)", ""] + RATE_HEAD
    for name, by_day in results.items():
        L += [rate_row(f"{day}, trained on {name}", r[0]["app model design"], r[4]) for day, r in by_day.items()]
    L += ["", "## Methods of experiment 09, compared at the same hand-only false rate (mean of day4 and day5)", "",
          "Thresholds are set on the test windows (to compare methods, not what a live app would get).", ""]
    for name, train_for in (("older sessions only (fresh test of 09)", lambda day: old),
                            ("older sessions + the other new day", lambda day: old + s[other[day]])):
        per = {k: [] for k in x9.METHODS}
        for day in new:
            out, decision, group = x9.scores(train_for(day), s[day])
            for k in x9.METHODS:
                per[k].append(x9.metrics(out[k], decision, group))
        L += [f"### Trained on {name}", ""] + x9.table({k: x9.mean_of(v) for k, v in per.items()}) + [""]
        print("methods:", name, "done", flush=True)

    # ---- 3: does the hand data hurt "which finger" on a finger session?
    from sklearn.metrics import f1_score

    L += ["## Does adding the hand data change \"which finger\"? (test: day3, not in training)", "",
          "| trained on | mean finger F1 | exact finger set | a finger reported when none moved |", "|---|---|---|---|"]
    base = s["main"] + s["day2"]
    for name, train in (("main + day2", base), ("main + day2 + day4 + day5", base + s["day4"] + s["day5"])):
        _, act, A, y1, _ = yes_no(train, s["day3"])
        f1 = np.mean([f1_score(A[:, j], act[:, j], zero_division=0) for j in range(5)])
        L.append(f"| {name} | {f1:.3f} | {(act[y1 == 1] == A[y1 == 1]).all(axis=1).mean():.0%} | "
                 f"{act[y1 != 1].any(axis=1).mean():.0%} |")
        print("day3:", name, "done", flush=True)
    L.append("")
    (HERE / "results.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
