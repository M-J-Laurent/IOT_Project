#!/usr/bin/env python
"""A setting a live app COULD use: require more confidence before saying "finger", with the cut-off chosen from the
training data only. For every training hand-only take, P(finger) is predicted by a model that did not see that take; the
cut-off is the value that only TARGET of those windows exceed. Then it is applied to a day the model never saw.
It can only remove detections. TARGET = 20% was fixed before running; 30% is shown for the trade-off.
Writes stricter.md. Run with the fingerMotion venv."""
import importlib.util
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "09_hand_rejection"))
import run as x9  # noqa: E402  (experiment 09; both experiments call their script run.py)

_spec = importlib.util.spec_from_file_location("run10", HERE / "run.py")
x10 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(x10)               # its own "import run" gets the 09 module imported above
assert x10.x9 is x9 and hasattr(x9, "take_data")
cat = x10.cat
TARGETS = (0.20, 0.30)


def evaluate(train, test, slow):
    """{setting: yes/no per late test window}, plus the cut-offs."""
    get = lambda takes, late=False: (np.hstack([cat(takes, "F", late), cat(takes, "S", late)]) if slow
                                     else cat(takes, "F", late))
    hand_takes = [i for i, t in enumerate(train) if t["kind"] == "hand"]
    oof = []
    for fold in np.array_split(np.array(hand_takes), 5):
        rest = [t for i, t in enumerate(train) if i not in set(fold.tolist())]
        held = [train[i] for i in fold]
        clf = x9.forest().fit(get(rest), cat(rest, "y1"))
        p = clf.predict_proba(get(held))[:, list(clf.classes_).index(1)]
        oof.append(p[cat(held, "group") == "hand"])
    oof = np.concatenate(oof)
    clf = x9.forest().fit(get(train), cat(train, "y1"))
    X = get(test, True)
    p, yes = clf.predict_proba(X)[:, list(clf.classes_).index(1)], clf.predict(X) == 1
    out, cuts = {"as the model decides by itself": yes}, {}
    for t in TARGETS:
        cuts[t] = float(np.quantile(oof, 1 - t))
        out[f"cut-off aimed at {t:.0%} hand-only"] = yes & (p > cuts[t])
    return out, cuts


def main():
    def sess(tag):
        return [x9.take_data(r) for r in x9.quality.usable(x9.load_all(x9.DATA, ["jay"], [tag]))[0]]

    s = {t: sess(t) for t in ("main", "day2", "day3", "day4", "day5")}
    old = s["main"] + s["day2"] + s["day3"]
    L = ["# 10 follow-up: a stricter confidence cut-off chosen from training data only", "",
         "Cut-off from training hand-only takes (each predicted by a model that did not see it). Applied to unseen data.",
         ""]
    for slow, name in ((False, "app model design"), (True, "app model design + slow features in stage 1")):
        L += [f"## {name}", ""] + x10.RATE_HEAD
        per_day = []
        for day, other in (("day4", "day5"), ("day5", "day4")):
            out, cuts = evaluate(old + s[other], s[day], slow)
            group = cat(s[day], "group", True)
            per_day.append((out, group, cuts, day))
        for setting in per_day[0][0]:
            vals = [np.mean([o[setting][g == k].mean() for o, g, _, _ in per_day]) for k in x10.SHOWN]
            L.append(f"| {setting} (mean) | " + " | ".join(f"{v:.0%}" for v in vals) + " |")
        for o, g, cuts, day in per_day:
            for setting in o:
                L.append(x10.rate_row(f"{day}: {setting}", o[setting], g))
        L += ["", "Cut-offs: " + "; ".join(f"{day} " + ", ".join(f"{t:.0%} -> {c:.2f}" for t, c in cuts.items())
                                             for _, _, cuts, day in per_day), ""]
        # what it costs when only fingers move: day3 is not in training
        train = s["main"] + s["day2"] + s["day4"] + s["day5"]
        out, cuts = evaluate(train, s["day3"], slow)
        y1, g = cat(s["day3"], "y1", True), cat(s["day3"], "group", True)
        L += ["Cost when the hand is still (test `day3`, trained on main + day2 + day4 + day5):", "",
              "| setting | finger movement detected | still flagged |", "|---|---|---|"]
        L += [f"| {k} | {v[y1 == 1].mean():.0%} | {v[g == 'still'].mean():.0%} |" for k, v in out.items()]
        L.append("")
        print(name, "done", flush=True)
    (HERE / "stricter.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
