#!/usr/bin/env python
"""Follow-up to run.py: the chosen extra-trees model is too big for the app (76 MB, 76 ms per decision). Do smaller ones
keep the score? Rule: the smallest whose score on the CHOOSING data is within 0.01 of the 200-tree model; then check it
on the confirmation data. Same arguments as run.py. Writes smaller.md."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run as x7  # noqa: E402

SIZES = {"extra trees": (200, 5, 76.1, 76), "extra trees 100/5": (100, 5, 38.0, 38),
         "extra trees 100/20": (100, 20, 15.3, 38), "extra trees 50/20": (50, 20, 7.6, 20)}  # trees, leaf, MB, ms
FEATURES, RULE = "current + position-tolerant", "at least one finger"
_make = x7.make


def make(model, balanced):                      # module level: worker processes get the patched version too
    clf = _make("extra trees" if model.startswith("extra trees") else model, balanced)
    if model in SIZES:
        clf.set_params(n_estimators=SIZES[model][0], min_samples_leaf=SIZES[model][1])
    return clf


x7.make = make


def main():
    gavin = sys.argv[sys.argv.index("--gavin") + 1] if "--gavin" in sys.argv else str(x7.ROOT / "shared/gavin/data")
    jay = lambda t: ("jay", str(x7.DATA), t)
    gav = lambda t: ("gavin", gavin, t)
    groups = {"choosing (jay main <-> day2)": [("dev day2", (jay("main"),), (jay("day2"),)),
                                               ("dev main", (jay("day2"),), (jay("main"),))],
              "confirm: jay day3": [("day3", (jay("main"), jay("day2")), (jay("day3"),))],
              "confirm: gavin 3 mounts": [(f"gavin {t}", tuple(gav(o) for o in x7.GAVIN_TAGS if o != t), (gav(t),))
                                          for t in x7.GAVIN_TAGS]}
    jobs = [(n, tr, te, FEATURES, m, 0.5, False) for g in groups.values() for n, tr, te in g for m in SIZES]
    res = x7.run_jobs(jobs, "smaller")
    L = ["# 07 follow-up: a smaller model", "",
         "Size and time measured for the six forests trained on jay main + day2 + day3 (one CPU thread).", ""]
    for title, g in groups.items():
        L += [f"## {title}", "", "| trees / min leaf | file MB | ms per decision " + x7.HEAD, "|---|---|---|---|---|---|---|---|"]
        for m, (trees, leaf, mb, ms) in SIZES.items():
            avg = x7.average([res[n, tr, te, FEATURES, m, 0.5, False][RULE] for n, tr, te in g])
            L.append(x7.line(f"{trees} / {leaf} | {mb} | {ms}", avg))
        L.append("")
    (x7.HERE / "smaller.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
