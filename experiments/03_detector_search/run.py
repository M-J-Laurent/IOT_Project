#!/usr/bin/env python
"""Experiment 03: how should the event detector's settings be chosen?

Compares fixed settings, random search and Bayesian search (Optuna TPE) with the same number of trials. Every search
runs on ONE session and is scored on the OTHER, in both directions, with several random seeds.
Run with the fingerMotion venv (needs jay's recordings):  python experiments/03_detector_search/run.py
Writes results.md next to this file. Takes a few minutes on a multi-core PC.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")          # one thread per search process

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "testing" / "fingerMotion"))

import dsp  # noqa: E402
from dataio import DATA, load_all  # noqa: E402

FA_LIMIT = 0.05
FIXED = {
    "lab06-style default (2-20 Hz, 8x)": dsp.DetCfg(),
    "old grid winner (4-45 Hz, 16x)": replace(dsp.DetCfg(), acc_band=(4.0, 45.0), gyr_band=(4.0, 45.0), hi=16.0, lo=6.4),
}
_cache: dict = {}


def session(subject: str, tag: str):
    if (subject, tag) not in _cache:
        _cache[subject, tag] = load_all(DATA, [subject], [tag])
    return _cache[subject, tag]


def job(args):
    subject, train_tags, sampler, seed, trials = args
    train = [r for t in train_tags for r in session(subject, t)]
    best, _, curve = dsp.search(train, FA_LIMIT, trials, sampler, seed)
    return args, best, curve


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subject", default="jay")
    ap.add_argument("--tags", default="main,day2", help="exactly two sessions")
    ap.add_argument("--trials", type=int, default=300)
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    tags = a.tags.split(",")
    if len(tags) != 2:
        raise SystemExit("give exactly two sessions")
    jobs = [(a.subject, (train,), sampler, seed, a.trials)
            for train in tags for sampler in ("random", "tpe") for seed in range(a.seeds)]
    jobs += [(a.subject, tuple(tags), "tpe", seed, a.trials) for seed in range(a.seeds)]
    t0 = time.time()
    results = {}
    with ProcessPoolExecutor(max_workers=min(len(jobs), max(1, (os.cpu_count() or 2) - 2))) as pool:
        for key, best, curve in pool.map(job, jobs):
            results[key] = (best, curve)
            print(f"done {len(results)}/{len(jobs)}  {key[1]} {key[2]} seed {key[3]}  ({time.time() - t0:.0f} s)", flush=True)

    sess = {t: session(a.subject, t) for t in tags}
    L = ["# 03: choosing the event-detector settings", "",
         f"Data: {a.subject}, sessions " + " and ".join(f"`{t}` ({len(sess[t])} takes)" for t in tags)
         + " (board re-mounted in between). Goal: highest finger recall with false alarms <= "
         f"{FA_LIMIT:.0%} and false triggers <= {dsp.FPM_LIMIT:g}/min. {a.trials} trials per search, {a.seeds} seeds. Regenerate: "
         "`python experiments/03_detector_search/run.py`.", "",
         "## Searched on one session, scored on the other", "",
         "Mean over both directions (and over seeds for the searches; ± is the standard deviation over seeds of that mean).",
         "", "| method | search-session recall / false alarm | **held-out recall** | **held-out false alarm** | held-out "
         "recall range | held-out false triggers/min | held-out firing, hand-only |", "|---|---|---|---|---|---|---|"]

    def held_rows(cfg_for):
        """cfg_for(train_tag, seed) -> settings. Returns array [seed][direction] of (train m, test m)."""
        return [[(dsp.evaluate(sess[tr], cfg_for(tr, s)), dsp.evaluate(sess[te], cfg_for(tr, s)))
                 for tr, te in (tags, tags[::-1])] for s in range(a.seeds)]

    methods = {name: (lambda tr, s, c=cfg: c) for name, cfg in FIXED.items()}
    for sampler, label in (("random", "random search"), ("tpe", "Bayesian search (TPE)")):
        methods[label] = lambda tr, s, sm=sampler: results[a.subject, (tr,), sm, s, a.trials][0]
    for name, cfg_for in methods.items():
        rows = held_rows(cfg_for)

        def stat(which, key):
            return np.array([[pair[which][key] for pair in seed] for seed in rows])

        rec, fa = stat(1, "recall"), stat(1, "false_alarm")
        spread = f" ± {rec.mean(axis=1).std():.3f}" if name not in FIXED else ""
        L.append(f"| {name} | {stat(0, 'recall').mean():.3f} / {stat(0, 'false_alarm').mean():.3f} "
                 f"| **{rec.mean():.3f}**{spread} | **{fa.mean():.3f}** | {rec.min():.2f} - {rec.max():.2f} "
                 f"| {stat(1, 'false_per_min').mean():.1f} | {stat(1, 'hand_fire').mean():.2f} |")
    L += ["", "The fixed settings were not tuned to these limits, so compare their recall together with their false "
          "alarm. The old grid winner was picked on `main` (with an earlier scoring), so only its `day2` score is truly "
          "held-out.", "", "## How fast each search improves", "",
          "Best objective found so far on the search session (recall, minus penalties for breaking either limit), mean "
          "over both sessions and all seeds:", ""]
    marks = [m for m in (25, 50, 100, 150, 200, 300, 500) if m <= a.trials]
    L += ["| sampler | " + " | ".join(f"{m} trials" for m in marks) + " |", "|---|" + "---|" * len(marks)]
    for sampler in ("random", "tpe"):
        curves = np.array([results[a.subject, (t,), sampler, s, a.trials][1] for t in tags for s in range(a.seeds)])
        L.append(f"| {sampler} | " + " | ".join(f"{curves[:, m - 1].mean():.3f}" for m in marks) + " |")

    both = [r for t in tags for r in sess[t]]
    finals = [results[a.subject, tuple(tags), "tpe", s, a.trials][0] for s in range(a.seeds)]
    scored = [(dsp.evaluate(both, c), c) for c in finals]
    best_m, best_c = max(scored, key=lambda mc: dsp.objective_value(mc[0], FA_LIMIT))
    L += ["", "## Searched on both sessions together (no held-out data left for these)", "",
          "One search per seed. If very different settings score about the same, the exact values are not meaningful.", "",
          "| seed | recall | false alarm | false/min | settings |", "|---|---|---|---|---|"]
    L += [f"| {i} | {m['recall']:.3f} | {m['false_alarm']:.3f} | {m['false_per_min']:.1f} | {dsp.describe(c)} |" for i, (m, c) in enumerate(scored)]
    L += ["", f"### Best of these: all groups of takes, both sessions", "", f"{dsp.describe(best_c)}", "", "```",
          dsp.SUMMARY_HEADER, dsp.summary_row("best searched", best_m)]
    L += [dsp.summary_row(n.split(" (")[0], dsp.evaluate(both, c)) for n, c in FIXED.items()]
    L += ["```", ""]
    L += ["## History", "",
          "The first run ([results_first_run_flawed_scoring.md](results_first_run_flawed_scoring.md)) counted recall after "
          "padding each detection by +-0.15 s but false alarm without padding. Bayesian search found that a detector "
          "flickering in short pulses scored high this way (about 41 false triggers/min vs 4-8 for the fixed settings). "
          "Fixed by scoring both on the unpadded output and limiting false triggers per minute. Recall numbers in the two "
          "files are therefore not comparable.", ""]
    (HERE / "results.md").write_text("\n".join(L), encoding="utf-8")
    print(f"wrote {HERE / 'results.md'} after {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
