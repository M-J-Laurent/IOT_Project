"""E14: confirmation of a shortlist FIXED BEFORE running this (see SUMMARY.md).

  part "shuffle"  sanity check: give every TRAINING take of one finger a random finger name. A correct evaluation must
                  then fall to about guessing (0.20). If it doesn't, something leaks.
  part "gavin"    second person, never used for choosing: leave one of his three back-of-hand mounts out; train on the
                  other two + his hand-1 session (all "pins up"), beep labels.
"""
from __future__ import annotations

import copy
import json
import sys

import numpy as np

from harness import CURRENT, RESULTS, ROOT, WHICH, fit_predict, raw_takes, session_scores, split_ids
import nets

E = ("shape", "cov_h1.5", "covlag_h1.5")
BASE = dict(features=E, gate_features=CURRENT, model=["et:100,5,sqrt", "logreg:0.003"])
N1 = dict(epochs=24, rot=45.0, width=1.5)
NETS = {"N1": N1, "N2": dict(N1, hist=2.5), "N3": dict(N1, pre="still")}


def net_probs(takes, train_ids, test_ids, seeds=3):
    out = {}
    for key, over in NETS.items():
        cfg = {**nets.DEFAULT, **over}
        data = nets.Data(takes, cfg)
        out[key] = np.mean([nets.predict(nets.train(cfg, data, takes, train_ids, s), data, takes, test_ids)[1]
                            for s in range(seeds)], axis=0)
    return out


def shuffle():
    takes = raw_takes()
    rng = np.random.default_rng(5)
    fake = copy.deepcopy(takes)
    for t in fake:
        if t["kind"] == "finger" and len(t["fingers"]) == 1:      # same movement windows, random finger name
            j = int(rng.integers(5))
            moved = t["A"].any(axis=1)
            t["A"] = np.zeros_like(t["A"])
            t["A"][moved, j] = 1
    cfg = {**nets.DEFAULT, **N1}
    data = nets.Data(takes, cfg)
    per = {}
    for tag in WHICH:
        tr, te = split_ids(takes, tag)
        pf = np.mean([nets.predict(nets.train(cfg, data, fake, tr, s), data, takes, te)[1] for s in range(2)], axis=0)
        per[tag] = session_scores(takes, te, nets.base_predictions(tag)[0], pf)       # scored against TRUE labels
    m = {k: float(np.mean([per[t][k] for t in WHICH])) for k in ("top1", "top1_onset", "f1")}
    m["per_session_top1"] = {t: round(per[t]["top1"], 3) for t in WHICH}
    print("N1 trained on RANDOM finger names, scored on true ones:", m, flush=True)
    with RESULTS.open("a", encoding="utf-8") as f:
        f.write(json.dumps(dict(name="sanity: N1 shuffled finger names", note="E14", metrics=m)) + "\n")


def gavin():
    mounts = ("mount-bare-1", "mount-bare-2", "mount-cloth-1")
    takes = raw_takes("gavin", ROOT / "shared" / "gavin" / "data", mounts + ("hand-1",))
    rows: dict = {}
    for held in mounts:
        tr, te = split_ids(takes, held)
        p1_cur, pf_cur = fit_predict(dict(features=CURRENT), takes, tr, te, "clean", cache_tag="gavin")
        p1_base, pf_base = fit_predict(BASE, takes, tr, te, "clean", cache_tag="gavin")
        net = net_probs(takes, tr, te)
        avg3 = np.mean([net[k] for k in ("N1", "N2", "N3")], axis=0)
        for name, p1, pf in (("current app model design", p1_cur, pf_cur),
                             ("new ET + logistic", p1_base, pf_base),
                             ("N1 network", p1_base, net["N1"]),
                             ("N1 + ET/logistic", p1_base, (net["N1"] + pf_base) / 2),
                             ("N1+N2+N3 + ET/logistic", p1_base, (2 * avg3 + pf_base) / 3)):
            rows.setdefault(name, {})[held] = session_scores(takes, te, p1, pf)
        print("gavin", held, "done", flush=True)
    print(f"{'model':28s} {'top1':>6} {'onset':>6} {'take':>5} {'f1':>6} {'exact':>5}  top1 per held-out mount")
    for name, per in rows.items():
        m = {k: float(np.nanmean([per[t].get(k, np.nan) for t in mounts])) for k in
             ("top1", "top1_onset", "take_top1", "f1", "exact")}
        m["per_session_top1"] = {t: round(per[t]["top1"], 3) for t in mounts}
        print(f"{name:28s} {m['top1']:6.3f} {m['top1_onset']:6.3f} {m['take_top1']:5.2f} {m['f1']:6.3f} {m['exact']:5.2f}  "
              f"{m['per_session_top1']}", flush=True)
        with RESULTS.open("a", encoding="utf-8") as f:
            f.write(json.dumps(dict(name=f"gavin confirm: {name}", note="E14", metrics=m)) + "\n")


if __name__ == "__main__":
    for part in sys.argv[1:] or ["shuffle", "gavin"]:
        {"shuffle": shuffle, "gavin": gavin}[part]()
