"""E9: per-wearing calibration. What if, after putting the board on, you record ONE take per finger first?

For each test session (main, day2, day3): calibration = for each finger its 50-0-50 medium-speed take from that session
(5 takes, about a minute of movement). The models are scored on the OTHER takes of that session only, so every row
here is judged on the same test takes, including "no calibration". weight = how many times the calibration takes are
repeated in the training data. "only calibration" trains on those 5 takes plus nothing else."""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from harness import (CURRENT, RESULTS, WHICH, WORKERS, build_cache, fit_predict, raw_takes, session_scores)

E = ("shape", "cov_h1.5", "covlag_h1.5")
CONFIGS = {"current": dict(features=CURRENT),
           "new (E avg ET + logistic)": dict(features=E, gate_features=CURRENT, model=["et:100,5,sqrt", "logreg:0.003"])}
SETTINGS = (("no calibration", 0, True), ("+ calibration x1", 1, True), ("+ calibration x5", 5, True),
            ("+ calibration x20", 20, True), ("ONLY calibration", 1, False))


def calibration_ids(takes, tag):
    out = {}
    for i, t in enumerate(takes):
        if t["tag"] == tag and t["kind"] == "finger" and len(t["fingers"]) == 1 and "p50-0-50" in t["name"] \
                and "_med_" in t["name"]:
            out.setdefault(t["fingers"][0], i)
    return sorted(out.values())


def job(args):
    cname, setting, weight, use_others, tag = args
    takes = raw_takes()
    calib = calibration_ids(takes, tag)
    test = [i for i, t in enumerate(takes) if t["tag"] == tag and i not in calib]
    others = [i for i, t in enumerate(takes) if t["tag"] != tag] if use_others else []
    p1, pf = fit_predict(CONFIGS[cname], takes, others + calib * weight, test, "clean")
    return cname, setting, tag, len(calib), session_scores(takes, test, p1, pf)


if __name__ == "__main__":
    build_cache(list(CURRENT) + list(E), ["clean"])
    jobs = [(c, s, w, u, t) for c in CONFIGS for s, w, u in SETTINGS for t in WHICH]
    got = {}
    with ProcessPoolExecutor(WORKERS) as pool:
        for cname, setting, tag, n, m in pool.map(job, jobs):
            got.setdefault((cname, setting), {})[tag] = m
            assert n == 5, (tag, n)
    print(f"{'model':28s} {'training':20s} {'top1':>6} {'onset':>6} {'take':>5} {'f1':>6} {'exact':>5}   top1 per session")
    for (cname, setting), per in got.items():
        avg = {k: float(np.nanmean([per[t][k] for t in WHICH])) for k in ("top1", "top1_onset", "take_top1", "f1", "exact")}
        per_s = {t: round(per[t]["top1"], 3) for t in WHICH}
        print(f"{cname:28s} {setting:20s} {avg['top1']:6.3f} {avg['top1_onset']:6.3f} {avg['take_top1']:5.2f} "
              f"{avg['f1']:6.3f} {avg['exact']:5.2f}   {per_s}")
        with RESULTS.open("a", encoding="utf-8") as f:
            f.write(json.dumps(dict(name=f"calib: {cname} {setting}", note="E9 calibration",
                                    metrics={**avg, "per_session_top1": per_s})) + "\n")
