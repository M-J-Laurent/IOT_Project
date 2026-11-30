"""E13: combine the settings that helped; then average networks that prepare the signal differently."""
import json

import numpy as np

from harness import CACHE, RESULTS, WHICH, raw_takes, session_scores, split_ids
from nets import base_predictions, run

BEST = dict(epochs=24, rot=45.0, width=1.5)

if __name__ == "__main__":
    run("N1 24ep rot45 w1.5", note="E13", **BEST)
    run("N2 N1 hist2.5", note="E13", **BEST, hist=2.5)
    run("N3 N1 still-level input", note="E13", **BEST, pre="still")
    run("N4 N1 time mask 0.2", note="E13", **BEST, mask=0.2)
    run("N5 N1 40 epochs", note="E13", **dict(BEST, epochs=40))
    takes = raw_takes()
    for combo in (("N1", "N3"), ("N1", "N2", "N3")):
        names = {"N1": "N1_24ep_rot45_w1.5", "N2": "N2_N1_hist2.5", "N3": "N3_N1_still-level_input"}
        for with_base in (False, True):
            per = {}
            for tag in WHICH:
                te = split_ids(takes, tag)[1]
                pfs = [np.load(CACHE / f"net_{names[c]}_{tag}.npz")["pf"] for c in combo]
                p1, pf_base = base_predictions(tag)
                pf = np.mean(pfs, axis=0)
                if with_base:
                    pf = (2 * pf + pf_base) / 3
                per[tag] = session_scores(takes, te, p1, pf)
            m = {k: float(np.mean([per[t][k] for t in WHICH])) for k in ("top1", "top1_onset", "take_top1", "f1", "exact")}
            m["per_session_top1"] = {t: round(per[t]["top1"], 3) for t in WHICH}
            label = "avg " + "+".join(combo) + (" + ET/logistic" if with_base else "")
            print(f"{label:46s} top1 {m['top1']:.3f} onset {m['top1_onset']:.3f} take {m['take_top1']:.2f} f1 {m['f1']:.3f} "
                  f"exact {m['exact']:.2f}  {m['per_session_top1']}", flush=True)
            with RESULTS.open("a", encoding="utf-8") as f:
                f.write(json.dumps(dict(name=label, note="E13 averages", metrics=m)) + "\n")
