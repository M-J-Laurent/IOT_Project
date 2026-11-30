"""E15: the one-time final check on the three live camera-test runs. Rules are in LOG.md, written before running."""
import json
import sys

import numpy as np

from harness import CURRENT, RESULTS, ROOT, fit_predict, raw_takes, decide
import confirm
import nets

sys.path.insert(0, str(ROOT / "app"))
import camera_eval as ce  # noqa: E402  only its window/instruction helpers; nothing in eval_runs is written
from dataio import load_all  # noqa: E402
from labels import FINGERS  # noqa: E402


def live_takes():
    out = []
    for run in sorted((ROOT / "app" / "eval_runs").iterdir()):
        info = json.loads((run / "script.json").read_text())
        r = load_all(run)[0]
        L, hop = int(round(0.5 * r.fs)), max(1, int(round(0.1 * r.fs)))
        starts = np.arange(0, len(r.t) - L + 1, hop)
        step = ce.window_steps(r, info["script"], starts, L)
        n = len(starts)
        out.append(dict(tag="live", name=run.name, kind="eval", fs=r.fs, sig=np.hstack([r.acc, r.gyr]), rest=r.rest_mask.copy(),
                        t=r.t - r.t[0], fingers=[], starts=starts, L=L, y1=np.zeros(n, int), A=np.zeros((n, 5), int),
                        late=np.ones(n, bool), still=np.array([r.rest_mask[s:s + L].all() for s in starts]),
                        step=step, script=info["script"]))
    return out


if __name__ == "__main__":
    jay = raw_takes()
    live = live_takes()
    takes = jay + live
    train = list(range(len(jay)))
    results: dict = {}
    for k, run in enumerate(live):
        test = [len(jay) + k]
        gate, pf_cur = fit_predict(dict(features=CURRENT), takes, train, test, "clean", cache_tag="jaylive")
        _, pf_base = fit_predict(confirm.BASE, takes, train, test, "clean", cache_tag="jaylive")
        net = confirm.net_probs(takes, train, test)
        avg3 = np.mean([net[n] for n in ("N1", "N2", "N3")], axis=0)
        models = {"current app model design": pf_cur, "new ET + logistic": pf_base, "N1 network": net["N1"],
                  "N1 + ET/logistic": (net["N1"] + pf_base) / 2, "N1+N2+N3 + ET/logistic": (2 * avg3 + pf_base) / 3}
        moving, step, script = gate.argmax(axis=1) == 1, run["step"], run["script"]
        for name, pf in models.items():
            m = results.setdefault(name, dict(hits=[[] for _ in range(5)], takes=[], hand_index=[], n_all=[], conf=[]))
            _, act = decide(gate, pf)
            for i, s in enumerate(script):
                sel = (step == i) & moving
                if s["kind"] == "finger" and sel.any():
                    j = FINGERS.index(s["asked"][0])
                    m["hits"][j] += list(pf[sel].argmax(axis=1) == j)
                    m["takes"].append((run["name"], s["asked"][0], FINGERS[pf[sel].sum(axis=0).argmax()]))
                elif s["kind"] == "finger":
                    m["takes"].append((run["name"], s["asked"][0], "nothing"))
                elif s["kind"] == "finger+hand" and sel.any():
                    m["hand_index"] += list(pf[sel].argmax(axis=1) == FINGERS.index("index"))
                elif s["kind"] == "all" and sel.any():
                    m["n_all"] += list(act[sel].sum(axis=1))
        print("run", run["name"], "done", flush=True)
    print(f"\n{'model':28s} {'top1':>6}  {'instructions right':>18} {'index+hand':>10} {'fingers named when all asked':>29}"
          f"   per finger top1 (thumb..pinky)")
    for name, m in results.items():
        per = [np.mean(h) if h else np.nan for h in m["hits"]]
        right = sum(a == b for _, a, b in m["takes"])
        row = dict(top1=float(np.nanmean(per)), instructions_right=f"{right}/{len(m['takes'])}",
                   index_hand=float(np.mean(m["hand_index"])), fingers_named_all=float(np.mean(m["n_all"])),
                   per_finger={f: round(float(v), 2) for f, v in zip(FINGERS, per)}, picked=m["takes"])
        print(f"{name:28s} {row['top1']:6.3f}  {row['instructions_right']:>18} {row['index_hand']:10.2f} "
              f"{row['fingers_named_all']:29.2f}   {' '.join(f'{v:.2f}' for v in per)}")
        with RESULTS.open("a", encoding="utf-8") as f:
            f.write(json.dumps(dict(name=f"FINAL live: {name}", note="E15", metrics=row)) + "\n")
    for name, m in results.items():
        print(f"\n{name}: asked -> picked")
        for run in sorted({t[0] for t in m["takes"]}):
            print("  ", run, ", ".join(f"{a}->{b}" for r, a, b in m["takes"] if r == run))
