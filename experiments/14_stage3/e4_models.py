"""E4: other inputs and models for stage 3, on the linear scale AS RECORDED (T2, no re-timing of any answers).
Settings are chosen on the main and day2 test folds only; the day3 fold is printed for the final check.
"wave" adds what happened WHEN inside the window (8 slices per axis, and the running sum)."""
import sys
from concurrent.futures import ProcessPoolExecutor

from common import HERE  # noqa: F401
from lib import report, run_session, scores

CHOOSE = ("main", "day2")
MODELS = [("base", m) for m in ("hgb", "hgb-slow", "et", "ridge", "svr", "mlp")] + \
         [("wave", m) for m in ("hgb", "hgb-slow", "et", "ridge", "svr", "mlp")] + \
         [("waveonly", "et"), ("wave", "et+svr"), ("wave", "et+mlp"), ("wave", "hgb-slow+svr")]


def job(args):
    feats, model, test = args
    return feats, model, test, run_session(test, target="T2", feats=feats, model=model)


if __name__ == "__main__":
    configs = [tuple(a.split(":")) for a in sys.argv[1:]] or MODELS
    got: dict = {}
    with ProcessPoolExecutor(6) as pool:
        for feats, model, test, out in pool.map(job, [(f, m, t) for f, m in configs for t in CHOOSE]):
            got.setdefault((feats, model), {})[test] = out
    ranked = sorted(got.items(), key=lambda kv: scores(kv[1])["nmse"])
    for (feats, model), parts in ranked:
        report(f"E4 choose {feats:9s} {model}", parts)
