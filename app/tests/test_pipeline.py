#!/usr/bin/env python
"""Self-checks for the merged data path. No board needed.
    python tests/test_pipeline.py            (uses testing/fingerMotion/data or shared/ if there are recordings)
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parent
sys.path.insert(0, str(APP))
import glove  # noqa: E402,F401  (puts the testing/ folders on the path)
from pipeline import Pipeline  # noqa: E402
from resample import Decimator  # noqa: E402

warnings.filterwarnings("ignore")
FAILED = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    if not ok:
        FAILED.append(name)


def test_decimator_chunking():
    rng = np.random.default_rng(0)
    x = np.column_stack([np.arange(3000), np.arange(3000) * 2315, rng.normal(0, 1, (3000, 6))])
    whole = Decimator(432, 4)(x)
    d, parts, i = Decimator(432, 4), [], 0
    while i < len(x):
        n = int(rng.integers(1, 9))
        parts.append(d(x[i:i + n]))
        i += n
    chunked = np.vstack([p for p in parts if len(p)])
    check("decimator: same output however the stream is chunked",
          whole.shape == chunked.shape and np.allclose(whole, chunked), f"{len(x)} -> {len(whole)} samples")


class _CountingSource:
    """Records what the finger worker hands over."""
    fs, window_samples = 432.0, 216

    def __init__(self, delay_s=0.0):
        self.fed, self.calls, self.delay_s = [], [], delay_s

    def feed(self, block):
        self.fed.append(block.copy())

    def infer(self, window, dt):
        self.calls.append((window[-self.window_samples:].copy(), dt))
        time.sleep(self.delay_s)


class _Tracker:
    """Records what the hand worker hands over."""
    def __init__(self):
        import threading
        self.seen, self.lock = [], threading.Lock()
        self.p, self.v = np.zeros(3), np.zeros(3)

    def update(self, s, t):
        self.seen.append(s[0])


def test_pipeline_delivery(slow_s: float):
    from device import open_device
    from glove import Glove

    g = Glove("fake", 416, 4, 1000)
    del open_device
    src, trk = _CountingSource(slow_s), _Tracker()
    p = Pipeline(g, trk, source=src)
    p.start()
    time.sleep(2.0)
    p.running = False
    for th in p.threads:
        th.join(timeout=2)
    st = p.stats()
    p.g.close()
    n_hand, n_fed = len(trk.seen), sum(len(b) for b in src.fed)
    label = f"(model taking {slow_s * 1000:.0f} ms)"
    check(f"pipeline: hand tracker gets every sample, in order {label}",
          n_hand >= 0.95 * p.n_samples and bool(np.all(np.diff(trk.seen) == 1)), f"{n_hand}/{p.n_samples}")
    # at the moment we stop, at most one model run's worth of samples may still be waiting in the queue
    waiting_ok = (slow_s + 0.15) * src.fs
    check(f"pipeline: finger path keeps up (nothing piles up) {label}", p.n_samples - n_fed <= waiting_ok,
          f"{n_fed}/{p.n_samples} processed at stop, at most {waiting_ok:.0f} may be waiting")
    dts = np.array([dt for _, dt in src.calls])
    covered = dts.sum() * src.fs
    check(f"pipeline: model calls account for the sample time that passed {label}", covered >= 0.8 * n_fed,
          f"{len(dts)} calls, median dt {np.median(dts) * 1000:.0f} ms, skipped hops {st['skipped_hops']}")
    check(f"pipeline: no worker errors {label}", not st["errors"], str(st["errors"]))


def test_live_matches_offline():
    """The live predictor (sample by sample, its own still baseline) must agree with the offline feature code that the
    model was trained and scored with (features.build_dataset)."""
    from dataio import load_all
    from features import build_dataset
    from finger_live import FingerPredictor, decide, latest_model, probabilities

    recs = []
    for data in (ROOT / "testing" / "fingerMotion" / "data", ROOT / "shared"):
        recs = [r for r in load_all(data) if r.rate_hz == 416 and r.kind == "finger"] if data.exists() else []
        if recs:
            break
    try:
        model_path = latest_model()
    except SystemExit:
        model_path = None
    if not recs or model_path is None:
        print("SKIP  live-vs-offline (needs 416 Hz recordings and a trained model)")
        return
    pred = FingerPredictor(432.0, path=model_path)
    m = pred.m
    agree1, agree2, n, worst = 0, 0, 0, 0.0
    for r in recs[::6]:
        ds = build_dataset([r], m["win"], m["hop"], "cam", 0.15, rich=m["rich"], shape=m.get("shape", False),
                           history=m.get("history", False))
        L, hop = int(round(m["win"] * r.fs)), max(1, int(round(m["hop"] * r.fs)))
        sig = np.hstack([r.acc, r.gyr])
        pred.reset()
        for k, start in enumerate(range(0, len(sig) - L + 1, hop)):
            was_learning = pred.base_feat is None
            pred.predict(sig[start:start + L], dt=hop / r.fs)
            if was_learning or r.t[start] < 3.0:
                continue
            x = ds.X[k:k + 1]
            off1, off2 = decide(m, x)      # same decision rule; what is tested is live vs offline FEATURES
            if n % 25 == 0:                # the fast one-row path must give exactly scikit-learn's probabilities
                x1 = x[:, :m.get("stage1_features") or x.shape[1]]
                xf = x[:, m.get("finger_features_from") or 0:]
                pairs = [(m["clf1"], x1)] + [(one, xf) for c in m["clf2"] if c is not None
                                             for one in (c if isinstance(c, list) else [c])]
                for c, xc in pairs:
                    worst = max(worst, float(np.abs(probabilities(c, xc) - c.predict_proba(xc)[0]).max()))
            agree1 += int(pred.p1 == off1)
            agree2 += int(np.array_equal(pred.active, off2))
            n += 1
    check("finger model: fast one-row probabilities equal scikit-learn's", worst < 1e-9, f"largest difference {worst:.1e}")
    check("finger model: live stage 1 matches the offline pipeline", n > 100 and agree1 / n >= 0.9,
          f"{agree1 / max(n, 1):.1%} of {n} windows ({model_path.name})")
    check("finger model: live 'which fingers' matches the offline pipeline", n > 100 and agree2 / n >= 0.85,
          f"{agree2 / max(n, 1):.1%}")


if __name__ == "__main__":
    test_decimator_chunking()
    test_pipeline_delivery(0.0)
    test_pipeline_delivery(0.25)  # a model slower than the hop: must skip, never delay the other paths
    test_live_matches_offline()
    print("\nALL PASSED" if not FAILED else f"\n{len(FAILED)} FAILED: {FAILED}")
    sys.exit(1 if FAILED else 0)
