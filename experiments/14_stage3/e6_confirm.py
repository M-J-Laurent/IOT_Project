"""E6: checks of the network chosen on main + day2 (20 epochs, rotated copies; fixed before running this).
  confirm  day3, not used to choose anything, next to the current kind of model (gradient boosting, 88 features)
  shuffle  sanity: train on answers shuffled between windows; must end up no better than about 1
  oracle   how much of the score is only direction? a cheat that knows the TRUE direction and says the average size
Run with the PyTorch environment.
"""
from __future__ import annotations

import numpy as np

import e5_cnn
from common import HERE, SESSIONS
from lib import load, report, run_session

CHOSEN = dict(epochs=20, width=32, augment=True)

if __name__ == "__main__":
    report("E6 confirm day3: current kind (boosting, 88)", {"day3": run_session("day3", target="T2")})
    cnn = e5_cnn.train_predict("day3", "T2", **CHOSEN)
    np.save(HERE / "cache" / "pred_chosen_day3.npy", cnn["pred"])
    report("E6 confirm day3: network", {"day3": cnn})

    parts = {}
    for test in SESSIONS:
        te = load(test)
        train = [load(t) for t in SESSIONS if t != test]
        size = np.array([np.mean(np.abs(np.concatenate([d["T2"][d["M"][:, j], j] for d in train]))) for j in range(5)])
        parts[test] = dict(pred=np.sign(te["T2"]) * size, y=te["T2"], M=te["M"])
    report("E6 cheat: true direction, average size", parts)

    real = e5_cnn.load
    rng = np.random.default_rng(0)
    cache = {t: dict(real(t)) for t in SESSIONS}
    for t in SESSIONS:
        d = cache[t]
        for j in range(5):                        # same sizes and same movement windows, answers handed out at random
            i = np.flatnonzero(d["M"][:, j])
            col = d["T2"][:, j].copy()
            col[i] = col[rng.permutation(i)]
            d["T2"] = d["T2"].copy()
            d["T2"][:, j] = col
    parts = {}
    for test in ("main", "day2"):
        e5_cnn.load = lambda t, _test=test: real(t) if t == _test else cache[t]       # test answers stay true
        parts[test] = e5_cnn.train_predict(test, "T2", seeds=1, **CHOSEN)
    e5_cnn.load = real
    report("E6 sanity: network trained on shuffled answers", parts)
