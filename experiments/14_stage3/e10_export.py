"""E10: variant C (chosen on main + day2): how far does it actually move the fingers, and export for the app.
Saves weights as plain arrays so the app runs them with numpy (app/curl_net.py):
  <out>/curl_without_day3.npz   for checking the app's implementation on a session it did not learn from
  app/models/curl_jay.npz       trained on everything, for the app's optional "position" mode
PyTorch environment.   python e10_export.py <scratch folder>"""
import sys
from pathlib import Path

import numpy as np

from common import HERE, SESSIONS
from e8_direct import smooth, with_position
from e9_all_fingers import QUIET_TRAIN, quiet, train_predict, variant


def export(nets, path: Path):
    arrays = {f"s{k}.{name}": v.cpu().numpy() for k, net in enumerate(nets) for name, v in net.state_dict().items()
              if not name.endswith("num_batches_tracked")}
    np.savez_compressed(path, seeds=len(nets), scale=np.r_[np.full(3, 8.0), np.full(3, 0.05)], points=216, **arrays)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    data = {t: with_position(t) for t in SESSIONS}
    for test in (*SESSIONS, None):
        train = [variant("C", data[t]) for t in SESSIONS if t != test]
        train += [quiet(t) for t in QUIET_TRAIN if t != test]
        nets: list = []
        te = data[test or "day3"]
        pred = train_predict(train, [te], keep=nets)[0]
        if test:
            p, want = smooth(np.clip(pred, -1.0, 0.5), te["take"]), te["M"]
            size = [p[want[:, j], j].std() / te["P"][want[:, j], j].std() for j in range(5)]
            corr = [np.corrcoef(p[want[:, j], j], te["P"][want[:, j], j])[0, 1] for j in range(5)]
            print(f"{test}: moving finger, shown movement size / camera's = {np.mean(size):.2f}  correlation "
                  f"{np.mean(corr):.2f}  per finger size {[round(float(v), 2) for v in size]} corr "
                  f"{[round(float(v), 2) for v in corr]}", flush=True)
        if test == "day3":
            export(nets, out / "curl_without_day3.npz")
            np.save(out / "torch_pred_day3.npy", pred)
        if test is None:
            export(nets, HERE.parents[1] / "app" / "models" / "curl_jay.npz")
            print("saved app/models/curl_jay.npz (trained on main, day2, day3 + still / hand-only takes)")
