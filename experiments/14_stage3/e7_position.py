"""E7: what the 3D hand would show. The app's integrate mode adds up stage 3's changes (for the fingers stage 2 picks)
and eases back to rest when nothing moves. How close is that position to the camera's, over whole takes?

Positions are on the linear scale: 0 = rest, -1 = fully curled. Compared for the fingers each take was meant to move.
  rest       never move the finger (the baseline any method has to beat)
  preset     the app's default now: a picked finger bends by a fixed amount (0.15 on the 0..1 scale = 70% curl)
  boosting   integrate mode with stage 3's current kind of model
  network    integrate mode with the E5 network
Two gates: "app" = the fingers stage 2 really picks (model trained without that session); "true" = the fingers that
really move, which shows stage 3's own share of the error.

    python experiments/14_stage3/e7_position.py <folder with without_<session>.joblib>        (app venv)
Needs the network predictions saved by e5_cnn.py and e6_confirm.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

from common import FINGERS, HERE, SESSIONS, calib_for, camera_angles, finger_takes
from lib import load, run_session

sys.path.insert(0, str(HERE.parents[1] / "app"))
from finger_live import FingerPredictor  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

LOW, HIGH = -1.0, 0.5            # clip: a finger can't curl past full, or straighten much past rest on this scale
PRESET = -0.7


def gate_and_truth(tag: str, models: Path):
    """Per take, for the cached (>= 3 s) windows: stage 2's fingers, stage 1's answer, true position at window end."""
    cache = HERE / "cache" / f"gate_{tag}.npz"
    if cache.exists():
        return dict(np.load(cache))
    act_all, p1_all, pos_all, want_all = [], [], [], []
    base_pred = None
    for r in finger_takes(tag):
        pred = base_pred = base_pred or FingerPredictor(r.fs, path=models / f"without_{tag}.joblib")
        pred.reset()
        L, hop = int(round(0.5 * r.fs)), max(1, int(round(0.1 * r.fs)))
        sig = np.hstack([r.acc, r.gyr])
        starts = np.arange(0, len(sig) - L + 1, hop)
        act, p1 = np.zeros((len(starts), 5), bool), np.zeros(len(starts), int)
        for k, s in enumerate(starts):
            with threadpool_limits(limits=1):
                pred.predict(sig[s:s + L], dt=hop / r.fs)
            act[k], p1[k] = pred.active, pred.p1
        ct, ang = camera_angles(r)
        cal = calib_for(r)
        span = np.array([cal[f]["curl"] - cal[f]["rest"] for f in FINGERS])
        rest = (ct > -2.0) & (ct < -0.3)
        straight = -(median_filter(ang, size=(5, 1), mode="nearest") - np.median(ang[rest], axis=0)) / span
        pos = np.stack([np.interp(r.rel[starts + L - 1], ct, straight[:, j]) for j in range(5)], axis=1)
        late = r.t[starts] - r.t[0] >= 3.0
        act_all.append(act[late])
        p1_all.append(p1[late])
        pos_all.append(pos[late])
        want_all.append(np.tile([f in r.fingers for f in FINGERS], (late.sum(), 1)))
    out = dict(act=np.concatenate(act_all), p1=np.concatenate(p1_all), pos=np.concatenate(pos_all),
               want=np.concatenate(want_all))
    np.savez_compressed(cache, **out)
    return out


def integrate(change, gate, moving, take, rest_tau, dt=0.1, win=0.5):
    out, pos, last = np.zeros_like(change), np.zeros(5), None
    for k in range(len(change)):
        if take[k] != last:
            pos, last = np.zeros(5), take[k]
        pos = pos + np.where(gate[k], change[k] * dt / win, 0.0)
        if not moving[k]:
            pos = pos * np.exp(-dt / rest_tau)
        pos = np.clip(pos, LOW, HIGH)
        out[k] = pos
    return out


def preset(gate, take, dt=0.1):
    out, pos, last = np.zeros(gate.shape), np.zeros(5), None
    for k in range(len(gate)):
        if take[k] != last:
            pos, last = np.zeros(5), take[k]
        pos = pos + (np.where(gate[k], PRESET, 0.0) - pos) * (1 - np.exp(-dt / 0.15))
        out[k] = pos
    return out


def main(models: Path):
    import inspect
    rest_tau = inspect.signature(FingerPredictor.__init__).parameters["rest_tau_s"].default
    rows: dict = {}
    for tag in SESSIONS:
        d, g = load(tag), gate_and_truth(tag, models)
        assert len(d["take"]) == len(g["p1"])
        boost = run_session(tag, target="T2")["pred"]
        name = "pred_chosen_day3.npy" if tag == "day3" else f"pred_cnn_20_epochs_rotated_copies_{tag}.npy"
        net = np.load(HERE / "cache" / name)
        gates = {"app": (g["act"], g["p1"] != 0), "true": (d["M"], d["M"].any(axis=1))}
        for gname, (gate, moving) in gates.items():
            shown = {"rest": np.zeros_like(boost), "preset": preset(gate, d["take"]),
                     "boosting": integrate(boost, gate, moving, d["take"], rest_tau),
                     "network": integrate(net, gate, moving, d["take"], rest_tau)}
            for method, p in shown.items():
                rows.setdefault((gname, method), {})[tag] = (p, g["pos"], g["want"])
    lines = [f"rest_tau_s = {rest_tau}", f"{'gate':6s} {'method':9s} | error (share of full curl, mean abs): main day2 day3 "
             "| NMSE of position: main day2 day3 | correlation: main day2 day3"]
    for (gname, method), per in rows.items():
        mae, nmse, corr = [], [], []
        for tag in SESSIONS:
            p, y, want = per[tag]
            e, n, c = [], [], []
            for j in range(5):
                m = want[:, j]
                e.append(np.mean(np.abs(p[m, j] - y[m, j])))
                n.append(np.mean((p[m, j] - y[m, j]) ** 2) / np.var(y[m, j]))
                c.append(np.corrcoef(p[m, j], y[m, j])[0, 1] if p[m, j].std() > 1e-9 else 0.0)
            mae.append(np.mean(e))
            nmse.append(np.mean(n))
            corr.append(np.mean(c))
        lines.append(f"{gname:6s} {method:9s} | " + " ".join(f"{v:5.0%}" for v in mae) + " | "
                     + " ".join(f"{v:5.2f}" for v in nmse) + " | " + " ".join(f"{v:5.2f}" for v in corr))
    text = "\n".join(lines)
    print(text)
    (HERE / "e7_position.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
