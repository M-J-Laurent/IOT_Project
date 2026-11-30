#!/usr/bin/env python
"""Experiment 02: where does the compute go, and which renderer should the live view use?

Runs the real app (`glovesense.py bench`) on a replayed recording with the trained finger model, once per renderer,
and times the model calls on their own. Needs a trained model (app/models or shared/<owner>/models) and recordings.

    app/.venv/Scripts/python experiments/02_pipeline_and_renderer/run.py [--seconds 20] [--csv recording.csv[.gz]]
(a window opens for each run - leave it visible and don't cover it, or the GPU may skip frames)
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "app"))


def default_recording() -> Path:
    for data in (ROOT / "testing" / "fingerMotion" / "data", *sorted((ROOT / "shared").glob("*/data"))):
        found = sorted(p for p in data.glob("*/main/*_index_p50-0-50_x10_slow_*.csv*") if ".cam." not in p.name)
        if found:
            return found[0]
    raise SystemExit("no recording found - pass --csv")


def model_costs() -> dict:
    import glove  # noqa: F401
    from finger_live import FingerPredictor
    from threadpoolctl import threadpool_limits

    p = FingerPredictor(432.0)
    rng = np.random.default_rng(0)
    seg = rng.normal(0, 0.01, (p.window_samples, 6)) + [0, 0, 1, 0, 0, 0]
    p.base_sig = np.median(seg, 0)
    p.base_feat = p._features(seg)
    x = (p._features(seg) - p.base_feat)[None, :]

    def med(fn, n=30):
        t = []
        for _ in range(n):
            a = time.perf_counter()
            fn()
            t.append((time.perf_counter() - a) * 1000)
        return float(np.median(t))

    def all_models():
        p.m["clf1"].predict(x)
        for j in range(5):
            p.m["clf2"][j].predict(x)
            p.m["reg3"][j].predict(x)

    out = dict(features_ms=med(lambda: p._features(seg)), models_default_threads_ms=med(all_models))
    with threadpool_limits(limits=1):
        out["models_one_thread_ms"] = med(all_models)
    return out


def bench(renderer: str, csv: Path, seconds: float) -> dict:
    rep = Path(tempfile.mkdtemp()) / "r.json"
    cmd = [sys.executable, str(ROOT / "app" / "glovesense.py"), "--port", f"replay:{csv}", "bench", "--renderer", renderer,
           "--fingers", "trained", "-s", str(seconds), "--report", str(rep)]
    subprocess.run(cmd, check=True, cwd=ROOT / "app")
    return json.loads(rep.read_text())


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--csv")
    a = ap.parse_args()
    csv = Path(a.csv).resolve() if a.csv else default_recording()
    costs = model_costs()
    runs = {r: bench(r, csv, a.seconds) for r in ("gl", "mpl")}

    def row(label, fn):
        return f"| {label} | " + " | ".join(fn(runs[r]) for r in runs) + " |"

    L = ["# Experiment 02: pipeline compute budget and renderer", "",
         f"_{time.strftime('%Y-%m-%d')}; {platform.system()} {platform.machine()}; replay of `{csv.name}` with the trained "
         f"finger model, {a.seconds:.0f} s per renderer. Same pipeline (app/pipeline.py), only the renderer differs._", "",
         "## Cost of one finger-model update", "", "| step | ms (median) |", "|---|---|",
         f"| features for one 0.5 s window | {costs['features_ms']:.2f} |",
         f"| 11 tree models, scikit-learn default threading | {costs['models_default_threads_ms']:.1f} |",
         f"| 11 tree models, 1 OpenMP thread (used by the app) | {costs['models_one_thread_ms']:.1f} |", "",
         "## Renderer comparison (whole app)", "", "| measure | OpenGL (gl) | matplotlib (mpl) |", "|---|---|---|",
         row("frames per second", lambda r: f"{r['render_fps']:.1f}"),
         row("sensor sample -> frame drawn, median ms", lambda r: f"{r['sample_to_frame_median_ms']:.1f}"),
         row("sensor sample -> frame drawn, 95th pct ms", lambda r: f"{r['sample_to_frame_p95_ms']:.1f}"),
         row("samples received per second", lambda r: f"{r['pipeline']['rate_hz']:.0f}"),
         row("samples lost", lambda r: str(r["pipeline"]["lost"])),
         row("hand tracker lag, 95th pct ms", lambda r: f"{r['pipeline']['hand_lag']['p95']:.2f}"),
         row("model run time in the app, median ms", lambda r: f"{r['pipeline']['infer']['median']:.1f}"),
         row("time between model runs, median / 95th pct ms (target 100)",
             lambda r: f"{r['pipeline']['infer_interval']['median']:.0f} / {r['pipeline']['infer_interval']['p95']:.0f}"),
         row("model updates skipped", lambda r: str(r["pipeline"]["skipped_hops"])),
         row("longest gap in the serial reader loop, ms", lambda r: f"{r['pipeline']['read_gap']['max']:.0f}"), "",
         "Latency here ends when the frame is submitted to be drawn; screen refresh adds on average ~8 ms (60 Hz). The GPU "
         "may still be working when the OpenGL timestamp is taken, so a 240 fps slow-motion video is the way to verify it.", ""]
    out = Path(__file__).with_name("results.md")
    out.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
