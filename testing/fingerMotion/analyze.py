#!/usr/bin/env python
"""Analysis tools for recorded finger-motion data.

  python analyze.py spectra  [--subject jay] [--tags main,test]    where is the energy? -> filter bands, sample rate
  python analyze.py detect   [--sweep] [--plot 3]                  event detector, scored against the recorded cues
  python analyze.py anchor                                         show the camera rest-baseline fix per recording
  python analyze.py baseline [--cv recording|tag|subject] [--labels nominal|cam] [--prior]
                                                                   3-stage baseline models, cross-validated
Figures go to figs/, a copy of each run's printed output to logs/ (both gitignored).
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import dsp
import quality
from dataio import DATA, SETTLE_S, Recording, load_all
from features import build_dataset
from labels import FINGERS

FIGS = Path(__file__).parent / "figs"
LOGS = Path(__file__).parent / "logs"
VALID_ODR = (13, 26, 52, 104, 208, 416, 833, 1660, 3330, 6660)


def select(args) -> list[Recording]:
    recs = load_all(DATA, args.subject.split(",") if args.subject else None, args.tags.split(",") if args.tags else None)
    if not recs:
        raise SystemExit("no recordings found (check --subject / --tags, or record some first)")
    bad = []
    if not getattr(args, "include_unusable", False):
        recs, bad = quality.usable(recs)
        if not recs:
            raise SystemExit("every selected recording is rated unusable (python quality.py says why)")
    counts = Counter(f"{r.subject}/{r.tag}" for r in recs)
    print(f"{len(recs)} recordings: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    if bad:
        left = Counter(f"{r.tag} {r.kind}" for r, _ in bad)
        print(f"left out {len(bad)} unusable takes (" + ", ".join(f"{k}: {v}" for k, v in sorted(left.items()))
              + ") - reasons: python quality.py; keep them: --include-unusable")
    return recs


# ============================================================================= spectra
def cmd_spectra(args):
    recs = select(args)
    kinds = set(args.kinds.split(","))
    recs = [r for r in recs if r.kind in kinds]
    if not recs:
        raise SystemExit(f"no recordings of kind {sorted(kinds)} (kinds: finger, finger+hand, hand, gesture, rest)")
    print(f"spectra of kinds {sorted(kinds)}: {len(recs)} recordings")
    by_rate = defaultdict(list)
    for r in recs:  # group by the MEASURED rate (the requested one can differ a lot if the stream was throttled)
        by_rate[int(round(r.fs / 25.0) * 25)].append(r)
    if len(by_rate) > 1:
        print(f"note: recordings span measured sample rates of about {sorted(by_rate)} Hz - analysed separately")
    for rate, rs in sorted(by_rate.items()):
        spectra_for_rate(rate, rs)


def spectra_for_rate(rate: int, recs: list[Recording]):
    fs = float(np.mean([r.fs for r in recs]))
    grid = np.linspace(0.5, 0.49 * fs, 160)
    S = {s: {"move": [], "rest": [], "rec": []} for s in ("acc", "gyr")}
    for r in recs:
        mv, st = r.phase == "MOVE", r.rest_mask
        if mv.sum() < 2 * fs or st.sum() < 1.5 * fs or r.kind == "rest":
            continue
        nper = int(min(2 * r.fs, mv.sum() // 2, st.sum() // 2))
        for name, x in (("acc", r.acc), ("gyr", r.gyr)):
            f, pm = dsp.psd(x[mv], r.fs, nper)
            _, pr = dsp.psd(x[st], r.fs, nper)
            S[name]["move"].append(np.interp(grid, f, pm))
            S[name]["rest"].append(np.interp(grid, f, pr))
        S["acc"]["rec"].append(r)
    n = len(S["acc"]["rec"])
    if n == 0:
        print(f"[{rate} Hz] no usable movement recordings")
        return
    print(f"\n===== {rate} Hz recordings ({n} movement takes, measured fs {fs:.1f} Hz, Nyquist {fs / 2:.0f} Hz) =====")

    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    for j, (name, unit) in enumerate((("acc", "g^2/Hz"), ("gyr", "(deg/s)^2/Hz"))):
        mv, rs = np.array(S[name]["move"]), np.array(S[name]["rest"])
        snr = 10 * np.log10(mv / rs)                    # per take, dB
        med_snr = np.median(snr, axis=0)
        excess = np.maximum(mv - rs, 0).mean(axis=0)    # mean excess power per frequency
        cum = np.cumsum(excess) / max(excess.sum(), 1e-30)
        f50, f90, f99 = (float(np.interp(q, cum, grid)) for q in (0.5, 0.9, 0.99))
        above10 = np.where(med_snr >= 10)[0]
        top = grid[np.argsort(excess)[::-1][:3]]
        print(f"\n{name}:  median SNR  " + "  ".join(
            f"{lo:g}-{hi:g}Hz: {np.median(med_snr[(grid >= lo) & (grid < hi)]):5.1f}dB"
            for lo, hi in _snr_bands(fs / 2) if ((grid >= lo) & (grid < hi)).any()))
        print(f"   excess (move-rest) power: 50% below {f50:.1f} Hz, 90% below {f90:.1f} Hz, 99% below {f99:.1f} Hz; "
              f"strongest near {', '.join(f'{x:.1f}' for x in sorted(top))} Hz")
        print(f"   SNR >= 10 dB up to {grid[above10[-1]] if len(above10) else 0:.1f} Hz")
        if f99 > 0.8 * fs / 2:
            print(f"   !! energy extends to the Nyquist limit ({fs / 2:.0f} Hz): the sample rate is the bottleneck - record faster")
        else:
            need = 2.5 * f99
            print(f"   -> content ends near {f99:.0f} Hz; ODR >= {need:.0f} Hz is enough (next valid setting: "
                  f"{next((o for o in VALID_ODR if o >= need), VALID_ODR[-1])} Hz)")

        a = ax[0, j]
        a.semilogy(grid, np.median(rs, axis=0), color="gray", label="still (median of takes)")
        a.semilogy(grid, np.median(mv, axis=0), color="tab:red", label="movement (median of takes)")
        a.set_title(f"{name} PSD, summed over axes [{unit}]")
        a.set_xlabel("Hz")
        a.grid(alpha=0.3)
        a.legend()

        a = ax[1, j]
        per_finger = defaultdict(list)
        for r, s in zip(S["acc"]["rec"], snr):
            if len(r.fingers) == 1:
                per_finger[next(iter(r.fingers))].append(s)
            elif len(r.fingers) == 5:
                per_finger["all"].append(s)
        for fn, ss in per_finger.items():
            a.plot(grid, np.median(ss, axis=0), label=f"{fn} ({len(ss)})")
        a.axhline(10, color="k", ls=":", lw=0.8)
        a.set_title(f"{name}: movement / still, median SNR by finger [dB]")
        a.set_xlabel("Hz")
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.tight_layout()
    FIGS.mkdir(exist_ok=True)
    out = FIGS / f"spectra_{rate}Hz_{'-'.join(sorted({r.kind for r in recs}))}.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"\nfigure: {out}")


def _snr_bands(nyq: float):
    edges = [0.5, 2, 5, 10, 20, 40, 80, 160, 320, 640]
    return [(lo, min(hi, nyq)) for lo, hi in zip(edges[:-1], edges[1:]) if lo < nyq]


# ============================================================================= detect
def cmd_detect(args):
    recs = select(args)
    cfg = dsp.DetCfg(acc_band=_pair(args.acc_band), gyr_band=_pair(args.gyr_band), hi=args.hi, lo=args.lo)
    if args.sweep:
        _search(recs, args)
        return
    print(f"\ndetector: acc band {cfg.acc_band} Hz, gyro band {cfg.gyr_band} Hz, start >{cfg.hi:g}x / stop <{cfg.lo:g}x still energy")
    print(f"{'recording':58s} {'recall':>6} {'falseAlarm':>10} {'onset':>8} {'events':>6}")
    rows = []
    for i, r in enumerate(recs):
        fused, on = dsp.run_detector(r, cfg)
        s = dsp.score_detection(r, on)
        rows.append(s)
        print(f"{r.name[:58]:58s} {s['recall']:6.2f} {s['false_alarm']:10.3f} {s['onset_s'] * 1000:+7.0f}ms {s['events']:6d}")
        if i < args.plot:
            _plot_detection(r, fused, on, cfg)
    print("\nsummary by group of takes:")
    print(dsp.SUMMARY_HEADER)
    print(dsp.summary_row("these settings", dsp.summarize(recs, rows)))
    truths = Counter(s["truth"] for r, s in zip(recs, rows) if r.kind not in ("hand", "gesture"))
    print(f"ground truth: {dict(truths)} (cam = camera-observed finger motion, cue = metronome period)\n"
          "recall = share of truly-moving time flagged; false alarm = share of time >0.3 s away from "
          "any true motion that is flagged; false/min = detections starting in such time; onset = first detection minus "
          "first true motion. Hand-only and gesture takes get no recall/false alarm, only how much of them is flagged.")


def _search(recs: list[Recording], args):
    """Search on some sessions, score on a session the search never saw; then one final search on everything."""
    def run(train, label):
        return dsp.search(train, args.fa_limit, args.trials, args.sampler, args.seed,
                          progress=lambda k, v: print(f"  {label}: trial {k}/{args.trials}, best objective {v:.3f}",
                                                      flush=True), fpm_limit=args.fpm_limit)[0]

    print(f"\nsettings search: {args.sampler}, {args.trials} trials each, highest finger recall with false alarm "
          f"<= {args.fa_limit:.0%} and false triggers <= {args.fpm_limit:g}/min")
    tags = sorted({(r.subject, r.tag) for r in recs})
    default = dsp.DetCfg()
    if len(tags) > 1:
        for held in tags:
            train = [r for r in recs if (r.subject, r.tag) != held]
            test = [r for r in recs if (r.subject, r.tag) == held]
            if not any(r.kind == "finger" for r in train) or not any(r.kind == "finger" for r in test):
                continue
            best = run(train, f"holding out {held[1]}")
            print(f"\n== tested on {held[0]}/{held[1]}, searched on the other session(s)\n  {dsp.describe(best)}")
            print(dsp.SUMMARY_HEADER)
            print(dsp.summary_row("searched: on its search data", dsp.evaluate(train, best)))
            print(dsp.summary_row("searched: on the HELD-OUT session", dsp.evaluate(test, best)))
            print(dsp.summary_row("current default, held-out", dsp.evaluate(test, default)) + "\n")
    else:
        print("only one session: the scores below are on the data that was searched, so they are optimistic")
    best = run(recs, "all selected takes")
    print(f"\n== final settings, searched on all the selected takes (no held-out score for exactly these)\n"
          f"  {dsp.describe(best)}")
    print(dsp.SUMMARY_HEADER)
    print(dsp.summary_row("searched", dsp.evaluate(recs, best)))
    print(dsp.summary_row("current default", dsp.evaluate(recs, default)))


def _pair(text: str) -> tuple[float, float]:
    lo, hi = text.split(",")
    return float(lo), float(hi)


def _plot_detection(r: Recording, fused, on, cfg):
    fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    ax[0].semilogy(r.rel, fused, label="energy / still baseline")
    ax[0].axhline(cfg.hi, color="r", ls="--", label=f"start {cfg.hi:g}x")
    ax[0].axhline(cfg.lo, color="orange", ls=":", label=f"stop {cfg.lo:g}x")
    ax[0].fill_between(r.rel, 0, 1, where=on, transform=ax[0].get_xaxis_transform(), color="g", alpha=0.25, label="detected")
    if r.has_cam and r.kind in ("finger", "finger+hand"):
        ax[0].fill_between(r.rel, 0, 1, where=r.cam_moving().any(axis=1), transform=ax[0].get_xaxis_transform(),
                           color="k", alpha=0.10, label="camera sees motion (truth)")
    else:
        ax[0].axvspan(0, r.move_dur, color="k", alpha=0.06, label="movement period (cues)")
    ax[0].legend(fontsize=8, loc="upper right")
    ax[0].set_title(r.name)
    for j, f in enumerate(FINGERS):
        if r.nominal[:, j].std() > 0:
            ax[1].plot(r.rel, r.nominal[:, j], label=f"{f} nominal")
            if r.has_cam:
                ax[1].plot(r.rel, r.cam_positions()[:, j], "--", label=f"{f} camera (anchored)")
    ax[1].legend(fontsize=8)
    ax[1].set_xlabel("time since movement start (s)")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    FIGS.mkdir(exist_ok=True)
    out = FIGS / f"detect_{r.name[:60]}.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"   plot: {out}")


# ============================================================================= anchor
def cmd_anchor(args):
    recs = [r for r in select(args) if r.has_cam]
    if not recs:
        raise SystemExit("no recordings with camera data")
    print(f"\n{'recording':48s} " + "  ".join(f"{f[:5]:>11}" for f in FINGERS) + "     (camera reading during the initial still period: raw -> anchored; ideal 0.50)")
    spread_raw, spread_anc = [], []
    for r in recs:
        raw, anc = r.cam_positions(False), r.cam_positions(True)
        m = r.rest_mask
        a, b = raw[m].mean(axis=0), anc[m].mean(axis=0)
        spread_raw.append(a)
        spread_anc.append(b)
        print(f"{r.name[:48]:48s} " + "  ".join(f"{x:4.2f}->{y:4.2f}   " for x, y in zip(a, b)))
    print(f"\nmean |reading - 0.5| over recordings:  raw {np.abs(np.array(spread_raw) - 0.5).mean():.3f}   anchored {np.abs(np.array(spread_anc) - 0.5).mean():.3f}")


# ============================================================================= baseline models
def _make_clf():
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(max_iter=80, max_depth=4, learning_rate=0.1, random_state=0)


def _make_reg():
    from sklearn.ensemble import HistGradientBoostingRegressor

    return HistGradientBoostingRegressor(max_iter=80, max_depth=4, learning_rate=0.1, random_state=0)


def cmd_baseline(args):
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, mean_absolute_error
    from sklearn.model_selection import GroupKFold

    warnings.filterwarnings("ignore")
    recs = select(args)
    ds = build_dataset(recs, args.win, args.hop, args.labels, args.lag, rich=args.rich)
    groups = {"recording": ds.rec, "tag": ds.tag, "subject": ds.subject}[args.cv]
    n_groups = len(np.unique(groups))
    if n_groups < 2:
        raise SystemExit(f"--cv {args.cv} needs at least 2 groups, found {n_groups} "
                         f"(record another session with a different --tag, or use --cv recording)")
    splitter = GroupKFold(n_splits=min(5, n_groups))
    n = len(ds.X)
    print(f"\n{n} windows ({args.win}s, hop {args.hop}s), {ds.X.shape[1]} features, labels={args.labels}, "
          f"cv={args.cv} ({n_groups} groups){', with previous-position prior' if args.prior else ''}")
    print(f"window classes: still {np.sum(ds.y1 == 0)}, finger {np.sum(ds.y1 == 1)}, other {np.sum(ds.y1 == 2)}; "
          f"windows with each finger moving: " + ", ".join(f"{f} {int(ds.A[:, j].sum())}" for j, f in enumerate(FINGERS)))

    X3 = np.hstack([ds.X, ds.P0]) if args.prior else ds.X
    p1 = np.zeros(n, int)
    p2 = np.zeros((n, 5), int)
    p3 = np.zeros((n, 5))
    for tr, te in splitter.split(ds.X, groups=groups):
        if len(np.unique(ds.y1[tr])) > 1:                         # stage 1
            p1[te] = _make_clf().fit(ds.X[tr], ds.y1[tr]).predict(ds.X[te])
        fin = tr[ds.y1[tr] == 1]
        for j in range(5):
            if len(np.unique(ds.A[fin, j])) > 1:                  # stage 2 (trained on finger windows only)
                p2[te, j] = _make_clf().fit(ds.X[fin], ds.A[fin, j]).predict(ds.X[te])
            act = tr[ds.A[tr, j] == 1]
            if len(act) > 10:                                     # stage 3 (trained on windows where that finger moves)
                p3[te, j] = _make_reg().fit(X3[act], ds.D[act, j]).predict(X3[te])

    print("\n--- stage 1: still / finger / other  (out-of-fold) ---")
    print(f"balanced accuracy {balanced_accuracy_score(ds.y1, p1):.3f}   accuracy {np.mean(p1 == ds.y1):.3f}")
    print("confusion (rows = truth, cols = predicted; classes still, finger, other):")
    print(confusion_matrix(ds.y1, p1, labels=[0, 1, 2]))

    print("\n--- stage 2: which finger moves ---")
    fm = ds.y1 == 1
    print(f"{'finger':8s} {'F1 (true finger windows)':>26} {'F1 (end-to-end cascade)':>26}")
    for j, f in enumerate(FINGERS):
        gated = p2[:, j] * (p1 == 1)
        print(f"{f:8s} {f1_score(ds.A[fm, j], p2[fm, j], zero_division=0):26.3f} {f1_score(ds.A[:, j], gated, zero_division=0):26.3f}")
    print(f"exact set of fingers correct (true finger windows): {np.mean((p2[fm] == ds.A[fm]).all(axis=1)):.3f}")

    print("\n--- stage 3: signed position change over the window, windows where the finger moves ---")
    print(f"{'finger':8s} {'MAE model':>10} {'MAE predict-0':>14} {'corr':>6} {'direction acc':>14}")
    for j, f in enumerate(FINGERS):
        m = ds.A[:, j] == 1
        if m.sum() < 10:
            continue
        big = m & (np.abs(ds.D[:, j]) > 0.08)
        corr = np.corrcoef(p3[m, j], ds.D[m, j])[0, 1] if p3[m, j].std() > 0 else float("nan")
        dir_acc = np.mean(np.sign(p3[big, j]) == np.sign(ds.D[big, j])) if big.sum() else float("nan")
        print(f"{f:8s} {mean_absolute_error(ds.D[m, j], p3[m, j]):10.3f} {np.abs(ds.D[m, j]).mean():14.3f} {corr:6.2f} {dir_acc:14.2f}")
    print("\nCaveat: out-of-fold scores on a handful of takes from one session/subject are optimistic and noisy; "
          "use --cv tag / --cv subject once there are multiple sessions/subjects. Labels come from the "
          f"{'metronome (nominal)' if args.labels == 'nominal' else 'camera'} trajectory, not true finger positions.")


# ============================================================================= main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="recordings folder (default: data/ here; ../../shared/jayzs/data = one person's shared "
                                   "copies, ../../shared = everyone's)")
    ap.add_argument("--subject", help="comma list (default: all)")
    ap.add_argument("--tags", help="comma list (default: all)")
    ap.add_argument("--include-unusable", action="store_true",
                    help="also use takes that quality.py rates unusable (left out by default)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("spectra")
    sp.add_argument("--kinds", default="finger", help="comma list of: finger, finger+hand, hand, gesture (default: finger only)")
    sp.set_defaults(fn=cmd_spectra)
    sub.add_parser("anchor").set_defaults(fn=cmd_anchor)

    d = sub.add_parser("detect")
    d.add_argument("--acc-band", default="2,20")
    d.add_argument("--gyr-band", default="2,20")
    d.add_argument("--hi", type=float, default=8.0)
    d.add_argument("--lo", type=float, default=3.0)
    d.add_argument("--sweep", action="store_true", help="search all detector settings (Bayesian optimisation)")
    d.add_argument("--fa-limit", type=float, default=0.05, help="sweep: highest acceptable false-alarm share")
    d.add_argument("--fpm-limit", type=float, default=dsp.FPM_LIMIT, help="sweep: most false triggers per minute")
    d.add_argument("--trials", type=int, default=150, help="sweep: settings tried per search")
    d.add_argument("--sampler", choices=["tpe", "random"], default="tpe", help="sweep: Bayesian (tpe) or random")
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--plot", type=int, default=0, help="save plots for the first N recordings")
    d.set_defaults(fn=cmd_detect)

    b = sub.add_parser("baseline")
    b.add_argument("--cv", choices=["recording", "tag", "subject"], default="recording")
    b.add_argument("--labels", choices=["nominal", "cam"], default="cam",
                   help="cam: label which fingers moved / by how much from the (anchored) camera where available, "
                        "else the metronome trajectory")
    b.add_argument("--prior", action="store_true", help="give stage 3 the true previous position as an input")
    b.add_argument("--rich", action=argparse.BooleanOptionalAction, default=True,
                   help="signed/orientation features (mean, net change, std, axis correlations) on top of band powers "
                        "(default on; --no-rich for band powers only)")
    b.add_argument("--win", type=float, default=0.5)
    b.add_argument("--hop", type=float, default=0.1)
    b.add_argument("--lag", type=float, default=0.15, help="reaction lag applied to nominal labels (s)")
    b.set_defaults(fn=cmd_baseline)
    args = ap.parse_args()
    if args.data:
        global DATA
        DATA = Path(args.data)
    LOGS.mkdir(exist_ok=True)      # keep a copy of everything printed, so results aren't lost with the terminal
    log = LOGS / f"{time.strftime('%Y%m%d-%H%M%S')}_{args.cmd}.txt"
    with log.open("w", encoding="utf-8") as f:
        f.write("analyze.py " + " ".join(sys.argv[1:]) + "\n")
        sys.stdout = _Tee(sys.__stdout__, f)
        try:
            args.fn(args)
        finally:
            sys.stdout = sys.__stdout__
    print(f"(copy saved to {log})")


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for s in self.streams:
            s.write(text)
        return len(text)

    def flush(self):
        for s in self.streams:
            s.flush()


if __name__ == "__main__":
    main()
