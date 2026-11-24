#!/usr/bin/env python
"""Quick look at one recording:  python view.py data/jay/main/<file>.csv [--psd] [--save out.png]"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal

from labels import FINGERS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--psd", action="store_true", help="also plot REST vs MOVE power spectra")
    ap.add_argument("--save")
    a = ap.parse_args()

    df = pd.read_csv(a.csv)
    t = df["t_s"].to_numpy()
    fs = (len(t) - 1) / (t[-1] - t[0])

    fig, ax = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    ax[0].plot(t, df[["aX", "aY", "aZ"]].to_numpy() - df.loc[df.phase == "REST", ["aX", "aY", "aZ"]].median().to_numpy())
    ax[0].set_ylabel("accel - rest (g)")
    ax[1].plot(t, df[["gX", "gY", "gZ"]])
    ax[1].set_ylabel("gyro (deg/s)")
    for i, f in enumerate(FINGERS):
        if df[f].nunique() > 1:
            line, = ax[2].plot(t, df[f], label=f"{f} (nominal)")
            if f"cam_{f}" in df:
                ax[2].plot(t, df[f"cam_{f}"], "--", color=line.get_color(), label=f"{f} (camera)")
    ax[2].set_ylabel("position (0 curled, 1 open)")
    ax[2].set_xlabel("time (s)")
    ax[2].legend(loc="upper right")
    for x in t[df.cue > 0]:
        for k in ax:
            k.axvline(x, color="k", alpha=0.08)
    for k in ax:
        k.grid(alpha=0.3)
    fig.suptitle(f"{a.csv}   ({fs:.0f} Hz)")
    fig.tight_layout()
    if a.save:
        fig.savefig(a.save, dpi=130)

    if a.psd:
        fig2, ax2 = plt.subplots(1, 2, figsize=(12, 4))
        for k, cols, name in ((ax2[0], ["aX", "aY", "aZ"], "accel"), (ax2[1], ["gX", "gY", "gZ"], "gyro")):
            for phase, color in (("REST", "gray"), ("MOVE", "tab:red")):
                x = df.loc[df.phase == phase, cols].to_numpy()
                x = signal.detrend(x, axis=0)
                f, p = signal.welch(x, fs=fs, nperseg=min(256, len(x)), axis=0)
                k.semilogy(f, p.sum(axis=1), color=color, label=phase)
            k.set_title(f"{name} PSD (summed over axes)")
            k.set_xlabel("Hz")
            k.grid(alpha=0.3)
            k.legend()
        fig2.tight_layout()
    if not a.save:
        plt.show()


if __name__ == "__main__":
    main()
