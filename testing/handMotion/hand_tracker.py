#!/usr/bin/env python3
"""
hand_tracker.py - IMU hand tracking with a rest-pose origin (CSE157/EECS257)
XIAO MG24 Sense (LSM6DS3TR-C 6-axis IMU) --USB serial--> Python

  python hand_tracker.py ports                                  list serial ports
  python hand_tracker.py latency                                USB round-trip test
  python hand_tracker.py record -o still.csv  -s 120            device untouched on a table
  python hand_tracker.py record -o motion.csv -s 30             rest at side -> move -> rest
  python hand_tracker.py analyze --still still.csv --motion motion.csv
  python hand_tracker.py live [--log demo.csv]                  real-time 3D hand sim

Install:  pip install pyserial numpy scipy matplotlib
Everything the analysis produces (PNGs + results.md with your numbers) goes to ./results/
"""
import argparse
import collections
import csv
import json
import math
import os
import sys
import threading
import time

import numpy as np

G = 9.80665
RESULTS_DIR = "results"
CSV_HEADER = ["host_s", "seq", "t_us", "ax_g", "ay_g", "az_g", "gx_dps", "gy_dps", "gz_dps"]


# ============================================================ serial I/O
def find_port():
    from serial.tools import list_ports
    ports = list(list_ports.comports())
    for p in ports:                                   # Seeed USB vendor id
        if p.vid == 0x2886:
            return p.device
    for p in ports:
        text = f"{p.description} {p.manufacturer} {p.product}"
        if any(k in text for k in ("XIAO", "Seeed", "nRF52")):
            return p.device
    for p in ports:
        if "usbmodem" in p.device or "ACM" in p.device or "USB" in (p.description or ""):
            return p.device
    return None


def open_serial(port=None):
    import serial
    port = port or find_port()
    if not port:
        sys.exit("No XIAO found. Plug it in, close the Arduino Serial Monitor, "
                 "or pass --port COM5 (Windows) / --port /dev/tty.usbmodemXXXX (Mac).")
    try:
        ser = serial.Serial(port, 115200, timeout=0.2)
    except serial.SerialException as e:
        sys.exit(f"Could not open {port}: {e}\n-> Is the Arduino Serial Monitor/Plotter still open? Close it.")
    time.sleep(0.3)
    ser.reset_input_buffer()
    print(f"Connected to {port}")
    return ser


def read_line(ser):
    return ser.readline().decode("ascii", "ignore").strip()


def parse_line(line):
    """'D,seq,t_us,ax_mg,ay_mg,az_mg,gx_cdps,gy_cdps,gz_cdps' -> (seq, t_us, ax, ay, az [g], gx, gy, gz [dps])"""
    if not line.startswith("D,"):
        return None
    f = line.split(",")
    if len(f) != 9:
        return None
    try:
        return (int(f[1]), int(f[2]),
                int(f[3]) / 1000.0, int(f[4]) / 1000.0, int(f[5]) / 1000.0,
                int(f[6]) / 100.0, int(f[7]) / 100.0, int(f[8]) / 100.0)
    except ValueError:
        return None


def ping(ser, n=100, verbose=True):
    """Round-trip time host -> XIAO -> host, in ms. One-way USB latency ~ RTT/2."""
    rtts = []
    for i in range(n):
        ser.reset_input_buffer()
        t0 = time.perf_counter()
        ser.write(b"p")
        ser.flush()
        while time.perf_counter() - t0 < 0.5:
            if read_line(ser).startswith("#PONG"):
                rtts.append((time.perf_counter() - t0) * 1000.0)
                break
        time.sleep(0.005)
        if verbose and (i + 1) % 25 == 0:
            print(f"  ping {i + 1}/{n}")
    if not rtts:
        sys.exit("No #PONG replies - is imu_stream.ino uploaded?")
    return np.array(rtts)


# ============================================================ orientation math
def madgwick_imu(q, gx, gy, gz, ax, ay, az, dt, beta):
    """One Madgwick 6-axis update. gyro in rad/s (bias removed), accel any unit. q=(w,x,y,z) body->world."""
    q0, q1, q2, q3 = q
    qd0 = 0.5 * (-q1 * gx - q2 * gy - q3 * gz)
    qd1 = 0.5 * (q0 * gx + q2 * gz - q3 * gy)
    qd2 = 0.5 * (q0 * gy - q1 * gz + q3 * gx)
    qd3 = 0.5 * (q0 * gz + q1 * gy - q2 * gx)
    n = math.sqrt(ax * ax + ay * ay + az * az)
    if n > 1e-6:
        ax, ay, az = ax / n, ay / n, az / n
        _2q0, _2q1, _2q2, _2q3 = 2 * q0, 2 * q1, 2 * q2, 2 * q3
        _4q0, _4q1, _4q2 = 4 * q0, 4 * q1, 4 * q2
        _8q1, _8q2 = 8 * q1, 8 * q2
        q0q0, q1q1, q2q2, q3q3 = q0 * q0, q1 * q1, q2 * q2, q3 * q3
        s0 = _4q0 * q2q2 + _2q2 * ax + _4q0 * q1q1 - _2q1 * ay
        s1 = _4q1 * q3q3 - _2q3 * ax + 4 * q0q0 * q1 - _2q0 * ay - _4q1 + _8q1 * q1q1 + _8q1 * q2q2 + _4q1 * az
        s2 = 4 * q0q0 * q2 + _2q0 * ax + _4q2 * q3q3 - _2q3 * ay - _4q2 + _8q2 * q1q1 + _8q2 * q2q2 + _4q2 * az
        s3 = 4 * q1q1 * q3 - _2q1 * ax + 4 * q2q2 * q3 - _2q2 * ay
        sn = math.sqrt(s0 * s0 + s1 * s1 + s2 * s2 + s3 * s3)
        if sn > 1e-12:
            qd0 -= beta * s0 / sn
            qd1 -= beta * s1 / sn
            qd2 -= beta * s2 / sn
            qd3 -= beta * s3 / sn
    q0 += qd0 * dt
    q1 += qd1 * dt
    q2 += qd2 * dt
    q3 += qd3 * dt
    n = math.sqrt(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3)
    return (q0 / n, q1 / n, q2 / n, q3 / n)


def euler_to_quat(roll, pitch, yaw):
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy)


def quat_from_accel(a):
    """Rest pose -> orientation with roll/pitch from gravity and yaw = 0 (this defines the origin heading)."""
    ax, ay, az = np.asarray(a, float) / np.linalg.norm(a)
    return euler_to_quat(math.atan2(ay, az), math.atan2(-ax, math.hypot(ay, az)), 0.0)


def quat_to_R(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def quat_to_euler_deg(q):
    w, x, y, z = q
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return math.degrees(roll), math.degrees(pitch), math.degrees(yaw)


def run_filter(t, acc, gyr, bias, beta=0.05, q0=None):
    """Run Madgwick over a recording. Returns Nx3 Euler angles (deg)."""
    q = q0 if q0 is not None else quat_from_accel(acc[:20].mean(0))
    out = np.zeros((len(t), 3))
    gr = np.radians(gyr - bias)
    dts = np.diff(t, prepend=t[0])
    for i in range(len(t)):
        dt = dts[i] if 0 < dts[i] < 0.1 else 0.01
        q = madgwick_imu(q, gr[i, 0], gr[i, 1], gr[i, 2], acc[i, 0], acc[i, 1], acc[i, 2], dt, beta)
        out[i] = quat_to_euler_deg(q)
    return np.unwrap(np.radians(out), axis=0) * 180 / np.pi


# ============================================================ record / latency
def cmd_ports(a):
    from serial.tools import list_ports
    for p in list_ports.comports():
        print(f"{p.device:25s} {p.description}  vid={p.vid}")
    print("auto-detected:", find_port())


def cmd_record(a):
    ser = open_serial(a.port)
    print(f"Recording {a.seconds:.0f} s to {a.out}. Starting in 3...", end="", flush=True)
    for k in (2, 1):
        time.sleep(1)
        print(f" {k}...", end="", flush=True)
    time.sleep(1)
    print(" GO")
    ser.reset_input_buffer()
    n = 0
    t0 = time.perf_counter()
    last_print = 0
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(CSV_HEADER)
        while (el := time.perf_counter() - t0) < a.seconds:
            s = parse_line(read_line(ser))
            if s:
                w.writerow([f"{el:.6f}", *s])
                n += 1
            if int(el) != last_print:
                last_print = int(el)
                print(f"\r  {last_print:4d}/{a.seconds:.0f} s   {n} samples", end="", flush=True)
    print(f"\nSaved {n} samples ({n / a.seconds:.1f} Hz) -> {a.out}")


def cmd_latency(a):
    ser = open_serial(a.port)
    print(f"Sending {a.n} pings...")
    r = ping(ser, a.n)
    res = dict(rtt_median_ms=float(np.median(r)), rtt_p95_ms=float(np.percentile(r, 95)),
               rtt_min_ms=float(r.min()), one_way_est_ms=float(np.median(r) / 2), n=int(len(r)))
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "latency.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(f"USB round trip: median {res['rtt_median_ms']:.2f} ms, p95 {res['rtt_p95_ms']:.2f} ms, "
          f"min {res['rtt_min_ms']:.2f} ms  ->  one-way ~ {res['one_way_est_ms']:.2f} ms")
    print(f"saved {RESULTS_DIR}/latency.json")


# ============================================================ analysis
def load_csv(path):
    d = np.genfromtxt(path, delimiter=",", names=True)
    t_us = d["t_us"].astype(np.int64)
    dt = np.diff(t_us)
    dt[dt < -(1 << 31)] += (1 << 32)                 # micros() wraps every ~71 min
    t = np.concatenate([[0], np.cumsum(dt)]) / 1e6
    acc = np.column_stack([d["ax_g"], d["ay_g"], d["az_g"]])
    gyr = np.column_stack([d["gx_dps"], d["gy_dps"], d["gz_dps"]])
    return t, acc, gyr, d["seq"].astype(np.int64)


def timing_stats(t, seq):
    dt = np.diff(t)
    gaps = np.diff(seq) - 1
    return dict(n=len(t), duration_s=float(t[-1]), fs_hz=float(1 / np.median(dt)),
                dt_mean_ms=float(dt.mean() * 1e3), jitter_ms=float(dt.std() * 1e3),
                dropped=int(gaps[gaps > 0].sum()))


def energy_cutoffs(f, psd, fracs=(0.90, 0.95, 0.99)):
    m = f > 0
    c = np.cumsum(psd[m])
    c /= c[-1]
    return {fr: float(f[m][min(np.searchsorted(c, fr), m.sum() - 1)]) for fr in fracs}


def time_to(tt, series, thr):
    idx = np.nonzero(np.abs(series) >= thr)[0]
    return float(tt[idx[0]]) if len(idx) else None


def fmt_t(x, dur):
    return f"{x:.1f} s" if x is not None else f"> {dur:.0f} s (not reached)"


def analyze_motion(path, out, win, hop, plt):
    from scipy import signal
    t, acc, gyr, seq = load_csv(path)
    ts = timing_stats(t, seq)
    fs = ts["fs_hz"]
    rest = t < min(2.0, t[-1] / 4)
    bias = gyr[rest].mean(0)
    eul = run_filter(t, acc, gyr, bias)

    # ---- Fig 1: raw signal + what the sim sees
    fig, axs = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True)
    for i, (c, lab) in enumerate(zip(("tab:red", "tab:green", "tab:blue"), "xyz")):
        axs[0].plot(t, acc[:, i], c, lw=0.9, label=f"a{lab}")
        axs[1].plot(t, gyr[:, i], c, lw=0.9, label=f"g{lab}")
    for i, (c, lab) in enumerate(zip(("tab:red", "tab:green", "tab:blue"), ("roll", "pitch", "yaw"))):
        axs[2].plot(t, eul[:, i] - eul[0, i], c, lw=1.1, label=lab)
    axs[0].set_ylabel("accel (g)")
    axs[1].set_ylabel("gyro (deg/s)")
    axs[2].set_ylabel("orientation (deg)\nMadgwick filter")
    axs[2].set_xlabel("time (s)")
    for ax in axs:
        ax.legend(loc="upper right", ncol=3, fontsize=8)
        ax.grid(alpha=0.3)
    axs[0].set_title(f"Raw IMU signal - hand motion  (fs = {fs:.1f} Hz, {ts['n']} samples)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig1_raw_signal.png"), dpi=150)
    plt.close(fig)

    # ---- spectra (sum of per-axis PSDs, mean removed)
    nps = min(256, len(t))
    f_w, p_g = signal.welch(signal.detrend(gyr, axis=0, type="constant"), fs=fs, nperseg=nps, axis=0)
    _, p_a = signal.welch(signal.detrend(acc, axis=0, type="constant"), fs=fs, nperseg=nps, axis=0)
    p_g, p_a = p_g.sum(1), p_a.sum(1)
    cut_g, cut_a = energy_cutoffs(f_w, p_g), energy_cutoffs(f_w, p_a)
    m = f_w >= 0.2
    f_dom = float(f_w[m][np.argmax(p_g[m])])

    # ---- Fig 2: FFT + PSD
    fig, axs = plt.subplots(2, 1, figsize=(11, 7.5))
    N = len(t)
    fr = np.fft.rfftfreq(N, 1 / fs)
    win_h = np.hanning(N)
    for i, (c, lab) in enumerate(zip(("tab:red", "tab:green", "tab:blue"), "xyz")):
        amp = np.abs(np.fft.rfft((gyr[:, i] - gyr[:, i].mean()) * win_h)) * 2 / win_h.sum()
        axs[0].plot(fr, amp, c, lw=0.9, label=f"gyro {lab}")
    axs[0].set_xlim(0, min(25, fs / 2))
    axs[0].set_ylabel("|FFT| (deg/s)")
    axs[0].set_title(f"FFT of gyro (Hann window, whole recording)  -  dominant motion frequency ~ {f_dom:.2f} Hz")
    axs[1].semilogy(f_w, p_g, "k", lw=1.2, label="gyro PSD (sum of axes)")
    axs[1].semilogy(f_w, p_a * (p_g.max() / max(p_a.max(), 1e-12)), "tab:purple", lw=1, alpha=0.8,
                    label="accel PSD (scaled to gyro)")
    axs[1].axvline(cut_g[0.95], color="tab:orange", ls="--", label=f"95% of gyro energy < {cut_g[0.95]:.1f} Hz")
    axs[1].axvline(cut_g[0.99], color="tab:red", ls=":", label=f"99% < {cut_g[0.99]:.1f} Hz")
    axs[1].axvspan(8, 12, color="gray", alpha=0.15, label="physiological tremor band (8-12 Hz)")
    axs[1].set_xlim(0, fs / 2)
    axs[1].set_xlabel("frequency (Hz)")
    axs[1].set_ylabel("PSD ((deg/s)^2/Hz)")
    axs[1].set_title(f"Welch PSD (nperseg={nps})  -  Nyquist = {fs / 2:.0f} Hz")
    for ax in axs:
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig2_fft_psd.png"), dpi=150)
    plt.close(fig)

    # ---- Fig 3: STFT spectrogram
    ax_i = int(np.argmax(gyr.var(0)))
    nov = win - hop
    fig, axs = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True)
    for k, (sig, lab, unit) in enumerate([(gyr[:, ax_i], f"gyro {'xyz'[ax_i]} (most active axis)", "deg/s"),
                                          (np.linalg.norm(acc, axis=1) - 1.0, "|accel| - 1 g", "g")]):
        f_s, t_s, Z = signal.stft(sig - sig.mean(), fs=fs, window="hann", nperseg=win, noverlap=nov)
        pm = axs[k].pcolormesh(t_s, f_s, 20 * np.log10(np.abs(Z) + 1e-9), shading="gouraud", cmap="magma")
        axs[k].set_ylim(0, min(20, fs / 2))
        axs[k].set_ylabel("frequency (Hz)")
        axs[k].set_title(f"STFT of {lab}")
        fig.colorbar(pm, ax=axs[k], label=f"dB ({unit})")
    axs[1].set_xlabel("time (s)")
    fig.suptitle(f"STFT: window {win} samples = {win / fs:.2f} s (Hann), hop {hop} = {hop / fs:.2f} s  ->  "
                 f"freq resolution {fs / win:.2f} Hz, time step {hop / fs:.2f} s", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig3_stft.png"), dpi=150)
    plt.close(fig)

    peak_dps = float(np.abs(gyr - bias).max())
    peak_g = float(np.abs(acc).max())
    return dict(timing=ts, f_dom=f_dom, cut_gyro=cut_g, cut_accel=cut_a, peak_dps=peak_dps, peak_g=peak_g,
                win=win, hop=hop, fs=fs)


def analyze_still(path, out, calib_s, plt):
    t, acc, gyr, seq = load_csv(path)
    ts = timing_stats(t, seq)
    if t[-1] < calib_s + 10:
        print(f"  still recording is short ({t[-1]:.0f} s) - record 60-120 s for a good drift number")
    cal = t < calib_s
    bias = gyr[cal].mean(0)
    a_ref = acc[cal].mean(0)
    noise_g = gyr.std(0)
    noise_a = acc.std(0) * 1000

    after = ~cal
    tt = t[after] - t[after][0]
    dts = np.diff(t, prepend=t[0])[after]
    ang_raw = np.cumsum(gyr[after] * dts[:, None], axis=0)
    ang_cal = np.cumsum((gyr[after] - bias) * dts[:, None], axis=0)
    worst_cal = np.abs(ang_cal).max(1)
    worst_raw = np.abs(ang_raw).max(1)
    slope = np.polyfit(tt, ang_cal, 1)[0] * 60          # deg/min per axis
    eul = run_filter(t[after], acc[after], gyr[after], bias, q0=quat_from_accel(a_ref))
    eul -= eul[0]
    rp_err = np.abs(eul[:, :2]).max()
    lin = (acc[after] - a_ref) * G
    vel = np.cumsum(lin * dts[:, None], axis=0)
    pos = np.cumsum(vel * dts[:, None], axis=0)
    perr = np.linalg.norm(pos, axis=1) * 100            # cm

    thr_deg = (2, 5, 10)
    thr_cm = (1, 5, 10)
    res = dict(timing=ts, bias_dps=bias.tolist(), gyro_noise_dps=noise_g.tolist(), accel_noise_mg=noise_a.tolist(),
               drift_rate_deg_min=slope.tolist(),
               t_deg_cal={d: time_to(tt, worst_cal, d) for d in thr_deg},
               t_deg_raw={d: time_to(tt, worst_raw, d) for d in thr_deg},
               t_cm={c: time_to(tt, perr, c) for c in thr_cm},
               yaw_filter_t5=time_to(tt, eul[:, 2], 5), rp_max_err_deg=float(rp_err),
               dur=float(tt[-1]), calib_s=calib_s)

    # ---- Fig 4: drift
    fig, axs = plt.subplots(3, 1, figsize=(11, 9.5), sharex=True)
    for i, (c, lab) in enumerate(zip(("tab:red", "tab:green", "tab:blue"), "xyz")):
        axs[0].plot(tt, ang_raw[:, i], c, lw=0.8, ls=":", label=f"{lab} raw (no bias removal)")
        axs[0].plot(tt, ang_cal[:, i], c, lw=1.4, label=f"{lab} calibrated")
    lim = max(12, float(np.abs(ang_cal).max()) * 1.3)
    axs[0].set_ylim(-lim, lim)
    for s in (5, -5):
        axs[0].axhline(s, color="k", ls="--", lw=0.8)
    axs[0].set_ylabel("integrated gyro angle (deg)")
    axs[0].set_title("Orientation drift - device untouched (dotted = uncalibrated, solid = rest-pose bias removed); dashed = 5 deg")
    axs[0].legend(fontsize=7, ncol=3)
    for i, (c, lab) in enumerate(zip(("tab:red", "tab:green", "tab:blue"), ("roll", "pitch", "yaw (no gravity correction)"))):
        axs[1].plot(tt, eul[:, i], c, lw=1.2, label=lab)
    axs[1].set_ylabel("Madgwick filter (deg)")
    axs[1].set_title("Sensor fusion: gravity holds roll/pitch, yaw drifts (no magnetometer)")
    axs[1].legend(fontsize=8)
    axs[2].semilogy(tt, np.maximum(perr, 1e-3), "k", lw=1.3, label="|position error| from double integration")
    for c, sty in zip(thr_cm, (":", "--", "-.")):
        axs[2].axhline(c, color="tab:red", ls=sty, lw=0.8, label=f"{c} cm")
    axs[2].set_ylabel("position error (cm)")
    axs[2].set_xlabel("time since origin set (s)")
    axs[2].set_title("Position drift - why we reset to the rest-pose origin (ZUPT)")
    axs[2].legend(fontsize=8)
    for ax in axs:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig4_drift.png"), dpi=150)
    plt.close(fig)
    return res


def write_results_md(out, M, S, lat, live):
    L = ["# Hand tracker - measured results", f"_generated {time.strftime('%Y-%m-%d %H:%M')}_", ""]
    if M:
        ts, fs = M["timing"], M["fs"]
        L += ["## Target signal (motion recording)", "",
              "| metric | value |", "|---|---|",
              f"| sampling rate (measured) | {fs:.1f} Hz (target 100 Hz), jitter {ts['jitter_ms']:.2f} ms, dropped {ts['dropped']} |",
              f"| Nyquist frequency | {fs / 2:.0f} Hz |",
              f"| dominant motion frequency | {M['f_dom']:.2f} Hz |",
              f"| gyro energy below | 90%: {M['cut_gyro'][0.9]:.1f} Hz, 95%: {M['cut_gyro'][0.95]:.1f} Hz, 99%: {M['cut_gyro'][0.99]:.1f} Hz |",
              f"| accel energy below | 90%: {M['cut_accel'][0.9]:.1f} Hz, 95%: {M['cut_accel'][0.95]:.1f} Hz, 99%: {M['cut_accel'][0.99]:.1f} Hz |",
              f"| oversampling vs 99% band | {fs / 2 / max(M['cut_gyro'][0.99], 0.1):.1f}x above Nyquist need |",
              f"| peak angular rate / accel | {M['peak_dps']:.0f} deg/s (range +/-{M['gyro_range']}"
              f"{', CLIPPED - sensor maxed out, raise the gyro range' if M['peak_dps'] >= 0.99 * 1.1468 * M['gyro_range'] else ''})"
              f" / {M['peak_g']:.2f} g (range +/-4) |",
              f"| STFT window | {M['win']} samples = {M['win'] / fs:.2f} s Hann, hop {M['hop']} = {M['hop'] / fs:.2f} s |",
              f"| time-frequency resolution | df = {fs / M['win']:.2f} Hz, dt = {M['hop'] / fs:.2f} s (window {M['win'] / fs:.2f} s) |",
              ""]
    if S:
        d = S["dur"]
        L += ["## Drift (still recording, device untouched)", "",
              "| metric | value |", "|---|---|",
              f"| gyro bias (x, y, z) | {', '.join(f'{b:+.3f}' for b in S['bias_dps'])} deg/s |",
              f"| gyro noise (std) | {', '.join(f'{b:.3f}' for b in S['gyro_noise_dps'])} deg/s |",
              f"| accel noise (std) | {', '.join(f'{b:.1f}' for b in S['accel_noise_mg'])} mg |",
              f"| drift rate after calibration (x, y, z) | {', '.join(f'{b:+.2f}' for b in S['drift_rate_deg_min'])} deg/min |",
              f"| time to 2 / 5 / 10 deg - calibrated | {fmt_t(S['t_deg_cal'][2], d)} / {fmt_t(S['t_deg_cal'][5], d)} / {fmt_t(S['t_deg_cal'][10], d)} |",
              f"| time to 2 / 5 / 10 deg - NO calibration | {fmt_t(S['t_deg_raw'][2], d)} / {fmt_t(S['t_deg_raw'][5], d)} / {fmt_t(S['t_deg_raw'][10], d)} |",
              f"| fused yaw time to 5 deg | {fmt_t(S['yaw_filter_t5'], d)} |",
              f"| fused roll/pitch max error | {S['rp_max_err_deg']:.2f} deg (gravity-corrected, does not grow) |",
              f"| position error 1 / 5 / 10 cm (double integration) | {fmt_t(S['t_cm'][1], d)} / {fmt_t(S['t_cm'][5], d)} / {fmt_t(S['t_cm'][10], d)} |",
              ""]
    fs = M["fs"] if M else 100.0
    if lat or live:
        L += ["## Latency (hand moves -> sim moves)", "", "| stage | ms | how measured |", "|---|---|---|",
              f"| wait for next sample (avg) | {500 / fs:.1f} | half the sample period at {fs:.0f} Hz |",
              "| sensor ODR alignment (avg) | 4.8 | half a 104 Hz IMU output period |"]
        if lat:
            L.append(f"| USB transfer (one-way) | {lat['one_way_est_ms']:.1f} | RTT/2 from {lat['n']} pings (median RTT {lat['rtt_median_ms']:.1f}, p95 {lat['rtt_p95_ms']:.1f}) |")
        if live:
            L.append(f"| sample -> frame drawn (host) | {live['sample_to_frame_median_ms']:.1f} (p95 {live['sample_to_frame_p95_ms']:.1f}) | live mode, device clock synced to host; includes USB + Python + matplotlib |")
        L.append("| display scan-out (avg) | 8.3 | half a 60 Hz refresh |")
        if live:
            tot = 500 / fs + 4.8 + live["sample_to_frame_median_ms"] + 8.3
            L += ["", f"**Estimated motion-to-photon latency: ~{tot:.0f} ms** "
                  "(validate with 240 fps slow-mo video: count frames between hand moving and sim moving)."]
        L.append("")
    L += ["## Figures", "- fig1_raw_signal.png - raw accel/gyro + fused orientation",
          "- fig2_fft_psd.png - FFT + PSD with energy cut-offs", "- fig3_stft.png - STFT spectrogram",
          "- fig4_drift.png - orientation + position drift", ""]
    with open(os.path.join(out, "results.md"), "w") as f:
        f.write("\n".join(L))


def cmd_analyze(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(a.out, exist_ok=True)
    M = S = None
    if a.motion:
        print(f"Analyzing motion: {a.motion}")
        M = analyze_motion(a.motion, a.out, a.win, a.hop, plt)
        M["gyro_range"] = a.gyro_range
        print(f"  fs {M['fs']:.1f} Hz | dominant {M['f_dom']:.2f} Hz | 95% gyro energy < {M['cut_gyro'][0.95]:.1f} Hz")
    if a.still:
        print(f"Analyzing drift: {a.still}")
        S = analyze_still(a.still, a.out, a.calib, plt)
        print(f"  time to 5 deg (calibrated): {fmt_t(S['t_deg_cal'][5], S['dur'])} | "
              f"position 5 cm: {fmt_t(S['t_cm'][5], S['dur'])}")
    lat = live = None
    for name in ("latency.json", "live_latency.json"):
        p = os.path.join(RESULTS_DIR, name)
        if os.path.exists(p):
            with open(p) as f:
                if name == "latency.json":
                    lat = json.load(f)
                else:
                    live = json.load(f)
    write_results_md(a.out, M, S, lat, live)
    print(f"Wrote figures + {a.out}/results.md")


# ============================================================ live tracker
class Tracker:
    """Per-sample orientation (Madgwick) + experimental position with zero-velocity updates.
    The origin = the rest pose: hand hanging at your side, captured during calibration."""

    def __init__(self, fs=100.0, beta=0.05, leak=0.99, calib_s=2.0, one_way_s=0.0):
        self.lock = threading.Lock()
        self.fs, self.beta, self.leak, self.one_way = fs, beta, leak, one_way_s
        self.q = (1.0, 0.0, 0.0, 0.0)
        self.v, self.p = np.zeros(3), np.zeros(3)
        self.bias, self.g_ref = np.zeros(3), 1.0
        self.trail = collections.deque(maxlen=300)
        self.offsets = collections.deque(maxlen=1000)
        self.prev_t_us, self.dev_s = None, 0.0
        self.still_count, self.stationary = 0, False
        self.recenter_time, self.n = None, 0
        self._start_calib(calib_s)

    def _start_calib(self, seconds):
        self.state, self.calib, self.calib_needed = "calibrating", [], int(seconds * self.fs)
        self.msg = "Hold still - hand resting at your side..."

    def recenter(self, seconds=1.5):
        with self.lock:
            self._start_calib(seconds)

    def update(self, s, t_recv):
        _, t_us, ax, ay, az, gx, gy, gz = s
        with self.lock:
            dt = 1.0 / self.fs
            if self.prev_t_us is not None:
                d = ((t_us - self.prev_t_us) % (1 << 32)) / 1e6
                self.dev_s += d
                if 0 < d < 0.1:
                    dt = d
            self.prev_t_us = t_us
            self.offsets.append(t_recv - self.dev_s)
            self.n += 1
            if self.state == "calibrating":
                self.calib.append((ax, ay, az, gx, gy, gz))
                if len(self.calib) >= self.calib_needed:
                    c = np.array(self.calib)
                    if c[:, 3:].std(0).max() > 8.0 or abs(np.linalg.norm(c[:, :3].mean(0)) - 1) > 0.15:
                        self.calib, self.msg = [], "Moved during calibration - hold still..."
                        return
                    self.bias = c[:, 3:].mean(0)
                    am = c[:, :3].mean(0)
                    self.g_ref = float(np.linalg.norm(am))
                    self.q = quat_from_accel(am)
                    self.v[:] = 0
                    self.p[:] = 0
                    self.trail.clear()
                    self.state, self.msg = "tracking", "Origin set at rest pose"
                    self.recenter_time = time.perf_counter()
                return
            g = (gx - self.bias[0], gy - self.bias[1], gz - self.bias[2])
            self.q = madgwick_imu(self.q, math.radians(g[0]), math.radians(g[1]), math.radians(g[2]),
                                  ax, ay, az, dt, self.beta)
            lin = (quat_to_R(self.q) @ np.array([ax, ay, az]) - np.array([0, 0, self.g_ref])) * G
            gmag = math.sqrt(g[0] ** 2 + g[1] ** 2 + g[2] ** 2)
            amag = math.sqrt(ax * ax + ay * ay + az * az)
            self.still_count = self.still_count + 1 if (gmag < 10.0 and abs(amag - self.g_ref) < 0.05) else 0
            self.stationary = self.still_count >= max(1, round(0.1 * self.fs))   # 100 ms of stillness -> zero-velocity update
            if self.stationary:
                self.v[:] = 0
            else:
                self.v = (self.v + lin * dt) * self.leak
            self.p = self.p + self.v * dt
            self.trail.append(self.p.copy())

    def snapshot(self):
        with self.lock:
            sample_host = (self.dev_s + min(self.offsets) - self.one_way) if self.offsets else None
            return dict(q=self.q, p=self.p.copy(), trail=np.array(self.trail) if len(self.trail) > 1 else None,
                        state=self.state, msg=self.msg, stationary=self.stationary, sample_host=sample_host,
                        recenter_time=self.recenter_time, n=self.n)


def synthetic_stream(fs=100.0):
    """Fake XIAO for rehearsing without hardware (--simulate). Yields (seq,t_us,ax..gz)."""
    def R_at(t):
        env = 0.0 if t < 3 else min(1.0, (t - 3) / 2)
        r = math.radians(40 * env * math.sin(2 * math.pi * 0.6 * t) + 0.05 * math.sin(2 * math.pi * 9 * t))
        p = math.radians(30 * env * math.sin(2 * math.pi * 1.1 * t))
        y = math.radians(25 * env * math.sin(2 * math.pi * 0.3 * t))
        return quat_to_R(euler_to_quat(r, p, y))
    rng = np.random.default_rng(0)
    bias = np.array([0.4, -0.3, 0.25])
    dt, k, t0 = 1 / fs, 0, time.perf_counter()
    while True:
        t = k * dt
        R0, R1 = R_at(t), R_at(t + dt)
        M = R0.T @ R1
        w = np.degrees(np.array([M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]]) / 2 / dt)
        acc = R0.T @ np.array([0, 0, 1.0]) + rng.normal(0, 0.002, 3)
        gyr = w + bias + rng.normal(0, 0.07, 3)
        yield (k, int((t0 + t) * 1e6) & 0xFFFFFFFF, *acc, *gyr)
        k += 1


def cmd_live(a):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    for k in list(plt.rcParams):
        if k.startswith("keymap.") and k not in ("keymap.quit",):
            plt.rcParams[k] = []

    running = True
    logger = None
    if a.simulate:
        ser, one_way = None, 0.0005
        print("SIMULATED INPUT (no hardware)")
    else:
        ser = open_serial(a.port)
        r = ping(ser, 30, verbose=False)
        one_way = float(r.min()) / 2000.0
        print(f"USB RTT median {np.median(r):.2f} ms (min {r.min():.2f})")
    tracker = Tracker(beta=a.beta, leak=a.leak, one_way_s=one_way)
    if a.log:
        logf = open(a.log, "w", newline="")
        logger = csv.writer(logf)
        logger.writerow(CSV_HEADER)
    t_start = time.perf_counter()

    def reader():
        if a.simulate:
            gen = synthetic_stream()
            nxt = time.perf_counter()
            while running:
                nxt += 0.01
                s = next(gen)
                time.sleep(max(0, nxt - time.perf_counter()))
                tracker.update(s, time.perf_counter())
            return
        while running:
            s = parse_line(read_line(ser))
            if s:
                tr = time.perf_counter()
                tracker.update(s, tr)
                if logger:
                    logger.writerow([f"{tr - t_start:.6f}", *s])

    th = threading.Thread(target=reader, daemon=True)
    th.start()

    # ---- scene
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(projection="3d")
    L = a.extent
    ax.set_xlim(-L, L)
    ax.set_ylim(-L, L)
    ax.set_zlim(-L, L)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z up (m)")
    ax.set_title("XIAO hand tracker" + ("  [SIMULATED INPUT]" if a.simulate else ""))
    ax.scatter([0], [0], [0], color="k", s=30)
    ax.text(0, 0, -0.04, "origin (rest pose)", fontsize=8)
    hx, hy, hz = 0.04, 0.09, 0.015   # controller-sized box; Y = long axis of the board
    corners = np.array([[sx * hx, sy * hy, sz * hz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    faces = [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]]
    poly = Poly3DCollection([corners[f] for f in faces], facecolor="tab:cyan", edgecolor="k", alpha=0.7)
    ax.add_collection3d(poly)
    axis_lines = [ax.plot([0, 0], [0, 0], [0, 0], c, lw=3)[0] for c in ("tab:red", "tab:green", "tab:blue")]
    trail_line, = ax.plot([], [], [], color="tab:orange", lw=1, alpha=0.7)
    info = fig.text(0.02, 0.02, "", family="monospace", fontsize=9, va="bottom")
    fig.text(0.02, 0.97, "[space] re-center at rest   [t] toggle position   [q] quit", fontsize=9, va="top")

    show_pos = {"on": not a.no_position}
    lat = collections.deque(maxlen=600)
    all_lat = []
    pending = {"sample_host": None}
    frames = collections.deque(maxlen=60)

    def on_key(evt):
        if evt.key == " ":
            tracker.recenter()
        elif evt.key == "t":
            show_pos["on"] = not show_pos["on"]

    def on_draw(evt):
        sh = pending["sample_host"]
        if sh is not None:
            age = (time.perf_counter() - sh) * 1000
            if 0 < age < 2000:
                lat.append(age)
                all_lat.append(age)

    def update(_):
        s = tracker.snapshot()
        frames.append(time.perf_counter())
        R = quat_to_R(s["q"])
        c = s["p"] if show_pos["on"] else np.zeros(3)
        pts = corners @ R.T + c
        poly.set_verts([pts[f] for f in faces])
        for i, ln in enumerate(axis_lines):
            e = c + R[:, i] * 0.1
            ln.set_data_3d([c[0], e[0]], [c[1], e[1]], [c[2], e[2]])
        tr = s["trail"]
        if show_pos["on"] and tr is not None:
            trail_line.set_data_3d(tr[:, 0], tr[:, 1], tr[:, 2])
        else:
            trail_line.set_data_3d([], [], [])
        pending["sample_host"] = s["sample_host"]
        r_, p_, y_ = quat_to_euler_deg(s["q"])
        fps = (len(frames) - 1) / (frames[-1] - frames[0]) if len(frames) > 2 else 0
        since = time.perf_counter() - s["recenter_time"] if s["recenter_time"] else 0
        med = np.median(lat) if lat else float("nan")
        p95 = np.percentile(lat, 95) if lat else float("nan")
        est = 5.0 + 4.8 + med + 8.3
        state = s["state"].upper() + ("  (at rest -> velocity zeroed)" if s["stationary"] and s["state"] == "tracking" else "")
        info.set_text(
            f"{state}\n{s['msg']}\n"
            f"roll {r_:+6.1f}  pitch {p_:+6.1f}  yaw {y_:+6.1f} deg\n"
            f"|position| from origin: {np.linalg.norm(s['p']) * 100:5.1f} cm  (experimental)\n"
            f"time since re-center: {since:5.0f} s   <- note when the sim visibly drifts\n"
            f"sample->frame latency: median {med:5.1f} ms, p95 {p95:5.1f} ms   ({fps:4.1f} fps)\n"
            f"est. motion->photon: ~{est:5.1f} ms  (+5 sample wait +4.8 IMU ODR +8.3 display)")
        return [poly, *axis_lines, trail_line, info]

    fig.canvas.mpl_connect("key_press_event", on_key)
    fig.canvas.mpl_connect("draw_event", on_draw)
    anim = FuncAnimation(fig, update, interval=16, blit=False, cache_frame_data=False)  # noqa: F841
    try:
        plt.show()
    finally:
        running = False
        th.join(timeout=1)
        if logger:
            logf.close()
            print(f"Logged samples -> {a.log}")
        if all_lat:
            arr = np.array(all_lat[50:] or all_lat)
            res = dict(sample_to_frame_median_ms=float(np.median(arr)),
                       sample_to_frame_p95_ms=float(np.percentile(arr, 95)),
                       one_way_usb_ms=one_way * 1000, frames=len(arr), simulated=bool(a.simulate))
            os.makedirs(RESULTS_DIR, exist_ok=True)
            with open(os.path.join(RESULTS_DIR, "live_latency.json"), "w") as f:
                json.dump(res, f, indent=2)
            print(f"sample->frame latency: median {res['sample_to_frame_median_ms']:.1f} ms, "
                  f"p95 {res['sample_to_frame_p95_ms']:.1f} ms  -> {RESULTS_DIR}/live_latency.json")


# ============================================================ CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", help="serial port (auto-detected if omitted)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ports").set_defaults(fn=cmd_ports)
    p = sub.add_parser("record")
    p.add_argument("-o", "--out", required=True)
    p.add_argument("-s", "--seconds", type=float, default=30)
    p.set_defaults(fn=cmd_record)
    p = sub.add_parser("latency")
    p.add_argument("-n", type=int, default=200)
    p.set_defaults(fn=cmd_latency)
    p = sub.add_parser("analyze")
    p.add_argument("--still")
    p.add_argument("--motion")
    p.add_argument("--out", default=RESULTS_DIR)
    p.add_argument("--win", type=int, default=128, help="STFT window in samples (128 = 1.28 s at 100 Hz)")
    p.add_argument("--hop", type=int, default=32, help="STFT hop in samples")
    p.add_argument("--calib", type=float, default=5.0, help="seconds at start of still.csv used for bias")
    p.add_argument("--gyro-range", type=int, default=1000, help="gyro range (deg/s) the motion file was recorded with")
    p.set_defaults(fn=cmd_analyze)
    p = sub.add_parser("live")
    p.add_argument("--log", help="also save the raw samples to this CSV")
    p.add_argument("--beta", type=float, default=0.05, help="Madgwick gain (higher = trusts gravity more)")
    p.add_argument("--leak", type=float, default=0.99, help="velocity decay per sample (limits position drift)")
    p.add_argument("--extent", type=float, default=0.25, help="half-size of the 3D view in meters")
    p.add_argument("--no-position", action="store_true", help="orientation only")
    p.add_argument("--simulate", action="store_true", help="fake IMU input for rehearsing without hardware")
    p.set_defaults(fn=cmd_live)
    a = ap.parse_args()
    if a.cmd == "analyze" and not (a.still or a.motion):
        ap.error("give --still and/or --motion")
    a.fn(a)


if __name__ == "__main__":
    main()
