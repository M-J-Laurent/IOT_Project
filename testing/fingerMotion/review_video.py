#!/usr/bin/env python3
"""Look at what really happened in a take that saved video.

  python review_video.py <take .csv or folder> [...]          review video(s): skeleton + what the camera claims
  python review_video.py <take> --rerun                       also run the hand tracker AGAIN on the saved frames

For each take it writes <take>.review.mp4 next to it: the saved frames with the tracked hand drawn on them, the time,
and the position the camera reported for every finger. Watch it to see whether a surprising answer was a real finger
movement or a camera mistake. --rerun reports how much the new angles differ from the ones saved while recording
(they should be close; the saved video is compressed). Another hand tracker can be compared the same way: give it the
same frames (video_io.load_video) and produce 21 world landmarks per frame.

With app/eval_runs/<time> as the folder it reviews a camera test run. Needs testing/fingerMotion/.venv.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import cam as camlib
from dataio import Recording, sidecar
from labels import FINGERS
from video_io import load_video, video_paths

BONES = [(c[i], c[i + 1]) for c in camlib.CHAINS.values() for i in range(len(c) - 1)]


def takes_in(path: Path) -> list[Path]:
    if path.is_file():
        return [video_paths(path)[0].with_name(video_paths(path)[0].name[: -len(".video.avi")] + ".csv")]
    return [v.with_name(v.name[: -len(".video.avi")] + ".csv") for v in sorted(path.rglob("*.video.avi"))]


def rerun_tracker():
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    opts = vision.HandLandmarkerOptions(base_options=BaseOptions(model_asset_path=camlib.ensure_model()),
                                        running_mode=vision.RunningMode.VIDEO, num_hands=1,
                                        min_hand_detection_confidence=0.5, min_tracking_confidence=0.5)
    tracker = vision.HandLandmarker.create_from_options(opts)

    def world_landmarks(frame, t_ms):
        import cv2

        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        res = tracker.detect_for_video(image, t_ms)
        if not res.hand_world_landmarks:
            return None
        return np.array([[p.x, p.y, p.z] for p in res.hand_world_landmarks[0]])

    return world_landmarks


def review(csv: Path, rerun: bool):
    import cv2

    rec = Recording(csv) if csv.exists() else Recording(Path(str(csv) + ".gz"))
    calib = rec.meta.get("cam_calib")
    sign = (calib or {}).get("mcp_sign", 1.0)
    frames = list(load_video(rec.path))
    t = np.array([f[0] for f in frames])
    fps = max(1.0, (len(t) - 1) / max(t[-1] - t[0], 1e-6))
    out = csv.with_name(video_paths(csv)[0].name.replace(".video.avi", ".review.mp4"))
    h, w = frames[0][1].shape[:2]
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    track = rerun_tracker() if rerun else None
    diffs, found_both, saved_found = [], 0, 0
    for k, (ts, frame, image_lm, world_lm, valid) in enumerate(frames):
        img = frame.copy()
        if valid:
            pts = [(int(x * w), int(y * h)) for x, y, _ in image_lm]
            for a, b in BONES:
                cv2.line(img, pts[a], pts[b], (0, 255, 0), 1, cv2.LINE_AA)
            for p in pts:
                cv2.circle(img, p, 3, (0, 255, 0), -1)
        img = cv2.flip(img, 1)                                  # mirrored like the live preview; text added after
        lines = [f"t = {ts:6.2f} s" + ("" if valid else "   NO HAND")]
        if valid and calib:
            pos = camlib.angles_to_pos(camlib.finger_angles(world_lm, sign), calib)
            lines.append("  ".join(f"{f[:2]} {v:.2f}" for f, v in zip(FINGERS, pos)))
        for i, line in enumerate(lines):
            cv2.putText(img, line, (10, 26 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(img, line, (10, 26 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
        writer.write(img)
        if track:
            again = track(frame, int(k * 1000 / fps) + 1)
            saved_found += valid
            if valid and again is not None:
                found_both += 1
                diffs.append(np.abs(camlib.finger_angles(again, sign) - camlib.finger_angles(world_lm, sign)))
    writer.release()
    print(f"{rec.name[:60]:60s} {len(frames)} frames -> {out.name}")
    if track and diffs:
        med = np.median(np.array(diffs), axis=0)
        print(f"    re-run: hand found again in {found_both}/{saved_found} frames; median difference from the saved "
              "angles: " + "  ".join(f"{f[:2]} {v:.1f}" for f, v in zip(FINGERS, med)) + "  (degrees; thumb: its own score)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--rerun", action="store_true", help="run the hand tracker again on the saved frames")
    a = ap.parse_args()
    takes = [t for p in a.paths for t in takes_in(p)]
    if not takes:
        raise SystemExit("No saved video found there (record with --save-video; older takes have none).")
    for csv in takes:
        review(csv, a.rerun)


if __name__ == "__main__":
    main()
