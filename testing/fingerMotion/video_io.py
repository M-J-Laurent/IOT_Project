"""Camera video of a take, saved next to its recording so camera answers can be checked and redone later.

  <take>.video.avi   the camera frames as the camera gave them (not mirrored, nothing drawn on them), Motion-JPEG
  <take>.video.npz   per frame: t_rel_s (same clock as <take>.cam.csv: seconds from movement start), valid,
                     image_lm and world_lm (n, 21, 3): the hand landmarks the live camera tracker found

These show you. They stay in data/ and app/eval_runs/ (both gitignored) and shared/share.py does not copy them.
Play the .avi in any video player; it uses the take's average frame rate, the exact times are in the .npz.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

QUALITY = 95


def video_paths(take_csv: Path) -> tuple[Path, Path]:
    name = Path(take_csv).name
    for end in (".video.avi", ".video.npz", ".csv.gz", ".csv"):
        if name.endswith(end):
            name = name[: -len(end)]
            break
    folder = Path(take_csv).parent
    return folder / f"{name}.video.avi", folder / f"{name}.video.npz"


def pack(frame_bgr, image_lm=None, world_lm=None) -> dict:
    """What the camera thread keeps per frame: compressed at once, so a long take fits in memory."""
    import cv2

    empty = np.full((21, 3), np.nan, np.float32)
    return dict(jpg=cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, QUALITY])[1],
                image_lm=empty if image_lm is None else np.asarray(image_lm, np.float32),
                world_lm=empty if world_lm is None else np.asarray(world_lm, np.float32))


def save_video(take_csv: Path, frames: list) -> Path | None:
    """frames: [(t_rel_s, valid, pack(...)), ...] in time order."""
    import cv2

    if len(frames) < 2:
        return None
    avi, npz = video_paths(take_csv)
    t = np.array([f[0] for f in frames], float)
    fps = max(1.0, (len(t) - 1) / max(t[-1] - t[0], 1e-6))
    first = cv2.imdecode(frames[0][2]["jpg"], cv2.IMREAD_COLOR)
    writer = cv2.VideoWriter(str(avi), cv2.VideoWriter_fourcc(*"MJPG"), fps, (first.shape[1], first.shape[0]))
    if not writer.isOpened():
        print(f"  WARNING: could not write {avi.name}; the take itself is saved")
        return None
    writer.set(cv2.VIDEOWRITER_PROP_QUALITY, QUALITY)
    for _, _, item in frames:
        writer.write(cv2.imdecode(item["jpg"], cv2.IMREAD_COLOR))
    writer.release()
    np.savez_compressed(npz, t_rel_s=t, valid=np.array([f[1] for f in frames], bool),
                        image_lm=np.stack([f[2]["image_lm"] for f in frames]),
                        world_lm=np.stack([f[2]["world_lm"] for f in frames]))
    return avi


def load_video(take_csv: Path):
    """Yields (t_rel_s, frame BGR, saved image_lm, saved world_lm, saved valid)."""
    import cv2

    avi, npz = video_paths(take_csv)
    if not avi.exists() or not npz.exists():
        raise FileNotFoundError(f"no saved video for {Path(take_csv).name}")
    d = np.load(npz)
    cap = cv2.VideoCapture(str(avi))
    for k in range(len(d["t_rel_s"])):
        ok, frame = cap.read()
        if not ok:
            break
        yield float(d["t_rel_s"][k]), frame, d["image_lm"][k], d["world_lm"][k], bool(d["valid"][k])
    cap.release()
