"""matplotlib renderer for scene.LiveController: the original look, kept as a fallback (`--renderer mpl`) where
OpenGL isn't available. It is slow for this 3D scene (~9 frames/s on the test PC)."""
from __future__ import annotations

import time

import numpy as np


def run(ctl, duration: float | None = None, frames: int = 0, save: str | None = None, inject: dict | None = None,
        on_ready=None):
    import matplotlib

    if frames:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    for k in list(plt.rcParams):
        if k.startswith("keymap.") and k != "keymap.quit":
            plt.rcParams[k] = []

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(projection="3d")

    def limits():
        for setlim in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
            setlim(-ctl.extent, ctl.extent)

    limits()
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z up (m)")
    ax.view_init(elev=ctl.camera[0], azim=ctl.camera[1])
    try:  # title in the window bar, so it can't overlap the key help
        fig.canvas.manager.set_window_title(ctl.title)
    except Exception:
        pass
    fig.text(0.02, 0.97, ctl.keys_help, fontsize=9, va="top")
    info = fig.text(0.02, 0.02, "", family="monospace", fontsize=8, va="bottom")
    artists: dict = {}
    state = {"extent": ctl.extent, "n": 0, "t0": time.perf_counter()}

    def draw_item(name, spec):
        kind = spec[0]
        art = artists.get(name)
        if kind == "text":
            _, pos, text, size = spec
            if art is None:
                art = artists[name] = ax.text(0, 0, 0, text, fontsize=size, weight="bold" if size > 10 else "normal")
            art.set_visible(pos is not None)
            if pos is not None:
                art.set_position_3d(tuple(pos))
                art.set_text(text)
            return
        pts = np.asarray(spec[1], float)
        if kind == "mesh":
            _, _, faces, rgba, edge = spec
            verts = [pts[f] for f in faces] if len(pts) else []
            if art is None:
                if not verts:
                    return
                art = artists[name] = Poly3DCollection(verts, facecolor=rgba, edgecolor=edge if edge else "none")
                ax.add_collection3d(art)
            art.set_visible(bool(verts))
            if verts:
                art.set_verts(verts)
        elif kind in ("line", "segments"):
            rgba, width = spec[2], spec[3]
            style = spec[4] if kind == "line" else "-"
            marker = spec[5] if kind == "line" else 0
            if kind == "segments" and len(pts):  # NaNs break the polyline into separate pieces
                pts = np.insert(pts, np.arange(2, len(pts), 2), np.nan, axis=0)
            if art is None:
                art = artists[name] = ax.plot([], [], [])[0]
            if len(pts):
                art.set_data_3d(pts[:, 0], pts[:, 1], pts[:, 2])
            else:
                art.set_data_3d([], [], [])
            art.set_color(rgba)
            art.set_linewidth(width)
            art.set_linestyle(style)
            art.set_marker("o" if marker else "")
            art.set_markersize(marker or 1)
        elif kind == "points":
            _, _, rgba, size = spec
            if art is None:
                art = artists[name] = ax.scatter([], [], [], color=rgba, s=size * 4, depthshade=False)
            art._offsets3d = (pts[:, 0], pts[:, 1], pts[:, 2]) if len(pts) else ([], [], [])

    def update(_):
        n = state["n"]
        if inject and str(n) in inject:
            ctl.on_key(inject[str(n)])
        scene, text = ctl.frame()
        for name, spec in scene.items():
            draw_item(name, spec)
        for name, art in artists.items():
            if name not in scene:
                art.set_visible(False)
        info.set_text(text)
        if ctl.extent != state["extent"]:
            state["extent"] = ctl.extent
            limits()
        state["n"] += 1
        if duration and time.perf_counter() - state["t0"] >= duration and not frames:
            plt.close(fig)
        return []

    fig.canvas.mpl_connect("key_press_event", lambda evt: ctl.on_key(evt.key))
    fig.canvas.mpl_connect("draw_event", lambda evt: ctl.drawn())
    if on_ready:
        on_ready()
        state["t0"] = time.perf_counter()
    if frames:  # headless test: run N frames, save a picture
        for i in range(frames):
            time.sleep(0.03)
            update(i)
            fig.canvas.draw()
        if save:
            fig.savefig(save, dpi=90)
        plt.close(fig)
    else:
        anim = FuncAnimation(fig, update, interval=16, blit=False, cache_frame_data=False)  # noqa: F841
        plt.show()
