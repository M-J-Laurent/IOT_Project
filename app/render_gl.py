"""GPU renderer (pyqtgraph + OpenGL) for scene.LiveController - the default: the matplotlib version draws this
scene at ~9 frames/s, this one at the display rate (numbers: experiments/README.md)."""
from __future__ import annotations

import sys
import time

import numpy as np
import pyqtgraph.opengl as gl
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets


def _dashes(pts: np.ndarray, style: str) -> np.ndarray:
    """A polyline as separate dash pieces (OpenGL lines have no dash style): returns (2M, 3)."""
    n = 14 if style == "--" else 30
    duty = 0.6 if style == "--" else 0.25
    out = []
    for a, b in zip(pts[:-1], pts[1:]):
        for k in range(n):
            out += [a + (b - a) * (k / n), a + (b - a) * ((k + duty) / n)]
    return np.array(out)


class _Item:
    """One named scene item and the OpenGL object(s) that show it."""

    def __init__(self, view, kind):
        self.view, self.kind, self.objs = view, kind, {}

    def _obj(self, key, make):
        if key not in self.objs:
            self.objs[key] = make()
            self.view.addItem(self.objs[key])
        return self.objs[key]

    def hide(self):
        for o in self.objs.values():
            o.setVisible(False)

    def update(self, spec):
        kind = spec[0]
        if kind == "text":
            _, pos, text, size = spec
            if pos is None:
                return self.hide()
            o = self._obj("t", lambda: gl.GLTextItem(color=QtGui.QColor(0, 0, 0), font=QtGui.QFont("Helvetica", size)))
            o.setData(pos=np.asarray(pos, float), text=text)
            return o.setVisible(True)
        pts = np.asarray(spec[1], float)
        if len(pts) == 0:
            return self.hide()
        if kind == "mesh":
            _, _, faces, rgba, edge = spec
            tri = np.array([t for f in faces for t in ((f[0], f[1], f[2]), (f[0], f[2], f[3]))])
            o = self._obj("m", lambda: gl.GLMeshItem(smooth=False, glOptions="translucent", drawEdges=False))
            o.setMeshData(vertexes=pts, faces=tri, faceColors=np.tile(rgba, (len(tri), 1)))
            o.setVisible(True)
            if edge is not None:
                seg = np.array([pts[f[i]] for f in faces for k in range(4) for i in (k, (k + 1) % 4)])
                e = self._obj("e", lambda: gl.GLLinePlotItem(mode="lines", antialias=True, glOptions="translucent"))
                e.setData(pos=seg, color=edge, width=1.0)
                e.setVisible(True)
        elif kind == "line":
            _, _, rgba, width, style, marker = spec
            if len(pts) < 2:
                return self.hide()
            solid = style == "-"
            o = self._obj("l" + ("s" if solid else "d"), lambda: gl.GLLinePlotItem(
                mode="line_strip" if solid else "lines", antialias=True, glOptions="translucent"))
            for k, other in self.objs.items():
                if k.startswith("l") and other is not o:
                    other.setVisible(False)
            o.setData(pos=pts if solid else _dashes(pts, style), color=rgba, width=float(width))
            o.setVisible(True)
            if marker:  # joint dots (also keeps fingers visible where the driver only draws 1 px lines, e.g. macOS)
                m = self._obj("dots", lambda: gl.GLScatterPlotItem(pxMode=True, glOptions="translucent"))
                m.setData(pos=pts, color=rgba, size=float(marker + 4))
                m.setVisible(True)
        elif kind == "segments":
            _, _, rgba, width = spec
            o = self._obj("g", lambda: gl.GLLinePlotItem(mode="lines", antialias=True, glOptions="translucent"))
            o.setData(pos=pts, color=rgba, width=float(width))
            o.setVisible(True)
        elif kind == "points":
            _, _, rgba, size = spec
            o = self._obj("p", lambda: gl.GLScatterPlotItem(pxMode=True, glOptions="translucent"))
            o.setData(pos=pts, color=rgba, size=float(size))
            o.setVisible(True)


def run(ctl, duration: float | None = None, frames: int = 0, save: str | None = None, inject: dict | None = None,
        on_ready=None, recorder=None):
    """Show the window until it is closed (or for `duration` seconds / `frames` frames, for tests and benchmarks).
    on_ready() is called once the window is up and has drawn a frame - start the sensor stream there: creating the
    window and compiling shaders stalls Python for a few hundred ms, which must not happen while samples arrive.
    recorder (demo_record.py): attach(win, layout, view) once, key(name) -> True if it used the key, tick() per frame."""
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])

    class View(gl.GLViewWidget):
        def paintGL(self, *args, **kw):
            super().paintGL(*args, **kw)
            ctl.drawn()

        def keyPressEvent(self, ev):
            key = ev.key()
            if key == QtCore.Qt.Key.Key_Space:
                name = " "
            elif key in (QtCore.Qt.Key.Key_Return, QtCore.Qt.Key.Key_Enter):
                name = "enter"
            else:
                name = ev.text().lower()
            if name == "q" or key == QtCore.Qt.Key.Key_Escape:
                win.close()
            elif name and not (recorder and recorder.key(name)):
                ctl.on_key(name)

    win = QtWidgets.QWidget()
    win.setWindowTitle(ctl.title)
    win.resize(1100, 900)
    win.setStyleSheet("background: white; color: black;")
    layout = QtWidgets.QVBoxLayout(win)
    keys = QtWidgets.QLabel(ctl.keys_help)
    view = View()
    view.setBackgroundColor("w")
    view.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
    info = QtWidgets.QLabel("")
    mono = QtGui.QFont("Consolas" if sys.platform == "win32" else "Menlo", 9)
    mono.setStyleHint(QtGui.QFont.StyleHint.Monospace)
    info.setFont(mono)
    info.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.NoTextInteraction)
    layout.addWidget(keys)
    banner = QtWidgets.QLabel("")
    banner.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
    banner.setWordWrap(True)
    banner.setStyleSheet("font-size: 24px; font-weight: bold; color: #07223d; background: #fbf3dc; padding: 8px;")
    banner.setVisible(False)
    layout.addWidget(banner)
    layout.addWidget(view, stretch=1)
    layout.addWidget(info)
    if recorder:
        recorder.attach(win, layout, view)
    elevation, azimuth = ctl.camera
    view.setCameraPosition(distance=3.6 * ctl.extent, elevation=elevation, azimuth=azimuth)
    for end, rgba in (((1, 0, 0), (0.8, 0.2, 0.2, 1)), ((0, 1, 0), (0.2, 0.6, 0.2, 1)), ((0, 0, 1), (0.2, 0.3, 0.8, 1))):
        view.addItem(gl.GLLinePlotItem(pos=np.array([(0, 0, 0), end], float) * 0.04, color=rgba, width=2))  # X Y Z (Z up)

    items: dict[str, _Item] = {}
    state = {"n": 0, "extent": ctl.extent, "t0": time.perf_counter(), "info_t": 0.0}

    def tick():
        n = state["n"]
        if inject and str(n) in inject:
            ctl.on_key(inject[str(n)])
        scene, text = ctl.frame()
        for name, spec in scene.items():
            if name not in items:
                items[name] = _Item(view, spec[0])
            items[name].update(spec)
        for name, item in items.items():
            if name not in scene:
                item.hide()
        now = time.perf_counter()
        if now - state["info_t"] > 0.1:  # text at 10 Hz: it doesn't need 60 and laying it out costs time
            info.setText(text)
            state["info_t"] = now
        if ctl.extent != state["extent"]:
            state["extent"] = ctl.extent
            view.setCameraPosition(distance=3.6 * ctl.extent)
        message = ctl.banner() if hasattr(ctl, "banner") else ""
        if message != banner.text():
            banner.setText(message)
            banner.setVisible(bool(message))
        view.update()
        if recorder:
            recorder.tick()
        state["n"] += 1
        if (frames and state["n"] >= frames) or (duration and now - state["t0"] >= duration):
            timer.stop()
            info.setText(text)
            app.processEvents()
            if save:
                view.grabFramebuffer().save(save)  # the 3D view incl. text labels (QWidget.grab() misses those)
            win.close()

    timer = QtCore.QTimer()
    timer.setTimerType(QtCore.Qt.TimerType.PreciseTimer)
    timer.timeout.connect(tick)
    win.show()
    view.setFocus()
    if on_ready:  # one complete frame first (window, GL context, shaders, fonts), then start the data
        scene, text = ctl.frame()
        for name, spec in scene.items():
            items[name] = _Item(view, spec[0])
            items[name].update(spec)
        info.setText(text)
        warm = view.grabFramebuffer()  # forces the first real draw now
        del warm
        app.processEvents()
        on_ready()
        state["t0"] = time.perf_counter()
    timer.start(15)
    while win.isVisible():
        app.processEvents(QtCore.QEventLoop.ProcessEventsFlag.WaitForMoreEvents)
    timer.stop()
