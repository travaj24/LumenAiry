"""Dock worker threads are stopped at close AND at interpreter exit.

What was wrong
--------------
``validation/gui/test_layout_shrink.py`` printed 13/13 passed and then the
process died at exit with 0xC0000409 in Qt ("QThread: Destroyed while
thread '' is still running"), on a loaded machine.  Offscreen, at that
script's exit, one QThread is still running: the wave-optics dock's startup
calibration worker (``_calib_worker``).  Two gaps let it live:

* ``main_window._shutdown_dock_workers`` (run from ``closeEvent``) looked
  only at the attributes ``_worker`` and ``_analysis_worker``, so it never
  stopped ``_calib_worker`` -- although that worker's own comment relies on
  the sweep;
* a script that exits without closing the window never runs ``closeEvent``.

Now the sweep stops a running ``QThread`` held under ANY attribute of a
dock widget or of the window, and ``MainWindow`` registers an exit hook (a
weak reference) that runs the sweep for a window that was never closed.
Headless: offscreen Qt platform; skipped where PySide6 is absent (CI).
"""
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
PySide6 = pytest.importorskip('PySide6')
from PySide6.QtCore import QThread, Qt  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication, QDockWidget, QMainWindow, QWidget)

_REPO = Path(__file__).resolve().parents[2]

try:
    from lumenairy.ui import main_window  # noqa: E402
    _MW_OK, _MW_SKIP = True, ''
except Exception as _e:          # GUI extra deps missing (matplotlib, ...)
    _MW_OK, _MW_SKIP = False, f'lumenairy.ui.main_window not importable: {_e}'


def _app():
    return QApplication.instance() or QApplication([])


class _LoopWorker(QThread):
    def run(self):
        while not self.isInterruptionRequested():
            self.msleep(5)


@pytest.mark.skipif(not _MW_OK, reason=_MW_SKIP)
@pytest.mark.parametrize('attr', ['_calib_worker', '_some_future_thread'])
def test_the_sweep_stops_a_worker_under_any_attribute(attr):
    """A dock worker named neither ``_worker`` nor ``_analysis_worker`` is
    stopped and joined (the published sweep returned [] and left it
    running)."""
    _app()
    win = QMainWindow()
    holder = QWidget()
    th = _LoopWorker()
    setattr(holder, attr, th)
    d = QDockWidget('t', win)
    d.setWidget(holder)
    win.addDockWidget(Qt.LeftDockWidgetArea, d)
    th.start()
    try:
        deadline = time.time() + 5
        while not th.isRunning() and time.time() < deadline:
            time.sleep(0.01)
        found = main_window._shutdown_dock_workers(win, per_worker_timeout_ms=5000)
        assert found == [th]
        assert not th.isRunning()
    finally:
        th.requestInterruption()
        th.wait(5000)


_EXIT_SCRIPT = textwrap.dedent('''
    import atexit, os, sys, time
    os.environ['QT_QPA_PLATFORM'] = 'offscreen'
    sys.path.insert(0, {repo!r})
    import types
    fake = types.ModuleType('pyvistaqt')
    class _Q:
        def __init__(self, *a, **k): pass
    fake.QtInteractor = _Q
    sys.modules.setdefault('pyvistaqt', fake)
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    import lumenairy.ui.layout_3d as m3
    m3.PYVISTAQT_AVAILABLE = False
    import lumenairy.ui.waveoptics_dock as wd
    from lumenairy.ui.main_window import MainWindow
    MainWindow._maybe_show_whats_new_on_startup = lambda self: None
    # a calibration that takes 3 s: still running when the script exits
    wd._local_asm_baseline_ms = lambda force=False, blocking=True: (time.sleep(3.0), 1.0)[1]
    state = {{}}
    def report():                 # registered FIRST, so it runs LAST
        th = state.get('th')
        print('WORKER RUNNING AT EXIT:', None if th is None else th.isRunning(), flush=True)
    atexit.register(report)
    win = MainWindow()
    dock = next(d.widget() for d in win.findChildren(
        __import__('PySide6.QtWidgets', fromlist=['QDockWidget']).QDockWidget)
        if isinstance(d.widget(), wd.WaveOpticsDock))
    dock._calib_worker = None
    dock._start_calibration(force=True)
    state['th'] = dock._calib_worker
    time.sleep(0.2)
    print('STARTED:', state['th'] is not None and state['th'].isRunning(), flush=True)
    sys.exit(0)                    # no close(): closeEvent never runs
''')


@pytest.mark.skipif(not _MW_OK, reason=_MW_SKIP)
def test_an_unclosed_window_joins_its_workers_at_exit(tmp_path):
    """End to end, in a child process: a MainWindow whose wave-optics
    calibration is still running when the script exits without closing the
    window.  The exit hook must join it before Python tears Qt down."""
    script = tmp_path / 'exit_with_worker.py'
    script.write_text(_EXIT_SCRIPT.format(repo=str(_REPO)), encoding='utf-8')
    r = subprocess.run([sys.executable, '-B', str(script)], capture_output=True,
                       stdin=subprocess.DEVNULL,
                       text=True, timeout=240, cwd=str(tmp_path),
                       env={**os.environ, 'QT_QPA_PLATFORM': 'offscreen'})
    out = r.stdout
    assert 'STARTED: True' in out, (r.returncode, out[-2000:], r.stderr[-2000:])
    assert 'WORKER RUNNING AT EXIT: False' in out, (out[-2000:], r.stderr[-2000:])
    assert r.returncode == 0, (r.returncode, r.stderr[-2000:])


@pytest.mark.skipif(not _MW_OK, reason=_MW_SKIP)
def test_a_deleted_thread_does_not_stop_the_sweep():
    """A QThread wrapper whose C++ object is gone raises RuntimeError on
    every call; met first, it used to abort the sweep and leave the running
    worker behind it."""
    shiboken6 = pytest.importorskip('shiboken6')
    _app()
    win = QMainWindow()
    holder = QWidget()
    dead = QThread()
    shiboken6.delete(dead)
    holder._a_dead_thread = dead               # met first
    live = _LoopWorker()
    holder._worker = live
    d = QDockWidget('t', win)
    d.setWidget(holder)
    win.addDockWidget(Qt.LeftDockWidgetArea, d)
    live.start()
    try:
        deadline = time.time() + 5
        while not live.isRunning() and time.time() < deadline:
            time.sleep(0.01)
        with pytest.raises(RuntimeError):
            dead.isRunning()                   # premise
        found = main_window._shutdown_dock_workers(win, per_worker_timeout_ms=5000)
        assert found == [live]
        assert not live.isRunning()
    finally:
        live.requestInterruption()
        live.wait(5000)
