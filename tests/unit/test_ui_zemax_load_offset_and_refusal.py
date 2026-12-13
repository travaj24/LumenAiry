"""The designer's File > Open on a .zmx (s1-apertures step 1, ruling 3).

Two behaviours, with no keyword in the UI:

* an off-axis SOURCE (a pure decenter between the object and the first lens
  surface) loads: the loader returns the centred prescription and
  ``object_offset_m``;
* a refused geometry (a lens-to-lens decenter) shows the loader's refusal
  text in the UI's message box, not a traceback.

``MainWindow._load_file`` already catches the exception and shows
``str(e)``; these tests pin that for the two cases without building the
window (headless: QT_QPA_PLATFORM=offscreen; the dialog and the message box
are replaced).  Skipped when the [gui] extra is not installed.
"""
import os
import tempfile
import types

import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
main_window = pytest.importorskip('lumenairy.ui.main_window')

from .test_zemax_loader_keeps_file_records import _two_singlets  # noqa: E402
from .test_zemax_loader_object_offset import _insert_cb  # noqa: E402


class _Model:
    wavelength_nm = 1310.0

    def __init__(self):
        self.loaded = None

    def load_prescription(self, rx, wv):
        self.loaded = (rx, wv)


def _fake_window():
    win = types.SimpleNamespace()
    win.model = _Model()
    win._suppress_dirty_marking = False
    win.status = []
    win.status_label = types.SimpleNamespace(setText=win.status.append)
    win.paths = []
    win._set_current_path = win.paths.append
    return win


def _open(monkeypatch, lines):
    fd, path = tempfile.mkstemp(suffix='.zmx', text=True)
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    shown = []
    monkeypatch.setattr(main_window.QFileDialog, 'getOpenFileName',
                        staticmethod(lambda *a, **k: (path, '')))
    monkeypatch.setattr(main_window.QMessageBox, 'critical',
                        staticmethod(lambda *a, **k: shown.append(a)))
    win = _fake_window()
    try:
        main_window.MainWindow._load_file(win)
    finally:
        os.unlink(path)
    return win, shown


@pytest.mark.filterwarnings('ignore::UserWarning')
def test_an_off_axis_source_loads_without_a_keyword(monkeypatch):
    win, shown = _open(monkeypatch, _insert_cb(_two_singlets(), 2, {2: 0.6}))
    assert shown == []
    rx, _wv = win.model.loaded
    assert rx['object_offset_m'] == (0.0, pytest.approx(-0.6e-3, rel=1e-12))
    assert win.status and win.status[-1].startswith('Loaded')


@pytest.mark.filterwarnings('ignore::UserWarning')
def test_a_refused_geometry_shows_the_refusal_text(monkeypatch):
    win, shown = _open(monkeypatch, _insert_cb(_two_singlets(), 4, {2: 0.6}))
    assert win.model.loaded is None
    (args,) = shown
    title, text = args[1], args[2]
    assert title == 'Error'
    assert 'off the axis of the first lens surface' in text
    assert 'ignore_lens_decenter_tilt=True' in text
    assert 'Traceback' not in text
