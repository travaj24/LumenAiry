"""
MainWindow — LumenAiry Designer application shell.

Author: Andrew Traverso
"""

from PySide6.QtCore import Qt, QTimer, QObject, QEvent
from PySide6.QtWidgets import (
    QMainWindow, QDockWidget, QToolBar, QFileDialog,
    QMessageBox, QLabel, QApplication, QInputDialog,
    QListWidget, QListWidgetItem, QWidget, QVBoxLayout,
    QHBoxLayout, QPushButton, QDialog,
)
from PySide6.QtGui import QAction, QColor, QPalette, QKeySequence

import json
import os
import numpy as np

from .model import SystemModel, Element, SurfaceRow, SourceDefinition
from .element_table import ElementTableEditor
from .layout_2d import Layout2DView
from .analysis import SpotDiagramWidget, SystemSummaryWidget
from .optimizer_dock import OptimizerDock
from .rayfan_dock import RayFanDock
from .layout_3d import Layout3DView
from .tolerance_dock import ToleranceDock
from .waveoptics_dock import WaveOpticsDock
from .glass_map_dock import GlassMapDock
from .slider_dock import SliderDock
from .library_dock import LibraryDock
from .zernike_dock import ZernikeDock
from .diagnostics import DiagnosticsDock, DiagnosticsBadge, diag
from .workspace import (
    WorkspaceBar, WorkspaceManager, ManageWorkspaceDialog,
    PinnedDocksDialog, default_dock_titles,
)


def _shutdown_dock_workers(window, per_worker_timeout_ms=2000):
    """v5.17 audit P2-38: app-wide version of coronagraph_dock's
    v5.4.2 'C1' close guard, run from MainWindow.closeEvent.

    QDockWidget.closeEvent does NOT fire for docked (non-floating)
    docks on application quit, so even a per-dock guard never runs
    then; without this sweep, quitting mid-run destroys the window
    while worker QThreads are alive -> 'QThread: Destroyed while
    thread is still running' hard abort (and a possibly truncated
    output file).  Every analysis dock stores its background thread
    on ``_worker`` (coherence_dock additionally ``_analysis_worker``),
    so one central sweep here replaces per-dock closeEvent copies.
    Interruption is requested on ALL running workers first so they
    wind down in parallel, then each is waited on (bounded).

    Every attribute of every dock widget (and of the window) that holds a
    running ``QThread`` is swept, whatever its name: the sweep used to
    look only at ``_worker`` / ``_analysis_worker`` and so never stopped
    the wave-optics dock's startup calibration thread (``_calib_worker``),
    the thread left running at exit in the 13/13-then-0xC0000409 GUI
    check.

    Each thread is handled on its own: a wrapper whose C++ object is
    already gone raises ``RuntimeError`` on every call, and that used to
    abort the whole sweep (``closeEvent`` swallowed it), leaving every later
    worker running.  Not seen: threads held only inside lists or dicts, or
    by widgets nested below a dock's top widget.

    Returns the list of workers that were running (for tests).
    """
    from PySide6.QtCore import QThread

    def _running(th):
        try:
            return th.isRunning()
        except RuntimeError:            # the C++ object is already deleted
            return False

    workers = []
    owners = [window] + [d.widget() for d in window.findChildren(QDockWidget)]
    for w in owners:
        if w is None:
            continue
        for th in list(vars(w).values()):
            if (isinstance(th, QThread) and _running(th)
                    and all(th is not x for x in workers)):
                workers.append(th)
    for th in workers:
        try:
            th.requestInterruption()
        except RuntimeError:
            pass
    for th in workers:
        try:
            th.wait(int(per_worker_timeout_ms))
        except RuntimeError:
            pass
    return workers


def _register_exit_sweep(window, timeout_ms=10000):
    """At interpreter exit, stop and join the dock workers of ``window``
    if it still exists (it was never closed).  The bound is longer than the
    close-time one: the process is ending, and a worker destroyed while
    running aborts it."""
    import atexit
    import weakref
    ref = weakref.ref(window)

    def _sweep():
        w = ref()
        if w is None:
            return
        try:
            _shutdown_dock_workers(w, per_worker_timeout_ms=timeout_ms)
        except Exception:
            pass

    atexit.register(_sweep)
    return _sweep


class MainWindow(QMainWindow):
    """LumenAiry Designer main application window."""

    def __init__(self):
        super().__init__()
        # A script (or test) that exits without closing the window never
        # runs closeEvent, so its dock workers were destroyed while running
        # ('QThread: Destroyed while thread is still running', 0xC0000409).
        # Sweep them at interpreter exit too; a weak reference, so the hook
        # keeps no window alive.
        _register_exit_sweep(self)
        self.setWindowTitle('LumenAiry Designer')
        self.setMinimumSize(1200, 700)
        self.setCorner(Qt.TopLeftCorner, Qt.LeftDockWidgetArea)
        self.setCorner(Qt.BottomLeftCorner, Qt.BottomDockWidgetArea)
        self.setCorner(Qt.TopRightCorner, Qt.RightDockWidgetArea)
        self.setCorner(Qt.BottomRightCorner, Qt.BottomDockWidgetArea)
        self.setDockNestingEnabled(True)

        # ── Model ──
        self.model = SystemModel()

        # File tracking for the window title.  Set by the load/save
        # paths.  `_dirty` flips True on system_changed and is cleared
        # again by save / load / new.  `_suppress_dirty_marking` is
        # raised during programmatic state changes (load_prescription,
        # restore_state) so they don't immediately mark dirty.
        self._current_path = None
        self._dirty = False
        self._suppress_dirty_marking = False
        # Drag-and-drop file open: handled by dragEnterEvent/dropEvent.
        self.setAcceptDrops(True)

        # ── Central widget: element table ──
        self.element_editor = ElementTableEditor(self.model)
        # 3.7.6: removed ``setMaximumHeight(350)``.  The cap was the
        # root cause of "layout dock won't shrink when docked": when
        # the user dragged the splitter between the top dock area
        # and the central area UP to shrink the 2D / 3D layout, the
        # freed vertical space wanted to flow into the central
        # widget -- but it was capped at 350 px, so the freed space
        # had nowhere to go and Qt refused to move the splitter at
        # all.  Removing the cap lets the element table grow into
        # the freed space naturally; the table has its own internal
        # scrollbar so excess rows don't push the layout open.
        self.setCentralWidget(self.element_editor)

        # ── Docks ──
        self._create_docks()
        # 3.7.6: capture the freshly-built default dock geometry
        # BEFORE any persisted workspace state is restored.  This
        # snapshot powers the View ▸ Reset to Default Layout menu
        # item; restoring it un-floats / re-tabs / re-sizes every
        # dock back to first-launch state without restarting the
        # application.
        self._default_layout_state = bytes(self.saveState().data())
        self._build_menus()
        # Workspace bar sits above the main toolbar; _build_toolbar runs
        # AFTER so its toolbar lands on a new row underneath.
        self._build_workspace_bar()
        self._build_toolbar()
        self._install_shortcuts()
        self._init_workspaces()

        # Ctrl+K / Ctrl+Shift+P command palette: indexed at click time
        # so any later menu changes are reflected on next open.
        try:
            from .command_palette import install_command_palette
            install_command_palette(self)
        except Exception:
            pass

        # ── Status bar ──
        self.status_label = QLabel('Ready')
        self.statusBar().addWidget(self.status_label, stretch=1)

        # Permanent right-aligned metrics: EFL / BFL / F# / EPD / wavelength.
        # Always visible regardless of which workspace tab is active --
        # users keep an eye on the design's headline numbers without
        # opening System Data.
        self.metric_efl  = QLabel('EFL —')
        self.metric_bfl  = QLabel('BFL —')
        self.metric_fnum = QLabel('f/# —')
        self.metric_epd  = QLabel('EPD —')
        self.metric_wv   = QLabel('λ —')
        # 3.6: clickable metrics raise the System Data dock so users
        # can drill from the headline numbers to the full table.
        for w in (self.metric_efl, self.metric_bfl, self.metric_fnum,
                  self.metric_epd, self.metric_wv):
            w.setStyleSheet(
                'padding: 0 8px; QLabel:hover { color: #5cb8ff; }')
            w.setToolTip('Click to open System Data')
            w.setCursor(Qt.PointingHandCursor)
            w.mousePressEvent = (
                lambda _e=None: self._show_and_raise(self.summary_dock))
            self.statusBar().addPermanentWidget(w)

        # Diagnostics badge on the right of the status bar.
        self.diag_badge = DiagnosticsBadge(self)
        self.diag_badge.clicked.connect(
            lambda: self._show_and_raise(self.diagnostics_dock))
        self.statusBar().addPermanentWidget(self.diag_badge)

        self.model.system_changed.connect(self._update_status)
        self.model.system_changed.connect(self._mark_dirty)
        self._refresh_window_title()
        self._update_status()  # populate metrics with the initial model state
        # Seed the Welcome dock's recent-files list from QSettings.
        try:
            self.welcome_widget.set_recent_files(self._recent_files())
        except Exception:
            pass
        # 3.7.9: trace_ready handler moved into _on_trace_ready
        # (wired below) so it can also clear the busy cursor /
        # progress indicator that _on_trace_started raises.

        # Undo/redo: the toolbar actions are wired later; this signal
        # keeps them enabled/disabled correctly.
        self.model.history_changed.connect(self._on_history_changed)

        # ── Autosave: debounce to 1s after the last change -----------
        self._autosave_timer = QTimer(self)
        self._autosave_timer.setSingleShot(True)
        self._autosave_timer.setInterval(1000)
        self._autosave_timer.timeout.connect(self.model.autosave_session)
        self.model.system_changed.connect(self._autosave_timer.start)

        # ── 3.7.9: debounced auto-retrace ----------------------------
        # The model's ``auto_retrace_mode`` pref has existed since
        # 3.x but was never wired -- traces only ran when the user
        # explicitly pressed Ctrl+T or clicked the toolbar's
        # Retrace.  Wire it now: every system_changed kicks a 200 ms
        # one-shot; if no further change arrives, ``model.retrace()``
        # runs.  Slider drags / rapid keystrokes coalesce into one
        # trace at the end of the edit.  ``auto_retrace_mode='manual'``
        # in the pref still suppresses the auto-fire path.
        self._auto_retrace_timer = QTimer(self)
        self._auto_retrace_timer.setSingleShot(True)
        self._auto_retrace_timer.setInterval(200)
        self._auto_retrace_timer.timeout.connect(self._do_auto_retrace)
        self.model.system_changed.connect(self._auto_retrace_timer.start)
        # ``trace_started`` shows the busy indicator immediately;
        # ``trace_ready`` (already wired above) clears it via the
        # status_label update.
        self.model.trace_started.connect(self._on_trace_started)
        self.model.trace_ready.connect(self._on_trace_ready)

        # 3.6: deferred What's-New popup, fires once per release.
        # Wrapped in QTimer.singleShot so the main window paints
        # before the modal appears.
        QTimer.singleShot(400, self._maybe_show_whats_new_on_startup)

        # Track the last-used insert type so Ctrl+R can repeat it.
        self._last_insert_action = None

        # Remember what the user was doing for Ctrl+R ("Repeat last
        # insert") -- set in each _ins_* method below.
        # Value should be a callable with no arguments.

    def showEvent(self, event):
        """After the window is shown, resize bottom docks to be compact."""
        super().showEvent(event)
        # Give more space to the top docks (layout) and less to the bottom
        try:
            self.resizeDocks(
                [self.layout_dock, self.optimizer_dock],
                [400, 150],
                Qt.Vertical,
            )
        except Exception:
            pass

    def _create_docks(self):
        def dock(title, widget, area, name):
            d = QDockWidget(title, self)
            d.setObjectName(name)
            d.setWidget(widget)
            # 3.7.6: drop the dock widget's own minimum to 0.  Even
            # after the contained widget reports a tiny minimum
            # (Layout2DView / Layout3DView), the QDockWidget itself
            # still carries a default minimum derived from its
            # title-bar + widget sizeHint -- which a docked splitter
            # respects as a hard floor.  Setting (0, 0) here is what
            # lets users actually drag the dock splitter below the
            # widget's natural width when the layouts are docked.
            d.setMinimumSize(0, 0)
            # Allow floating (pop out) + closing.  Users with big
            # simulations tend to want Wave Optics or Spot Diagram on
            # a separate monitor.
            d.setFeatures(QDockWidget.DockWidgetMovable
                          | QDockWidget.DockWidgetFloatable
                          | QDockWidget.DockWidgetClosable)
            self.addDockWidget(area, d)
            return d

        self.layout_view = Layout2DView(self.model)
        self.layout_dock = dock('2D Layout', self.layout_view, Qt.TopDockWidgetArea, 'layout')

        self.layout3d_view = Layout3DView(self.model)
        self.layout3d_dock = dock('3D Layout', self.layout3d_view, Qt.TopDockWidgetArea, 'layout3d')

        # 3.6.1: forward element-table row selection to the layout
        # views so a click in the table highlights the corresponding
        # element in 2D / 3D.  The reverse direction (layout-click ->
        # table) was already plumbed via SystemModel.element_selected.
        self.element_editor.element_selected_in_table.connect(
            self.layout_view.set_selected_element)
        self.element_editor.element_selected_in_table.connect(
            self.layout3d_view.set_selected_element)

        # 3.6.1 (Stage C.2): OSLO-style "attach slider".  Right-click
        # any numeric cell in the surface sub-table and pick "Attach
        # slider to this parameter…" -- the SystemModel adds the
        # variable, the editor emits this signal, and we raise +
        # pulse the new slider.
        self.element_editor.slider_attach_requested.connect(
            self._on_slider_attach)

        self.spot_widget = SpotDiagramWidget(self.model)
        self.spot_dock = dock('Spot Diagram', self.spot_widget, Qt.RightDockWidgetArea, 'spot')

        self.summary_widget = SystemSummaryWidget(self.model)
        self.summary_dock = dock('System Data', self.summary_widget, Qt.RightDockWidgetArea, 'summary')

        self.rayfan_widget = RayFanDock(self.model)
        self.rayfan_dock = dock('Ray Fan / OPD', self.rayfan_widget, Qt.RightDockWidgetArea, 'rayfan')

        self.glassmap_widget = GlassMapDock(self.model)
        self.glassmap_dock = dock('Glass Map', self.glassmap_widget, Qt.RightDockWidgetArea, 'glassmap')

        self.library_widget = LibraryDock(self.model)
        self.library_dock = dock('Library', self.library_widget, Qt.RightDockWidgetArea, 'library')

        self.optimizer_widget = OptimizerDock(self.model)
        self.optimizer_dock = dock('Optimizer', self.optimizer_widget, Qt.BottomDockWidgetArea, 'optimizer')

        self.slider_widget = SliderDock(self.model)
        self.slider_dock = dock('Sliders', self.slider_widget, Qt.BottomDockWidgetArea, 'sliders')

        self.tolerance_widget = ToleranceDock(self.model)
        self.tolerance_dock = dock('Tolerance', self.tolerance_widget, Qt.BottomDockWidgetArea, 'tolerance')

        self.waveoptics_widget = WaveOpticsDock(self.model)
        self.waveoptics_dock = dock('Wave Optics', self.waveoptics_widget, Qt.BottomDockWidgetArea, 'waveoptics')

        self.zernike_widget = ZernikeDock(self.model)
        self.zernike_dock = dock('Zernike', self.zernike_widget, Qt.BottomDockWidgetArea, 'zernike')

        # Snapshots dock: A/B comparison of named designs.
        from .snapshots_dock import SnapshotsDock
        self.snapshots_widget = SnapshotsDock(self.model)
        self.snapshots_dock = dock('Snapshots', self.snapshots_widget,
                                    Qt.RightDockWidgetArea, 'snapshots')

        # ---- New analysis docks (through-focus, PSF/MTF, sensitivity,
        # interferometry, phase retrieval, field browser).  All float
        # in the bottom-docks tab group with the other analysis tools.
        from .through_focus_dock import ThroughFocusDock
        self.through_focus_widget = ThroughFocusDock(self.model)
        self.through_focus_dock = dock(
            'Through-focus', self.through_focus_widget,
            Qt.BottomDockWidgetArea, 'through_focus')

        # Caustic diagnostic dock (3.5.9) — wraps caustic_diagnostic +
        # plot_caustic_diagnostic from the core (3.5.4).  Ships in the
        # Analysis workspace by default; useful for debugging through-
        # focus oddities where the geometric caustic doesn't sit where
        # the wave-optics PSF claims focus is.
        from .caustic_dock import CausticDock
        self.caustic_widget = CausticDock(self.model)
        self.caustic_dock = dock(
            'Caustic diagnostic', self.caustic_widget,
            Qt.BottomDockWidgetArea, 'caustic')

        # 3.6: five new specialty docks landing the bulk of the
        # remaining library coverage (Richards-Wolf vector
        # diffraction, Köhler partial coherence, Shack-Hartmann
        # sensing, LG aberration tensor, thin-grating efficiency).
        # All ride in the appropriate workspace via DEFAULT_WORKSPACES.
        from .richards_wolf_dock import RichardsWolfDock
        self.richards_wolf_widget = RichardsWolfDock(self.model)
        self.richards_wolf_dock = dock(
            'Richards-Wolf focus', self.richards_wolf_widget,
            Qt.BottomDockWidgetArea, 'richards_wolf')

        from .coherence_dock import CoherenceDock
        self.coherence_widget = CoherenceDock(self.model)
        self.coherence_dock = dock(
            'Partial coherence (Köhler)', self.coherence_widget,
            Qt.BottomDockWidgetArea, 'coherence')

        from .shack_hartmann_dock import ShackHartmannDock
        self.sh_widget = ShackHartmannDock(self.model)
        self.sh_dock = dock(
            'Shack-Hartmann', self.sh_widget,
            Qt.BottomDockWidgetArea, 'shack_hartmann')

        from .lg_aberration_dock import LGAberrationDock
        self.lg_widget = LGAberrationDock(self.model)
        self.lg_dock = dock(
            'LG aberration tensor', self.lg_widget,
            Qt.BottomDockWidgetArea, 'lg_aberration')

        from .thin_grating_dock import ThinGratingDock
        self.thin_grating_widget = ThinGratingDock(self.model)
        self.thin_grating_dock = dock(
            'Thin grating', self.thin_grating_widget,
            Qt.BottomDockWidgetArea, 'thin_grating')

        from .psf_mtf_dock import PSFMTFDock
        self.psfmtf_widget = PSFMTFDock(self.model)
        self.psfmtf_dock = dock(
            'PSF / MTF', self.psfmtf_widget,
            Qt.BottomDockWidgetArea, 'psfmtf')

        from .sensitivity_dock import SensitivityDock
        self.sensitivity_widget = SensitivityDock(self.model)
        self.sensitivity_dock = dock(
            'Sensitivity', self.sensitivity_widget,
            Qt.BottomDockWidgetArea, 'sensitivity')

        from .interferometry_dock import InterferometryDock
        self.interferometry_widget = InterferometryDock(self.model)
        self.interferometry_dock = dock(
            'Interferometry', self.interferometry_widget,
            Qt.BottomDockWidgetArea, 'interferometry')

        from .phase_retrieval_dock import PhaseRetrievalDock
        self.phase_retrieval_widget = PhaseRetrievalDock(self.model)
        self.phase_retrieval_dock = dock(
            'Phase Retrieval', self.phase_retrieval_widget,
            Qt.BottomDockWidgetArea, 'phase_retrieval')

        # v5.4 audit P1-B: Wavefront map dock surfaces plot_wavefront()
        # with OPD-source / units / aperture-overlay controls and a
        # live optimiser-iteration hook.
        from .wavefront_map_dock import WavefrontMapDock
        self.wavefront_map_widget = WavefrontMapDock(self.model)
        self.wavefront_map_dock = dock(
            'Wavefront map', self.wavefront_map_widget,
            Qt.BottomDockWidgetArea, 'wavefront_map')

        # v5.4 audit P1-A: AO closed-loop dock surfaces ao_closed_loop()
        # with DM / WFS / leaky-integrator controls + residual plot.
        from .ao_dock import AOClosedLoopDock
        self.ao_widget = AOClosedLoopDock(self.model)
        self.ao_dock = dock(
            'AO closed loop', self.ao_widget,
            Qt.BottomDockWidgetArea, 'ao_closed_loop')

        # v5.4 audit P1-C: Coronagraph workflow dock surfaces the
        # 4-stop chain (apodised pupil -> Lyot focal mask -> Lyot stop
        # -> image plane) with live contrast-curve plot.
        from .coronagraph_dock import CoronagraphDock
        self.coronagraph_widget = CoronagraphDock(self.model)
        self.coronagraph_dock = dock(
            'Coronagraph workflow', self.coronagraph_widget,
            Qt.BottomDockWidgetArea, 'coronagraph')

        # v5.4 audit P2-A: Algebra operator-chain inspector dock --
        # surfaces lumenairy.algebra (8 operator kinds) with tree view,
        # ABCD display, save/load chain, and "from prescription"
        # ergonomic populator.
        from .algebra_dock import AlgebraDock
        self.algebra_widget = AlgebraDock(self.model)
        self.algebra_dock_widget = dock(
            'Operator algebra', self.algebra_widget,
            Qt.BottomDockWidgetArea, 'algebra')

        # v5.4 audit P2-D: Coatings stack design dock -- surfaces
        # elements/coatings.py with stack editor, substrate dropdown,
        # R(lambda) sweep, and AR / Bragg-HR quick templates.
        from .coatings_dock import CoatingsDock
        self.coatings_widget = CoatingsDock(self.model)
        self.coatings_dock = dock(
            'Thin-film coatings', self.coatings_widget,
            Qt.BottomDockWidgetArea, 'coatings')

        # v5.4 audit P2-B: Log viewer dock -- displays library
        # telemetry from the v5.3.2 _logging hooks (per-Newton, per-
        # scipy-iter, per-MC-trial) with level + module filter, pause,
        # find, and CSV save.
        from .log_viewer_dock import LogViewerDock
        self.log_viewer_widget = LogViewerDock(self.model)
        self.log_viewer_dock = dock(
            'Log viewer', self.log_viewer_widget,
            Qt.BottomDockWidgetArea, 'log_viewer')

        # v5.4 audit P3-C: Chebyshev freeform fit tool -- lets users
        # fit measured z(x, y) profilometer / interferometer data to
        # 2-D Chebyshev polynomials and emit the coefficient dict in
        # the lumenairy.elements.freeform.surface_sag_chebyshev
        # canonical format.
        from .chebyshev_fit_dock import ChebyshevFitDock
        self.chebyshev_fit_widget = ChebyshevFitDock(self.model)
        self.chebyshev_fit_dock = dock(
            'Chebyshev fit', self.chebyshev_fit_widget,
            Qt.BottomDockWidgetArea, 'chebyshev_fit')

        from .field_browser_dock import FieldBrowserDock
        self.field_browser_widget = FieldBrowserDock(self.model)
        self.field_browser_dock = dock(
            'Field Browser', self.field_browser_widget,
            Qt.RightDockWidgetArea, 'field_browser')

        # Materials dock: Glass Map + User Library in a single tabbed
        # container.  We keep the individual docks alive (and in the
        # View menu) for users who prefer the split layout.
        from .materials_dock import MaterialsDock
        self.materials_widget = MaterialsDock(self.model)
        self.materials_dock = dock(
            'Materials', self.materials_widget,
            Qt.RightDockWidgetArea, 'materials')

        # Multi-configuration designer.
        from .multiconfig_dock import MultiConfigDock
        self.multiconfig_widget = MultiConfigDock(self.model)
        self.multiconfig_dock = dock(
            'Multi-Config', self.multiconfig_widget,
            Qt.BottomDockWidgetArea, 'multiconfig')

        # Ghost-path analyzer (double-bounce intensity estimates).
        from .ghost_dock import GhostDock
        self.ghost_widget = GhostDock(self.model)
        self.ghost_dock = dock(
            'Ghost Analysis', self.ghost_widget,
            Qt.BottomDockWidgetArea, 'ghost')

        # Jones-pupil 2x4 visualization for polarization analysis.
        from .jones_pupil_dock import JonesPupilDock
        self.jones_pupil_widget = JonesPupilDock(self.model)
        self.jones_pupil_dock = dock(
            'Jones Pupil', self.jones_pupil_widget,
            Qt.RightDockWidgetArea, 'jones_pupil')

        # Footprint plot — ray bundle outline drawn on each surface.
        from .footprint_dock import FootprintDock
        self.footprint_widget = FootprintDock(self.model)
        self.footprint_dock = dock(
            'Footprint', self.footprint_widget,
            Qt.BottomDockWidgetArea, 'footprint')

        # Distortion plot — chief-ray distortion vs field + grid.
        from .distortion_dock import DistortionDock
        self.distortion_widget = DistortionDock(self.model)
        self.distortion_dock = dock(
            'Distortion', self.distortion_widget,
            Qt.BottomDockWidgetArea, 'distortion')

        # Spot-vs-field — array of spot diagrams across configured fields.
        from .spot_field_dock import SpotFieldDock
        self.spot_field_widget = SpotFieldDock(self.model)
        self.spot_field_dock = dock(
            'Spot vs Field', self.spot_field_widget,
            Qt.BottomDockWidgetArea, 'spot_field')

        # Diagnostics dock: hidden by default; the status-bar badge
        # surfaces when there is something to look at.
        self.diagnostics_widget = DiagnosticsDock()
        self.diagnostics_dock = dock(
            'Diagnostics', self.diagnostics_widget,
            Qt.BottomDockWidgetArea, 'diagnostics')
        self.diagnostics_dock.hide()

        # Embedded Python REPL: model, np, plt, result, wave pre-bound.
        from .repl_dock import ReplDock
        self.repl_widget = ReplDock(self.model)
        self.repl_dock = dock(
            'Python', self.repl_widget,
            Qt.BottomDockWidgetArea, 'repl')
        # Stream wave-optics results into the REPL after each run.
        self.waveoptics_widget.run_finished.connect(
            self.repl_widget.set_wave_result)

        # 3.6: route the focal-plane field into the Shack-Hartmann
        # dock so the user doesn't have to manually re-import.
        def _push_field_to_sh(result):
            try:
                planes = result.get('planes') if isinstance(result, dict) else None
                if planes:
                    last = planes[-1]
                    self.sh_widget.set_field(last['field'], last['dx'])
            except Exception:
                pass
        self.waveoptics_widget.run_finished.connect(_push_field_to_sh)

        # Welcome panel: empty-state guidance with quick-start actions
        # and a recent-files list.  Default in the Design workspace.
        from .welcome_dock import WelcomeDock
        self.welcome_widget = WelcomeDock()
        self.welcome_dock = dock(
            'Welcome', self.welcome_widget,
            Qt.RightDockWidgetArea, 'welcome')
        self.welcome_widget.open_path_requested.connect(self._open_recent)
        self.welcome_widget.open_demo_requested.connect(self._open_demo)
        self.welcome_widget.insert_singlet_requested.connect(
            self._ins_plano_convex)
        self.welcome_widget.insert_achromat_requested.connect(
            lambda: self._ins_thorlabs('AC254-100-C'))
        self.welcome_widget.browse_library_requested.connect(
            lambda: self._show_and_raise(self.library_dock))
        self.welcome_widget.show_shortcuts_requested.connect(
            self._show_shortcuts)
        self.welcome_widget.show_repl_requested.connect(
            lambda: self._show_and_raise(self.repl_dock))
        # 3.7.9: Welcome dock example-design buttons reuse the
        # same template builders as Insert > From Template.
        self.welcome_widget.insert_template_requested.connect(
            self._ins_template)

        # When the wave-optics dock finishes a run, hand the focal-plane
        # field to the Zernike dock so its decompose button operates on
        # a real (unwrapped, reference-sphere-subtracted) OPD map.
        self.waveoptics_widget.run_finished.connect(
            self._populate_zernike_from_waveoptics)

        # Tab groups
        self.tabifyDockWidget(self.spot_dock, self.summary_dock)
        self.tabifyDockWidget(self.summary_dock, self.rayfan_dock)
        self.tabifyDockWidget(self.rayfan_dock, self.glassmap_dock)
        self.tabifyDockWidget(self.glassmap_dock, self.library_dock)
        self.spot_dock.raise_()

        self.tabifyDockWidget(self.layout_dock, self.layout3d_dock)
        self.layout_dock.raise_()

        self.tabifyDockWidget(self.optimizer_dock, self.slider_dock)
        self.tabifyDockWidget(self.slider_dock, self.tolerance_dock)
        self.tabifyDockWidget(self.tolerance_dock, self.waveoptics_dock)
        self.tabifyDockWidget(self.waveoptics_dock, self.zernike_dock)
        self.tabifyDockWidget(self.zernike_dock, self.through_focus_dock)
        self.tabifyDockWidget(self.through_focus_dock, self.psfmtf_dock)
        self.tabifyDockWidget(self.psfmtf_dock, self.sensitivity_dock)
        self.tabifyDockWidget(self.sensitivity_dock, self.interferometry_dock)
        self.tabifyDockWidget(self.interferometry_dock,
                               self.phase_retrieval_dock)
        self.tabifyDockWidget(self.snapshots_dock, self.field_browser_dock)
        self.tabifyDockWidget(self.field_browser_dock, self.materials_dock)
        self.tabifyDockWidget(self.phase_retrieval_dock,
                               self.multiconfig_dock)
        self.optimizer_dock.raise_()

        # When a wave-optics run finishes, auto-populate downstream
        # docks that depend on an exit-pupil field.
        self.waveoptics_widget.run_finished.connect(
            self._populate_downstream_docks)

    def _populate_downstream_docks(self, results):
        """Route the latest wave-optics run into the analysis docks that
        consume an exit-pupil field (through-focus, PSF/MTF).  Zernike
        is handled by the existing _populate_zernike_from_waveoptics."""
        if not results or results.get('error'):
            return
        planes = results.get('planes') or []
        if not planes:
            return
        exit_plane = next(
            (p for p in planes if p.get('label') == 'LensExit'), None) \
            or planes[-1]
        try:
            self.through_focus_widget.set_source_field(
                exit_plane['field'],
                exit_plane.get('dx', results.get('dx')),
                float(results['wavelength']),
                z_center=results.get('bfl_m'))
        except Exception:
            pass
        try:
            import numpy as _np
            self.psfmtf_widget._pupil = _np.asarray(
                exit_plane['field'], dtype=_np.complex128)
            self.psfmtf_widget._dx = float(
                exit_plane.get('dx', results.get('dx')))
            self.psfmtf_widget._wavelength = float(results['wavelength'])
            self.psfmtf_widget._focal_length = float(
                results.get('bfl_m') or 0.0)
        except Exception:
            pass

    def _populate_zernike_from_waveoptics(self, results):
        """Hand the focal-plane field from a wave-optics run to the Zernike
        dock so its decomposition runs on a real (unwrapped, reference-
        sphere-subtracted) OPD map.  Fails loudly through the diagnostics
        sink instead of disappearing silently.
        """
        if not results or results.get('error'):
            return
        planes = results.get('planes') or []
        if not planes:
            return
        # Prefer an explicitly-labeled "Focus" plane; if absent, fall
        # back to whichever saved plane has the largest z (the last
        # plane the user saved, regardless of renaming).
        focus = next((p for p in planes if p.get('label') == 'Focus'), None)
        if focus is None:
            focus = max(planes, key=lambda p: p.get('z', 0.0))
        try:
            wavelength = float(results['wavelength'])
            dx = float(focus.get('dx', results.get('dx', 0.0)))
            aperture = float(self.model.epd_m)
            _, efl, _ = self.model.get_abcd()
            self.zernike_widget.set_field(
                focus['field'], dx, wavelength, aperture,
                focal_length=efl if np.isfinite(efl) else None,
            )
        except Exception as e:
            try:
                from .diagnostics import diag
                diag.report('zernike-populate', e,
                            context='populate from wave-optics')
            except Exception:
                pass

    # ------------------------------------------------------------------
    #  Workspace tab system
    # ------------------------------------------------------------------

    def _build_workspace_bar(self):
        """Create the top-of-window workspace tab strip (no contents
        yet — _init_workspaces fills it after the toolbar exists)."""
        self.workspace_bar = WorkspaceBar(self)
        self.addToolBar(Qt.TopToolBarArea, self.workspace_bar)
        # New row break so the main toolbar lands underneath the tabs.
        self.addToolBarBreak(Qt.TopToolBarArea)

    def _init_workspaces(self):
        """Build the dock registry, the workspace manager, restore any
        persisted workspaces (else load defaults), and apply the active
        workspace so the initial UI is the configured one."""
        # Build the registry from the QDockWidget objectName values that
        # were assigned in _create_docks.
        self._dock_registry = {
            d.objectName(): d
            for d in self.findChildren(QDockWidget)
            if d.objectName()
        }

        self.workspace_mgr = WorkspaceManager(self, self._dock_registry)
        self.workspace_mgr.init_defaults()
        # 3.6.1: connect the migration-prompt signal BEFORE load_json
        # so the prompt can fire (deferred via QTimer.singleShot) on
        # the user's first 3.6.1 launch with a pre-3.6.1 saved layout.
        self.workspace_mgr.needs_reset_prompt.connect(
            self._offer_workspace_reset)

        # Restore from QSettings if available.
        try:
            from PySide6.QtCore import QSettings
            s = QSettings('lumenairy', 'OpticalDesigner')
            payload = s.value('workspaces/data')
            if payload:
                self.workspace_mgr.load_json(payload)
        except Exception:
            pass

        # Wire dock visibility tracking: when the user toggles a dock
        # via the View menu or close button, update the current
        # workspace's dock_names so the change is sticky.
        for name, dock in self._dock_registry.items():
            act = dock.toggleViewAction()
            act.toggled.connect(
                lambda visible, n=name:
                    self.workspace_mgr.on_user_toggled_dock(n, bool(visible)))

        # Populate the tab bar and apply the saved/active workspace.
        self.workspace_bar.set_names(
            self.workspace_mgr.titles(),
            current_index=self.workspace_mgr.current_index,
        )
        self.workspace_bar.switched.connect(self._on_workspace_switched)
        self.workspace_bar.add_requested.connect(
            self._on_workspace_add_requested)
        self.workspace_bar.rename_requested.connect(
            self._on_workspace_rename_requested)
        self.workspace_bar.delete_requested.connect(
            self._on_workspace_delete_requested)
        self.workspace_bar.duplicate_requested.connect(
            self._on_workspace_duplicate_requested)
        self.workspace_bar.manage_requested.connect(
            self._on_workspace_manage_requested)

        # Apply once -- this hides docks not in the active workspace.
        self.workspace_mgr.apply_index(self.workspace_mgr.current_index)

        # Optimizer progress: status-bar message + badge on the Optimize tab.
        self.model.optimization_progress.connect(self._on_optimization_progress)
        self.model.optimization_finished.connect(self._on_optimization_finished)

    def _on_workspace_switched(self, idx):
        """User clicked a different tab.  Save the outgoing layout
        and apply the new one."""
        if idx == self.workspace_mgr.current_index:
            return
        # Save the current dock geometry into the OUTGOING workspace
        # before switching -- so positions are preserved per-tab.
        self.workspace_mgr.save_current_layout()
        self.workspace_mgr.apply_index(idx)

    def _on_slider_attach(self, triple):
        """3.6.1 (Stage C.2): user picked "Attach slider to this
        parameter…" in the prescription editor.  Raise the Sliders
        dock and pulse the matching ParameterSlider.
        """
        try:
            elem_idx, surf_idx, field = triple
        except Exception:
            return
        try:
            self._show_and_raise(self.slider_dock)
        except Exception:
            pass
        try:
            self.slider_widget.attach_variable(
                elem_idx, surf_idx, field)
        except Exception:
            pass

    def _offer_workspace_reset(self):
        """3.6.1 + 3.7.10: one-time prompt offered to upgraders whose
        saved workspaces predate the current trimmed defaults.
        Choosing Yes reinitialises workspaces from
        DEFAULT_WORKSPACES; choosing No keeps the user's current
        layout.  Either way the prompt is only shown once --
        defaults_revision tracks acknowledgement.
        """
        try:
            ans = QMessageBox.question(
                self, 'Workspaces reorganised',
                "Default workspaces have been reorganised so each "
                "tab's headline tool gets the dominant space:\n\n"
                "• Design       — prescription + system data + "
                "layout thumbnail\n"
                "• Optimize     — merit function & sliders + live "
                "spot / OPD / MTF\n"
                "• Analysis     — 2×2 plot grid (spot / rayfan / "
                "PSF-MTF / distortion)\n"
                "• Wave Optics — Wave-optics dock dominant + "
                "Zernike + interferometry-family tabs\n"
                "• Tolerancing — Monte-Carlo histograms + "
                "sensitivity worst-offenders\n"
                "• Materials   — glass catalog + Abbe map\n\n"
                "The 2D layout is now only on the Design tab so it "
                "doesn't crowd out each workspace's primary tool. "
                "Every specialty dock remains one click away via "
                "View → Configure Workspace Docks…\n\n"
                "Reset to the new defaults?  Your custom workspace "
                "tabs are preserved either way.",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No)
        except Exception:
            ans = QMessageBox.No
        if ans == QMessageBox.Yes:
            try:
                self.workspace_mgr.init_defaults()
                self.workspace_bar.set_names(
                    self.workspace_mgr.titles(),
                    current_index=self.workspace_mgr.current_index)
                self.workspace_mgr.apply_index(
                    self.workspace_mgr.current_index)
                self.status_label.setText(
                    'Workspaces reset to 3.6.1 minimal defaults.')
            except Exception as exc:
                QMessageBox.warning(self, 'Workspace reset',
                                     f'Could not reset workspaces: '
                                     f'{type(exc).__name__}: {exc}')

    def _on_workspace_add_requested(self):
        name, ok = QInputDialog.getText(
            self, 'New Workspace', 'Workspace name:')
        if not ok:
            return
        idx = self.workspace_mgr.add(name=name or 'New Workspace')
        # Rebuild the tab bar (don't fire switched yet).
        self.workspace_bar.set_names(
            self.workspace_mgr.titles(),
            current_index=self.workspace_mgr.current_index,
        )
        # Open Manage Docks immediately so the user can populate it.
        self._on_workspace_manage_requested(idx)
        # Switch to the new tab.
        self.workspace_mgr.save_current_layout()
        self.workspace_mgr.apply_index(idx)
        self.workspace_bar.set_current_index(idx)

    def _on_workspace_rename_requested(self, idx):
        ws = (self.workspace_mgr.workspaces[idx]
              if 0 <= idx < len(self.workspace_mgr.workspaces) else None)
        if ws is None:
            return
        name, ok = QInputDialog.getText(
            self, 'Rename Workspace', 'New name:', text=ws.name)
        if not ok or not name.strip():
            return
        self.workspace_mgr.rename(idx, name.strip())
        self.workspace_bar.set_names(
            self.workspace_mgr.titles(),
            current_index=self.workspace_mgr.current_index,
        )

    def _on_workspace_duplicate_requested(self, idx):
        new_idx = self.workspace_mgr.duplicate(idx)
        if new_idx < 0:
            return
        # Save current layout to source first so the dup carries it.
        self.workspace_mgr.save_current_layout()
        self.workspace_bar.set_names(
            self.workspace_mgr.titles(),
            current_index=self.workspace_mgr.current_index,
        )
        # Switch into the duplicate.
        self.workspace_mgr.apply_index(new_idx)
        self.workspace_bar.set_current_index(new_idx)

    def _on_workspace_delete_requested(self, idx):
        if len(self.workspace_mgr.workspaces) <= 1:
            QMessageBox.information(
                self, 'Delete Workspace',
                'You need to keep at least one workspace.')
            return
        ws = self.workspace_mgr.workspaces[idx]
        ans = QMessageBox.question(
            self, 'Delete Workspace',
            f'Delete the "{ws.name}" workspace?',
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if ans != QMessageBox.Yes:
            return
        self.workspace_mgr.remove(idx)
        self.workspace_bar.set_names(
            self.workspace_mgr.titles(),
            current_index=self.workspace_mgr.current_index,
        )
        self.workspace_mgr.apply_index(self.workspace_mgr.current_index)

    def _on_workspace_manage_requested(self, idx):
        ws = (self.workspace_mgr.workspaces[idx]
              if 0 <= idx < len(self.workspace_mgr.workspaces) else None)
        if ws is None:
            return
        titles = default_dock_titles()
        # Make sure every dock that actually exists is offered, even
        # if it's not in the canonical title map.
        for name in self._dock_registry:
            titles.setdefault(name, name)
        # Drop entries for docks that don't exist on this window.
        titles = {n: t for n, t in titles.items()
                  if n in self._dock_registry}
        dlg = ManageWorkspaceDialog(self, ws, titles)
        if dlg.exec() != QDialog.Accepted:
            return
        new_names = dlg.selected_dock_names()
        self.workspace_mgr.set_dock_names(idx, new_names)
        # If the user just edited the current workspace, re-apply it.
        if idx == self.workspace_mgr.current_index:
            self.workspace_mgr.apply_index(idx)

    def _on_optimization_progress(self, iteration, merit):
        """Show optimization progress in status + Optimize tab badge."""
        self.status_label.setText(
            f'Optimizing — iter {iteration}, merit {merit:.4g}')
        try:
            idx = self.workspace_bar.find_tab('Optimize')
            if idx < 0:
                # Try matching the workspace by name in the manager
                for i, ws in enumerate(self.workspace_mgr.workspaces):
                    if ws.name == 'Optimize':
                        idx = i
                        break
            if idx >= 0:
                self.workspace_bar.set_tab_text(
                    idx, f'Optimize • iter {iteration}')
        except Exception:
            pass

    def _on_optimization_finished(self, success, message):
        """Clear the Optimize tab badge and report the final state."""
        self.status_label.setText(message or
                                  ('Optimization complete' if success
                                   else 'Optimization failed'))
        try:
            for i, ws in enumerate(self.workspace_mgr.workspaces):
                if ws.name == 'Optimize':
                    self.workspace_bar.set_tab_text(i, 'Optimize')
                    break
        except Exception:
            pass

    def _set_compact_mode(self, on):
        """Toggle a screen-real-estate-maximizing layout: hide the menu
        bar and dock title bars.  Workspace bar + main toolbar stay so
        the user can still navigate."""
        self.menuBar().setVisible(not on)
        # Replace each dock's title bar with an empty widget when on,
        # restore the default when off.
        for dock in self._dock_registry.values():
            if on:
                dock.setTitleBarWidget(QWidget())
            else:
                dock.setTitleBarWidget(None)

    def _on_pinned_docks_requested(self):
        """Edit the set of docks pinned across all workspaces."""
        titles = default_dock_titles()
        for name in self._dock_registry:
            titles.setdefault(name, name)
        titles = {n: t for n, t in titles.items()
                  if n in self._dock_registry}
        dlg = PinnedDocksDialog(
            self, set(self.workspace_mgr.pinned_docks), titles)
        if dlg.exec() != QDialog.Accepted:
            return
        new_pinned = dlg.selected_dock_names()
        # Replace the set wholesale.
        self.workspace_mgr.pinned_docks = set(new_pinned)
        # Re-apply the current workspace so the pinned changes take
        # effect immediately.
        self.workspace_mgr.apply_index(self.workspace_mgr.current_index)

    def _export_workspaces(self):
        """Export the current workspace set to a .workspace JSON file."""
        path, _ = QFileDialog.getSaveFileName(
            self, 'Export Workspaces',
            'lumenairy_designer.workspace',
            'Workspace JSON (*.workspace *.json)')
        if not path:
            return
        try:
            self.workspace_mgr.save_current_layout()
            with open(path, 'w', encoding='utf-8') as f:
                f.write(self.workspace_mgr.to_json())
            self.status_label.setText(f'Exported workspaces to {os.path.basename(path)}')
        except Exception as e:
            diag.report('workspace-export', e, context=path)
            QMessageBox.critical(self, 'Export failed', str(e))

    def _import_workspaces(self):
        path, _ = QFileDialog.getOpenFileName(
            self, 'Import Workspaces', '',
            'Workspace JSON (*.workspace *.json);;All files (*)')
        if not path:
            return
        try:
            with open(path, 'r', encoding='utf-8') as f:
                payload = f.read()
            ok = self.workspace_mgr.load_json(payload)
            if not ok:
                QMessageBox.warning(self, 'Import',
                                    'No workspaces found in that file.')
                return
            self.workspace_bar.set_names(
                self.workspace_mgr.titles(),
                current_index=self.workspace_mgr.current_index,
            )
            self.workspace_mgr.apply_index(self.workspace_mgr.current_index)
            self.status_label.setText(
                f'Imported workspaces from {os.path.basename(path)}')
        except Exception as e:
            diag.report('workspace-import', e, context=path)
            QMessageBox.critical(self, 'Import failed', str(e))

    def _reset_workspaces(self):
        ans = QMessageBox.question(
            self, 'Reset Workspaces',
            'Discard all custom workspaces and restore defaults?',
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if ans != QMessageBox.Yes:
            return
        self.workspace_mgr.init_defaults()
        self.workspace_bar.set_names(
            self.workspace_mgr.titles(),
            current_index=0,
        )
        self.workspace_mgr.apply_index(0)

    def _reset_to_default_layout(self):
        """3.7.6: Restore the full dock layout to first-launch defaults.

        Re-tabs the 2D / 3D layouts together, un-floats every dock,
        snaps split-areas back to their initial sizes, and resets
        the workspace set to the built-in defaults.  Persists the
        new state to QSettings so the next launch starts clean.
        """
        ans = QMessageBox.question(
            self, 'Reset to Default Layout',
            'Restore the default dock layout and workspace set?\n\n'
            'This re-tabs the 2D / 3D layouts, un-floats every dock, '
            'and discards any custom workspaces.  Your prescription, '
            'undo history, and preferences are NOT affected.',
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if ans != QMessageBox.Yes:
            return
        try:
            blob = getattr(self, '_default_layout_state', None)
            if blob:
                from PySide6.QtCore import QByteArray
                self.restoreState(QByteArray(blob))
            # Re-apply default workspace definitions and select index 0.
            self.workspace_mgr.init_defaults()
            self.workspace_bar.set_names(
                self.workspace_mgr.titles(), current_index=0)
            self.workspace_mgr.apply_index(0)
            # Reapply the showEvent's default dock sizes so the layout
            # dock gets its big-area allocation back.
            try:
                self.resizeDocks(
                    [self.layout_dock, self.optimizer_dock],
                    [400, 150],
                    Qt.Vertical,
                )
            except Exception:
                pass
        except Exception:
            pass

    def _save_workspace_preferences(self):
        """Persist the workspace set to QSettings."""
        try:
            from PySide6.QtCore import QSettings
            self.workspace_mgr.save_current_layout()
            s = QSettings('lumenairy', 'OpticalDesigner')
            s.setValue('workspaces/data', self.workspace_mgr.to_json())
        except Exception:
            pass

    def closeEvent(self, event):
        try:
            self._save_workspace_preferences()
        except Exception:
            pass
        # v5.17 audit P2-38: stop + join running dock worker threads
        # before the window (and the dock C++ objects the workers
        # emit into) is destroyed.  See _shutdown_dock_workers.
        try:
            _shutdown_dock_workers(self)
        except Exception:
            pass
        super().closeEvent(event)

    def _build_menus(self):
        mb = self.menuBar()

        # File
        fm = mb.addMenu('&File')
        fm.addAction('&New', self._new_system).setShortcut('Ctrl+N')
        fm.addAction('&Open Prescription File...', self._load_file).setShortcut('Ctrl+O')
        fm.addAction('Load &Thorlabs Lens...', self._load_thorlabs)
        fm.addSeparator()
        fm.addAction('Save Design (&JSON)...',
                     self._save_json_design).setShortcut('Ctrl+S')
        fm.addAction('Save Design &As (JSON)...',
                     self._save_json_design_as).setShortcut('Ctrl+Shift+S')
        fm.addAction('Open Design (JSON)...', self._open_json_design)
        fm.addSeparator()
        fm.addAction('Open &Demo Lens (AC254-100-C)', self._open_demo)
        fm.addSeparator()
        fm.addAction('&Export Prescription...', self._export_prescription)
        fm.addAction('Export &Python Sim Script...', self._export_python_script)
        fm.addSeparator()
        fm.addAction('&Quit', self.close).setShortcut('Ctrl+Q')

        # Edit (undo/redo)
        em = mb.addMenu('&Edit')
        self.act_undo = QAction('&Undo', self)
        self.act_undo.setShortcut(QKeySequence.Undo)   # Ctrl+Z on most platforms
        self.act_undo.setEnabled(False)
        self.act_undo.triggered.connect(self.model.undo)
        em.addAction(self.act_undo)
        self.act_redo = QAction('&Redo', self)
        self.act_redo.setShortcut(QKeySequence.Redo)   # Ctrl+Y / Ctrl+Shift+Z
        self.act_redo.setEnabled(False)
        self.act_redo.triggered.connect(self.model.redo)
        em.addAction(self.act_redo)
        em.addSeparator()
        em.addAction('Save Snapshot...', self._save_snapshot).setShortcut('Ctrl+B')
        em.addAction('Restore Last Session', self._restore_session)

        # Insert
        im = mb.addMenu('&Insert')
        lm = im.addMenu('&Lens')
        lm.addAction('Plano-Convex Singlet...', self._ins_plano_convex).setShortcut('Ctrl+L')
        lm.addAction('Biconvex Singlet...', self._ins_biconvex)
        lm.addAction('Achromatic Doublet...', self._ins_doublet).setShortcut('Ctrl+Shift+L')
        lm.addSeparator()
        lm.addAction('Cylindrical Lens...', self._ins_cylindrical)
        lm.addAction('Biconic Singlet...', self._ins_biconic)

        # 3.7.9: From-template inserts.  Pre-built multi-element
        # skeletons that drop a complete sub-system into the
        # prescription instead of one surface at a time.  Common
        # builds (cemented doublet, Plossl eyepiece, microscope
        # objective) save 5-15 clicks per use.
        tm = im.addMenu('From &Template')
        tm.addAction('Cemented doublet (F/4.5, EFL 100 mm)…',
                     lambda: self._ins_template('cemented_doublet'))
        tm.addAction('Plossl eyepiece (25 mm focal)…',
                     lambda: self._ins_template('plossl'))
        tm.addAction('Petzval objective (F/2.8 photographic)…',
                     lambda: self._ins_template('petzval'))
        tm.addAction('Kepler telescope (3× afocal)…',
                     lambda: self._ins_template('kepler_telescope'))
        tm.addAction('4-f relay (unit magnification)…',
                     lambda: self._ins_template('4f_relay'))

        mm = im.addMenu('&Mirror')
        mm.addAction('Flat Mirror...', self._ins_flat_mirror).setShortcut('Ctrl+M')
        mm.addAction('Curved Mirror...', self._ins_curved_mirror)

        dm = im.addMenu('&DOE / Diffractive')
        dm.addAction('Microlens Array...', self._ins_mla)
        dm.addAction('Diffraction Grating...', self._ins_grating)
        dm.addAction('Dammann Grating...', self._ins_dammann)

        # ── Sources (3.6) ──
        # Quick presets that swap the source on the current model.
        # Equivalent to clicking Source row 0 and editing, but
        # discoverable from the Insert menu.
        sm = im.addMenu('&Source')
        sm.addAction('Plane wave (fills EPD)',
                     lambda: self._ins_source_preset('plane_wave'))
        sm.addAction('Gaussian beam (d = 1 mm)',
                     lambda: self._ins_source_preset('gaussian'))
        sm.addAction('Gaussian aperture (sigma = 5 mm)',
                     lambda: self._ins_source_preset('gaussian_aperture'))
        sm.addAction('Top-hat aperture',
                     lambda: self._ins_source_preset('top_hat'))
        sm.addAction('Fiber mode (MFD)',
                     lambda: self._ins_source_preset('fiber_mode'))
        sm.addAction('Point source (1000 mm)',
                     lambda: self._ins_source_preset('point_source'))

        im.addSeparator()
        # Thorlabs catalog grouped by family.  Within each family,
        # entries are sorted by focal length and the EFL is shown in
        # the menu label so users can pick by f rather than part #.
        cm = im.addMenu('Thorlabs &Catalog')
        self._build_thorlabs_menu(cm)

        im.addSeparator()
        im.addAction('Repeat last insert', self._repeat_last_insert).setShortcut('Ctrl+R')
        im.addAction('&Delete Element', self._delete_element).setShortcut('Ctrl+D')
        im.addSeparator()
        im.addAction('Find nearest Thorlabs part (from current system EFL)...',
                     self._find_nearest_thorlabs)

        # Analysis: raise/focus the corresponding dock rather than
        # spawning ad-hoc dialogs so every feature has a single
        # canonical entry point.
        am = mb.addMenu('&Analysis')
        am.addAction('&Retrace', lambda: self.model.run_trace()).setShortcut('Ctrl+T')
        am.addSeparator()
        # 3.6: F-key shortcuts give one-keystroke access to the most-
        # used analyses.  F5 (wave optics), F6 (retrace), F7
        # (through-focus), F8 (Zernike), F9 (PSF/MTF), F10 (caustic).
        am.addAction('Through-focus scan (F7)',
                     lambda: self._fkey_run('through_focus_dock')
                     ).setShortcut('F7')
        am.addAction('PSF / MTF (F9)',
                     lambda: self._fkey_run('psfmtf_dock')
                     ).setShortcut('F9')
        am.addAction('Zernike decomposition (F8)',
                     lambda: self._fkey_run('zernike_dock')
                     ).setShortcut('F8')
        am.addAction('Caustic diagnostic (F10)',
                     lambda: self._fkey_run('caustic_dock')
                     ).setShortcut('F10')
        am.addAction('Sensitivity',
                     lambda: self._show_and_raise(self.sensitivity_dock))
        am.addAction('Interferometry',
                     lambda: self._show_and_raise(self.interferometry_dock))
        am.addAction('Phase retrieval',
                     lambda: self._show_and_raise(self.phase_retrieval_dock))
        am.addAction('Field browser (HDF5/Zarr)',
                     lambda: self._show_and_raise(self.field_browser_dock))
        am.addAction('Ghost analysis',
                     lambda: self._show_and_raise(self.ghost_dock))
        am.addAction('Jones pupil',
                     lambda: self._show_and_raise(self.jones_pupil_dock))
        am.addAction('Footprint',
                     lambda: self._show_and_raise(self.footprint_dock))
        am.addAction('Distortion',
                     lambda: self._show_and_raise(self.distortion_dock))
        am.addAction('Spot vs Field',
                     lambda: self._show_and_raise(self.spot_field_dock))
        am.addSeparator()
        am.addAction('Custom MHS chain (Wave Optics → tab 2)',
                     self._open_mhs_tab)
        # 3.6 specialty analyses.
        am.addAction('Richards-Wolf focus (high-NA)',
                     lambda: self._show_and_raise(self.richards_wolf_dock))
        am.addAction('Partial coherence (Köhler)',
                     lambda: self._show_and_raise(self.coherence_dock))
        am.addAction('Shack-Hartmann sensing',
                     lambda: self._show_and_raise(self.sh_dock))
        am.addAction('LG aberration tensor',
                     lambda: self._show_and_raise(self.lg_dock))
        am.addAction('Thin grating',
                     lambda: self._show_and_raise(self.thin_grating_dock))
        am.addSeparator()
        am.addAction('Chromatic focal shift (dialog)', self._run_chromatic)
        am.addAction('Quick Zernikes from ray-trace OPD',
                     self._zernike_from_trace)
        am.addSeparator()
        am.addAction('Run Wave Optics (F5)', self._run_waveoptics_now)\
            .setShortcut('F5')
        am.addAction('Retrace (F6)',
                     lambda: self.model.run_trace()).setShortcut('F6')
        am.addSeparator()
        am.addAction('Export current spot diagram (PNG)...',
                     self._export_spot_png)
        am.addAction('Export design report (HTML)...',
                     self._export_report_html)

        # View
        vm = mb.addMenu('&View')
        # 3.6.1: top-level "Configure Workspace Docks" promoted out of
        # the Workspace submenu so users can find it in one click when
        # they want to add the (now off-by-default) specialty docks.
        vm.addAction('&Configure Workspace Docks...',
                     lambda: self._on_workspace_manage_requested(
                         self.workspace_mgr.current_index))
        # 3.7.6: top-level "Reset to Default Layout" -- restores
        # the first-launch dock arrangement (tabbed 2D / 3D, default
        # split sizes, default workspaces).  Separate from the
        # buried "Reset Workspaces to Defaults" in the Workspace
        # submenu so users who broke their layout by dragging docks
        # around can recover without restarting.
        vm.addAction('Reset to &Default Layout',
                     self._reset_to_default_layout)
        vm.addSeparator()
        # ── Layouts & overview ──
        for d in [self.layout_dock, self.layout3d_dock, self.summary_dock,
                  self.library_dock, self.welcome_dock,
                  self.snapshots_dock]:
            vm.addAction(d.toggleViewAction())
        vm.addSeparator()
        # ── Geometric analysis ──
        for d in [self.spot_dock, self.rayfan_dock, self.psfmtf_dock,
                  self.through_focus_dock, self.footprint_dock,
                  self.distortion_dock, self.spot_field_dock,
                  self.field_browser_dock, self.caustic_dock]:
            vm.addAction(d.toggleViewAction())
        vm.addSeparator()
        # ── Wave optics & specialty (3.6.1: 3.6.0's specialty docks
        # now exposed in the View menu, not just the Manage Docks
        # dialog). ──
        for d in [self.waveoptics_dock, self.zernike_dock,
                  self.interferometry_dock, self.phase_retrieval_dock,
                  self.ghost_dock, self.jones_pupil_dock,
                  self.richards_wolf_dock, self.coherence_dock,
                  self.sh_dock, self.lg_dock, self.thin_grating_dock]:
            vm.addAction(d.toggleViewAction())
        vm.addSeparator()
        # ── Materials, optimization, utilities ──
        for d in [self.materials_dock, self.glassmap_dock,
                  self.optimizer_dock, self.slider_dock,
                  self.tolerance_dock, self.sensitivity_dock,
                  self.multiconfig_dock, self.repl_dock,
                  self.diagnostics_dock]:
            vm.addAction(d.toggleViewAction())

        vm.addSeparator()
        ws_menu = vm.addMenu('&Workspace')
        ws_menu.addAction('New Workspace...', self._on_workspace_add_requested)
        ws_menu.addAction('Rename Current...',
                          lambda: self._on_workspace_rename_requested(
                              self.workspace_mgr.current_index))
        ws_menu.addAction('Duplicate Current',
                          lambda: self._on_workspace_duplicate_requested(
                              self.workspace_mgr.current_index))
        ws_menu.addAction('Delete Current',
                          lambda: self._on_workspace_delete_requested(
                              self.workspace_mgr.current_index))
        ws_menu.addSeparator()
        ws_menu.addAction('Manage Docks for Current...',
                          lambda: self._on_workspace_manage_requested(
                              self.workspace_mgr.current_index))
        ws_menu.addAction('Pin Docks Across All Workspaces...',
                          self._on_pinned_docks_requested)
        ws_menu.addSeparator()
        ws_menu.addAction('Export Workspaces to File...',
                          self._export_workspaces)
        ws_menu.addAction('Import Workspaces from File...',
                          self._import_workspaces)
        ws_menu.addSeparator()
        ws_menu.addAction('Reset Workspaces to Defaults',
                          self._reset_workspaces)

        vm.addSeparator()
        compact_act = QAction('&Compact Mode', self, checkable=True)
        compact_act.setShortcut('F11')
        compact_act.setToolTip(
            'Hide menu bar and dock title bars to maximize working area '
            '(F11 to toggle back).')
        compact_act.toggled.connect(self._set_compact_mode)
        vm.addAction(compact_act)
        self._compact_action = compact_act

        vm.addSeparator()
        colors_menu = vm.addMenu('&Colors')
        colors_menu.addAction('2D Layout Background...', self._pick_bg_2d)
        colors_menu.addAction('3D Layout Background...', self._pick_bg_3d)
        colors_menu.addAction('Ray Color...', self._pick_ray_color)
        colors_menu.addAction('Use Wavelength Colors',
                              self._toggle_wavelength_colors).setCheckable(True)
        colors_menu.addSeparator()
        colors_menu.addAction('UI Highlight Color...', self._pick_accent)

        vm.addSeparator()
        theme_menu = vm.addMenu('&Theme')
        theme_menu.addAction('Dark', lambda: self._set_theme('dark'))
        theme_menu.addAction('Light', lambda: self._set_theme('light'))
        theme_menu.addAction('Midnight Blue', lambda: self._set_theme('midnight'))

        # Preferences (between Theme and Help).
        pm = mb.addMenu('&Preferences')
        units_menu = pm.addMenu('&Units')
        self._units_group = []
        for name, key in [('Engineering (mm / um / nm)', 'engineering'),
                           ('SI (m / m / m)',            'si')]:
            act = QAction(name, self, checkable=True)
            act.setChecked(self.model.unit_preference == key)
            act.triggered.connect(lambda _=False, k=key: self._set_units(k))
            units_menu.addAction(act)
            self._units_group.append((key, act))

        retrace_menu = pm.addMenu('Auto-&retrace')
        self._retrace_group = []
        for name, key in [('On every edit (default)', 'on'),
                           ('Geometric only',          'geometric-only'),
                           ('Manual (Ctrl+T)',         'manual')]:
            act = QAction(name, self, checkable=True)
            act.setChecked(self.model.auto_retrace_mode == key)
            act.triggered.connect(
                lambda _=False, k=key: self._set_retrace_mode(k))
            retrace_menu.addAction(act)
            self._retrace_group.append((key, act))

        pm.addSeparator()
        pm.addAction('Report error-routing policy...',
                     self._edit_error_routing_policy)

        # Options — per-function kwarg overrides, surfaced from the
        # core library through a tabbed dialog.
        om = mb.addMenu('&Options')
        om.addAction('Lens function options...',
                     self._show_lens_options)

        # ── Tools (3.5.9+) ──
        # Cross-cutting utilities backed by core-library functions.
        tm = mb.addMenu('&Tools')
        tm.addAction('Scale system...', self._show_scale_dialog)
        tm.addAction('Find nearest Thorlabs part...',
                     self._find_nearest_thorlabs)
        tm.addAction('Quick Zernikes from ray-trace OPD',
                     self._zernike_from_trace)
        tm.addAction('Chromatic focal shift...', self._run_chromatic)

        # Help
        hm = mb.addMenu('&Help')
        cmd_act = QAction('Command Palette (Ctrl+K)...', self)
        cmd_act.setShortcut('Ctrl+K')
        cmd_act.triggered.connect(self._open_command_palette)
        hm.addAction(cmd_act)
        # 3.7.9: also bound to F1 and Ctrl+? so the cheatsheet is
        # one keystroke away from anywhere in the application.
        act_shortcuts = hm.addAction(
            'Keyboard Shortcuts…', self._show_shortcuts)
        act_shortcuts.setShortcuts(['F1', 'Ctrl+?'])
        hm.addSeparator()
        from .. import __version__ as _v
        hm.addAction(f'What\'s New in {_v}…', self._show_whats_new)
        hm.addAction('GUI README...', self._open_gui_readme)
        hm.addAction('Examples folder...', self._open_examples_folder)
        hm.addAction('Wiki / Documentation', self._open_wiki)
        hm.addAction('Report a Bug', self._open_issues)
        hm.addSeparator()
        hm.addAction('&About', self._show_about)

    # ------------------------------------------------------------------
    # Preference handlers
    # ------------------------------------------------------------------

    def _set_units(self, key):
        self.model.unit_preference = key
        for k, act in getattr(self, '_units_group', []):
            act.setChecked(k == key)
        # Notify the element table so it repaints number suffixes.
        try:
            self.model.display_changed.emit()
        except Exception:
            pass
        self.status_label.setText(f'Unit preference: {key}')

    def _set_retrace_mode(self, key):
        self.model.auto_retrace_mode = key
        for k, act in getattr(self, '_retrace_group', []):
            act.setChecked(k == key)
        self.status_label.setText(f'Auto-retrace: {key}')

    def _edit_error_routing_policy(self):
        """Toggle the canonical error-routing policy (used by the
        diagnostics sink): where do non-fatal errors surface?"""
        from PySide6.QtWidgets import QDialog, QVBoxLayout, QCheckBox, QLabel
        try:
            from .diagnostics import diag
        except Exception:
            QMessageBox.warning(
                self, 'Unavailable', 'Diagnostics sink not present.')
            return
        dlg = QDialog(self)
        dlg.setWindowTitle('Error-routing policy')
        dlg.setMinimumWidth(360)
        layout = QVBoxLayout(dlg)
        layout.addWidget(QLabel(
            'Choose where each severity surfaces.  The Diagnostics '
            'dock always gets everything; these toggles control '
            'whether higher-severity events also pop a modal dialog '
            'or flash the status bar.'))
        chk_modal_error = QCheckBox('Pop modal on ERROR')
        chk_modal_error.setChecked(
            getattr(diag, 'modal_on_error', True))
        layout.addWidget(chk_modal_error)
        chk_status_warn = QCheckBox('Flash status bar on WARN')
        chk_status_warn.setChecked(
            getattr(diag, 'status_on_warn', True))
        layout.addWidget(chk_status_warn)
        from PySide6.QtWidgets import QDialogButtonBox
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        layout.addWidget(bb)
        if dlg.exec() == QDialog.Accepted:
            diag.modal_on_error = chk_modal_error.isChecked()
            diag.status_on_warn = chk_status_warn.isChecked()

    # ------------------------------------------------------------------
    # Report export
    # ------------------------------------------------------------------

    def _export_report_html(self):
        """One-page HTML report: layout, spot, fans, Zernikes, summary.

        Images are embedded as base64 PNGs so the file is self-contained.
        """
        path, _ = QFileDialog.getSaveFileName(
            self, 'Export design report',
            filter='HTML (*.html)')
        if not path:
            return
        try:
            import base64
            from io import BytesIO
            import numpy as np
            parts = []
            parts.append(
                '<!doctype html><html><head><meta charset="utf-8">'
                '<title>Optical design report</title>'
                '<style>'
                'body{font-family:sans-serif;max-width:980px;margin:2em auto;'
                'color:#222}'
                'h1{border-bottom:2px solid #5cb8ff}'
                'h2{color:#3a6a9a;margin-top:1.5em}'
                'table{border-collapse:collapse;margin:0.5em 0}'
                'td,th{padding:2px 10px;border:1px solid #ccc;font-family:monospace}'
                '.fig{margin:0.5em 0}'
                '</style></head><body>')
            parts.append(f'<h1>Optical design report</h1>')
            try:
                from datetime import datetime
                parts.append(f'<p>Generated {datetime.now().isoformat(timespec="seconds")}</p>')
            except Exception:
                pass

            # System summary
            m = self.model
            parts.append('<h2>System summary</h2>')
            _, efl, bfl = m.get_abcd()
            parts.append('<table>')
            for lbl, val in [
                ('Wavelength (nm)', f'{m.wavelength_nm:.2f}'),
                ('EPD (mm)',         f'{m.epd_mm:.3f}'),
                ('EFL (mm)',         f'{efl*1e3:.4f}' if np.isfinite(efl) else 'inf'),
                ('BFL (mm)',         f'{bfl*1e3:.4f}' if np.isfinite(bfl) else 'inf'),
                ('Elements',         str(len(m.elements))),
            ]:
                parts.append(f'<tr><th>{lbl}</th><td>{val}</td></tr>')
            parts.append('</table>')

            def _fig_to_b64(fig):
                buf = BytesIO()
                fig.savefig(buf, format='png', dpi=120, bbox_inches='tight')
                return base64.b64encode(buf.getvalue()).decode('ascii')

            # Layout
            try:
                if hasattr(self, 'layout_view') and hasattr(self.layout_view,
                                                             'fig'):
                    parts.append('<h2>Layout</h2>')
                    parts.append(
                        f'<div class="fig"><img src="data:image/png;base64,'
                        f'{_fig_to_b64(self.layout_view.fig)}"/></div>')
            except Exception:
                pass
            # Spot diagram
            try:
                if hasattr(self, 'spot_widget'):
                    parts.append('<h2>Spot diagram</h2>')
                    # Grab widget pixels via Qt's QBuffer/QByteArray for
                    # PNG serialisation -- no matplotlib figure exists
                    # for the SpotDiagramWidget.
                    from PySide6.QtCore import QBuffer, QByteArray, QIODevice
                    pm = self.spot_widget.grab()
                    ba = QByteArray()
                    qb = QBuffer(ba)
                    qb.open(QIODevice.WriteOnly)
                    pm.save(qb, 'PNG')
                    qb.close()
                    b64 = base64.b64encode(bytes(ba)).decode('ascii')
                    parts.append(
                        f'<div class="fig"><img src="data:image/png;base64,'
                        f'{b64}"/></div>')
            except Exception:
                pass
            # Ray fan
            try:
                if hasattr(self.rayfan_widget, 'fig'):
                    parts.append('<h2>Ray fan / OPD</h2>')
                    parts.append(
                        f'<div class="fig"><img src="data:image/png;base64,'
                        f'{_fig_to_b64(self.rayfan_widget.fig)}"/></div>')
            except Exception:
                pass
            # Zernikes
            try:
                if hasattr(self.zernike_widget, 'fig') and \
                   self.zernike_widget._coeffs is not None:
                    parts.append('<h2>Zernike decomposition</h2>')
                    parts.append(
                        f'<div class="fig"><img src="data:image/png;base64,'
                        f'{_fig_to_b64(self.zernike_widget.fig)}"/></div>')
            except Exception:
                pass

            # Prescription table
            try:
                pres = self.model.to_prescription()
                parts.append('<h2>Prescription</h2>')
                parts.append('<table><tr><th>Surf</th><th>radius</th>'
                             '<th>thickness</th><th>glass</th><th>conic</th></tr>')
                thk = pres.get('thicknesses', [])
                for i, s in enumerate(pres.get('surfaces', [])):
                    R = s.get('radius', float('inf'))
                    k = s.get('conic', 0.0)
                    g = s.get('glass_after', '') or ''
                    t = thk[i] if i < len(thk) else 0.0
                    R_txt = 'inf' if not np.isfinite(R) else f'{R:.6g}'
                    parts.append(f'<tr><td>{i}</td><td>{R_txt}</td>'
                                 f'<td>{t:.6g}</td><td>{g}</td>'
                                 f'<td>{k:.4g}</td></tr>')
                parts.append('</table>')
            except Exception:
                pass

            parts.append('</body></html>')
            with open(path, 'w', encoding='utf-8') as fh:
                fh.write('\n'.join(parts))
            self.status_label.setText(f'Report written to {path}')
        except Exception as e:
            QMessageBox.warning(
                self, 'Report failed',
                f'{type(e).__name__}: {e}')

    def _build_thorlabs_menu(self, parent_menu):
        """Group the Thorlabs catalog by family + EFL for findability."""
        from ..io.prescriptions import THORLABS_CATALOG

        try:
            from .. import raytrace as _rt
        except Exception:
            _rt = None

        def _efl_of(part):
            entry = THORLABS_CATALOG[part]
            kind = entry.get('type', '')
            # Quick paraxial EFL estimate from glass + radii so we can
            # sort within a family.  Falls back to part-name sort if
            # the catalog entry doesn't carry simple-singlet keys.
            try:
                if kind == 'singlet':
                    R1 = entry['R1']
                    R2 = entry['R2']
                    # High-index glass table for the
                    # menu-sort heuristic.  A table listing only
                    # ('S-LAH64', 'N-SF11') leaves Thorlabs parts carrying
                    # N-LASF9 or S-NPH1 falling back to the n_d=1.5168
                    # N-BK7 estimate, sorting them alongside crown
                    # singlets despite ~10-15% shorter EFLs at the same
                    # radii (docs/history/lumenairy.ui.main_window.md).
                    # Bundle approximate n_d's so the menu sort lands them
                    # in the right bucket; the actual physics still uses
                    # the proper dispersion lookup via get_glass_index.
                    n = 1.5168     # N-BK7 visible -- close enough to sort
                    if 'glass' in entry:
                        if entry['glass'] in ('S-LAH64', 'N-SF11'):
                            n = 1.785
                        elif entry['glass'] == 'N-LASF9':
                            n = 1.85
                        elif entry['glass'] == 'S-NPH1':
                            n = 1.81
                    inv = (n - 1) * (1.0 / R1 - 1.0 / R2)
                    return 1.0 / inv if inv else float('inf')
                if kind == 'doublet':
                    # Use lensmaker on outer surfaces, average glass.
                    R1, R3 = entry['R1'], entry['R3']
                    n = 1.6
                    inv = (n - 1) * (1.0 / R1 - 1.0 / R3)
                    return 1.0 / inv if inv else float('inf')
            except Exception:
                pass
            return float('inf')

        # Bucket by family prefix (LA, LB, AC etc.)
        families = {}
        for part in THORLABS_CATALOG:
            fam = ''.join(c for c in part.split('-')[0]
                          if c.isalpha()) or 'Other'
            families.setdefault(fam, []).append(part)

        FAMILY_LABELS = {
            'LA':  'Plano-convex (LA-)',
            'LB':  'Bi-convex (LB-)',
            'LC':  'Plano-concave (LC-)',
            'LD':  'Bi-concave (LD-)',
            'LE':  'Meniscus (LE-)',
            'LF':  'Aspheric (LF-)',
            'AC':  'Achromatic doublets (AC-)',
            'ACA': 'Achromatic apochromats (ACA-)',
            'ACT': 'Achromatic triplets (ACT-)',
        }

        for fam in sorted(families):
            label = FAMILY_LABELS.get(fam, f'{fam}-')
            sub = parent_menu.addMenu(label)
            # Sort by EFL ascending then part name.
            parts = sorted(families[fam], key=lambda p: (_efl_of(p), p))
            for part in parts:
                f_mm = _efl_of(part) * 1e3
                if f_mm == float('inf') or f_mm != f_mm:
                    text = part
                else:
                    text = f'{part}    (f \u2248 {f_mm:.0f} mm)'
                sub.addAction(text,
                              lambda p=part: self._ins_thorlabs(p))

    def _install_shortcuts(self):
        """Window-level shortcuts that don't already live on a menu action."""
        from PySide6.QtGui import QShortcut

        # Alt+\u2191 / Alt+\u2193: move element up/down in the table.
        QShortcut(QKeySequence('Alt+Up'), self,
                  activated=self.element_editor._move_up)
        QShortcut(QKeySequence('Alt+Down'), self,
                  activated=self.element_editor._move_down)
        # Ctrl+E focuses the element table.
        QShortcut(QKeySequence('Ctrl+E'), self,
                  activated=lambda: self.element_editor.table.setFocus())
        # Shift+Up / Shift+Down: nudge the selected element's distance
        # by +/-0.1 mm without needing to click into the cell first.
        QShortcut(QKeySequence('Shift+Up'), self,
                  activated=lambda: self._nudge_distance(+0.1))
        QShortcut(QKeySequence('Shift+Down'), self,
                  activated=lambda: self._nudge_distance(-0.1))
        # Ctrl+Shift+Up / Ctrl+Shift+Down: bigger nudge (+/-1 mm).
        QShortcut(QKeySequence('Ctrl+Shift+Up'), self,
                  activated=lambda: self._nudge_distance(+1.0))
        QShortcut(QKeySequence('Ctrl+Shift+Down'), self,
                  activated=lambda: self._nudge_distance(-1.0))

        # Ctrl+1 .. Ctrl+9: jump directly to workspace tab N.
        for i in range(1, 10):
            QShortcut(QKeySequence(f'Ctrl+{i}'), self,
                      activated=lambda i=i: self._switch_to_workspace(i - 1))

    def _nudge_distance(self, delta_mm: float):
        """Bump the currently-selected element's axial distance.

        This is a pragmatic keyboard nudge that works from anywhere in
        the window -- the user doesn't have to click into the Distance
        cell first.  Undo-safe (goes through the model's _checkpoint).

        Routed through ``set_display_distance`` so the
        nudge respects the current coordinate-display mode.  Pre-4.15
        the bump mutated ``Element.distance_mm`` directly, which is
        the relative-gap field; in 'absolute' display mode the value
        in the Distance column is the front-vertex Z, so a Shift-Up /
        Shift-Down keystroke was meant to nudge that Z (and shift this
        element AND every downstream element by ``delta_mm``).  Both
        coordinate modes end up shifting downstream elements the same
        way -- in absolute mode by ``set_display_distance``'s relative
        back-derivation, in relative mode by the direct relative
        assignment -- so the keyboard contract is now consistent
        with whichever value the column is showing.
        """
        try:
            idx = self.element_editor.table.currentIndex().row()
            if idx <= 0 or idx >= len(self.model.elements):
                return
            # Read whatever the Distance column currently displays
            # (relative gap OR absolute front-vertex Z), add delta_mm,
            # and write it back through the coord-mode-aware setter.
            cur_display = self.model.get_display_distance(idx)
            new_display = max(0.0, cur_display + delta_mm)
            self.model.set_display_distance(idx, new_display)
            self.status_label.setText(
                f'Nudged E{idx} distance by {delta_mm:+.2f} mm '
                f'(now {self.model.elements[idx].distance_mm:.3f} mm)')
        except Exception as e:
            try:
                from .diagnostics import diag
                diag.report('nudge-distance', e)
            except Exception:
                pass

    def _build_toolbar(self):
        tb = QToolBar('Main')
        tb.setObjectName('main_toolbar')
        tb.setMovable(False)
        self.addToolBar(tb)

        tb.addAction('New', self._new_system).setToolTip('Start a fresh system (Ctrl+N)')
        tb.addAction('Open', self._load_file).setToolTip('Open a prescription file (Ctrl+O)')
        tb.addAction('Save', self._save_json_design).setToolTip(
            'Save current design as JSON (Ctrl+S)')

        tb.addSeparator()
        self.tb_undo = tb.addAction('\u21ba Undo')
        self.tb_undo.setToolTip('Undo last edit (Ctrl+Z)')
        self.tb_undo.setEnabled(False)
        self.tb_undo.triggered.connect(self.model.undo)
        self.tb_redo = tb.addAction('\u21bb Redo')
        self.tb_redo.setToolTip('Redo (Ctrl+Y)')
        self.tb_redo.setEnabled(False)
        self.tb_redo.triggered.connect(self.model.redo)

        tb.addSeparator()
        tb.addAction('Insert Lens', self._ins_plano_convex).setToolTip(
            'Insert a plano-convex singlet (Ctrl+L)')
        tb.addAction('Insert Mirror', self._ins_flat_mirror).setToolTip(
            'Insert a flat mirror (Ctrl+M)')

        tb.addSeparator()
        tb.addAction('Retrace', lambda: self.model.run_trace()).setToolTip(
            'Rerun the geometric trace (Ctrl+T)')
        tb.addAction('Run Wave Optics', self._run_waveoptics_now).setToolTip(
            'Kick off a full wave-optics simulation (F5)')
        tb.addAction('Optimize', self._run_local_optimize_toolbar).setToolTip(
            'Run a local geometric optimization with current variables')

        tb.addSeparator()
        tb.addAction('Fit View', self.layout_view.rebuild).setToolTip(
            'Re-fit the 2D layout to the system extent')

    def _on_history_changed(self, can_undo, can_redo):
        if hasattr(self, 'act_undo'):
            self.act_undo.setEnabled(can_undo)
        if hasattr(self, 'act_redo'):
            self.act_redo.setEnabled(can_redo)
        if hasattr(self, 'tb_undo'):
            self.tb_undo.setEnabled(can_undo)
        if hasattr(self, 'tb_redo'):
            self.tb_redo.setEnabled(can_redo)

    def _show_and_raise(self, dock):
        """Make a dock visible + front-most (for diagnostics click, etc.)."""
        dock.show()
        dock.raise_()

    def _run_waveoptics_now(self):
        self._show_and_raise(self.waveoptics_dock)
        if hasattr(self.waveoptics_widget, '_on_run'):
            try:
                self.waveoptics_widget._on_run()
            except Exception as e:
                diag.report('waveoptics-launch', e)

    def _run_local_optimize_toolbar(self):
        self._show_and_raise(self.optimizer_dock)
        if hasattr(self.optimizer_widget, '_start_optimize'):
            try:
                self.optimizer_widget._start_optimize()
            except Exception as e:
                diag.report('optimizer-launch', e)

    def _save_snapshot(self):
        """Ctrl+B: save a named snapshot."""
        name, ok = QInputDialog.getText(
            self, 'Save Snapshot', 'Snapshot name:',
            text=f'Snapshot {len(self.model.snapshots) + 1}')
        if ok and name:
            self.model.save_snapshot(name)
            self._show_and_raise(self.snapshots_dock)

    def _repeat_last_insert(self):
        if self._last_insert_action is not None:
            self._last_insert_action()

    def _show_shortcuts(self):
        """Sortable + filterable shortcut reference (3.6).

        Replaces the prior plain-text QMessageBox so the list is
        searchable and so new shortcuts (F-keys, Ctrl+1..9, etc.)
        get a real entry rather than getting buried.  Auto-derived
        from a single source-of-truth list so the dialog never
        drifts from the actual key bindings.
        """
        from PySide6.QtWidgets import (
            QDialog, QVBoxLayout, QTableWidget, QTableWidgetItem,
            QHeaderView, QLineEdit, QDialogButtonBox)
        rows = [
            # (Category, Shortcut, Action)
            ('File',     'Ctrl+N',         'New system'),
            ('File',     'Ctrl+O',         'Open prescription (.zmx / .txt / .seq)'),
            ('File',     'Ctrl+S',         'Save design as JSON'),
            ('File',     'Ctrl+Shift+S',   'Save design As JSON'),
            ('File',     'Ctrl+Q',         'Quit'),
            ('Edit',     'Ctrl+Z',         'Undo'),
            ('Edit',     'Ctrl+Y',         'Redo (Ctrl+Shift+Z on macOS)'),
            ('Edit',     'Ctrl+B',         'Save snapshot'),
            ('Insert',   'Ctrl+L',         'Plano-convex singlet'),
            ('Insert',   'Ctrl+Shift+L',   'Achromatic doublet'),
            ('Insert',   'Ctrl+M',         'Flat mirror'),
            ('Insert',   'Ctrl+R',         'Repeat last insert'),
            ('Insert',   'Ctrl+D',         'Delete selected element'),
            ('Table',    'Ctrl+E',         'Focus element table'),
            ('Table',    'Alt+\u2191 / Alt+\u2193',  'Move selected element up / down'),
            ('Table',    'Shift+\u2191 / Shift+\u2193',
                         'Bump element distance \u00b10.1 mm'),
            ('Table',    'Ctrl+Shift+\u2191 / \u2193',
                         'Bump element distance \u00b11 mm'),
            ('Analysis', 'Ctrl+T',         'Retrace'),
            ('Analysis', 'F5',             'Run Wave Optics'),
            ('Analysis', 'F6',             'Retrace'),
            ('Analysis', 'F7',             'Through-focus scan'),
            ('Analysis', 'F8',             'Zernike decomposition'),
            ('Analysis', 'F9',             'PSF / MTF'),
            ('Analysis', 'F10',            'Caustic diagnostic'),
            ('View',     'Ctrl+1 .. Ctrl+9',
                         'Jump to workspace tab N'),
            ('View',     'F11',            'Compact mode (toggle menus / titlebars)'),
            ('Help',     'Ctrl+K',         'Command palette'),
            ('Help',     'Ctrl+Shift+P',   'Command palette (alt)'),
        ]
        dlg = QDialog(self)
        dlg.setWindowTitle('Keyboard Shortcuts')
        dlg.resize(600, 500)
        v = QVBoxLayout(dlg)
        filt = QLineEdit()
        filt.setPlaceholderText('Filter\u2026 (try "F", "Ctrl+S", "trace")')
        v.addWidget(filt)
        tbl = QTableWidget(len(rows), 3)
        tbl.setHorizontalHeaderLabels(['Category', 'Shortcut', 'Action'])
        tbl.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeToContents)
        tbl.horizontalHeader().setStretchLastSection(True)
        tbl.setSortingEnabled(True)
        from PySide6.QtWidgets import QAbstractItemView
        tbl.setEditTriggers(QAbstractItemView.NoEditTriggers)
        tbl.setSelectionBehavior(QAbstractItemView.SelectRows)
        for i, (cat, sc, act) in enumerate(rows):
            tbl.setItem(i, 0, QTableWidgetItem(cat))
            tbl.setItem(i, 1, QTableWidgetItem(sc))
            tbl.setItem(i, 2, QTableWidgetItem(act))
        v.addWidget(tbl, stretch=1)

        def _apply_filter(text):
            t = text.strip().lower()
            for r in range(tbl.rowCount()):
                row_text = ' '.join(
                    tbl.item(r, c).text() for c in range(3)).lower()
                tbl.setRowHidden(r, bool(t) and t not in row_text)

        filt.textChanged.connect(_apply_filter)
        bb = QDialogButtonBox(QDialogButtonBox.Close)
        bb.rejected.connect(dlg.reject)
        bb.accepted.connect(dlg.accept)
        v.addWidget(bb)
        dlg.exec()

    def _restore_session(self):
        if self.model.restore_session():
            QMessageBox.information(self, 'Restored',
                'Last autosaved session restored.')
        else:
            QMessageBox.information(self, 'No session',
                'No autosaved session was found.')

    # ---- JSON design save/load (native format) ------------------------

    def _save_json_design(self):
        path, _ = QFileDialog.getSaveFileName(
            self, 'Save Design (JSON)',
            filter='LumenAiry Designer JSON (*.json)')
        if not path:
            return
        if not path.endswith('.json'):
            path += '.json'
        try:
            data = self.model._state_to_jsonable(self.model._capture_state())
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2)
            self.status_label.setText(f'Saved {os.path.basename(path)}')
            self._set_current_path(path)
        except Exception as e:
            diag.report('json-save', e, context=path)
            QMessageBox.critical(self, 'Save failed', str(e))

    def _open_json_design(self):
        path, _ = QFileDialog.getOpenFileName(
            self, 'Open Design (JSON)',
            filter='LumenAiry Designer JSON (*.json);;All files (*)')
        if not path:
            return
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            self._suppress_dirty_marking = True
            try:
                state = self.model._state_from_jsonable(data)
                self.model._checkpoint()
                self.model._restore_state(state)
            finally:
                self._suppress_dirty_marking = False
            self.status_label.setText(f'Loaded {os.path.basename(path)}')
            self._set_current_path(path)
        except Exception as e:
            diag.report('json-load', e, context=path)
            QMessageBox.critical(self, 'Load failed', str(e))

    # ---- Analysis-menu helpers ----------------------------------------

    def _zernike_from_trace(self):
        """Compute Zernike coefficients from the geometric OPD at exit
        pupil -- no wave-optics simulation needed.  Fast and useful for
        quick aberration inspection while sliders are being dragged."""
        try:
            from ..raytrace import (make_rings, make_grid, trace,
                                     find_paraxial_focus)
            from ..analysis import zernike_decompose
        except Exception as e:
            diag.report('zernike-trace', e)
            return
        surfaces = self.model.build_trace_surfaces()
        if not surfaces:
            return
        wv = self.model.wavelength_m
        semi_ap = self.model.epd_m / 2
        try:
            rays = make_grid(semi_ap, 25, wv)
            bfl = find_paraxial_focus(surfaces, wv)
            if np.isfinite(bfl):
                from ..raytrace import Surface
                surfaces[-1].thickness = bfl
                surfaces.append(Surface(
                    radius=np.inf, semi_diameter=np.inf,
                    glass_before=surfaces[-1].glass_after,
                    glass_after=surfaces[-1].glass_after))
            result = trace(rays, surfaces, wv)
            # OPD at the image plane = opd - mean(opd), sampled where alive.
            r = result.image_rays
            alive = r.alive
            opd = r.opd[alive] - r.opd[alive].mean()
            x = rays.x[alive]
            y = rays.y[alive]
            # Build a sparse OPD map on a regular grid for zernike_decompose.
            N = 128
            dx = 2 * semi_ap / N
            grid = np.full((N, N), np.nan)
            ix = np.clip(((x / dx) + N / 2).astype(int), 0, N - 1)
            iy = np.clip(((y / dx) + N / 2).astype(int), 0, N - 1)
            grid[iy, ix] = opd
            coeffs, names = zernike_decompose(
                grid, dx, aperture=2 * semi_ap, n_modes=21)
            msg = 'Zernike coefficients from ray-traced OPD (nm RMS):\n'
            for j, (c, name) in enumerate(zip(coeffs, names)):
                if abs(c) > 1e-12:
                    msg += f'  Z{j:2d} {name:30s}{c*1e9:+8.2f} nm\n'
            QMessageBox.information(self, 'Zernikes from trace', msg)
        except Exception as e:
            diag.report('zernike-trace', e)
            QMessageBox.warning(self, 'Zernike decomposition failed', str(e))

    def _run_through_focus(self):
        """Legacy entry point kept for any external callers -- the menu
        now points at the dedicated Through-focus dock directly."""
        self._show_and_raise(self.through_focus_dock)

    def _find_nearest_thorlabs(self):
        """Rank Thorlabs catalog parts by |dEFL| to the current system
        and offer to replace the first lens element with the best match.
        """
        try:
            from ..io.prescriptions import THORLABS_CATALOG
            from ..raytrace import system_abcd, surfaces_from_prescription
            pres = self.model.to_prescription()
            surfs = surfaces_from_prescription(pres)
            _, target_efl, _, _ = system_abcd(surfs,
                                               self.model.wavelength_nm * 1e-9)
        except Exception as e:
            QMessageBox.warning(self, 'Nearest Thorlabs', str(e))
            return
        from math import isfinite

        def _efl_of_part(name):
            entry = THORLABS_CATALOG[name]
            try:
                if entry.get('type') == 'singlet':
                    R1 = entry['R1']; R2 = entry['R2']
                    n = 1.5168
                    inv = (n - 1) * (1.0 / R1 - 1.0 / R2)
                    return 1.0 / inv if inv else float('inf')
                if entry.get('type') == 'doublet':
                    R1 = entry['R1']; R3 = entry['R3']
                    n = 1.6
                    inv = (n - 1) * (1.0 / R1 - 1.0 / R3)
                    return 1.0 / inv if inv else float('inf')
            except Exception:
                pass
            return float('inf')

        if not isfinite(target_efl):
            QMessageBox.information(
                self, 'Nearest Thorlabs',
                'Current system has no finite EFL to match.')
            return
        ranked = sorted(
            THORLABS_CATALOG.keys(),
            key=lambda p: abs(_efl_of_part(p) - target_efl))
        lines = [
            f'Target EFL = {target_efl*1e3:.3f} mm\n',
            f'{"rank":>5s}  {"part":<14s}  {"EFL (mm)":>10s}  {"dEFL (mm)":>10s}',
        ]
        for i, p in enumerate(ranked[:20]):
            f_p = _efl_of_part(p) * 1e3
            lines.append(f'{i+1:>5d}  {p:<14s}  {f_p:>10.3f}  '
                         f'{f_p - target_efl*1e3:+10.3f}')
        QMessageBox.information(
            self, 'Nearest Thorlabs parts', '\n'.join(lines))

    def _run_chromatic(self):
        """Quick chromatic focal shift using the current wavelengths list."""
        try:
            from ..analysis import chromatic_focal_shift
            from ..raytrace import surfaces_from_prescription, system_abcd
            pres = self.model.to_prescription()
            surfaces = surfaces_from_prescription(pres)
            wls = sorted([w * 1e-9 for w in self.model.wavelengths_nm])
            if len(wls) < 2:
                QMessageBox.information(self, 'Chromatic shift',
                    'Add at least two wavelengths (Optimizer dock \u2192 +\u03bb) '
                    'to compute chromatic focal shift.')
                return
            efls = []
            bfls = []
            for w in wls:
                _, efl, bfl, _ = system_abcd(surfaces, w)
                efls.append(efl * 1e3)
                bfls.append(bfl * 1e3)
            lines = ['Chromatic focal shift:',
                     f'  {"wv(nm)":>10s}  {"EFL(mm)":>10s}  {"BFL(mm)":>10s}']
            for w, ef, bf in zip(wls, efls, bfls):
                lines.append(f'  {w*1e9:10.1f}  {ef:10.3f}  {bf:10.3f}')
            lines.append(f'  EFL P-V: {max(efls) - min(efls):.4f} mm')
            QMessageBox.information(self, 'Chromatic focal shift',
                                    '\n'.join(lines))
        except Exception as e:
            diag.report('chromatic', e)
            QMessageBox.warning(self, 'Failed', str(e))

    def _export_spot_png(self):
        """Save whatever the spot-diagram widget is currently showing."""
        path, _ = QFileDialog.getSaveFileName(
            self, 'Save spot diagram as PNG',
            filter='PNG image (*.png)')
        if not path:
            return
        if not path.endswith('.png'):
            path += '.png'
        try:
            pm = self.spot_widget.grab()
            pm.save(path, 'PNG')
            self.status_label.setText(
                f'Saved {os.path.basename(path)}')
        except Exception as e:
            diag.report('spot-png', e, context=path)

    def _export_python_script(self):
        """Use the codegen module to emit a self-contained sim script."""
        path, _ = QFileDialog.getSaveFileName(
            self, 'Export Python sim script',
            filter='Python source (*.py)')
        if not path:
            return
        if not path.endswith('.py'):
            path += '.py'
        try:
            from .. import generate_simulation_script
            rx = self.model.to_prescription()
            code = generate_simulation_script(
                rx, wavelength=self.model.wavelength_m)
            with open(path, 'w', encoding='utf-8') as f:
                f.write(code)
            self.status_label.setText(f'Wrote {os.path.basename(path)}')
        except Exception as e:
            diag.report('codegen', e, context=path)
            QMessageBox.critical(self, 'Export failed', str(e))

    # ── Actions ─────────────────────────────────────────────────────

    def _new_system(self):
        self._suppress_dirty_marking = True
        try:
            # ``reset_design()`` clears the DESIGN (elements,
            # wavelength, EPD, fields, history, snapshots,
            # optimization variables).  Re-running ``__init__()`` on
            # the live QObject -- the pre-audit approach -- also wiped
            # ``prefs`` (2-D/3-D backgrounds, ray colour, accent,
            # theme), ``lens_options``, ``auto_retrace_mode`` and
            # ``unit_preference``, none of which "New system" should
            # touch, and re-invoked ``QObject.__init__`` on an
            # already-constructed C++ object.
            self.model.reset_design()
        finally:
            self._suppress_dirty_marking = False
        self._current_path = None
        self._dirty = False
        self._refresh_window_title()

    def _delete_element(self):
        self.element_editor._delete_element()

    # ── Element dialog helper ──────────────────────────────────────

    def _elem_dialog(self, title, fields, advanced=None):
        """Show a dialog. fields: {key: (label, default, min, max, decimals, suffix)}.

        If ``advanced`` is provided (same dict shape) it is shown behind
        an "Advanced..." expander so quick inserts stay quick but the
        user can override auto-computed defaults when they need to.
        """
        from PySide6.QtWidgets import (
            QDialog, QFormLayout, QDialogButtonBox, QDoubleSpinBox,
            QSpinBox, QPushButton, QWidget,
        )

        dlg = QDialog(self)
        dlg.setWindowTitle(title)
        dlg.setMinimumWidth(360)
        form = QFormLayout(dlg)

        def add_fields(target_form, field_map):
            out = {}
            for key, (label, val, lo, hi, dec, sfx) in field_map.items():
                if isinstance(val, int) and dec == 0:
                    sp = QSpinBox()
                    sp.setRange(int(lo), int(hi)); sp.setValue(val)
                else:
                    sp = QDoubleSpinBox()
                    sp.setRange(lo, hi); sp.setValue(val); sp.setDecimals(dec)
                if sfx:
                    sp.setSuffix(f' {sfx}')
                target_form.addRow(f'{label}:', sp)
                out[key] = sp
            return out

        widgets = add_fields(form, fields)

        # --- Advanced expander ---
        adv_widgets = {}
        if advanced:
            adv_panel = QWidget()
            adv_form = QFormLayout(adv_panel)
            adv_form.setContentsMargins(0, 0, 0, 0)
            adv_widgets = add_fields(adv_form, advanced)
            adv_panel.hide()
            btn_adv = QPushButton('Advanced \u25bc')
            btn_adv.setCheckable(True)

            def toggle_advanced():
                if btn_adv.isChecked():
                    btn_adv.setText('Advanced \u25b2')
                    adv_panel.show()
                else:
                    btn_adv.setText('Advanced \u25bc')
                    adv_panel.hide()
            btn_adv.clicked.connect(toggle_advanced)
            form.addRow(btn_adv)
            form.addRow(adv_panel)

        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept); bb.rejected.connect(dlg.reject)
        form.addRow(bb)

        if dlg.exec() != QDialog.Accepted:
            return {}, False
        out = {k: w.value() for k, w in widgets.items()}
        out.update({k: w.value() for k, w in adv_widgets.items()})
        return out, True

    # ── Insert elements ────────────────────────────────────────────

    def _ins_before_detector(self, elem):
        self.model.insert_element(len(self.model.elements) - 1, elem)

    def _ins_plano_convex(self):
        f_default = 100.0
        p, ok = self._elem_dialog(
            'Insert Plano-Convex Singlet',
            {
                'f':    ('Focal length',           f_default, 1, 10000, 1, 'mm'),
                'dist': ('Distance from previous', 50.0,      0, 1e6,   2, 'mm'),
            },
            advanced={
                't':    ('Center thickness (0 = auto)', 0.0,  0, 100,   3, 'mm'),
                'sd':   ('Semi-diameter (0 = auto)',    0.0,  0, 100,   3, 'mm'),
                'n':    ('Glass index (approx)',        1.517, 1.3, 2.2, 4, ''),
            },
        )
        if not ok: return
        f, d = p['f'], p['dist']
        n = p.get('n', 1.517)
        # Thick-lens-EXACT (audit S4-20): with the plano face R2=inf the
        # thick-lens term (n-1)*t/(n*R1*R2) vanishes, so 1/f=(n-1)/R holds
        # for ANY t -- this is a target radius, not a thin-lens seed to "fix"
        # (contrast the biconvex R below, which IS a thin-lens approximation).
        R = f * (n - 1)
        t = p.get('t') or max(f * 0.04, 2)
        sd = p.get('sd') or f * 0.12
        self._ins_before_detector(Element(0, f'PC f={f:.0f}', 'Singlet', d, surfaces=[
            SurfaceRow(R, t, 'N-BK7', sd), SurfaceRow(np.inf, 0, '', sd)]))
        self._last_insert_action = self._ins_plano_convex

    def _ins_biconvex(self):
        p, ok = self._elem_dialog(
            'Insert Biconvex Singlet',
            {
                'f':    ('Focal length', 100, 1, 10000, 1, 'mm'),
                'dist': ('Distance from previous', 50, 0, 1e6, 2, 'mm'),
            },
            advanced={
                't':  ('Center thickness (0 = auto)',   0.0, 0, 100, 3, 'mm'),
                'sd': ('Semi-diameter (0 = auto)',      0.0, 0, 100, 3, 'mm'),
                'n':  ('Glass index (approx)',          1.517, 1.3, 2.2, 4, ''),
            })
        if not ok: return
        f, d = p['f'], p['dist']
        n = p.get('n', 1.517)
        R = 2 * f * (n - 1)   # biconvex: 1/f = (n-1)*(1/R1 - 1/R2) with R1=-R2
        t = p.get('t') or max(f * 0.05, 2)
        sd = p.get('sd') or f * 0.12
        self._ins_before_detector(Element(0, f'BX f={f:.0f}', 'Singlet', d, surfaces=[
            SurfaceRow(R, t, 'N-BK7', sd), SurfaceRow(-R, 0, '', sd)]))
        self._last_insert_action = self._ins_biconvex

    def _ins_doublet(self):
        p, ok = self._elem_dialog('Insert Achromatic Doublet', {
            'f': ('Focal length', 100, 1, 10000, 1, 'mm'),
            'dist': ('Distance from previous', 50, 0, 1e6, 2, 'mm'),
        })
        if not ok: return
        f, d = p['f'], p['dist']; s = f / 100; sd = 12.7 * s
        self._ins_before_detector(Element(0, f'Doublet f={f:.0f}', 'Doublet', d, surfaces=[
            SurfaceRow(62.8*s, 6*s, 'N-BAF10', sd),
            SurfaceRow(-46.5*s, 2.5*s, 'N-SF6HT', sd),
            SurfaceRow(-184.5*s, 0, '', sd)]))
        self._last_insert_action = self._ins_doublet

    def _ins_template(self, kind):
        """3.7.9: drop a multi-element template into the prescription.

        Templates are simple skeletons that work as starting points
        for common compound systems.  Surface radii are scaled from
        the chosen EFL via the doublet-style ``s = f / 100``
        convention used by the existing Insert > Lens > Achromatic
        Doublet builder, so the inserted elements have sensible
        proportions at any focal length without per-template
        tuning.

        Each template inserts ALL of its elements before the
        detector in chronological order.  Users tune from there.
        """
        templates = {
            'cemented_doublet': {
                'prompt_title': 'Cemented Doublet',
                'fields': {
                    'f': ('Focal length', 100, 10, 5000, 1, 'mm'),
                    'dist': ('Distance from source',
                              30, 0, 1e6, 2, 'mm'),
                },
                'build': lambda p: [
                    Element(0, f'Doublet f={p["f"]:.0f}', 'Doublet',
                            p['dist'], surfaces=[
                                SurfaceRow(62.8 * p['f'] / 100,
                                            6 * p['f'] / 100,
                                            'N-BAF10',
                                            12.7 * p['f'] / 100),
                                SurfaceRow(-46.5 * p['f'] / 100,
                                            2.5 * p['f'] / 100,
                                            'N-SF6HT',
                                            12.7 * p['f'] / 100),
                                SurfaceRow(-184.5 * p['f'] / 100,
                                            0, '',
                                            12.7 * p['f'] / 100),
                            ]),
                ],
            },
            'plossl': {
                'prompt_title': 'Plossl Eyepiece (symmetric doublet pair)',
                'fields': {
                    'f': ('Eye-piece focal length',
                           25, 5, 200, 1, 'mm'),
                    'dist': ('Distance from source',
                              50, 0, 1e6, 2, 'mm'),
                },
                'build': lambda p: (
                    lambda f, d, s, sd: [
                        Element(0, 'Plossl-back', 'Doublet', d,
                                surfaces=[
                                    SurfaceRow(31.4 * s, 3 * s,
                                                'N-SF6HT', sd),
                                    SurfaceRow(-23.3 * s, 3 * s,
                                                'N-BK7', sd),
                                    SurfaceRow(-23.3 * s, 0.5 * s,
                                                '', sd),
                                ]),
                        Element(0, 'Plossl-front', 'Doublet',
                                0.5 * s, surfaces=[
                                    SurfaceRow(23.3 * s, 3 * s,
                                                'N-BK7', sd),
                                    SurfaceRow(-23.3 * s, 3 * s,
                                                'N-SF6HT', sd),
                                    SurfaceRow(-31.4 * s, 0, '', sd),
                                ]),
                    ])(p['f'], p['dist'], p['f'] / 25,
                        12.7 * p['f'] / 25),
            },
            'petzval': {
                'prompt_title': 'Petzval Objective (2 doublets)',
                'fields': {
                    'f': ('System focal length',
                           150, 30, 5000, 1, 'mm'),
                    'dist': ('Distance from source',
                              80, 0, 1e6, 2, 'mm'),
                },
                'build': lambda p: (
                    lambda f, d, s, sd: [
                        Element(0, 'Petzval-front', 'Doublet', d,
                                surfaces=[
                                    SurfaceRow(94.2 * s, 7 * s,
                                                'N-BAK1', sd),
                                    SurfaceRow(-55.5 * s, 3 * s,
                                                'F2', sd),
                                    SurfaceRow(-160.0 * s, 0, '',
                                                sd),
                                ]),
                        Element(0, 'Petzval-rear', 'Doublet',
                                30 * s, surfaces=[
                                    SurfaceRow(83.6 * s, 5 * s,
                                                'N-BAK1', sd),
                                    SurfaceRow(-49.4 * s, 3 * s,
                                                'F2', sd),
                                    SurfaceRow(-200.0 * s, 0, '',
                                                sd),
                                ]),
                    ])(p['f'], p['dist'], p['f'] / 150,
                        12.7 * p['f'] / 150),
            },
            'kepler_telescope': {
                'prompt_title': 'Kepler Telescope (afocal, magnification M)',
                'fields': {
                    'fo': ('Objective focal length',
                            300, 30, 5000, 1, 'mm'),
                    'm': ('Magnification (×)',
                           3.0, 1.5, 50.0, 1, ''),
                    'dist': ('Distance from source',
                              80, 0, 1e6, 2, 'mm'),
                },
                'build': lambda p: (
                    lambda fo, fe, d, so, se, sd_o, sd_e: [
                        Element(0, f'Obj f={fo:.0f}', 'Doublet', d,
                                surfaces=[
                                    SurfaceRow(62.8 * so, 6 * so,
                                                'N-BAF10', sd_o),
                                    SurfaceRow(-46.5 * so, 2.5 * so,
                                                'N-SF6HT', sd_o),
                                    SurfaceRow(-184.5 * so, 0, '',
                                                sd_o),
                                ]),
                        Element(0, f'Eyepiece f={fe:.0f}', 'Doublet',
                                fo + fe, surfaces=[
                                    SurfaceRow(31.4 * se, 3 * se,
                                                'N-SF6HT', sd_e),
                                    SurfaceRow(-23.3 * se, 3 * se,
                                                'N-BK7', sd_e),
                                    SurfaceRow(-23.3 * se, 0, '',
                                                sd_e),
                                ]),
                    ])(p['fo'], p['fo'] / p['m'], p['dist'],
                        p['fo'] / 100, p['fo'] / p['m'] / 25,
                        12.7 * p['fo'] / 100,
                        12.7 * p['fo'] / p['m'] / 25),
            },
            '4f_relay': {
                'prompt_title': '4-f Relay (unit magnification)',
                'fields': {
                    'f': ('Focal length of each lens',
                           100, 10, 5000, 1, 'mm'),
                    'dist': ('Distance from source',
                              0, 0, 1e6, 2, 'mm'),
                },
                'build': lambda p: (
                    lambda f, d, s, sd: [
                        Element(0, f'Relay-1 f={f:.0f}', 'Doublet',
                                d + f, surfaces=[
                                    SurfaceRow(62.8 * s, 6 * s,
                                                'N-BAF10', sd),
                                    SurfaceRow(-46.5 * s, 2.5 * s,
                                                'N-SF6HT', sd),
                                    SurfaceRow(-184.5 * s, 0, '',
                                                sd),
                                ]),
                        Element(0, f'Relay-2 f={f:.0f}', 'Doublet',
                                2 * f, surfaces=[
                                    SurfaceRow(62.8 * s, 6 * s,
                                                'N-BAF10', sd),
                                    SurfaceRow(-46.5 * s, 2.5 * s,
                                                'N-SF6HT', sd),
                                    SurfaceRow(-184.5 * s, 0, '',
                                                sd),
                                ]),
                    ])(p['f'], p['dist'], p['f'] / 100,
                        12.7 * p['f'] / 100),
            },
        }
        spec = templates.get(kind)
        if not spec:
            return
        p, ok = self._elem_dialog(
            f'Insert: {spec["prompt_title"]}', spec['fields'])
        if not ok:
            return
        elements = spec['build'](p)
        # Each _ins_before_detector creates one undo entry, so
        # reverting a multi-element template takes N Ctrl+Z keystrokes.
        # An "undo group" wrapper for batch operations is queued
        # for a future release.
        for elem in elements:
            self._ins_before_detector(elem)
        self._last_insert_action = lambda k=kind: self._ins_template(k)

    def _ins_cylindrical(self):
        p, ok = self._elem_dialog('Insert Cylindrical Lens', {
            'R': ('Radius of curvature', 50, 1, 10000, 2, 'mm'),
            't': ('Center thickness', 3, 0.1, 50, 2, 'mm'),
            'dist': ('Distance from previous', 50, 0, 1e6, 2, 'mm'),
        })
        if not ok:
            return
        # Ask which axis carries the curvature.  X-axis (the default
        # in 2.5) means the lens focuses in X; Y-axis swaps the radii.
        axis, ok2 = QInputDialog.getItem(
            self, 'Cylindrical axis',
            'Which axis carries the curvature?',
            ['X (focuses in X)', 'Y (focuses in Y)'], 0, False)
        if not ok2:
            return
        R, t, d = p['R'], p['t'], p['dist']
        sd = self.model.epd_mm / 2
        if axis.startswith('X'):
            r_x, r_y = R, np.inf
            label = f'Cyl-X R={R:.0f}'
        else:
            r_x, r_y = np.inf, R
            label = f'Cyl-Y R={R:.0f}'
        self._ins_before_detector(Element(
            0, label, 'Singlet', d, surfaces=[
                SurfaceRow(r_x, t, 'N-BK7', sd,
                           radius_y=r_y, conic_y=0.0),
                SurfaceRow(np.inf, 0, '', sd,
                           radius_y=np.inf, conic_y=0.0)]))

    def _ins_biconic(self):
        p, ok = self._elem_dialog('Insert Biconic Singlet', {
            'Rx': ('Radius X', 50, 1, 10000, 2, 'mm'),
            'Ry': ('Radius Y', 70, 1, 10000, 2, 'mm'),
            't': ('Center thickness', 4, 0.1, 50, 2, 'mm'),
            'dist': ('Distance from previous', 50, 0, 1e6, 2, 'mm'),
        })
        if not ok:
            return
        Rx, Ry, t, d = p['Rx'], p['Ry'], p['t'], p['dist']
        sd = self.model.epd_mm / 2
        self._ins_before_detector(Element(
            0, f'Biconic {Rx:.0f}/{Ry:.0f}', 'Singlet', d, surfaces=[
                SurfaceRow(Rx, t, 'N-BK7', sd, radius_y=Ry, conic_y=0.0),
                SurfaceRow(np.inf, 0, '', sd)]))

    def _ins_flat_mirror(self):
        p, ok = self._elem_dialog('Insert Flat Mirror', {
            'dist': ('Distance from previous', 50, 0, 1e6, 2, 'mm'),
        })
        if not ok: return
        sd = self.model.epd_mm / 2
        self._ins_before_detector(Element(0, 'Flat mirror', 'Mirror', p['dist'], surfaces=[
            SurfaceRow(np.inf, 0, '', sd, surf_type='Mirror')]))

    def _ins_curved_mirror(self):
        p, ok = self._elem_dialog('Insert Curved Mirror', {
            'f': ('Focal length', 100, -1e4, 1e4, 1, 'mm'),
            'dist': ('Distance from previous', 50, 0, 1e6, 2, 'mm'),
        })
        if not ok: return
        sd = self.model.epd_mm / 2
        self._ins_before_detector(Element(0, f'Mirror f={p["f"]:.0f}', 'Mirror', p['dist'],
            surfaces=[SurfaceRow(2*p['f'], 0, '', sd, surf_type='Mirror')]))

    def _ins_mla(self):
        p, ok = self._elem_dialog('Insert Microlens Array', {
            'pitch': ('Lenslet pitch', 0.050, 0.001, 10, 4, 'mm'),
            'f': ('Lenslet focal length', 0.210, 0.001, 100, 4, 'mm'),
            'nx': ('Array size NxN', 12, 1, 1000, 0, ''),
            'sd': ('Semi-diameter', 5.0, 0.01, 100, 2, 'mm'),
            'dist': ('Distance from previous', 50, 0, 1e6, 2, 'mm'),
        })
        if not ok: return
        nx = int(p['nx'])
        self._ins_before_detector(Element(0, f'MLA {nx}x{nx}', 'MLA', p['dist'],
            surfaces=[SurfaceRow(np.inf, 0, '', p['sd'])],
            aux={'pitch_mm': p['pitch'], 'f_mm': p['f'], 'nx': nx, 'ny': nx}))

    def _ins_grating(self):
        p, ok = self._elem_dialog('Insert Diffraction Grating', {
            'period': ('Grating period', 0.010, 1e-4, 10, 4, 'mm'),
            'sd': ('Semi-diameter', 5.0, 0.01, 100, 2, 'mm'),
            'dist': ('Distance from previous', 50, 0, 1e6, 2, 'mm'),
        })
        if not ok: return
        self._ins_before_detector(Element(0, f'Grating p={p["period"]:.4f}', 'DOE', p['dist'],
            surfaces=[SurfaceRow(np.inf, 0, '', p['sd'])],
            aux={'period_mm': p['period'], 'type': 'grating'}))

    def _ins_dammann(self):
        p, ok = self._elem_dialog('Insert Dammann Grating', {
            'period': ('Period', 0.164, 0.001, 10, 4, 'mm'),
            'orders': ('Orders NxN', 12, 2, 64, 0, ''),
            'levels': ('Phase levels', 8, 2, 32, 0, ''),
            'sd': ('Semi-diameter', 5.0, 0.01, 100, 2, 'mm'),
            'dist': ('Distance from prev', 50, 0, 1e6, 2, 'mm'),
        })
        if not ok: return
        n = int(p['orders'])
        self._ins_before_detector(Element(0, f'Dammann {n}x{n}', 'Dammann', p['dist'],
            surfaces=[SurfaceRow(np.inf, 0, '', p['sd'])],
            aux={'period_mm': p['period'], 'orders_x': n, 'orders_y': n,
                 'phase_levels': int(p['levels'])}))

    def _ins_thorlabs(self, part):
        from ..io.prescriptions import thorlabs_lens
        try:
            p, ok = self._elem_dialog(f'Insert {part}', {
                'dist': ('Distance from previous', 50, 0, 1e6, 2, 'mm'),
            })
            if not ok: return
            rx = thorlabs_lens(part)
            surfs = rx.get('surfaces', []); thick = rx.get('thicknesses', [])
            ap = rx.get('aperture_diameter'); sd = ap * 1e3 / 2 if ap else np.inf
            rows = []
            for i, ps in enumerate(surfs):
                R = ps['radius'] * 1e3 if np.isfinite(ps['radius']) else np.inf
                t = thick[i] * 1e3 if i < len(thick) else 0.0
                g = ps.get('glass_after', ''); g = '' if g == 'air' else g
                rows.append(SurfaceRow(R, t, g, sd, ps.get('conic', 0.0)))
            et = 'Doublet' if len(rows) == 3 else 'Singlet'
            self._ins_before_detector(Element(0, part, et, p['dist'], surfaces=rows))
        except Exception as e:
            QMessageBox.critical(self, 'Error', str(e))

    # ── Color preferences ──────────────────────────────────────────

    def _pick_color(self, pref_key, title):
        from PySide6.QtWidgets import QColorDialog
        current = QColor(self.model.prefs.get(pref_key, '#ffffff'))
        color = QColorDialog.getColor(current, self, title)
        if color.isValid():
            self.model.prefs[pref_key] = color.name()
            self.model.display_changed.emit()
            self.status_label.setText(f'{title}: {color.name()}')

    def _pick_bg_2d(self):
        self._pick_color('bg_2d', '2D Layout Background')
        # Apply immediately
        self.layout_view.scene.setBackgroundBrush(
            QColor(self.model.prefs['bg_2d']))

    def _pick_bg_3d(self):
        self._pick_color('bg_3d', '3D Layout Background')
        if self.layout3d_view._plotter:
            self.layout3d_view._plotter.set_background(
                self.model.prefs['bg_3d'])

    def _pick_ray_color(self):
        self._pick_color('ray_color', 'Ray Color')
        self.model.prefs['ray_use_wavelength'] = False
        self.model.run_trace()  # retrace to update ray display

    def _toggle_wavelength_colors(self):
        self.model.prefs['ray_use_wavelength'] = not self.model.prefs['ray_use_wavelength']
        self.model.run_trace()

    def _pick_accent(self):
        self._pick_color('accent', 'UI Highlight Color')
        # Re-apply theme with the new accent
        apply_theme(QApplication.instance(), self.model.prefs)

    def _set_theme(self, theme_name):
        self.model.prefs['theme'] = theme_name
        apply_theme(QApplication.instance(), self.model.prefs)
        self.status_label.setText(f'Theme: {theme_name}')

    # ── File operations ────────────────────────────────────────────

    def _load_thorlabs(self):
        from ..io.prescriptions import THORLABS_CATALOG, thorlabs_lens
        parts = sorted(THORLABS_CATALOG.keys())
        part, ok = QInputDialog.getItem(self, 'Load Thorlabs Lens', 'Part:', parts, 0, False)
        if ok and part:
            try:
                rx = thorlabs_lens(part)
                self.model.load_prescription(rx, self.model.wavelength_nm)
                self.status_label.setText(f'Loaded {part}')
            except Exception as e:
                QMessageBox.critical(self, 'Error', str(e))

    def _load_file(self):
        fp, _ = QFileDialog.getOpenFileName(
            self, 'Open Prescription File', '',
            'Prescription files (*.zmx *.txt *.seq);;'
            'Zemax (*.zmx *.txt);;CODE V sequence (*.seq);;All files (*)')
        if not fp: return
        try:
            lower = fp.lower()
            self._suppress_dirty_marking = True
            try:
                if lower.endswith('.zmx'):
                    from ..io.prescriptions import load_zemax_zmx
                    rx = load_zemax_zmx(fp)
                elif lower.endswith('.seq'):
                    from ..io.prescriptions import load_codev_seq
                    rx = load_codev_seq(fp)
                else:
                    from ..io.prescriptions import load_zemax_prescription_data_txt
                    rx = load_zemax_prescription_data_txt(fp)
                wv = rx.get('wavelength', self.model.wavelength_nm * 1e-9)
                if isinstance(wv, float) and wv < 1e-3:
                    wv *= 1e9
                self.model.load_prescription(rx, wv)
            finally:
                self._suppress_dirty_marking = False
            self.status_label.setText(f'Loaded {rx.get("name", fp)}')
            self._set_current_path(fp)
        except Exception as e:
            QMessageBox.critical(self, 'Error', str(e))

    def _export_prescription(self):
        fp, _ = QFileDialog.getSaveFileName(
            self, 'Export', 'prescription.json',
            'JSON (*.json);;Zemax ZMX (*.zmx);;CODE V sequence (*.seq)')
        if not fp: return
        rx = self.model.to_prescription()
        lower = fp.lower()
        try:
            if lower.endswith('.zmx'):
                from ..io.prescriptions import export_zemax_zmx
                export_zemax_zmx(rx, fp,
                                 wavelength=self.model.wavelength_nm * 1e-9)
            elif lower.endswith('.seq'):
                from ..io.prescriptions import export_codev_seq
                export_codev_seq(rx, fp,
                                 wavelength=self.model.wavelength_nm * 1e-9)
            else:
                def conv(o):
                    if isinstance(o, (np.integer,)): return int(o)
                    if isinstance(o, (np.floating,)): return float(o)
                    if isinstance(o, np.ndarray): return o.tolist()
                    return o
                with open(fp, 'w') as f:
                    json.dump(rx, f, indent=2, default=conv)
            self.status_label.setText(f'Exported to {fp}')
        except Exception as e:
            QMessageBox.critical(self, 'Error', str(e))

    def _do_auto_retrace(self):
        """3.7.9: debounced auto-retrace handler.

        Honours ``model.auto_retrace_mode``: ``'on'`` /
        ``'geometric-only'`` retrace, ``'manual'`` is a no-op.
        Caught exceptions don't propagate so a broken prescription
        edit doesn't tear down the timer wiring -- the status label
        gets a diagnostic line and the next edit retries.
        """
        try:
            self.model.retrace()
        except Exception as e:
            self.status_label.setText(f'Trace failed: {e}')

    def _on_trace_started(self):
        """3.7.9: visual feedback for the duration of a trace.

        Sets a wait cursor + 'Tracing...' status so users don't
        think the GUI is frozen on heavy systems.  Paired with
        :meth:`_on_trace_ready` which restores the cursor and
        updates the status to the trace result.

        Track that we've
        set a cursor so _on_trace_ready can defensively restore
        even if signals fire out of pair-order (e.g., a future
        worker that emits trace_ready before trace_started).
        """
        try:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            self._trace_cursor_set = True
        except Exception:
            self._trace_cursor_set = False
        self.status_label.setText('Tracing…')

    def _on_trace_ready(self, r):
        """3.7.9: restore cursor + status after a trace completes.

        Wrap restore in
        try/finally so the cursor is ALWAYS restored even if the
        downstream status update raises.  Also defensive: only
        restore if _trace_cursor_set is True (avoids stacking a
        restoreOverrideCursor() against nothing if trace_ready
        fires without a paired trace_started).
        """
        try:
            if getattr(self, '_trace_cursor_set', False):
                try:
                    QApplication.restoreOverrideCursor()
                except Exception:
                    pass
                self._trace_cursor_set = False
        finally:
            pass  # final-block placeholder for future cleanup hooks
        if r is None:
            self.status_label.setText('No trace')
            return
        try:
            n_alive = int(np.sum(r.image_rays.alive))
            n_total = r.image_rays.n_rays
            self.status_label.setText(
                f'Traced {n_alive}/{n_total} rays')
        except Exception:
            self.status_label.setText('Trace complete')

    def _update_status(self):
        n = self.model.num_elements - 2
        efl = self.model.efl_mm
        bfl = self.model.bfl_mm
        epd = self.model.epd_mm
        wv  = self.model.wavelength_nm
        efl_s = f'{efl:.2f}' if np.isfinite(efl) else '—'
        bfl_s = f'{bfl:.2f}' if np.isfinite(bfl) else '—'
        if np.isfinite(efl) and epd > 0:
            fnum_s = f'{abs(efl) / epd:.2f}'
        else:
            fnum_s = '—'
        self.status_label.setText(f'{n} elements')
        # Permanent right-side metrics
        self.metric_efl.setText(f'EFL {efl_s} mm')
        self.metric_bfl.setText(f'BFL {bfl_s} mm')
        self.metric_fnum.setText(f'f/# {fnum_s}')
        self.metric_epd.setText(f'EPD {epd:.3g} mm')
        self.metric_wv.setText(f'λ {wv:.1f} nm')

    def _mark_dirty(self):
        """Flip dirty=True and refresh the title.  Suppressed during
        programmatic state restores so loads don't immediately show '*'."""
        if self._suppress_dirty_marking:
            return
        if not self._dirty:
            self._dirty = True
            self._refresh_window_title()

    def _set_current_path(self, path):
        self._current_path = path
        self._dirty = False
        self._refresh_window_title()
        if path:
            self._push_recent_file(path)

    _RECENT_LIMIT = 10

    def _recent_files(self):
        """3.7.9: returns a list of ``(path, iso_timestamp)`` tuples,
        most-recent first.  Migrates the legacy ``recent_files``
        (list of paths only) storage transparently -- old entries
        come back with ``timestamp=None`` which the Welcome dock
        renders without an age tag.

        For backward-compat with callers that expected a flat
        string list, use :meth:`_recent_file_paths`.
        """
        try:
            from PySide6.QtCore import QSettings
            s = QSettings('lumenairy', 'OpticalDesigner')
            v = s.value('recent_files') or []
            if isinstance(v, str):
                v = [v]
            out = []
            for entry in v:
                if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                    out.append((str(entry[0]), entry[1]))
                elif entry:
                    out.append((str(entry), None))
            return out
        except Exception:
            return []

    def _recent_file_paths(self):
        """3.7.9: legacy-style path-only view of the recent-files
        list, for callers that pre-date the ``(path, timestamp)``
        format change.
        """
        return [p for p, _ in self._recent_files() if p]

    def _push_recent_file(self, path):
        """3.7.9: prepend (path, current_time_iso) to the recent
        files list, dedup paths, cap at _RECENT_LIMIT, persist.
        """
        try:
            from PySide6.QtCore import QSettings
            import datetime as _dt
            now_iso = _dt.datetime.now().isoformat(timespec='seconds')
            recents = [
                (p, t) for (p, t) in self._recent_files() if p != path]
            recents.insert(0, (path, now_iso))
            recents = recents[:self._RECENT_LIMIT]
            s = QSettings('lumenairy', 'OpticalDesigner')
            # QSettings doesn't reliably round-trip nested tuples on
            # all platforms; store as a flat alternating list and
            # reconstruct on read.
            s.setValue('recent_files', recents)
            if hasattr(self, 'welcome_widget'):
                self.welcome_widget.set_recent_files(recents)
        except Exception:
            pass

    def _open_recent(self, path):
        """Open a path clicked in the Welcome dock recent-files list."""
        if not path or not os.path.exists(path):
            QMessageBox.warning(
                self, 'Open Recent', f'File not found:\n{path}')
            return
        lower = path.lower()
        try:
            self._suppress_dirty_marking = True
            try:
                if lower.endswith('.json'):
                    with open(path, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                    state = self.model._state_from_jsonable(data)
                    self.model._checkpoint()
                    self.model._restore_state(state)
                else:
                    if lower.endswith('.zmx'):
                        from ..io.prescriptions import load_zemax_zmx
                        rx = load_zemax_zmx(path)
                    elif lower.endswith('.seq'):
                        from ..io.prescriptions import load_codev_seq
                        rx = load_codev_seq(path)
                    else:
                        from ..io.prescriptions import load_zemax_prescription_data_txt
                        rx = load_zemax_prescription_data_txt(path)
                    wv = rx.get('wavelength', self.model.wavelength_nm * 1e-9)
                    if isinstance(wv, float) and wv < 1e-3:
                        wv *= 1e9
                    self.model.load_prescription(rx, wv)
            finally:
                self._suppress_dirty_marking = False
            self._set_current_path(path)
            self.status_label.setText(f'Loaded {os.path.basename(path)}')
        except Exception as e:
            diag.report('open-recent', e, context=path)
            QMessageBox.critical(self, 'Load failed', str(e))

    def _open_demo(self):
        """Load the AC254-100-C demo lens (wired to the Welcome dock)."""
        try:
            from ..io.prescriptions import thorlabs_lens
            self._suppress_dirty_marking = True
            try:
                self.model.load_prescription(thorlabs_lens('AC254-100-C'), 1310.0)
            finally:
                self._suppress_dirty_marking = False
            self._dirty = False
            self._refresh_window_title()
            self.status_label.setText('Loaded demo: AC254-100-C')
        except Exception as e:
            QMessageBox.critical(self, 'Demo failed', str(e))

    def _refresh_window_title(self):
        base = 'LumenAiry Designer'
        if self._current_path:
            name = os.path.basename(self._current_path)
            star = '*' if self._dirty else ''
            self.setWindowTitle(f'{base} — {name}{star}')
        else:
            star = '*' if self._dirty else ''
            self.setWindowTitle(f'{base}{(" — Untitled" + star) if star else ""}')

    def _switch_to_workspace(self, idx):
        """Programmatically switch to workspace at idx (Ctrl+digit)."""
        try:
            mgr = self.workspace_mgr
        except AttributeError:
            return
        if not (0 <= idx < len(mgr.workspaces)):
            return
        if idx == mgr.current_index:
            return
        mgr.save_current_layout()
        mgr.apply_index(idx)
        self.workspace_bar.set_current_index(idx)

    # ---- Drag-and-drop file open ------------------------------------

    _DROP_EXTS = ('.zmx', '.txt', '.seq', '.json')

    def dragEnterEvent(self, event):
        md = event.mimeData()
        if md.hasUrls():
            for url in md.urls():
                fp = url.toLocalFile()
                if fp.lower().endswith(self._DROP_EXTS):
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dropEvent(self, event):
        md = event.mimeData()
        if not md.hasUrls():
            event.ignore()
            return
        for url in md.urls():
            fp = url.toLocalFile()
            lower = fp.lower()
            if not lower.endswith(self._DROP_EXTS):
                continue
            try:
                self._suppress_dirty_marking = True
                if lower.endswith('.json'):
                    with open(fp, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                    state = self.model._state_from_jsonable(data)
                    self.model._checkpoint()
                    self.model._restore_state(state)
                else:
                    if lower.endswith('.zmx'):
                        from ..io.prescriptions import load_zemax_zmx
                        rx = load_zemax_zmx(fp)
                    elif lower.endswith('.seq'):
                        from ..io.prescriptions import load_codev_seq
                        rx = load_codev_seq(fp)
                    else:
                        from ..io.prescriptions import load_zemax_prescription_data_txt
                        rx = load_zemax_prescription_data_txt(fp)
                    wv = rx.get('wavelength', self.model.wavelength_nm * 1e-9)
                    if isinstance(wv, float) and wv < 1e-3:
                        wv *= 1e9
                    self.model.load_prescription(rx, wv)
            except Exception as e:
                diag.report('drop-load', e, context=fp)
                QMessageBox.critical(self, 'Load failed', str(e))
                self._suppress_dirty_marking = False
                continue
            finally:
                self._suppress_dirty_marking = False
            self._set_current_path(fp)
            self.status_label.setText(f'Loaded {os.path.basename(fp)}')
            event.acceptProposedAction()
            return  # only handle the first valid file
        event.ignore()

    def _show_about(self):
        # Probe optional deps so users know what's active without
        # opening Wave Optics first.
        def _probe(mod):
            try:
                __import__(mod)
                return True
            except Exception:
                return False
        deps = [
            ('pyFFTW', _probe('pyfftw')),
            ('CuPy (GPU)', _probe('cupy')),
            ('JAX', _probe('jax')),
            ('h5py (HDF5)', _probe('h5py')),
            ('zarr (Zarr)', _probe('zarr')),
            ('numba', _probe('numba')),
            ('astropy (FITS)', _probe('astropy')),
        ]
        deps_html = '<br>'.join(
            f'  {"✓" if ok else "✗"} {name}'
            for name, ok in deps)
        QMessageBox.about(self, 'About LumenAiry Designer',
            '<h3>LumenAiry Designer</h3>'
            '<p>Open-source optical design application built on the '
            '<code>lumenairy</code> library.</p>'
            f'<p>Library version: <b>{_get_version()}</b></p>'
            '<p>Author: Andrew Traverso · License: MIT</p>'
            '<p><b>Optional dependencies detected</b>:<br>'
            f'{deps_html}</p>'
            '<p><a href="https://github.com/travaj24/LumenAiry">'
            'GitHub</a> · '
            '<a href="https://github.com/travaj24/LumenAiry/wiki">'
            'Wiki</a> · '
            '<a href="https://github.com/travaj24/LumenAiry/issues">'
            'Report a bug</a></p>')

    def _open_command_palette(self):
        """Manual entry point for the command palette (Help menu).

        The Ctrl+K / Ctrl+Shift+P shortcut also opens the same dialog
        via the QShortcut installed in __init__.
        """
        from .command_palette import CommandPalette
        dlg = CommandPalette(self, self)
        try:
            geom = self.geometry()
            dlg.move(
                geom.x() + (geom.width() - dlg.width()) // 2,
                geom.y() + 60,
            )
        except Exception:
            pass
        dlg.exec()

    def _show_lens_options(self):
        """Open the tabbed lens-function options dialog.

        Stores the user's choices on ``model.lens_options``; the
        Wave-Optics dock reads them back when delegating to the
        real-lens functions.
        """
        from .lens_options_dialog import LensOptionsDialog
        dlg = LensOptionsDialog(self.model, self)
        if dlg.exec() == 1:  # QDialog.Accepted
            # Refresh the wave-optics forecast so the user can see
            # immediately if their changes matter for cost (e.g.
            # turning off parallel_amp pushes the forecast up).
            try:
                self.waveoptics_widget._update_forecast()
            except Exception:
                pass
            self.status_label.setText('Lens function options updated.')

    def _show_scale_dialog(self):
        """Tools > Scale system… (3.5.9).

        Wraps :func:`lumenairy.scale_prescription`: every linear
        dimension (radii, thicknesses, semi-diameters, aperture
        diameter, asphere coefficients) multiplied by ``factor``;
        F-number and NA are preserved.  Result is loaded back into
        the model and pushed onto the undo stack so the operation
        is reversible from the menu's standard Edit > Undo.
        """
        from PySide6.QtWidgets import QDoubleSpinBox, QDialog, QVBoxLayout, \
            QFormLayout, QDialogButtonBox, QLabel
        try:
            pres = self.model.to_prescription()
        except Exception as exc:
            QMessageBox.warning(self, 'Scale system',
                                 f'Could not export current system: '
                                 f'{type(exc).__name__}: {exc}')
            return

        dlg = QDialog(self)
        dlg.setWindowTitle('Scale system')
        v = QVBoxLayout(dlg)
        v.addWidget(QLabel(
            'Multiply every linear dimension (radii, thicknesses,\n'
            'semi-diameters, aperture, aspheric coeffs) by the\n'
            'scale factor.  F-number and NA are preserved; the\n'
            'wavelength is NOT scaled.'))
        form = QFormLayout()
        spin = QDoubleSpinBox()
        spin.setDecimals(6)
        spin.setRange(1e-6, 1e6)
        spin.setValue(1.0)
        spin.setToolTip(
            'Common values: 0.001 to convert mm-built systems to '
            'metres; 1000 for the reverse.  Any positive factor is '
            'physically meaningful by self-similarity.')
        form.addRow('Scale factor:', spin)
        v.addLayout(form)
        bb = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        v.addWidget(bb)
        if dlg.exec() != QDialog.Accepted:
            return

        factor = float(spin.value())
        if factor <= 0 or not np.isfinite(factor):
            QMessageBox.warning(self, 'Scale system',
                                 'Scale factor must be a positive '
                                 'finite number.')
            return
        try:
            import lumenairy as _la
            scaled = _la.scale_prescription(pres, factor)
        except Exception as exc:
            QMessageBox.warning(self, 'Scale system',
                                 f'scale_prescription failed: '
                                 f'{type(exc).__name__}: {exc}')
            return

        try:
            self.model.load_prescription(scaled,
                                          wavelength_nm=self.model.wavelength_nm)
        except Exception as exc:
            QMessageBox.warning(self, 'Scale system',
                                 f'Could not load the scaled '
                                 f'prescription back into the model: '
                                 f'{type(exc).__name__}: {exc}')
            return
        self.status_label.setText(
            f'System scaled by {factor:g} (linear dimensions only).')

    # ────────────────────────────────────────────────────────────────
    # 3.6 helpers — Save As, source presets, dock helpers, Help menu
    # ────────────────────────────────────────────────────────────────

    def _save_json_design_as(self):
        """Save Design As: forces the file dialog regardless of any
        previously-saved path.  Promotes a chosen path to current.
        """
        prev = self._current_path
        self._current_path = ''   # force fresh dialog
        self._save_json_design()
        if not self._current_path:
            self._current_path = prev  # user cancelled

    def _ins_source_preset(self, kind: str):
        """Apply a quick source preset.  Mirrors the source-row form
        on the element table but reachable from Insert > Source so
        new users aren't forced to hunt for row 0.
        """
        from .model import SourceDefinition
        # The source-type combo is built from SourceDefinition.TYPES
        # (element_table.py), and every ``source_type`` branch in
        # ``to_source`` / ``describe`` / the layout glyphs dispatches on
        # membership of that list.  An unlisted string is therefore not
        # a source at all -- it silently falls through every branch to
        # the plane-wave default -- so reject it here rather than
        # installing it.
        if kind not in SourceDefinition.TYPES:
            raise ValueError(
                f'_ins_source_preset: unknown source kind {kind!r}; '
                f'expected one of {SourceDefinition.TYPES}.')
        defaults = {
            'plane_wave': dict(),
            'gaussian': dict(beam_diameter_mm=1.0),
            'gaussian_aperture': dict(sigma_mm=5.0),
            'top_hat': dict(top_hat_diameter_mm=2.0),
            'fiber_mode': dict(fiber_mfd_um=10.4, fiber_NA=0.14),
            'point_source': dict(object_distance_mm=1000.0),
        }
        kwargs = defaults.get(kind, {})
        # ``SystemModel.source`` is a read-only property, so assigning
        # to it raised AttributeError out of the Qt slot and all six
        # Insert > Source presets were dead.  ``set_source`` is the
        # mutator: it checkpoints for undo, syncs the wavelength,
        # invalidates the caches and emits ``system_changed``.
        self.model.set_source(SourceDefinition(
            kind, wavelength_nm=self.model.wavelength_nm, **kwargs))
        self.status_label.setText(
            f'Source set to: {self.model.source.describe()}')

    def _fkey_run(self, dock_attr: str):
        """F-key dispatcher: raise the named dock and (when it
        exposes a Run-equivalent action) trigger it so a single
        keystroke produces the analysis the user wanted.
        """
        dock = getattr(self, dock_attr, None)
        if dock is None:
            return
        self._show_and_raise(dock)
        widget = dock.widget()
        # Look for a sensible run-button to click.  Each dock that
        # opts in exposes either a 'btn_run' or a method named
        # 'run' / 'compute' / 'recompute'.
        for attr in ('btn_run', 'btn_compute', 'btn_recompute'):
            btn = getattr(widget, attr, None)
            if btn is not None and btn.isEnabled():
                btn.click()
                return
        for m in ('run', 'compute', 'recompute', '_run', '_compute'):
            f = getattr(widget, m, None)
            if callable(f):
                try:
                    f()
                except Exception:
                    pass
                return

    def _open_mhs_tab(self):
        """Raise the Wave Optics dock and switch to its Custom MHS
        chain tab so the menu entry actually lands the user there.
        """
        self._show_and_raise(self.waveoptics_dock)
        try:
            self.waveoptics_widget._tabs.setCurrentIndex(1)
        except Exception:
            pass

    def _show_whats_new(self, *, force_show=False):
        """Show the in-app changelog highlight for the current version.

        Stored vs current __version__ comparison: when the GUI starts,
        if last_seen_version != current and the user hasn't opted out,
        the same modal pops automatically (see __init__'s call).
        """
        from .. import __version__
        title = f'What\'s New in {__version__}'
        body = (
            f'<h3>LumenAiry Designer {__version__}</h3>'
            '<p>v5.4.0 is the largest release in the v5.x line; '
            'it closes the v5.3.2 library + GUI audits in a '
            'coordinated ship.</p>'
            '<h4>New docks</h4>'
            '<ul>'
            '<li><b>Wavefront map</b> — OPD visualisation with '
            'live optimiser hook</li>'
            '<li><b>AO closed-loop</b> — DM + WFS + leaky-'
            'integrator controller</li>'
            '<li><b>Coronagraph workflow</b> — 4-stop chain '
            'builder</li>'
            '<li><b>Operator algebra</b> — symbolic optical-'
            'system construction</li>'
            '<li><b>Thin-film coatings</b> — stack designer '
            'with 12-material registry</li>'
            '<li><b>Log viewer</b> — v5.3.2 telemetry stream</li>'
            '<li><b>Chebyshev fit</b> — freeform metrology tool</li>'
            '</ul>'
            '<h4>Library extensions</h4>'
            '<p>7 new primitives retire dock-inline workarounds: '
            '<code>make_shack_hartmann_wfs</code>, '
            '<code>zernike_decompose</code> (normalization / '
            'weighting), <code>retrace_ghost_path</code>, '
            '<code>create_*_phase_mask</code>, '
            '<code>COATING_MATERIAL_REGISTRY</code>, '
            '<code>chebyshev_fit_2d</code>.</p>'
            '<p><b>See <a href="https://github.com/travaj24/'
            'LumenAiry/blob/main/CHANGELOG.md">CHANGELOG.md</a></b> '
            'for complete history.  Press Ctrl+K for the command '
            'palette to discover new docks.</p>'
        )
        QMessageBox.about(self, title, body)
        try:
            from PySide6.QtCore import QSettings
            s = QSettings('lumenairy', 'OpticalDesigner')
            s.setValue('last_seen_version', __version__)
        except Exception:
            pass

    def _maybe_show_whats_new_on_startup(self):
        """Auto-open the What's New modal once per release."""
        try:
            from PySide6.QtCore import QSettings
            from .. import __version__
            s = QSettings('lumenairy', 'OpticalDesigner')
            seen = s.value('last_seen_version', '') or ''
            if str(seen) != str(__version__):
                self._show_whats_new()
        except Exception:
            pass

    def _open_gui_readme(self):
        """Open GUI_README.md from the install root in the OS handler."""
        import os
        from PySide6.QtGui import QDesktopServices
        from PySide6.QtCore import QUrl
        candidates = [
            os.path.join(os.path.dirname(__file__),
                         '..', '..', 'GUI_README.md'),
            os.path.join(os.path.dirname(__file__),
                         '..', '..', '..', 'GUI_README.md'),
        ]
        for path in candidates:
            path = os.path.abspath(path)
            if os.path.exists(path):
                QDesktopServices.openUrl(QUrl.fromLocalFile(path))
                return
        QMessageBox.information(
            self, 'GUI README',
            'Could not locate GUI_README.md beside the install.  '
            'Visit the wiki: '
            'https://github.com/travaj24/LumenAiry/wiki')

    def _open_examples_folder(self):
        """Locate and open the examples/ folder shipped with the repo."""
        import os
        from PySide6.QtGui import QDesktopServices
        from PySide6.QtCore import QUrl
        candidates = [
            os.path.join(os.path.dirname(__file__),
                         '..', '..', 'examples'),
            os.path.join(os.path.dirname(__file__),
                         '..', '..', '..', 'examples'),
        ]
        for path in candidates:
            path = os.path.abspath(path)
            if os.path.isdir(path):
                QDesktopServices.openUrl(QUrl.fromLocalFile(path))
                return
        QMessageBox.information(
            self, 'Examples',
            'Could not locate the examples/ folder beside the install.')

    def _open_wiki(self):
        from PySide6.QtGui import QDesktopServices
        from PySide6.QtCore import QUrl
        QDesktopServices.openUrl(QUrl(
            'https://github.com/travaj24/LumenAiry/wiki'))

    def _open_issues(self):
        from PySide6.QtGui import QDesktopServices
        from PySide6.QtCore import QUrl
        QDesktopServices.openUrl(QUrl(
            'https://github.com/travaj24/LumenAiry/issues'))


def _get_version():
    try:
        from .. import __version__
        return __version__
    except Exception:
        return '?'


def _cli_main():
    """Entry point for the ``lumenairy-designer`` console script."""
    import sys
    from PySide6.QtWidgets import QApplication
    app = QApplication(sys.argv)
    app.setApplicationName('LumenAiry Designer')
    apply_dark_theme(app)
    window = MainWindow()
    args = sys.argv[1:]
    if '--demo' in args:
        from ..io.prescriptions import thorlabs_lens
        window.model.load_prescription(thorlabs_lens('AC254-100-C'), 1310.0)
    elif args and not args[0].startswith('-'):
        fp = args[0]
        try:
            lower = fp.lower()
            if lower.endswith('.zmx'):
                from ..io.prescriptions import load_zemax_zmx
                rx = load_zemax_zmx(fp)
            elif lower.endswith('.seq'):
                from ..io.prescriptions import load_codev_seq
                rx = load_codev_seq(fp)
            else:
                from ..io.prescriptions import load_zemax_prescription_data_txt
                rx = load_zemax_prescription_data_txt(fp)
            wv = rx.get('wavelength', 1310e-9)
            if isinstance(wv, float) and wv < 1e-3: wv *= 1e9
            window.model.load_prescription(rx, wv)
        except Exception as e:
            print(f'Error: {e}', file=sys.stderr)
    window.show()
    sys.exit(app.exec())


# ════════════════════════════════════════════════════════════════════════
# Themes
# ════════════════════════════════════════════════════════════════════════

THEMES = {
    'dark': {
        'bg': '#0a0c10', 'panel': '#12161e', 'base': '#0c1018',
        'alt_base': '#0e1118', 'text': '#dde8f8', 'dim': '#7a94b8',
        'border': '#2a3548', 'btn': '#1a2030', 'hover': '#243048',
        'grid': '#1a2030', 'highlight_text': '#ffffff',
    },
    'light': {
        'bg': '#f0f2f5', 'panel': '#ffffff', 'base': '#ffffff',
        'alt_base': '#f5f6f8', 'text': '#1a1a2e', 'dim': '#6a7a8a',
        'border': '#c0c8d4', 'btn': '#e8ecf0', 'hover': '#d0d8e4',
        'grid': '#e0e4e8', 'highlight_text': '#ffffff',
    },
    'midnight': {
        'bg': '#0d1117', 'panel': '#161b22', 'base': '#0d1117',
        'alt_base': '#111820', 'text': '#c9d1d9', 'dim': '#8b949e',
        'border': '#30363d', 'btn': '#21262d', 'hover': '#30363d',
        'grid': '#21262d', 'highlight_text': '#ffffff',
    },
}


class _WheelOnFocusFilter(QObject):
    """3.7.9: swallow ALL wheel events on spin boxes / combo boxes
    / sliders, regardless of focus state.

    The default Qt behaviour binds ``wheelEvent`` to value-change
    on every spinbox / combobox / slider, which is a recurring
    source of "I scrolled and the value changed" friction --
    including while the widget is focused, because users
    routinely scroll the surrounding form area without intending
    to edit a value.

    3.7.9 first cut filtered only unfocused widgets; users
    reported the focused-and-scrolling case was still broken
    (which it was -- once you click into a spinbox to type, any
    subsequent scroll edit-bombs it).  3.7.9 hotfix: block the
    wheel entirely on these widgets.  Users who want
    scroll-to-edit can click the up/down arrows or type the
    value; the scroll is reserved for actual page scrolling.

    Implementation: intercept ``QEvent.Wheel`` events targeted at
    one of the affected widget classes, call ``event.ignore()``
    so Qt re-dispatches to the parent (a containing scroll area
    will receive it and scroll the form normally), and return
    True to halt the wheel-edit handler.
    """

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Wheel:
            from PySide6.QtWidgets import (
                QAbstractSpinBox, QComboBox, QSlider,
            )
            if isinstance(watched, (QAbstractSpinBox, QComboBox, QSlider)):
                event.ignore()
                return True
        return False


_WHEEL_FILTER_SINGLETON = None


def apply_theme(app, prefs=None):
    """Apply a theme with configurable accent color."""
    global _WHEEL_FILTER_SINGLETON
    # Install the wheel-on-focus filter once per app.  Idempotent
    # (the singleton check prevents duplicate filters on every
    # theme change).
    if _WHEEL_FILTER_SINGLETON is None:
        _WHEEL_FILTER_SINGLETON = _WheelOnFocusFilter(app)
        app.installEventFilter(_WHEEL_FILTER_SINGLETON)
    if prefs is None:
        prefs = {'theme': 'dark', 'accent': '#5cb8ff'}

    theme_name = prefs.get('theme', 'dark')
    accent = prefs.get('accent', '#5cb8ff')
    t = THEMES.get(theme_name, THEMES['dark'])

    pal = QPalette()
    pal.setColor(QPalette.Window, QColor(t['bg']))
    pal.setColor(QPalette.WindowText, QColor(t['text']))
    pal.setColor(QPalette.Base, QColor(t['base']))
    pal.setColor(QPalette.AlternateBase, QColor(t['alt_base']))
    pal.setColor(QPalette.Text, QColor(t['text']))
    pal.setColor(QPalette.Button, QColor(t['btn']))
    pal.setColor(QPalette.ButtonText, QColor(t['text']))
    pal.setColor(QPalette.Highlight, QColor(accent))
    pal.setColor(QPalette.HighlightedText, QColor(t['highlight_text']))
    pal.setColor(QPalette.ToolTipBase, QColor(t['panel']))
    pal.setColor(QPalette.ToolTipText, QColor(t['text']))
    pal.setColor(QPalette.PlaceholderText, QColor(t['dim']))
    pal.setColor(QPalette.Mid, QColor(t['border']))
    pal.setColor(QPalette.Dark, QColor(t['bg']))
    pal.setColor(QPalette.Shadow, QColor('#000000'))
    app.setPalette(pal)

    # Build stylesheet with the theme colors and accent
    bg = t['bg']; panel = t['panel']; text = t['text']; dim = t['dim']
    border = t['border']; btn = t['btn']; hover = t['hover']; grid = t['grid']

    app.setStyleSheet(f"""
        QMainWindow {{ background: {bg}; }}
        QMainWindow::separator {{ background: {border}; width: 4px; height: 4px; }}
        QMainWindow::separator:hover {{ background: {accent}; }}
        QDockWidget {{ color: {dim}; font-size: 12px; font-weight: bold; border: 1px solid {border}; }}
        QDockWidget::title {{ background: {panel}; padding: 6px; border-bottom: 1px solid {border}; }}
        QTabBar::tab {{ background: {panel}; color: {dim}; padding: 6px 14px; border: 1px solid {border}; border-bottom: none; font-family: Consolas; font-size: 11px; }}
        QTabBar::tab:selected {{ background: {hover}; color: {text}; border-bottom: 2px solid {accent}; }}
        QTabBar::tab:hover {{ background: {hover}; color: {text}; }}
        QMenuBar {{ background: {panel}; color: {text}; border-bottom: 1px solid {border}; }}
        QMenuBar::item:selected {{ background: {hover}; }}
        QMenu {{ background: {panel}; color: {text}; border: 1px solid {border}; }}
        QMenu::item:selected {{ background: {hover}; }}
        QToolBar {{ background: {panel}; border-bottom: 1px solid {border}; spacing: 4px; padding: 2px; }}
        QToolButton {{ background: {btn}; border: 1px solid {border}; color: {text}; padding: 4px 10px; font-family: Consolas; font-size: 12px; }}
        QToolButton:hover {{ background: {hover}; border-color: {accent}; }}
        QToolButton:pressed {{ background: {hover}; }}
        QStatusBar {{ background: {panel}; color: {dim}; border-top: 1px solid {border}; font-family: Consolas; font-size: 12px; }}
        QTableView {{ background: {bg}; alternate-background-color: {t['alt_base']}; color: {text}; gridline-color: {grid}; border: none; font-family: Consolas; font-size: 12px; selection-background-color: {hover}; }}
        QHeaderView::section {{ background: {panel}; color: {dim}; border: 1px solid {grid}; padding: 4px; font-family: Consolas; font-size: 11px; font-weight: bold; }}
        QLineEdit {{ background: {btn}; color: {text}; border: 1px solid {border}; padding: 3px 6px; font-family: Consolas; font-size: 12px; }}
        QLineEdit:focus {{ border-color: {accent}; }}
        QPushButton {{ background: {btn}; border: 1px solid {border}; color: {text}; padding: 5px 12px; font-family: Consolas; font-size: 12px; }}
        QPushButton:hover {{ background: {hover}; border-color: {accent}; }}
        QPushButton:pressed {{ background: {hover}; }}
        QPushButton:checked {{ background: {accent}; color: {t['highlight_text']}; }}
        QPushButton#run_button {{ background: {accent}; border: 1px solid {accent}; color: {t['highlight_text']}; padding: 6px 16px; font-weight: bold; }}
        QPushButton#run_button:hover {{ background: {hover}; border-color: {accent}; }}
        QPushButton#run_button:disabled {{ background: {btn}; color: {dim}; border: 1px solid {border}; }}
        QLabel {{ color: {text}; font-family: Consolas; font-size: 12px; }}
        QComboBox {{ background: {btn}; color: {text}; border: 1px solid {border}; padding: 3px 6px; font-family: Consolas; }}
        QComboBox:hover {{ border-color: {accent}; }}
        QComboBox QAbstractItemView {{ background: {panel}; color: {text}; border: 1px solid {border}; selection-background-color: {hover}; }}
        QScrollBar:vertical {{ background: {bg}; width: 10px; border: none; }}
        QScrollBar::handle:vertical {{ background: {border}; border-radius: 4px; min-height: 20px; }}
        QScrollBar::handle:vertical:hover {{ background: {dim}; }}
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
        QScrollBar:horizontal {{ background: {bg}; height: 10px; border: none; }}
        QScrollBar::handle:horizontal {{ background: {border}; border-radius: 4px; min-width: 20px; }}
        QScrollBar::handle:horizontal:hover {{ background: {dim}; }}
        QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0; }}
        QSplitter::handle {{ background: {border}; }}
        QSplitter::handle:hover {{ background: {accent}; }}
        QGroupBox {{ border: 1px solid {border}; margin-top: 8px; padding-top: 12px; color: {dim}; font-family: Consolas; font-size: 11px; }}
        QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 4px; }}
        QSpinBox, QDoubleSpinBox {{ background: {btn}; color: {text}; border: 1px solid {border}; padding: 2px 4px; font-family: Consolas; }}
        QSpinBox:focus, QDoubleSpinBox:focus {{ border-color: {accent}; }}
        QTextEdit {{ background: {bg}; color: {dim}; border: none; }}
        QProgressBar {{ background: {btn}; border: 1px solid {border}; text-align: center; color: {text}; font-size: 11px; }}
        QProgressBar::chunk {{ background: {accent}; }}
        QCheckBox {{ color: {text}; spacing: 6px; }}
        QCheckBox::indicator {{
            width: 14px; height: 14px;
            border: 1px solid {dim};
            border-radius: 2px;
            background: {btn};
        }}
        QCheckBox::indicator:hover {{ border: 1px solid {accent}; }}
        QCheckBox::indicator:checked {{
            background: {accent};
            border: 1px solid {accent};
            image: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 14 14'><path d='M2.5 7.5 L5.8 10.8 L11.5 3.5' fill='none' stroke='white' stroke-width='2.4' stroke-linecap='round' stroke-linejoin='round'/></svg>");
        }}
        QCheckBox::indicator:checked:hover {{ background: {hover}; border-color: {accent}; }}
        QCheckBox::indicator:indeterminate {{
            background: {btn};
            border: 1px solid {accent};
            image: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 14 14'><line x1='3' y1='7' x2='11' y2='7' stroke='%23dde8f8' stroke-width='2.4' stroke-linecap='round'/></svg>");
        }}
        QCheckBox::indicator:disabled {{
            border: 1px solid {grid};
            background: {bg};
        }}
        QGroupBox::indicator {{
            width: 14px; height: 14px;
            border: 1px solid {dim};
            border-radius: 2px;
            background: {btn};
        }}
        QGroupBox::indicator:checked {{
            background: {accent};
            border: 1px solid {accent};
            image: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 14 14'><path d='M2.5 7.5 L5.8 10.8 L11.5 3.5' fill='none' stroke='white' stroke-width='2.4' stroke-linecap='round' stroke-linejoin='round'/></svg>");
        }}
    """)


def apply_dark_theme(app):
    """Backward-compatible entry point — applies dark theme with default accent."""
    apply_theme(app, {'theme': 'dark', 'accent': '#5cb8ff'})
