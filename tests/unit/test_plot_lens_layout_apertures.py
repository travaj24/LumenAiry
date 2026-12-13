"""``plot_lens_layout`` draws each surface over ITS OWN clear aperture.

THE DEFECT.  With no ``semi_diameter`` keyword the function took ONE
half-height -- ``aperture_diameter / 2``, else the largest per-surface
semi-diameter -- and drew every surface out to it.  A strongly curved
surface with a small clear aperture was then drawn far beyond its rim and
ran through the next element: on the finalized design-larch file the last
back-group surface (R 11.40 mm, semi-diameter 5.47 mm) was drawn to
9.72 mm, where its sag of 5.4 mm crosses the window 1.5 mm behind it.

The contract pinned here:

* each surface is drawn to the prescription's own per-surface
  semi-diameter (or, without one, its aperture record; the single
  fallback value only for a surface that has neither); the explicit
  ``semi_diameter`` keyword still overrides every surface;
* the two surfaces of one glass element are joined by a flat step out to
  the larger of their two semi-diameters and an edge line, and no drawn
  glass crosses the next element's glass;
* the object plane is drawn at the TRUE conjugate
  (``object_to_first_vertex_m`` / ``object_at_infinity`` of a loaded
  file), not at the legacy launch plane ``object_distance``.

Assertions read ``Line2D`` / ``Polygon`` artist data (by ``gid``), never
pixels.
"""
import os
import tempfile
import warnings

import numpy as np
import pytest

matplotlib = pytest.importorskip('matplotlib')
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from lumenairy.analysis.plotting import plot_lens_layout  # noqa: E402
from lumenairy.io.prescriptions_zemax import load_zemax_zmx  # noqa: E402
from tests.support.design_data import design_data_path  # noqa: E402

_RSA = design_data_path('designs')
DESIGN_LARCH = os.path.join(
    _RSA, r'larch\larch_doe.zmx')
ACHROMAT = os.path.join(
    _RSA, r'larch\candidates\study45_ladder_RB.zmx')
ACHROMAT_DOUBLET = os.path.join(
    _RSA,
    r'larch\candidates\study11_B2p_doublet_as_built.zmx')

_HEADER = ['VERS 210000 0 123 0 0', 'MODE SEQ', 'NAME layout_test',
           'UNIT MM X W X CM MR CPMM', 'ENPD 10.0', 'WAVM 1 1.31 1.0',
           'PWAV 1']


def _meniscus_then_window():
    """STOP (DIAM 9.72) -- meniscus R 20 / R 11.4 (DIAM 6 / 5.47), 4 mm
    N-BK7 -- 1.5 mm air -- 1 mm flat window (DIAM 6) -- image.  The back
    surface's sag at its own rim (5.47 mm) is 1.40 mm; at 9.72 mm it is
    5.44 mm, through the window."""
    return _HEADER + [
        'SURF 0', '  TYPE STANDARD', '  CURV 0.0', '  DISZ INFINITY',
        'SURF 1', '  STOP', '  TYPE STANDARD', '  CURV 0.0', '  DISZ 5.0',
        '  DIAM 9.72',
        'SURF 2', '  TYPE STANDARD', '  CURV 0.05 0 0 0 0 ""', '  DISZ 4.0',
        '  GLAS N-BK7 0 0 1.5 50.0', '  DIAM 6.0',
        'SURF 3', '  TYPE STANDARD', '  CURV 0.087719298245614 0 0 0 0 ""',
        '  DISZ 1.5', '  DIAM 5.47',
        'SURF 4', '  TYPE STANDARD', '  CURV 0.0', '  DISZ 1.0',
        '  GLAS N-BK7 0 0 1.5 50.0', '  DIAM 6.0',
        'SURF 5', '  TYPE STANDARD', '  CURV 0.0', '  DISZ 20.0',
        '  DIAM 6.0',
        'SURF 6', '  TYPE STANDARD', '  CURV 0.0', '  DISZ 0.0',
        '  DIAM 3.0',
        'BLNK',
    ]


def _finite_object_stop_in_front():
    """Object 30 mm -- STOP plane (DIAM 2) -- 4 mm -- biconvex singlet:
    the legacy launch plane ``object_distance`` is 4 mm (the stop, which
    lies outside the lens window, to the first vertex), the true conjugate
    ``object_to_first_vertex_m`` 34 mm."""
    return _HEADER + [
        'SURF 0', '  TYPE STANDARD', '  CURV 0.0', '  DISZ 30.0',
        'SURF 1', '  STOP', '  TYPE STANDARD', '  CURV 0.0', '  DISZ 4.0',
        '  DIAM 2.0',
        'SURF 2', '  TYPE STANDARD', '  CURV 0.02 0 0 0 0 ""', '  DISZ 4.0',
        '  GLAS N-BK7 0 0 1.5 50.0', '  DIAM 6.0',
        'SURF 3', '  TYPE STANDARD', '  CURV -0.02 0 0 0 0 ""',
        '  DISZ 60.0', '  DIAM 6.0',
        'SURF 4', '  TYPE STANDARD', '  CURV 0.0', '  DISZ 0.0',
        '  DIAM 3.0',
        'BLNK',
    ]


def _load_lines(lines, **kw):
    fd, path = tempfile.mkstemp(suffix='.zmx', text=True)
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    try:
        return _load_path(path, **kw)
    finally:
        os.unlink(path)


def _load_path(path, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return load_zemax_zmx(path, **kw)


def _local(path, **kw):
    if not os.path.isfile(path):
        pytest.skip('design file not present (local)')
    return _load_path(path, **kw)


def _draw(rx, **kw):
    kw.setdefault('show_rays', False)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        fig, ax = plot_lens_layout(rx, **kw)
    return fig, ax


def _surface_curves(ax, n):
    """The drawn (z, h) curve of each lens surface: by ``gid`` when the
    renderer sets one, else (the historical renderer) the first ``n``
    lines, which it drew one per surface in order."""
    by_gid = {ln.get_gid(): ln for ln in ax.lines}
    if all(f'surface_{i}' in by_gid for i in range(n)):
        lines = [by_gid[f'surface_{i}'] for i in range(n)]
    else:
        lines = ax.lines[:n]
    return [(np.asarray(ln.get_xdata(), float),
             np.asarray(ln.get_ydata(), float)) for ln in lines]


def _glass_polygons(ax):
    out = []
    for p in ax.patches:
        try:
            xy = np.asarray(p.get_xy(), float)
        except AttributeError:
            continue
        out.append(xy)
    return out


def _segments_at(poly, h):
    """z-intervals of a closed polygon on the horizontal line at h
    (even-odd rule)."""
    zs = []
    n = len(poly)
    for k in range(n):
        (z0, h0), (z1, h1) = poly[k], poly[(k + 1) % n]
        if (h0 <= h < h1) or (h1 <= h < h0):
            zs.append(z0 + (h - h0) * (z1 - z0) / (h1 - h0))
    zs.sort()
    return [(zs[i], zs[i + 1]) for i in range(0, len(zs) - 1, 2)]


def _assert_no_glass_crossing(ax, tol=1e-9):
    """No two drawn glass regions overlap at any height."""
    polys = _glass_polygons(ax)
    assert polys, 'no glass drawn'
    hmax = max(float(np.max(np.abs(p[:, 1]))) for p in polys)
    worst = 0.0
    where = None
    for h in np.linspace(-hmax, hmax, 801):
        segs = []
        for k, p in enumerate(polys):
            segs += [(a, b, k) for a, b in _segments_at(p, h)]
        segs.sort()
        for (a0, b0, k0), (a1, b1, k1) in zip(segs, segs[1:]):
            over = b0 - a1
            if k0 != k1 and over > worst:
                worst, where = over, (h, k0, k1)
    assert worst <= tol, (
        f'drawn glass overlaps by {worst * 1e3:.4g} mm at h = '
        f'{where[0] * 1e3:.4g} mm (glass regions {where[1]} / {where[2]})')


def _assert_half_heights_are_the_loaders(rx, ax):
    sds = [s.get('semi_diameter') for s in rx['surfaces']]
    curves = _surface_curves(ax, len(sds))
    for i, ((z, h), sd) in enumerate(zip(curves, sds)):
        assert sd is not None and np.isfinite(sd) and sd > 0, i
        assert float(np.max(np.abs(h))) == pytest.approx(sd, rel=1e-12), (
            f'surface {i}: drawn to {np.max(np.abs(h)) * 1e3:.4f} mm, '
            f'semi-diameter {sd * 1e3:.4f} mm')


# --- synthetic (always runs) ------------------------------------------------


def test_synthetic_no_drawn_glass_crosses_the_next_glass():
    rx = _load_lines(_meniscus_then_window(), surface_range=(1, 5))
    fig, ax = _draw(rx)
    try:
        _assert_no_glass_crossing(ax)
    finally:
        plt.close(fig)


def test_synthetic_per_surface_half_heights_are_the_loaders():
    rx = _load_lines(_meniscus_then_window(), surface_range=(1, 5))
    fig, ax = _draw(rx)
    try:
        _assert_half_heights_are_the_loaders(rx, ax)
    finally:
        plt.close(fig)


def test_the_keyword_still_overrides_every_surface():
    rx = _load_lines(_meniscus_then_window(), surface_range=(1, 5))
    fig, ax = _draw(rx, semi_diameter=2e-3)
    try:
        for z, h in _surface_curves(ax, len(rx['surfaces'])):
            assert float(np.max(np.abs(h))) == pytest.approx(2e-3,
                                                             rel=1e-12)
    finally:
        plt.close(fig)


def test_an_element_edge_joins_two_different_semi_diameters():
    """The meniscus (6.0 / 5.47 mm): the smaller back surface gets a flat
    step from its rim out to 6.0 mm at its rim sag, and the edge line
    runs at 6.0 mm between the two surfaces."""
    rx = _load_lines(_meniscus_then_window(), surface_range=(1, 5))
    fig, ax = _draw(rx)
    try:
        edges = [ln for ln in ax.lines if ln.get_gid() == 'edge_1']
        assert edges, 'no edge drawn for the meniscus (surfaces 1-2)'
        pts = np.concatenate([np.c_[ln.get_xdata(), ln.get_ydata()]
                              for ln in edges])
        (zf, hf), (zb, hb) = _surface_curves(ax, 3)[1:3]
        top = pts[pts[:, 1] > 0]
        assert np.max(top[:, 1]) == pytest.approx(6.0e-3, rel=1e-12)
        # the step sits at the back surface's rim sag
        z_back_rim = zb[np.argmax(hb)]
        assert np.any(np.isclose(top[:, 0], z_back_rim, rtol=0,
                                 atol=1e-12)
                      & np.isclose(top[:, 1], 5.47e-3, rtol=1e-12))
    finally:
        plt.close(fig)


def test_the_object_plane_is_drawn_at_the_true_conjugate():
    rx = _load_lines(_finite_object_stop_in_front())
    assert rx['object_distance'] == pytest.approx(0.004)
    assert rx['object_to_first_vertex_m'] == pytest.approx(0.034)
    fig, ax = _draw(rx, show_rays=True)
    try:
        obj = [ln for ln in ax.lines if ln.get_gid() == 'object_plane']
        assert len(obj) == 1, 'no object plane drawn'
        z = np.asarray(obj[0].get_xdata(), float)
        assert np.allclose(z, -0.034, rtol=0, atol=1e-12)
        # the fans start at the same plane
        rays = [ln for ln in ax.lines if ln.get_gid() == 'ray']
        assert rays
        assert all(float(ln.get_xdata()[0]) == pytest.approx(-0.034)
                   for ln in rays)
    finally:
        plt.close(fig)


def test_an_object_at_infinity_draws_no_object_plane():
    rx = _load_lines(_meniscus_then_window(), surface_range=(1, 5))
    fig, ax = _draw(rx, show_rays=True)
    try:
        assert not [ln for ln in ax.lines
                    if ln.get_gid() == 'object_plane']
    finally:
        plt.close(fig)


# --- local design files -----------------------------------------------------


@pytest.mark.parametrize('where', ['source', 'lens_surface'])
def test_a_decentred_file_draws_without_glass_crossing(where):
    """A decentred surface: a COORDBRK decenter of 0.6 mm in front of the
    stop and the lens (an off-axis source, returned as object_offset_m), or
    an SCBD decenter of 0.3 mm on the meniscus back surface (imported
    centred with ignore_lens_decenter_tilt=True).  Decenters are not
    rendered (see Notes); the per-surface apertures must still not
    cross."""
    lines = _meniscus_then_window()
    kw = {'surface_range': (2, 6)}
    if where == 'source':
        out = []
        for ln in lines:
            if ln.startswith('SURF '):
                n = int(ln.split()[1])
                if n == 1:
                    out += ['SURF 1', '  TYPE COORDBRK', '  PARM 2 0.6',
                            '  DISZ 0']
                if n >= 1:
                    ln = f'SURF {n + 1}'
            out.append(ln)
        lines = out
    else:
        out = []
        for ln in lines:
            out.append(ln)
            if ln == 'SURF 3':
                out.append('  SCBD 1 0 0 0.3 0 0 0 0')
        lines = out
        kw = {'surface_range': (1, 5), 'ignore_lens_decenter_tilt': True}
    rx = _load_lines(lines, **kw)
    if where == 'source':
        # the source sits 0.6 mm below the lens axis that the lens was
        # decentred onto
        assert rx['object_offset_m'][1] == pytest.approx(-0.6e-3)
    else:
        assert rx['ignored_lens_decenter_tilt']
    fig, ax = _draw(rx)
    try:
        _assert_no_glass_crossing(ax)
        _assert_half_heights_are_the_loaders(rx, ax)
    finally:
        plt.close(fig)


@pytest.mark.parametrize('which', ['design_larch', 'achromat_hybrid',
                                   'achromat_doublet'])
def test_design_files_no_drawn_glass_crosses_and_half_heights(which):
    """design larch (the reported case) and two achromat candidates with a
    thin hybrid (loaded with their BINARY_2 surfaces as base conics)."""
    if which == 'design_larch':
        rx = _local(DESIGN_LARCH)
    elif which == 'achromat_hybrid':
        rx = _local(ACHROMAT, ignore_surface_types=['BINARY_2'])
    else:
        rx = _local(ACHROMAT_DOUBLET, ignore_surface_types=['BINARY_2'])
    fig, ax = _draw(rx)
    try:
        _assert_no_glass_crossing(ax)
        _assert_half_heights_are_the_loaders(rx, ax)
    finally:
        plt.close(fig)


# OpticStudio 2023 R1's own semi-diameters (LDE SemiDiameter, read through
# ZOS-API from a copy of the achromat doublet file), keyed by surface
# number: the independent check of the drawn half-heights.
_STUDY11_OPTICSTUDIO_SD_MM = {
    4: 4.104563856550166, 5: 4.0985667126785685, 6: 8.92988370348396,
    7: 9.802542440044643, 8: 10.924588881045242, 9: 11.058150593342141,
    10: 11.348076495158187, 11: 9.77103173936406, 12: 11.268413678227006,
    14: 11.268413678227006, 16: 11.268413678227006, 17: 11.268831906755405,
    18: 11.526492809427612, 19: 12.241444796289132, 20: 13.336860690104164,
    21: 12.032695564869035, 22: 13.503759490884763, 23: 13.301088276916408,
    24: 13.21313379386628, 25: 9.110002253718758, 26: 9.061755040928375,
    27: 8.908478377504778, 28: 12.565477390255383, 29: 11.392414824100602,
    30: 10.511112637387201, 31: 8.863811283658588, 32: 8.46397544049172,
    33: 7.059254329334684, 34: 5.506332105480625, 35: 12.7, 36: 12.7,
    37: 1.6980880210596974, 38: 3.8379246688683564, 39: 1.619258118034779,
}


def test_drawn_half_heights_match_opticstudio():
    rx = _local(ACHROMAT_DOUBLET, ignore_surface_types=['BINARY_2'])
    fig, ax = _draw(rx)
    try:
        nums = [e['surf_num'] for e in rx['elements']
                if e['element_type'] == 'surface']
        assert sorted(nums) == sorted(_STUDY11_OPTICSTUDIO_SD_MM)
        for (z, h), sn in zip(_surface_curves(ax, len(nums)), nums):
            assert float(np.max(np.abs(h))) * 1e3 == pytest.approx(
                _STUDY11_OPTICSTUDIO_SD_MM[sn], rel=1e-12, abs=1e-12), sn
    finally:
        plt.close(fig)


# --- review rulings (round 2) -----------------------------------------------


def _unknown_glass_lines():
    """The meniscus + window file with its glass renamed to a glass no
    registry carries."""
    return [ln.replace('GLAS N-BK7', 'GLAS NO-SUCH-GLASS')
            for ln in _meniscus_then_window()]


def test_an_unknown_glass_draws_the_elements_and_warns_once():
    """The image-plane solve and the trace both need every glass index.
    With a glass missing from the registry the elements are still drawn,
    and ONE warning names the glass -- the overlay used to be skipped
    silently (a broad except swallowed the error)."""
    rx = _load_lines(_unknown_glass_lines(), surface_range=(1, 5))
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        fig, ax = plot_lens_layout(rx)
    try:
        msgs = [str(w.message) for w in wl
                if 'plot_lens_layout' in str(w.message)]
        assert msgs == [
            'plot_lens_layout: glass NO-SUCH-GLASS is not in the glass '
            'registry: no rays or image plane drawn (add it to '
            'lumenairy.glass.GLASS_REGISTRY to trace the system).'], msgs
        assert len(_surface_curves(ax, len(rx['surfaces']))) == len(
            rx['surfaces'])
        assert _glass_polygons(ax)
        assert not [ln for ln in ax.lines if ln.get_gid() == 'ray']
    finally:
        plt.close(fig)


def test_an_unexpected_error_in_the_overlay_propagates(monkeypatch):
    """Only the failures the overlay understands become a warning; a bug
    (here a TypeError) is not swallowed."""
    import lumenairy.raytrace as rt
    rx = _load_lines(_meniscus_then_window(), surface_range=(1, 5))

    def boom(*a, **k):
        raise TypeError('a bug')
    monkeypatch.setattr(rt, 'find_paraxial_focus', boom)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(TypeError, match='a bug'):
            plot_lens_layout(rx)
    plt.close('all')


def test_an_air_to_air_surface_is_dashed_and_not_filled():
    """SURF 1 of the meniscus file (the STOP plane, air on both sides) is
    drawn as a light dashed line so it cannot read as a glass edge, and no
    glass region is built on it."""
    rx = _load_lines(_meniscus_then_window(), surface_range=(1, 5))
    fig, ax = _draw(rx)
    try:
        by = {ln.get_gid(): ln for ln in ax.lines}
        assert by['surface_0'].get_linestyle() == '--'
        for i in (1, 2, 3, 4):
            assert by[f'surface_{i}'].get_linestyle() == '-', i
        gids = sorted(p.get_gid() for p in ax.patches)
        assert gids == ['glass_1', 'glass_3']
    finally:
        plt.close(fig)


# --- review C1-C3 -----------------------------------------------------------

DESIGN_CEDAR = os.path.join(_RSA, r'cedar\cedar.zmx')


def _singlet(curv_front, curv_back, thick_mm, diam_mm):
    return _HEADER + [
        'SURF 0', '  TYPE STANDARD', '  CURV 0.0', '  DISZ INFINITY',
        'SURF 1', '  STOP', '  TYPE STANDARD', '  CURV 0.0', '  DISZ 2.0',
        f'  DIAM {diam_mm}',
        'SURF 2', '  TYPE STANDARD', f'  CURV {curv_front} 0 0 0 0 ""',
        f'  DISZ {thick_mm}', '  GLAS N-BK7 0 0 1.5 50.0',
        f'  DIAM {diam_mm}',
        'SURF 3', '  TYPE STANDARD', f'  CURV {curv_back} 0 0 0 0 ""',
        '  DISZ 20.0', f'  DIAM {diam_mm}',
        'SURF 4', '  TYPE STANDARD', '  CURV 0.0', '  DISZ 0.0',
        '  DIAM 3.0', 'BLNK']


def _layout_warnings(rx, **kw):
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        fig, ax = plot_lens_layout(rx, **kw)
    return fig, ax, [str(w.message) for w in wl
                     if str(w.message).startswith('plot_lens_layout')]


def test_rim_sags_exceeding_the_centre_thickness_warn():
    """R +10 / -10 mm, 1 mm thick, semi-diameter 8 mm: the rim sags
    (2.0 mm each) exceed the centre thickness, so the drawn glass crosses
    itself.  It is still drawn, with ONE warning naming the surfaces and
    the two thicknesses (it used to be silent)."""
    rx = _load_lines(_singlet(0.1, -0.1, 1.0, 8.0))
    fig, ax, msgs = _layout_warnings(rx, show_rays=False)
    try:
        hits = [m for m in msgs if 'the drawn glass crosses itself' in m]
        assert len(hits) == 1, msgs
        # L2: named by the Zemax surface number, never a bare index
        assert 'between SURF 2 and SURF 3 (N-BK7)' in hits[0]
        assert 'centre thickness 1 mm' in hits[0]
        assert _glass_polygons(ax)
    finally:
        plt.close(fig)


def test_a_semi_diameter_beyond_the_radius_warns():
    """R 5 mm with a semi-diameter of 6 mm: the sphere's sag is undefined
    beyond 5 mm, so the curve stops there.  Drawn, with one warning naming
    the surface and both numbers."""
    rx = _load_lines(_singlet(0.2, -0.02, 6.0, 6.0))
    fig, ax, msgs = _layout_warnings(rx, show_rays=False)
    try:
        hits = [m for m in msgs if 'sag is defined' in m]
        assert len(hits) == 1, msgs
        assert 'SURF 2 (R = 5 mm)' in hits[0]
        assert 'semi-diameter 6 mm' in hits[0] and '(5 mm)' in hits[0]
    finally:
        plt.close(fig)


def test_a_prescription_of_mirrors_only_raises_saying_so():
    rx = {'surfaces': [], 'thicknesses': [],
          'elements': [{'element_type': 'mirror', 'surf_num': 3}]}
    with pytest.raises(ValueError, match='does not draw mirrors'):
        plot_lens_layout(rx)
    plt.close('all')


def test_the_vertical_axis_is_y():
    rx = _load_lines(_meniscus_then_window(), surface_range=(1, 5))
    fig, ax = _draw(rx)
    try:
        assert ax.get_ylabel() == 'y [m]'
    finally:
        plt.close(fig)


def test_what_is_not_drawn_is_said_once():
    """Design cedar (local): two fold mirrors, and an off-axis source."""
    rx = _local(DESIGN_CEDAR)
    fig, ax, msgs = _layout_warnings(rx, show_rays=False)
    try:
        hits = [m for m in msgs if 'centred, unfolded y-z section' in m]
        assert len(hits) == 1, msgs
        assert '2 mirror(s) (SURF 19, 28) are not drawn' in hits[0]
        assert EXPECT_CEDAR in hits[0], hits[0]
    finally:
        plt.close(fig)


EXPECT_CEDAR = 'the off-axis source at (x, y) = (+0.000, -0.600) mm'


# --- last pass: L2 / L3 -----------------------------------------------------

US_PATENT = design_data_path('crosscheck', '.venv-zemax', 'Lib', 'site-packages',
                             'rayoptics', 'zemax', 'tests', 'US05831776-1.zmx')


def test_a_hand_built_prescription_names_drawn_surfaces():
    """Without Zemax surface numbers the message says "drawn surface n" --
    never a bare index that reads like a Zemax number."""
    rx = {'surfaces': [
        {'radius': 0.01, 'conic': 0.0, 'glass_before': 'air',
         'glass_after': 'N-BK7', 'semi_diameter': 8e-3},
        {'radius': -0.01, 'conic': 0.0, 'glass_before': 'N-BK7',
         'glass_after': 'air', 'semi_diameter': 8e-3}],
        'thicknesses': [1e-3], 'aperture_diameter': 16e-3}
    fig, ax, msgs = _layout_warnings(rx, show_rays=False)
    try:
        hits = [m for m in msgs if 'the drawn glass crosses itself' in m]
        assert len(hits) == 1, msgs
        assert 'between drawn surface 0 and drawn surface 1' in hits[0]
    finally:
        plt.close(fig)


def test_no_crossing_alarm_after_an_undrawn_mirror():
    """Design cedar (local, a double pass): the return pass is drawn back over
    the forward one because the mirror is not drawn -- not an impossible
    lens.  The unfolded note says where such elements are drawn."""
    rx = _local(DESIGN_CEDAR)
    fig, ax, msgs = _layout_warnings(rx, show_rays=False)
    try:
        assert not [m for m in msgs if 'crosses itself' in m], msgs
        hits = [m for m in msgs if 'centred, unfolded y-z section' in m]
        assert len(hits) == 1
        assert ('the elements after a mirror where the unfolded path puts '
                'them') in hits[0]
    finally:
        plt.close(fig)


def test_the_true_crossing_alarm_still_fires():
    """US05831776-1 (rayoptics' test file, local): its own semi-diameters
    make glass thinner than zero at the rim -- an unfolded system, so the
    warning stays, naming Zemax surfaces."""
    if not os.path.isfile(US_PATENT):
        pytest.skip('rayoptics test file not present (local)')
    rx = _load_path(US_PATENT)
    fig, ax, msgs = _layout_warnings(rx, show_rays=False)
    try:
        hits = [m for m in msgs if 'crosses itself' in m]
        assert hits, msgs
        assert all('between SURF ' in m for m in hits)
    finally:
        plt.close(fig)


def _vignetting_singlet():
    """Object 30 mm -- STOP (DIAM 9.77) -- 4 mm -- a 2 mm semi-diameter
    singlet: the fan fills the stop, the lens stops all but the chief ray."""
    return _HEADER + [
        'SURF 0', '  TYPE STANDARD', '  CURV 0.0', '  DISZ 30.0',
        'SURF 1', '  STOP', '  TYPE STANDARD', '  CURV 0.0', '  DISZ 4.0',
        '  DIAM 9.77',
        'SURF 2', '  TYPE STANDARD', '  CURV 0.02 0 0 0 0 ""', '  DISZ 4.0',
        '  GLAS N-BK7 0 0 1.5 50.0', '  DIAM 2.0',
        'SURF 3', '  TYPE STANDARD', '  CURV -0.02 0 0 0 0 ""',
        '  DISZ 60.0', '  DIAM 2.0',
        'SURF 4', '  TYPE STANDARD', '  CURV 0.0', '  DISZ 0.0',
        '  DIAM 3.0', 'BLNK']


def test_a_fan_reduced_to_one_ray_says_where_it_is_vignetted():
    rx = _load_lines(_vignetting_singlet(), surface_range=(1, 3))
    fig, ax, msgs = _layout_warnings(rx)
    try:
        hits = [m for m in msgs if 'every off-axis ray' in m]
        assert len(hits) == 1, msgs
        assert 'vignetted at SURF 2 (semi-diameter 2 mm)' in hits[0]
        assert 'the ray drawn is not the beam' in hits[0]
    finally:
        plt.close(fig)


def test_grating_orders_not_traced_are_said():
    """A DGRATING in the prescription: the one "not shown" warning says the
    rays and the image plane ignore its orders."""
    from .test_niche_d4_dgrating import _crossed_doe_zmx
    rx = _load_lines(_crossed_doe_zmx())
    assert rx['diffractives']
    fig, ax, msgs = _layout_warnings(rx)
    try:
        hits = [m for m in msgs if 'centred, unfolded y-z section' in m]
        assert len(hits) == 1, msgs
        assert 'the rays and the image plane ignore the grating orders of ' \
               'DGRATING SURF' in hits[0]
        assert 'not the real ray paths' in hits[0]
    finally:
        plt.close(fig)


def test_an_ignored_diffractive_surface_type_is_said():
    """A BINARY_2 surface imported as its base conic (ignore_surface_types):
    the fans do not trace its phase, and the warning says so."""
    from .test_zemax_loader_surface_types import _retype
    from .test_zemax_loader_keeps_file_records import _two_singlets
    rx = _load_lines(_retype(_two_singlets(), 5, 'TYPE BINARY_2',
                             ['PARM 0 1', 'XDAT 1 3 0 0 1 0 0 ""']),
                     ignore_surface_types=['BINARY_2'])
    fig, ax, msgs = _layout_warnings(rx)
    try:
        hits = [m for m in msgs if 'centred, unfolded y-z section' in m]
        assert len(hits) == 1, msgs
        assert 'the BINARY_2 surface(s) drawn as their base conic' in hits[0]
    finally:
        plt.close(fig)
