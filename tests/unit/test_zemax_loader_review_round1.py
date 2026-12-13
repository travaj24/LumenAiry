"""s1-apertures step 1, review round 1 (REVIEW_S1_APERTURES_STEP1.md).

Each test below failed on aac7d642 (or pins a hazard / an unchanged value,
said so in its docstring):

B1  the source decenter was returned twice (object_offset_m AND an unmarked
    coord_breaks entry); the entry is now marked ``'expressed_by'`` and the
    warning / docstrings say the two are ONE displacement.
B2  an object at INFINITY with the STOP behind the first lens gave a finite
    object_distance (the sum of the remaining gaps).  Round 2 (C1): ONE key
    had two meanings, so they are separated: ``object_distance`` is the
    LEGACY launch plane of the source-field consumers (for an object at
    infinity exactly d1894095's value, never inf) and the new
    ``object_to_first_vertex_m`` / ``object_at_infinity`` are the conjugate,
    which ``eval_image_plane_wfe`` and ``field_of_view`` now read.  The six
    source-plane consumers behave exactly as on d1894095 again.  The .txt
    loader's values and keys do not change (its callers live outside the
    library).
C2  (round 2) world_surfaces_from_prescription misplaces lens surfaces
    against coordinate breaks (pre-existing): strict-xfail reproducer; the
    refusal text no longer recommends it.
N1  design cedar's offset is a multi-configuration value: the warning names the
    configuration and ``configurations['object_offset_m_by_config']`` gives
    each one (checked against OpticStudio).
N2  loading group by group no longer turns a lens-to-lens decenter into a
    "source offset".
N3  the in-window stop refusal tells the truth for an image-side stop and
    names the "source decenter removed downstream" case and the reach of
    its keyword.
N5  the frame roll in front of the first lens is returned (``frame_roll_deg``).
N6  OpticStudio's coordinate return on a COORDBRK (``SCBD 3 3 1``) is no
    longer refused.
Warnings: design cedar loads with 3 warnings (was 5).
"""
import math
import os
import tempfile
import warnings

import numpy as np
import pytest

from lumenairy.io.prescriptions_zemax import (
    load_zemax_prescription_data_txt,
    load_zemax_zmx,
)

from tests.support.design_data import design_data_path

from .test_zemax_loader_keeps_file_records import _two_singlets
from .test_zemax_loader_object_offset import (
    D_CEDAR_ZMX,
    _insert_cb,
    _move_stop,
)

REVIEW_ZOS = os.environ.get('LUMENAIRY_S1_REVIEW_ZOS',
                            design_data_path('scratch', 'review_s1_apertures', 'zos'))
RAYOPTICS = design_data_path('crosscheck', '.venv-zemax', 'Lib', 'site-packages',
                             'rayoptics', 'zemax', 'tests')
_NEEDS_D_CEDAR = pytest.mark.skipif(not os.path.isfile(D_CEDAR_ZMX),
                                reason='design-cedar .zmx not present (local)')


def _review_file(name):
    return os.path.join(REVIEW_ZOS, name + '.zmx')


def _needs_review(name):
    return pytest.mark.skipif(
        not os.path.isfile(_review_file(name)),
        reason=f"review OpticStudio-saved {name}.zmx not present (local)")


def _write(lines):
    fd, path = tempfile.mkstemp(suffix='.zmx', text=True)
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    return path


def _load(lines, **kw):
    path = _write(lines)
    try:
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter('always')
            rx = load_zemax_zmx(path, **kw)
    finally:
        os.unlink(path)
    return rx, [str(w.message) for w in wl]


def _refusal(lines, **kw):
    path = _write(lines)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            with pytest.raises(NotImplementedError) as ei:
                load_zemax_zmx(path, **kw)
    finally:
        os.unlink(path)
    return str(ei.value)


def _load_path(path, **kw):
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        rx = load_zemax_zmx(path, **kw)
    return rx, [str(w.message) for w in wl]


def _source_offset_file():
    """Two singlets with a COORDBRK decenter y +0.6 mm between the object and
    the first lens surface (SURF 2): an off-axis source."""
    return _insert_cb(_two_singlets(), 2, {2: 0.6})


# ==========================================================================
# B1: one displacement, two descriptions
# ==========================================================================


def test_the_source_decenter_entry_is_marked_and_the_warning_says_so():
    rx, msgs = _load(_source_offset_file())
    (cb,) = rx['coord_breaks']
    assert cb['surf_num'] == 2
    assert cb['expressed_by'] == ('object_offset_m',)
    (w,) = [m for m in msgs if 'object_offset_m' in m]
    assert 'COORDBRK 2' in w and "marked 'expressed_by'" in w
    assert 'never both' in w


def test_a_coordbreak_behind_the_first_lens_is_not_marked():
    rx, _ = _load(_insert_cb(_source_offset_file(), 6, {5: 15.0}))
    marks = {cb['surf_num']: cb.get('expressed_by') for cb in rx['coord_breaks']}
    assert marks == {2: ('object_offset_m',), 6: None}


def test_applying_both_descriptions_counts_the_offset_twice():
    """Pins the hazard the mark guards against: the exact tracer, one ray
    parallel to the axis, local y at the first lens surface."""
    from lumenairy.raytrace import make_ray, trace
    from lumenairy.raytrace.trace import surfaces_from_prescription

    rx, _ = _load(_source_offset_file())
    y_off = rx['object_offset_m'][1]

    def y_at_first_lens(y0, with_cb):
        ss = surfaces_from_prescription(rx, include_coord_breaks=with_cb)
        t = trace(make_ray(0.0, y0, 0.0, 0.0, wavelength=1.31e-6), ss,
                  1.31e-6)
        return float(t.ray_history[1 if with_cb else 0].y[0])

    assert y_at_first_lens(y_off, False) == pytest.approx(-0.6e-3, rel=1e-12)
    assert y_at_first_lens(0.0, True) == pytest.approx(-0.6e-3, rel=1e-12)
    # both: twice the offset -- the misuse the mark and the warning forbid
    assert y_at_first_lens(y_off, True) == pytest.approx(-1.2e-3, rel=1e-12)


@_NEEDS_D_CEDAR
def test_design_cedar_surface_2_entry_is_marked():
    rx, _ = _load_path(D_CEDAR_ZMX)
    marks = {cb['surf_num']: cb.get('expressed_by') for cb in rx['coord_breaks']}
    assert marks == {2: ('object_offset_m',), 27: None, 29: None}


# ==========================================================================
# B2 / round 2 C1: object at infinity -- two quantities, two keys
# ==========================================================================

_INF_HEAD = [
    'VERS 210000 0 123 0 0', 'MODE SEQ', 'NAME inf_obj',
    'UNIT MM X W X CM MR CPMM', 'ENPD 5.0', 'WAVM 1 1.31 1.0', 'PWAV 1',
    'SURF 0', '  TYPE STANDARD', '  DISZ INFINITY']
#: object at infinity, a 10 mm dummy gap, the singlet, the STOP 5 mm behind it
#: (the review's inf_object_stop_after_lens.zmx)
_INF_SINGLET = _INF_HEAD + [
    'SURF 1', '  TYPE STANDARD', '  DISZ 10',
    'SURF 2', '  TYPE STANDARD', '  CURV 0.02', '  GLAS N-BK7', '  DISZ 4',
    '  DIAM 6',
    'SURF 3', '  TYPE STANDARD', '  CURV -0.01', '  DISZ 5', '  DIAM 6',
    'SURF 4', '  STOP', '  TYPE STANDARD', '  DISZ 90', '  DIAM 3',
    'SURF 5', '  TYPE STANDARD', '  DISZ 0']
#: the same singlet with the STOP 5 mm IN FRONT of it
_INF_SINGLET_STOP_FRONT = _INF_HEAD + [
    'SURF 1', '  STOP', '  TYPE STANDARD', '  DISZ 5', '  DIAM 3',
    'SURF 2', '  TYPE STANDARD', '  CURV 0.02', '  GLAS N-BK7', '  DISZ 4',
    '  DIAM 6',
    'SURF 3', '  TYPE STANDARD', '  CURV -0.01', '  DISZ 95', '  DIAM 6',
    'SURF 4', '  TYPE STANDARD', '  DISZ 0']


def _inf_singlet():
    rx, _ = _load(_INF_SINGLET)
    return rx


def test_object_at_infinity_behind_a_later_stop_keeps_the_legacy_plane():
    """object_distance is the LEGACY launch plane (0: the first surface, as
    on d1894095) and never inf; the conjugate is in the new keys.  (aac7d642
    returned 10 mm, 03524e30 inf.)"""
    rx = _inf_singlet()
    assert rx['object_distance'] == 0.0
    assert rx['object_to_first_vertex_m'] == float('inf')
    assert rx['object_at_infinity'] is True


def test_object_at_infinity_without_a_stop_keeps_the_legacy_plane():
    """d1894095's value (the infinite DISZ contributes 0, the 10 mm dummy
    gap is summed) -- not changed by this package."""
    rx, _ = _load([ln for ln in _INF_SINGLET if ln.strip() != 'STOP'])
    assert rx['object_distance'] == pytest.approx(10e-3, rel=1e-15)
    assert rx['object_to_first_vertex_m'] == float('inf')


def test_a_stop_in_front_of_the_lens_keeps_the_tx_plane_convention():
    rx, _ = _load(_INF_SINGLET_STOP_FRONT)
    assert rx['object_distance'] == pytest.approx(5e-3, rel=1e-15)
    assert rx['object_to_first_vertex_m'] == float('inf')
    assert rx['object_at_infinity'] is True


def test_a_finite_object_has_both_distances():
    """Finite object, STOP behind the first lens: object_distance is the sum
    from SURF 0 (head's value) and equals the true conjugate."""
    rx, _ = _load(_two_singlets())
    assert rx['object_at_infinity'] is False
    assert rx['object_distance'] == pytest.approx(25e-3, rel=1e-15)
    assert rx['object_to_first_vertex_m'] == pytest.approx(25e-3, rel=1e-15)


def test_a_finite_object_in_front_of_a_tx_plane_stop():
    """Finite object 4 mm in front of a STOP on SURF 1 (design cedar's layout):
    the legacy plane is the stop (81.43 mm there), the conjugate the
    object."""
    rx, _ = _load(_move_stop(_two_singlets(), 1))
    assert rx['object_distance'] == pytest.approx(5e-3, rel=1e-15)
    assert rx['object_to_first_vertex_m'] == pytest.approx(25e-3, rel=1e-15)


@_NEEDS_D_CEDAR
def test_design_cedar_distances():
    rx, _ = _load_path(D_CEDAR_ZMX)
    assert rx['object_distance'] == pytest.approx(81.431842848496564e-3,
                                                  rel=1e-12)
    assert rx['object_to_first_vertex_m'] == pytest.approx(
        85.431842848496564e-3, rel=1e-12)
    assert rx['object_at_infinity'] is False


@pytest.mark.skipif(not os.path.isdir(RAYOPTICS),
                    reason='rayoptics test files not present (local)')
@pytest.mark.parametrize('name', ['US08011793-1.zmx', 'US00583336-2-scaled.zmx',
                                  'HoO-V2C18Ex66.zmx', 'HoO-V2C18Ex66NEW.zmx'])
def test_third_party_infinite_object_files(name):
    """d1894095's legacy value 0 (aac7d642: 400 / 4.5 / 70 / 70 mm), and the
    conjugate inf."""
    rx, _ = _load_path(os.path.join(RAYOPTICS, name))
    assert rx['object_distance'] == 0.0
    assert rx['object_to_first_vertex_m'] == float('inf')
    assert rx['object_at_infinity'] is True


def _txt(rows, tmp_path, name):
    p = tmp_path / name
    head = ['SURFACE DATA SUMMARY:', '',
            'Surf\tType\tRadius\tThickness\tGlass\tClear Diam\tChip Zone'
            '\tMech Diam\tConic\tComment']
    p.write_text('\n'.join(head + rows) + '\n', encoding='utf-8')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return load_zemax_prescription_data_txt(str(p))


def test_txt_loader_values_are_unchanged_for_a_later_stop(tmp_path):
    """The .txt loader keeps its own rule in this package: a STOP after the
    first lens gives 0 (as on d1894095), and it gains no new key."""
    rx = _txt(['OBJ\tSTANDARD\tInfinity\t20\t\t2\t0\t2\t0\t',
               '1\tSTANDARD\tInfinity\t5\t\t4\t0\t4\t0\t',
               '2\tSTANDARD\t100\t3\tN-BK7\t12\t0\t12\t0\t',
               '3\tSTANDARD\t-100\t10\t\t12\t0\t12\t0\t',
               'STO\tSTANDARD\tInfinity\t10\t\t9\t0\t9\t0\t',
               '5\tSTANDARD\t125\t3\tN-BK7\t12\t0\t12\t0\t',
               '6\tSTANDARD\t-125\t40\t\t12\t0\t12\t0\t',
               'IMA\tSTANDARD\tInfinity\t0\t\t2\t0\t2\t0\t'],
              tmp_path, 'later_stop.txt')
    assert rx['object_distance'] == 0.0
    assert 'object_to_first_vertex_m' not in rx
    assert 'object_at_infinity' not in rx


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    'B2 in the .txt loader (NOT changed in this package): an object at '
    'infinity with no STOP before the first lens sums the remaining gaps '
    '(5 mm) instead of reporting infinity'))
def test_txt_loader_infinite_object_reproducer(tmp_path):
    rx = _txt(['OBJ\tSTANDARD\tInfinity\tInfinity\t\t2\t0\t2\t0\t',
               '1\tSTANDARD\tInfinity\t5\t\t4\t0\t4\t0\t',
               '2\tSTANDARD\t100\t3\tN-BK7\t12\t0\t12\t0\t',
               '3\tSTANDARD\t-100\t40\t\t12\t0\t12\t0\t',
               'IMA\tSTANDARD\tInfinity\t0\t\t2\t0\t2\t0\t'],
              tmp_path, 'inf_object.txt')
    if not np.isfinite(rx['object_distance']):
        pytest.fail('premise: the .txt loader already reports infinity')
    assert rx['object_distance'] == float('inf')


# --- the conjugate consumers (round 2, C1 d) -------------------------------


def _paraxial_bfl(rx):
    from lumenairy.raytrace import system_abcd_prescription
    M = system_abcd_prescription(rx, 1.31e-6)
    M = M[0] if isinstance(M, tuple) else M
    return -float(M[0, 0]) / float(M[1, 0])


@pytest.mark.parametrize('lines, base_note', [
    (_INF_SINGLET, 'd1894095 refused (object_distance 0)'),
    (_INF_SINGLET_STOP_FRONT, 'd1894095: -8.254920 mm (object at 5 mm)'),
], ids=['stop_behind', 'stop_5mm_in_front'])
def test_image_plane_wfe_takes_the_conjugate_from_the_new_keys(lines,
                                                                base_note):
    from lumenairy.analysis.image_plane_wfe import eval_image_plane_wfe
    rx, _ = _load(lines)
    res = eval_image_plane_wfe(rx, 1.31e-6, n_pupil=5)
    bfl = _paraxial_bfl(rx)
    assert bfl == pytest.approx(65.0e-3, abs=0.2e-3)          # +65 mm
    assert res.img_d_m_paraxial == pytest.approx(bfl, rel=1e-4), base_note


@pytest.mark.parametrize('lines, base_note', [
    (_INF_SINGLET, 'd1894095: same (object_distance 0 -> infinite branch)'),
    (_INF_SINGLET_STOP_FRONT,
     'd1894095: (0.354428 rad, 1.850 mm) -- a 5 mm finite conjugate'),
], ids=['stop_behind', 'stop_5mm_in_front'])
def test_field_of_view_takes_the_conjugate_from_the_new_keys(lines,
                                                              base_note):
    from lumenairy.raytrace import system_abcd
    from lumenairy.raytrace.paraxial import field_of_view
    from lumenairy.raytrace.trace import surfaces_from_prescription
    rx, _ = _load(lines)
    _, efl, _, _ = system_abcd(surfaces_from_prescription(rx), 1.31e-6)
    with warnings.catch_warnings():
        warnings.simplefilter('error')        # no "finite-conjugate" warning
        theta, h = field_of_view(rx, 1.31e-6, sensor_half_height_m=2e-3)
    assert theta == pytest.approx(math.atan(2e-3 / efl), rel=1e-12), base_note
    assert h == float('inf')


def test_a_hand_built_prescription_still_uses_object_distance():
    """No conjugate keys (make_singlet, thorlabs_lens, a hand-built dict):
    the consumers read object_distance as before."""
    from lumenairy.raytrace.paraxial import _object_conjugate
    assert _object_conjugate({'object_distance': 0.5}) == 0.5
    assert _object_conjugate({}) == 0.0


def test_plot_layout_draws_the_infinite_conjugate():
    """object_at_infinity -> the infinite case, drawn exactly as a
    hand-built prescription with object_distance = inf (aac7d642 drew a
    point object 10 mm in front of the lens).  s1-layout: plot_lens_layout
    now reads the TRUE conjugate keys, so the comparison prescription drops
    them (editing object_distance on the loaded one is refused, as in
    field_of_view / eval_image_plane_wfe)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    from lumenairy.analysis.plotting import plot_lens_layout

    def lines(rx):
        fig, ax = plt.subplots()
        plot_lens_layout(rx, ax=ax, wavelength=1.31e-6)
        out = [np.asarray(ln.get_xydata()).copy() for ln in ax.get_lines()]
        plt.close(fig)
        return out

    rx = _inf_singlet()
    assert rx['object_at_infinity'] is True
    rx_inf = {k: v for k, v in rx.items()
              if k not in ('object_at_infinity', 'object_to_first_vertex_m',
                           'object_distance_as_loaded')}
    rx_inf['object_distance'] = float('inf')
    a, b = lines(rx), lines(rx_inf)
    assert len(a) == len(b)
    for u, v in zip(a, b):
        np.testing.assert_array_equal(u, v)


# --- the six source-plane consumers behave exactly as on d1894095 (C1 c) ----
# Fingerprints of each consumer's output on the infinite-object singlet,
# measured on d1894095 by the review (logs\round2\cons_base.json:
# consumers_probe.py, N = 64, dx = 100 um, Gaussian w 1.5 mm, n_field =
# n_pupil = 4, poly_order 3; HFPI 256 paths, rng 1; subaperture 2 x 2 patches).


def _probe_field():
    x = (np.arange(64) - 32) * 100e-6
    X, Y = np.meshgrid(x, x)
    return np.exp(-(X ** 2 + Y ** 2) / (1.5e-3) ** 2).astype(complex)


def _fp(obj):
    arrs = []

    def grab(x, depth=0):
        if depth > 3:
            return
        if (isinstance(x, np.ndarray) and x.size
                and np.issubdtype(x.dtype, np.number)):
            arrs.append(np.asarray(x, dtype=complex).ravel())
        elif isinstance(x, (list, tuple)):
            for y in x:
                grab(y, depth + 1)
        elif isinstance(x, dict):
            for y in x.values():
                grab(y, depth + 1)
        elif hasattr(x, '__dict__'):
            for y in vars(x).values():
                grab(y, depth + 1)
    grab(obj)
    a = np.concatenate(arrs)
    fin = np.isfinite(a)
    return int(a.size), int((~fin).sum()), float(np.real(a[fin]).sum()), \
        float(np.linalg.norm(a[fin]))


_SMALL = dict(n_field=4, n_pupil=4, poly_order=3)
_BASE_FP = {
    'fit_canonical_polynomials': (110, 0, 4595.696645781802, 4593.509590338903),
    'fit_hf_polynomials': (40, 0, 4595.406218696311, 4593.512095730358),
    'propagate_hfpi_through_prescription': (4096, 0, 171978829.09078825,
                                            181855914.78878045),
    'propagate_subaperture_asymptotic': (4096, 0, -15.685234333096123,
                                         16.358973779397587),
}


def _run_consumer(name, rx):
    from lumenairy.propagators import asymptotic_canonical_fit as acf
    from lumenairy.propagators.hfpi import propagate_hfpi_through_prescription
    from lumenairy.propagators.subaperture import (
        propagate_subaperture_asymptotic,
    )
    E = _probe_field()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if name == 'fit_canonical_polynomials':
            return acf.fit_canonical_polynomials(rx, 1.31e-6, **_SMALL)
        if name == 'fit_hf_polynomials':
            return acf.fit_hf_polynomials(rx, 1.31e-6, **_SMALL)
        if name == 'propagate_hfpi_through_prescription':
            return propagate_hfpi_through_prescription(
                E, 100e-6, rx, wavelength=1.31e-6, n_paths=256, rng=1,
                on_undersampled='silent')
        return propagate_subaperture_asymptotic(
            E, 100e-6, rx, wavelength=1.31e-6, n_patches=(2, 2), **_SMALL)


# The subaperture consumer's s is bounded by the conditioning of its phase,
# not at 1e-12.  Each 2 x 2 patch fits its phase by least squares (OpenBLAS),
# and the two OpenBLAS kernel families give two values: Haswell (AVX2; the
# pin, measured on such a host) and SkylakeX (AVX-512 hosts: s =
# -15.685234333069593, rel 1.69e-12).  The fields then differ by a pure
# common phase (max = rms = 5.71e-12 rad, amplitude rel 7e-16), so l2 is
# unmoved and s moves by delta * |sum Im a|.  Bound: a P-term fit of a phase
# of size Phi is good to delta <= P * eps * Phi, with P = 35 phase terms and
# Phi = 4.59e3 rad (the fitted phase's linear part) -> 3.6e-11 rad (worst
# patch seen 1.15e-11); s moves by at most delta * |sum Im a| / |sum Re a| =
# 3.6e-11 * 0.296 = 1.06e-11 relative -> rel 1.1e-11.  l2 keeps 1e-12, and
# the other consumers keep 1e-12 (bitwise equal on both kernel families).
_SUBAP_PHASE_TERMS = 35
_SUBAP_PHI_RAD = 4.59e3
_SUBAP_DELTA_RAD = _SUBAP_PHASE_TERMS * np.finfo(float).eps * _SUBAP_PHI_RAD
_SUBAP_IM_OVER_RE = 0.296
_SUBAP_S_REL = 1.1e-11
_S_REL = {'propagate_subaperture_asymptotic': _SUBAP_S_REL}


@pytest.mark.parametrize('name', sorted(_BASE_FP))
def test_source_plane_consumers_give_the_base_result(name):
    """03524e30 refused these (a regression: on d1894095 they ran, with the
    source plane on the first surface); now they get the base value of
    object_distance (0) and give the base result."""
    res = _run_consumer(name, _inf_singlet())
    n, nbad, s, l2 = _fp(res)
    bn, bbad, bs, bl2 = _BASE_FP[name]
    assert (n, nbad) == (bn, bbad)
    assert s == pytest.approx(bs, rel=_S_REL.get(name, 1e-12))
    assert l2 == pytest.approx(bl2, rel=1e-12)
    if name != 'propagate_subaperture_asymptotic':
        return
    # The derivation's premises hold for THIS field ...
    a = np.asarray(res, dtype=complex).ravel()
    assert _SUBAP_DELTA_RAD * _SUBAP_IM_OVER_RE <= _SUBAP_S_REL
    assert abs(a.imag.sum()) / abs(a.real.sum()) == pytest.approx(
        _SUBAP_IM_OVER_RE, rel=0.01)
    # ... and the widened bound still sees a common-phase (piston) error 10x
    # the derived one, of either sign: s stays phase-sensitive.
    for sign in (+1, -1):
        sp = _fp(a * np.exp(1j * sign * 10 * _SUBAP_DELTA_RAD))[2]
        assert sp != pytest.approx(bs, rel=_SUBAP_S_REL), (
            f'a piston of {sign * 10 * _SUBAP_DELTA_RAD:.2e} rad moved s by '
            f'only {abs(sp - bs) / abs(bs):.2e} relative')


def test_jax_source_plane_consumers_build_as_on_base():
    jax = pytest.importorskip('jax')
    from lumenairy.optimize.jax_merits import make_lg_aberration_merit_jax
    from lumenairy.propagators.asymptotic_jax_twin import (
        fit_canonical_polynomials_jax,
    )
    prev = bool(jax.config.read('jax_enable_x64'))
    jax.config.update('jax_enable_x64', True)   # the path requires it
    try:
        rx = _inf_singlet()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            fit = fit_canonical_polynomials_jax(rx, 1.31e-6, **_SMALL)
            term = make_lg_aberration_merit_jax(
                rx, 1.31e-6, {(0, 0): 0.0}, lambda p: (None,) * 6,
                poly_order=3, n_field=4, n_pupil=4)
        assert type(fit).__name__ == 'CanonicalPolyFit'
        assert type(term).__name__ == 'JaxMeritTerm'
    finally:
        jax.config.update('jax_enable_x64', prev)


def test_waveoptics_dock_helper_passes_its_argument_through():
    """The dock's helper only: the loaded object_distance never reaches the
    dock -- the UI model recomputes the distance from the element geometry
    and maps a non-finite value to 0 (ui/model.py object_distance_m()).
    With round 2 the loader's object_distance is never inf anyway."""
    pytest.importorskip('PySide6')
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from lumenairy.raytrace.trace import surfaces_from_prescription
    from lumenairy.ui.waveoptics_dock import _prescription_from_surfaces
    rx = _inf_singlet()
    p = _prescription_from_surfaces(surfaces_from_prescription(rx), 6e-3,
                                    rx['object_distance'])
    assert p['object_distance'] == 0.0


# --- C2: world_surfaces_from_prescription (pre-existing, fixed later) -------


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    'pre-existing (identical on d1894095), fix in a later step: '
    'world_surfaces_from_prescription orders the lens surfaces by their list '
    'position against the coordinate breaks\' Zemax numbers, so the first '
    'lens surface is placed in FRONT of the source decenter (COORDBRK 2) -- '
    'y = 0 instead of +0.6 mm; trace(include_coord_breaks=True) is right'))
def test_world_surfaces_place_a_lens_behind_its_coordinate_break():
    from lumenairy.raytrace.world import world_surfaces_from_prescription
    rx, _ = _load(_source_offset_file())
    ws = world_surfaces_from_prescription(rx)
    if len(ws) != len(rx['surfaces']):
        pytest.fail('premise: one world surface per lens-only surface')
    assert float(ws[0].world_origin[1]) == pytest.approx(0.6e-3, rel=1e-12)


def test_the_refusal_text_no_longer_recommends_world_surfaces():
    msg = _refusal(_insert_cb(_two_singlets(), 4, {2: 0.6}))
    assert 'world_surfaces_from_prescription' not in msg
    assert 'trace(include_coord_breaks=True)' in msg


# ==========================================================================
# N2: group-by-group loading
# ==========================================================================


def _decenter_between_groups():
    """Two singlets with a COORDBRK decenter y 0.6 mm BETWEEN them (after
    the first singlet's back surface, SURF 3): a lens-to-lens decenter."""
    return _insert_cb(_two_singlets(), 4, {2: 0.6})


def test_a_second_group_window_does_not_turn_the_decenter_into_a_source():
    msg = _refusal(_decenter_between_groups(), surface_range=(6, 7))
    assert 'FOLLOWS powered surface 3' in msg
    assert 'lens-to-lens decenter, not an off-axis source' in msg
    rx, _ = _load(_decenter_between_groups(), surface_range=(6, 7),
                  ignore_lens_decenter_tilt=True)
    assert rx['object_offset_m'] is None


def test_a_true_source_offset_is_still_one_from_a_later_window():
    """Control: the decenter is in FRONT of the first singlet (nothing
    powered between the object and it); the second group's window still
    sees an off-axis source."""
    rx, _ = _load(_source_offset_file(), surface_range=(6, 7))
    assert rx['object_offset_m'] == (0.0, pytest.approx(-0.6e-3, rel=1e-12))


@_needs_review('v_undo_mid')
def test_review_file_v_undo_mid_second_window_is_refused():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for rng in ((11, 39), (12, 39)):
            with pytest.raises(NotImplementedError,
                               match='FOLLOWS powered surface 9'):
                load_zemax_zmx(_review_file('v_undo_mid'), surface_range=rng)
        rx = load_zemax_zmx(_review_file('v_undo_mid'), surface_range=(4, 9))
    assert rx['object_offset_m'] == (0.0, 0.0)


# ==========================================================================
# N1: multi-configuration offset
# ==========================================================================


def _mce_source_offset_file():
    lines = [ln for ln in _source_offset_file() if ln != 'BLNK']
    return lines + [
        'MNUM 3 2',
        'PRAM   2   1 0.000000000000E+00 0 2 0 1 1 1.0 0.0 0 "" 0',
        'PRAM   2   2 6.000000000000E-01 0 2 0 1 1 1.0 0.0 0 "" 0',
        'PRAM   2   3 -4.000000000000E-01 0 2 0 1 1 1.0 0.0 0 "" 0']


def test_the_offset_per_configuration_and_the_warning_names_it():
    rx, msgs = _load(_mce_source_offset_file())
    byc = rx['configurations']['object_offset_m_by_config']
    assert sorted(byc) == [1, 2, 3]
    assert byc[1] == (0.0, 0.0)
    assert byc[2] == (0.0, pytest.approx(-0.6e-3, rel=1e-12))
    assert byc[3] == (0.0, pytest.approx(+0.4e-3, rel=1e-12))
    assert byc[2] == rx['object_offset_m']          # the saved one
    (w,) = [m for m in msgs if 'object_offset_m' in m]
    assert 'configuration 2 of 3' in w


#: OpticStudio (2023 R1, ZOS-API) per configuration of design cedar: COORDBRK 2
#: decenter y and the on-axis chief ray at SURF 4 (local y) [mm] (review
#: logs\zos_d_cedar_configs.json).
ZOS_D_CEDAR_CONFIGS = {2: (0.2, -0.2), 3: (-0.4, 0.4)}


@_NEEDS_D_CEDAR
def test_design_cedar_offset_per_configuration_against_opticstudio():
    rx, msgs = _load_path(D_CEDAR_ZMX)
    byc = rx['configurations']['object_offset_m_by_config']
    assert len(byc) == 16
    for c, (_dec_y, chief_y) in ZOS_D_CEDAR_CONFIGS.items():
        assert byc[c] == (0.0, pytest.approx(chief_y * 1e-3, rel=1e-12))
    (w,) = [m for m in msgs if 'object_offset_m' in m]
    assert 'configuration 16 of 16' in w


# ==========================================================================
# N5: the frame roll
# ==========================================================================


def test_a_roll_in_front_of_the_lens_is_returned():
    rx, msgs = _load(_insert_cb(_two_singlets(), 2, {1: 0.2, 5: 30}))
    assert rx['frame_roll_deg'] == pytest.approx(30.0, abs=1e-12)
    assert rx['object_offset_m'] == (pytest.approx(-0.2e-3 * math.cos(
        math.radians(30)), rel=1e-12), pytest.approx(0.1e-3, rel=1e-12))
    assert rx['coord_breaks'][0]['expressed_by'] == (
        'object_offset_m', 'frame_roll_deg')
    (w,) = [m for m in msgs if 'object_offset_m' in m]
    assert 'frame_roll_deg = +30' in w


def test_a_coaxial_file_has_no_roll():
    rx, _ = _load(_two_singlets())
    assert rx['frame_roll_deg'] == 0.0


@_needs_review('v_rolldec0')
def test_review_file_v_rolldec0_against_opticstudio():
    """OpticStudio global frames (review logs): SURF 4 rotation Rz(+30 deg)
    (its local x axis at (0.866, 0.5, 0)), vertex (0.2, 0, 81.43) mm, object
    vertex (0, 0, -4) mm -> roll +30 deg, offset R^T (p0 - p4)."""
    rx, _ = _load_path(_review_file('v_rolldec0'))
    R = np.array([[0.8660254037844386, -0.5, 0.0],
                  [0.5, 0.8660254037844386, 0.0], [0.0, 0.0, 1.0]])
    off = R.T @ (np.array([0.0, 0.0, -4.0])
                 - np.array([0.2, 0.0, 81.43184284849656]))
    assert rx['frame_roll_deg'] == pytest.approx(
        math.degrees(math.atan2(R[1, 0], R[0, 0])), abs=1e-9)
    assert rx['object_offset_m'][0] == pytest.approx(off[0] * 1e-3, abs=1e-15)
    assert rx['object_offset_m'][1] == pytest.approx(off[1] * 1e-3, abs=1e-15)


# ==========================================================================
# N3: the in-window stop refusal texts
# ==========================================================================


def test_an_image_side_stop_refusal_says_where_it_is():
    """A decenter after the last lens, then a STOP dummy, inside the
    window: refused, and the text says the stop is behind the lens."""
    lines = _insert_cb(_move_stop(_two_singlets(), 7), 7, {2: 0.6})
    msg = _refusal(lines, surface_range=(2, 8))
    assert 'STOP on SURF 8' in msg
    assert 'behind a decenter / tilt that follows the lens' in msg
    assert 'source side' not in msg
    assert 'WHOLE window' in msg


def test_the_source_side_stop_refusal_names_the_downstream_case():
    lines = _insert_cb(_move_stop(_two_singlets(), 1), 2, {2: 0.6})
    msg = _refusal(lines, surface_range=(1, 7))
    assert 'source decenter will be REMOVED downstream' in msg
    assert 'ignore_lens_decenter_tilt=True' in msg
    assert 'WHOLE window' in msg


# ==========================================================================
# N6: OpticStudio's coordinate return on a COORDBRK
# ==========================================================================


def test_a_coordinate_return_record_on_a_coordbreak_is_decoded():
    lines = _insert_cb(_two_singlets(), 4, {6: 1})
    out = []
    for ln in lines:
        out.append(ln)
        if ln == 'SURF 4':
            out.append('  SCBD 3 3 1')
    rx, _ = _load(out)
    (r,) = rx['surface_tilt_decenter']
    assert (r['surf_num'], r['position'], r['status']) == (
        4, 'coordinate_return', 'coordinate_return')
    assert rx['ignored_tilt_decenter_records'] == []


@_needs_review('v_cb_cordret')
def test_review_file_v_cb_cordret_loads_as_opticstudio_places_it():
    """OpticStudio: the grating (SURF 11) and every surface after the
    coordinate return lie on SURF 4's axis (global x = y = 0, rotation the
    identity), so the source offset and the grating origin are (0, 0)."""
    rx, _ = _load_path(_review_file('v_cb_cordret'))
    assert rx['object_offset_m'] == (0.0, 0.0)
    assert [d['origin'] for d in rx['diffractives']] == [(0.0, 0.0)]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        rx_ign = load_zemax_zmx(_review_file('v_cb_cordret'),
                                ignore_surface_tilt_decenter=True)
    assert rx['thicknesses'] == rx_ign['thicknesses']
    assert [{k: v for k, v in cb.items() if k != 'expressed_by'}
            for cb in rx['coord_breaks']] == rx_ign['coord_breaks']


# ==========================================================================
# design cedar: three warnings, each read once
# ==========================================================================


@_NEEDS_D_CEDAR
def test_design_cedar_loads_with_three_warnings():
    _rx, msgs = _load_path(D_CEDAR_ZMX)
    assert len(msgs) == 3, msgs
    assert sum('object_offset_m' in m for m in msgs) == 1
    assert sum('DGRATING' in m for m in msgs) == 1
    assert sum('MULTI-CONFIGURATION data' in m for m in msgs) == 1
    (w,) = [m for m in msgs if 'object_offset_m' in m]
    assert 'STOP on SURF 1 lies outside the imported surface window' in w
    assert not any('EXCLUDES' in m for m in msgs)


# ==========================================================================
# Round 3 (coordinator ruling): no silent ignore of an edited object_distance
# ==========================================================================


def _conj_consumers():
    from lumenairy.analysis.image_plane_wfe import eval_image_plane_wfe
    from lumenairy.raytrace.paraxial import field_of_view
    return (
        ('eval_image_plane_wfe',
         lambda rx: eval_image_plane_wfe(rx, 1.31e-6, n_pupil=5)),
        ('field_of_view',
         lambda rx: field_of_view(rx, 1.31e-6, sensor_half_height_m=2e-3)))


@pytest.mark.parametrize('which', [0, 1], ids=['image_plane_wfe',
                                               'field_of_view'])
def test_an_edited_object_distance_is_refused(which):
    name, fn = _conj_consumers()[which]
    rx, _ = _load(_INF_SINGLET_STOP_FRONT)
    assert rx['object_distance_as_loaded'] == rx['object_distance'] == 5e-3
    rx['object_distance'] = 0.2                  # the WRONG key to edit
    with pytest.raises(ValueError) as ei:
        fn(rx)
    msg = str(ei.value)
    assert f'{name}: object_distance was changed after loading' in msg
    assert 'object_to_first_vertex_m and object_at_infinity' in msg
    assert 'edit those' in msg and 'remove them to fall back' in msg


def _gaussian_image_distance(rx, s):
    """The thin-lens imaging equation in Newton's form about the singlet's
    focal points: x x' = f^2, x = s - FFD, x' = s' - BFL (paraxial ABCD of
    the singlet from its first to its last vertex)."""
    from lumenairy.raytrace import system_abcd_prescription
    M = system_abcd_prescription(rx, 1.31e-6)
    M = M[0] if isinstance(M, tuple) else M
    A, C, D = float(M[0, 0]), float(M[1, 0]), float(M[1, 1])
    f, bfl, ffd = -1.0 / C, -A / C, -D / C
    return bfl + f * f / (s - ffd)


def test_editing_the_conjugate_key_is_used():
    from lumenairy.analysis.image_plane_wfe import eval_image_plane_wfe
    rx, _ = _load(_INF_SINGLET)
    rx['object_at_infinity'] = False
    rx['object_to_first_vertex_m'] = 0.2        # an object 200 mm away
    res = eval_image_plane_wfe(rx, 1.31e-6, n_pupil=5)
    want = _gaussian_image_distance(rx, 0.2)
    assert want == pytest.approx(98.262e-3, abs=1e-5)      # 98.26 mm
    assert res.img_d_m_paraxial == pytest.approx(want, rel=1e-4)


def test_removing_the_conjugate_keys_falls_back_to_object_distance():
    """As for a prescription built by hand: the legacy object_distance (5 mm
    here) is read again -- d1894095's -8.254920 mm."""
    from lumenairy.analysis.image_plane_wfe import eval_image_plane_wfe
    rx, _ = _load(_INF_SINGLET_STOP_FRONT)
    del rx['object_at_infinity'], rx['object_to_first_vertex_m']
    res = eval_image_plane_wfe(rx, 1.31e-6, n_pupil=5)
    assert res.img_d_m_paraxial == pytest.approx(-8.254920e-3, abs=1e-8)


def test_a_library_round_trip_does_not_trip_the_check():
    """The user library's own JSON round trip (save_lens / load_lens use
    _serialize_prescription / _deserialize_prescription) and
    normalize_prescription keep object_distance and its as-loaded twin
    equal."""
    from lumenairy.analysis.image_plane_wfe import eval_image_plane_wfe
    from lumenairy.io.prescriptions_transforms import normalize_prescription
    from lumenairy.user_library import (
        _deserialize_prescription,
        _serialize_prescription,
    )
    rx, _ = _load(_INF_SINGLET_STOP_FRONT)
    ref = eval_image_plane_wfe(rx, 1.31e-6, n_pupil=5).img_d_m_paraxial
    back = _deserialize_prescription(_serialize_prescription(rx))
    assert back['object_to_first_vertex_m'] == float('inf')
    for p in (back, normalize_prescription(rx)):
        got = eval_image_plane_wfe(p, 1.31e-6, n_pupil=5).img_d_m_paraxial
        assert got == ref


def test_scaling_keeps_the_keys_consistent():
    from lumenairy.analysis.image_plane_wfe import eval_image_plane_wfe
    from lumenairy.io.prescriptions_transforms import scale_prescription
    rx, _ = _load(_two_singlets())                   # finite object, 25 mm
    sc = scale_prescription(rx, 0.5)
    assert sc['object_distance'] == pytest.approx(12.5e-3, rel=1e-15)
    assert sc['object_distance_as_loaded'] == sc['object_distance']
    assert sc['object_to_first_vertex_m'] == pytest.approx(12.5e-3,
                                                           rel=1e-15)
    a = eval_image_plane_wfe(rx, 1.31e-6, n_pupil=5).img_d_m_paraxial
    b = eval_image_plane_wfe(sc, 1.31e-6, n_pupil=5).img_d_m_paraxial
    assert b == pytest.approx(0.5 * a, rel=1e-9)
    inf_sc = scale_prescription(_inf_singlet(), 0.5)
    assert inf_sc['object_to_first_vertex_m'] == float('inf')


# ==========================================================================
# Round 3, R3-B1: the two conjugate keys must agree (no hidden precedence)
# ==========================================================================


@pytest.mark.parametrize('which', [0, 1], ids=['image_plane_wfe',
                                               'field_of_view'])
@pytest.mark.parametrize('lines, edit', [
    (_INF_SINGLET, {'object_to_first_vertex_m': 0.2}),       # flag True
    (None, {'object_to_first_vertex_m': float('inf')}),      # flag False
], ids=['infinite_flag_finite_distance', 'finite_flag_infinite_distance'])
def test_disagreeing_conjugate_keys_are_refused(which, lines, edit):
    name, fn = _conj_consumers()[which]
    rx, _ = _load(lines if lines is not None else _two_singlets())
    rx.update(edit)
    with pytest.raises(ValueError) as ei:
        fn(rx)
    msg = str(ei.value)
    assert f'{name}: the conjugate keys disagree' in msg
    assert 'object_at_infinity' in msg and 'object_to_first_vertex_m' in msg
    assert 'consistently' in msg


@pytest.mark.parametrize('which', [0, 1], ids=['image_plane_wfe',
                                               'field_of_view'])
def test_both_keys_edited_consistently_are_used(which):
    name, fn = _conj_consumers()[which]
    rx, _ = _load(_INF_SINGLET)
    rx['object_at_infinity'] = False
    rx['object_to_first_vertex_m'] = 0.2
    out = fn(rx)
    if name == 'eval_image_plane_wfe':
        assert out.img_d_m_paraxial == pytest.approx(
            _gaussian_image_distance(rx, 0.2), rel=1e-4)       # 98.26 mm
    else:
        from lumenairy.raytrace.paraxial import field_of_view
        ref = dict(rx)
        for k in ('object_at_infinity', 'object_to_first_vertex_m',
                  'object_distance_as_loaded'):
            ref.pop(k)
        ref['object_distance'] = 0.2       # the same 200 mm conjugate, by hand
        assert out == field_of_view(ref, 1.31e-6, sensor_half_height_m=2e-3)


def test_scaling_and_the_library_round_trip_keep_the_pair_consistent():
    from lumenairy.io.prescriptions_transforms import scale_prescription
    from lumenairy.raytrace.paraxial import _object_conjugate
    from lumenairy.user_library import (
        _deserialize_prescription,
        _serialize_prescription,
    )
    rx = _inf_singlet()
    for p in (scale_prescription(rx, 0.5),
              _deserialize_prescription(_serialize_prescription(rx))):
        assert p['object_at_infinity'] is True
        assert p['object_to_first_vertex_m'] == float('inf')
        assert _object_conjugate(p) == float('inf')


# ==========================================================================
# Coordinator nit after round 3: a nan conjugate distance is a corrupted key
# ==========================================================================


@pytest.mark.parametrize('which', [0, 1], ids=['image_plane_wfe',
                                               'field_of_view'])
@pytest.mark.parametrize('lines, edit', [
    (_INF_SINGLET, {'object_to_first_vertex_m': float('nan')}),  # flag True
    (None, {'object_to_first_vertex_m': float('nan')}),          # flag False
    (None, {'object_to_first_vertex_m': float('nan'),
            'object_at_infinity': None}),                        # no flag
], ids=['infinite_flag_nan', 'finite_flag_nan', 'no_flag_nan'])
def test_a_nan_conjugate_distance_is_refused(which, lines, edit):
    """object_at_infinity True with object_to_first_vertex_m = nan used to
    return inf with no message (nan is not finite, so it read as agreeing);
    a nan distance is a corrupted key and is refused in every direction."""
    name, fn = _conj_consumers()[which]
    rx, _ = _load(lines if lines is not None else _two_singlets())
    rx.update(edit)
    if rx.get('object_at_infinity') is None:
        rx.pop('object_at_infinity', None)
    with pytest.raises(ValueError) as ei:
        fn(rx)
    msg = str(ei.value)
    assert f'{name}: object_to_first_vertex_m is nan' in msg
    assert 'corrupted' in msg


# ==========================================================================
# Coordinator ruling: -inf is not a distance; a finite negative one is legal
# ==========================================================================


@pytest.mark.parametrize('which', [0, 1], ids=['image_plane_wfe',
                                               'field_of_view'])
@pytest.mark.parametrize('lines, edit', [
    (_INF_SINGLET, {'object_to_first_vertex_m': float('-inf')}),  # flag True
    (None, {'object_to_first_vertex_m': float('-inf')}),          # flag False
    (None, {'object_to_first_vertex_m': float('-inf'),
            'object_at_infinity': None}),                         # no flag
], ids=['infinite_flag_neg_inf', 'finite_flag_neg_inf', 'no_flag_neg_inf'])
def test_a_minus_inf_conjugate_distance_is_refused(which, lines, edit):
    """object_to_first_vertex_m = -inf is not a valid distance: refused the
    same way as nan, whatever object_at_infinity says (it used to read as an
    object at infinity next to a True flag, and fall to the
    infinite-conjugate branch of field_of_view with no flag)."""
    name, fn = _conj_consumers()[which]
    rx, _ = _load(lines if lines is not None else _two_singlets())
    rx.update(edit)
    if rx.get('object_at_infinity') is None:
        rx.pop('object_at_infinity', None)
    with pytest.raises(ValueError) as ei:
        fn(rx)
    msg = str(ei.value)
    assert f'{name}: object_to_first_vertex_m is -inf' in msg
    assert 'not a valid distance' in msg


def test_a_finite_negative_conjugate_is_a_virtual_object_and_stays_legal():
    """A finite NEGATIVE object_to_first_vertex_m is a VIRTUAL object (the
    beam converges towards a point behind the first vertex) -- a legal
    conjugate, NOT a corrupted key.  Only nan and -inf are refused; do not
    "fix" this into a refusal.  (What each consumer then does with a virtual
    object is its own business: eval_image_plane_wfe asks for a real object.)
    """
    from lumenairy.raytrace.paraxial import _object_conjugate
    rx, _ = _load(_two_singlets())
    rx['object_at_infinity'] = False
    rx['object_to_first_vertex_m'] = -0.05
    assert _object_conjugate(rx, 'probe') == -0.05
    from lumenairy.io.prescriptions_transforms import scale_prescription
    assert _object_conjugate(scale_prescription(rx, 0.5), 'probe') == (
        pytest.approx(-0.025, rel=1e-15))



@pytest.mark.parametrize('source', ['conjugate_keys', 'object_distance'])
def test_field_of_view_refuses_a_virtual_object(source):
    """A finite NEGATIVE conjugate (a virtual object) used to fall into
    field_of_view's infinite-conjugate branch with no message -- a quiet
    wrong answer.  field_of_view does not support a virtual object and now
    says so, naming the value; the helper itself still returns it (see
    test_a_finite_negative_conjugate_is_a_virtual_object_and_stays_legal)."""
    from lumenairy.raytrace.paraxial import field_of_view
    if source == 'conjugate_keys':
        rx, _ = _load(_two_singlets())
        rx['object_at_infinity'] = False
        rx['object_to_first_vertex_m'] = -0.05
    else:                                  # a hand-built prescription
        rx, _ = _load(_two_singlets())
        for k in ('object_at_infinity', 'object_to_first_vertex_m',
                  'object_distance_as_loaded'):
            rx.pop(k)
        rx['object_distance'] = -0.05
    for kw in ({}, {'sensor_half_height_m': 4.8e-3}):
        with pytest.raises(ValueError) as ei:
            field_of_view(rx, 1.31e-6, **kw)
        msg = str(ei.value)
        assert 'field_of_view' in msg and '-0.05' in msg
        assert 'virtual object' in msg and 'not supported' in msg



def _hand_built(rx, object_distance):
    """The loaded prescription with the conjugate keys removed, as a
    prescription built by hand: object_distance set, or absent for None."""
    for k in ('object_at_infinity', 'object_to_first_vertex_m',
              'object_distance_as_loaded', 'object_distance'):
        rx.pop(k, None)
    if object_distance is not None:
        rx['object_distance'] = object_distance
    return rx


def test_field_of_view_refuses_an_object_at_the_first_vertex():
    """object_to_first_vertex_m == 0 with object_at_infinity False is a real
    object AT the first vertex -- a degenerate finite conjugate.  It used to
    get the object-at-infinity answer with no message; field_of_view now
    refuses it, naming the value."""
    from lumenairy.raytrace.paraxial import field_of_view
    rx, _ = _load(_two_singlets())
    rx['object_at_infinity'] = False
    rx['object_to_first_vertex_m'] = 0.0
    for kw in ({}, {'sensor_half_height_m': 4.8e-3}):
        with pytest.raises(ValueError) as ei:
            field_of_view(rx, 1.31e-6, **kw)
        msg = str(ei.value)
        assert 'field_of_view' in msg and '(0 m)' in msg
        assert 'first vertex' in msg and 'not supported' in msg


@pytest.mark.parametrize('object_distance', [0.0, None],
                         ids=['zero', 'absent'])
def test_field_of_view_legacy_zero_or_absent_object_distance_is_object_at_infinity(
        object_distance):
    """STATED BEHAVIOUR: on a prescription without the conjugate keys (built
    by hand, or from the .txt loader), object_distance 0 or absent means "no
    finite conjugate given" and field_of_view answers for an object at
    infinity -- exactly as for object_distance = inf.  Only the loaded keys'
    explicit 0 (an object at the vertex) is refused."""
    from lumenairy.raytrace.paraxial import field_of_view
    ref = _hand_built(_load(_two_singlets())[0], float('inf'))
    rx = _hand_built(_load(_two_singlets())[0], object_distance)
    for kw in ({}, {'sensor_half_height_m': 4.8e-3}):
        assert field_of_view(rx, 1.31e-6, **kw) == field_of_view(
            ref, 1.31e-6, **kw)
    assert field_of_view(rx, 1.31e-6) == (float('inf'), float('inf'))


@pytest.mark.parametrize('source', ['conjugate_keys', 'object_distance'])
def test_eval_image_plane_wfe_refuses_a_zero_conjugate_on_both_paths(source):
    """STATED BEHAVIOUR: eval_image_plane_wfe needs a real object (> 0) or an
    object at infinity; a zero conjugate is refused whether it comes from the
    loaded keys or from a hand-set object_distance."""
    from lumenairy.analysis.image_plane_wfe import eval_image_plane_wfe
    rx, _ = _load(_two_singlets())
    if source == 'conjugate_keys':
        rx['object_at_infinity'] = False
        rx['object_to_first_vertex_m'] = 0.0
    else:
        rx = _hand_built(rx, 0.0)
    with pytest.raises(ValueError) as ei:
        eval_image_plane_wfe(rx, 1.31e-6, n_pupil=5)
    assert 'must be > 0 (got 0 m)' in str(ei.value)
    key = ('object_to_first_vertex_m' if source == 'conjugate_keys'
           else 'object_distance')
    assert f'prescription {key} must be > 0' in str(ei.value)


def test_eval_image_plane_wfe_names_the_conjugate_key_of_a_virtual_object():
    """Review C3: a virtual object set through the conjugate keys used to be
    refused as "prescription object_distance must be > 0 (got -0.05 m)" --
    object_distance was not the key that held -0.05.  The message names
    object_to_first_vertex_m and its value."""
    from lumenairy.analysis.image_plane_wfe import eval_image_plane_wfe
    rx, _ = _load(_two_singlets())
    rx['object_at_infinity'] = False
    rx['object_to_first_vertex_m'] = -0.05
    with pytest.raises(ValueError) as ei:
        eval_image_plane_wfe(rx, 1.31e-6, n_pupil=5)
    msg = str(ei.value)
    assert 'object_to_first_vertex_m must be > 0 (got -0.05 m)' in msg
    assert 'object_distance must' not in msg
