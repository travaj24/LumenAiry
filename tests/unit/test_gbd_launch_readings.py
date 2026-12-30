"""The GBD element's launch: the deconvolved axial launch (opt-in) and the
launch readings recorded before the transport.

The default launch puts a beamlet of waist one lattice spacing on every
lattice point with amplitude = the field SAMPLE there, so the beamlet frame
reproduces its input only as a Gaussian blur of the beamlet width about each
launch direction.  ``launch='deconvolved'`` launches every beamlet along the
axis and solves the amplitudes so that the frame reproduces the samples on
the lattice exactly.  These tests check the launch at the launch plane (no
transport): the exact reproduction, the deconvolution's worst amplification
against the lattice symbol, the global phase the field-read launch leaves on
a curved input (its beamlets are flat, so each carries only the tangent
plane of the wavefront: -k w0^2 / (2 R) rad), the interpolation error of the
deconvolved frame for content near the lattice Nyquist (base-band deficit
plus the lattice alias of a Gaussian interpolant), and that the readings
are recorded without changing a result.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

import lumenairy as la
import lumenairy._fingerprint as F
import lumenairy.elements.lenses_gbd as LG
from lumenairy.propagators.gbd import reconstruct_field_from_beamlets

LAM = 1e-6
K0 = 2 * np.pi / LAM


def _grid(n, dx):
    x = (np.arange(n) - n / 2) * dx
    return np.meshgrid(x, x)


def _beam(X, Y, w=150e-6, tx=0.0, R=np.inf, a=1.0):
    ph = K0 * tx * X
    if np.isfinite(R):
        ph = ph + K0 * (X ** 2 + Y ** 2) / (2 * R)
    return (a * np.exp(-(X ** 2 + Y ** 2) / w ** 2) * np.exp(1j * ph)).astype(complex)


def _lens(ap=0.9e-3):
    return la.make_singlet(R1=0.02, R2=-0.02, d=2e-3, glass='N-BK7', aperture=ap)


def _launch(E, dx, launch, sample_step=None):
    r = LG._resolve_launch(E, dx, dx, LAM, _lens(), True, sample_step, 256,
                           None, 'auto', launch, 'test')
    b, _, gain = LG._launch_bundle(r['E_dec'], dx, dx, LAM, r['sample_step'],
                                   r['waist_factor'], r['use_ds'], launch)
    return r, b, gain


def _rel_pf(a, b):
    a, b = np.ravel(a), np.ravel(b)
    nb = np.vdot(b, b).real
    return float(np.sqrt(max(np.vdot(a, a).real + nb - 2 * abs(np.vdot(b, a)), 0) / nb))


def test_deconvolved_frame_reproduces_the_lattice_samples():
    """Measured 1.8e-7 (the banded solve) against 2.0e-3 for the sampled
    launch, whose frame blurs the curved beam by its beamlet width."""
    X, Y = _grid(128, 8e-6)
    E = _beam(X, Y, R=10e-3)
    errs = {}
    for launch in ('sampled', 'deconvolved'):
        r, b, _ = _launch(E, 8e-6, launch)
        rec = reconstruct_field_from_beamlets(b, Ny=128, Nx=128, dx=8e-6,
                                              wavelength=LAM, window=5.0)
        errs[launch] = _rel_pf(np.asarray(rec), r['E_dec'])
    assert errs['deconvolved'] < 1e-6, errs
    assert 1e-3 < errs['sampled'] < 4e-3, errs


def test_deconvolution_worst_gain_is_the_lattice_symbol_ratio():
    """Waist = spacing: kernel exp(-j^2) on the lattice; the worst 2-D
    amplification is (S(0) / S(pi))^2 = 34.77."""
    X, Y = _grid(64, 10e-6)
    _, _, gain = _launch(_beam(X, Y, w=100e-6), 10e-6, 'deconvolved')
    j = np.arange(1, 12)
    s0 = 1 + 2 * np.sum(np.exp(-j ** 2.0))
    spi = 1 + 2 * np.sum((-1.0) ** j * np.exp(-j ** 2.0))
    assert gain == pytest.approx((s0 / spi) ** 2, rel=1e-9)
    assert 34.7 < gain < 34.8


@pytest.mark.parametrize('N, dx, ss, R', [
    (128, 8e-6, 1, 10e-3), (128, 8e-6, 1, -10e-3), (192, 5e-6, 1, 5e-3),
    (192, 5e-6, 2, 10e-3)])
def test_sampled_launch_global_phase_is_the_tangent_plane_law(N, dx, ss, R):
    """The field-read launch puts each flat beamlet along the local
    wavefront normal, so it carries the wavefront's tangent plane and drops
    exp(-i k (r - r_n)^2 / 2R) across the beamlet: the frame comes out
    multiplied by 1 / sqrt(1 + i k w0^2 / 2R) per axis, a global phase of
    -k w0^2 / (2 R) rad over both axes with w0 = sample_step x pitch.
    Measured ratio to that law 0.998 / 0.998 / 0.999 / 0.996; the
    deconvolved launch leaves none (< 1e-9 rad measured)."""
    X, Y = _grid(N, dx)
    E = _beam(X, Y, R=R)
    r, b, _ = _launch(E, dx, 'sampled', sample_step=ss)
    _, piston, _ = LG._frame_residual(b, r['E_dec'], dx, dx, LAM, 512.0)
    w0 = r['waist_factor'] * dx
    law = -K0 * w0 * w0 / (2 * R)
    assert 0.98 < piston / law < 1.02, (piston, law)
    r, b, _ = _launch(E, dx, 'deconvolved', sample_step=ss)
    _, piston_d, _ = LG._frame_residual(b, r['E_dec'], dx, dx, LAM, 512.0)
    assert abs(piston_d) < 1e-5, (piston_d, law)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    "known defect of the default launch: its frame carries a global phase "
    "of -k w0^2 / (2 R) on a curved input (measured -2.0e-2 rad at R +10 mm "
    "on 128 x 8 um); launch='deconvolved' carries none"))
def test_default_launch_carries_no_global_phase_on_a_curved_input():
    X, Y = _grid(128, 8e-6)
    r, b, _ = _launch(_beam(X, Y, R=10e-3), 8e-6, 'sampled')
    _, piston, _ = LG._frame_residual(b, r['E_dec'], 8e-6, 8e-6, LAM, 512.0)
    assert abs(piston) < 1e-5, piston


@pytest.mark.parametrize('Ny, Nx, dx, dy', [
    (64, 64, 10e-6, 12e-6), (63, 65, 10e-6, 10e-6), (63, 65, 10e-6, 12e-6)])
def test_deconvolved_solve_and_readings_on_anisotropic_and_odd_grids(Ny, Nx, dx, dy):
    """The separable solve on a pitch dx != dy (elliptical beamlets, a
    diagonal beam tensor) and on odd sizes reproduces the lattice samples
    (measured 2.7e-7 / 1.5e-7 on the first two), and every reading is
    taken there."""
    x = (np.arange(Nx) - Nx / 2) * dx
    y = (np.arange(Ny) - Ny / 2) * dy
    X, Y = np.meshgrid(x, y)
    E = _beam(X, Y, w=100e-6, R=10e-3, tx=0.005)
    lens = _lens(0.6e-3)
    r = LG._resolve_launch(E, dx, dy, LAM, lens, True, None, 256, None,
                           'auto', 'deconvolved', 'test')
    b, _, gain = LG._launch_bundle(r['E_dec'], dx, dy, LAM, r['sample_step'],
                                   r['waist_factor'], r['use_ds'], 'deconvolved')
    rec = reconstruct_field_from_beamlets(b, Ny=Ny, Nx=Nx, dx=dx, dy=dy,
                                          wavelength=LAM, window=5.0)
    assert _rel_pf(np.asarray(rec), r['E_dec']) < 2e-6
    assert 34.7 < gain < 34.8
    for launch in ('sampled', 'deconvolved'):
        rd = LG.gbd_launch_readings(E, prescription=lens, wavelength=LAM,
                                    dx=dx, dy=dy, launch=launch)
        for name in LG.GBD_LAUNCH_READING_POLICIES:
            assert rd[name] is not None, (launch, name, rd)


def test_launch_residual_is_the_same_on_odd_and_even_grids():
    """The launch residual of one beam on 181 and on 180 pixels (w 120 um,
    4 um pitch, low-NA singlet): measured 7.99e-4 on both, the element being
    7.86e-4 off on both."""
    vals = {}
    for n in (180, 181):
        X, Y = _grid(n, 4e-6)
        rd = LG.gbd_launch_readings(_beam(X, Y, w=120e-6), prescription=_lens(),
                                    wavelength=LAM, dx=4e-6,
                                    output_plane_distance=5e-3)
        vals[n] = rd['launch_residual']
    assert 4e-4 < vals[180] < 1.6e-3, vals
    assert 0.5 < vals[181] / vals[180] < 2.0, vals


def test_deconvolved_frame_error_near_the_lattice_nyquist():
    """A Gaussian interpolant is not band-limited: content at a phase step
    u per lattice cell is partly carried at the lattice alias u - 2 pi and
    the base band is short by as much (at the lattice points they add up to
    the sample).  For waist = spacing the 1-D frame error is
    sqrt((1 - b)^2 + sum_m (G_m / S)^2), G_m = exp(-(u + 2 pi m)^2 / 4).
    Measured on a w 150 um beam tilted 40 mrad on 128 x 8 um (u = 2.01):
    residual 4.05e-2, power 0.945, against 3.94e-2 / 0.946 from the
    formula; 10 mrad (u = 0.50) reads 4.7e-4."""
    X, Y = _grid(128, 8e-6)
    out = {}
    for t in (0.01, 0.04):
        r, b, _ = _launch(_beam(X, Y, tx=t), 8e-6, 'deconvolved')
        res, _, power = LG._frame_residual(b, r['E_dec'], 8e-6, 8e-6, LAM, 512.0)
        out[t] = (res, power)
    u = K0 * 0.04 * 8e-6
    m = np.arange(-6, 7)
    G = np.exp(-((u + 2 * np.pi * m) ** 2) / 4.0)
    bb = G[m == 0][0] / G.sum()
    pred = np.sqrt((1 - bb) ** 2 + np.sum((G[m != 0] / G.sum()) ** 2))
    assert 0.5 * pred < out[0.04][0] < 2.0 * pred, (out, pred)
    assert out[0.01][0] < 1e-3, out


def test_exit_angle_reading_is_zero_on_a_collimated_beam_and_reads_a_converging_one():
    """An axial beamlet carries a collimated input's content along its own
    base ray, whatever the lens power, so the exit-angle reading is exactly
    0 there (read 5 mm past the singlet).  A w 150 um beam converging to
    R -5 mm on 192 x 5 um reads 6.30e-3 measured; the deconvolved launch is
    7.2e-3 off on it."""
    X, Y = _grid(64, 10e-6)
    rd = LG.gbd_launch_readings(_beam(X, Y, w=100e-6), prescription=_lens(0.6e-3),
                                wavelength=LAM, dx=10e-6, output_plane_distance=5e-3,
                                launch='deconvolved')
    assert rd['exit_fresnel_phase'] == 0.0, rd
    X, Y = _grid(192, 5e-6)
    rd = LG.gbd_launch_readings(_beam(X, Y, R=-5e-3), prescription=_lens(),
                                wavelength=LAM, dx=5e-6, output_plane_distance=5e-3,
                                launch='deconvolved')
    assert 3.15e-3 < rd['exit_fresnel_phase'] < 1.26e-2, rd


def test_deconvolved_launch_warns_on_its_own_launch_residual():
    """Under launch='deconvolved' the launch residual warns by default.  A
    w 150 um beam tilted 40 mrad on 128 x 8 um reads 4.05e-2 (the launch is
    3.5e-2 off 5 mm past the singlet) and warns on it; the same beam
    untilted reads 2.6e-4 (2.6e-4 off) and warns on nothing."""
    fn = 'apply_real_lens_gbd'
    pols = LG._reading_policies(None, fn, 'deconvolved')
    assert pols['launch_residual'] == 'warn', pols
    X, Y = _grid(128, 8e-6)
    kw = dict(prescription=_lens(), wavelength=LAM, dx=8e-6,
              output_plane_distance=5e-3, launch='deconvolved')
    rd = LG.gbd_launch_readings(_beam(X, Y, tx=0.04), **kw)
    assert 2.0e-2 < rd['launch_residual'] < 8.1e-2, rd
    with pytest.warns(RuntimeWarning, match='between lattice points'):
        over = LG._judge_launch_readings(rd, pols, fn, launch='deconvolved')
    assert 'launch_residual' in over, over
    rd = LG.gbd_launch_readings(_beam(X, Y), **kw)
    assert rd['launch_residual'] < 1e-3, rd
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        assert LG._judge_launch_readings(rd, pols, fn, launch='deconvolved') == []


def test_router_route_keeps_gbd_when_fga_refuses_the_field():
    """Under on_gbd_launch='route' a field whose GBD launch reads over its
    bar (launch residual 3.1e-2 measured: a w 100 um beam on 64 x 10 um, a
    0.3 mm stop) goes to FGA only if FGA takes it; FGA refuses this one
    (the stop cuts the beam), so GBD is kept with a warning and the result
    is bit for bit the default ('record') result."""
    X, Y = _grid(64, 10e-6)
    E = _beam(X, Y, w=100e-6)
    kw = dict(prescription=_lens(0.3e-3), wavelength=LAM, dx=10e-6,
              output_plane_distance=5e-3, return_method=True)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        a, m = la.apply_real_lens_auto(E, **kw)
    assert m == 'gbd'
    with pytest.warns(RuntimeWarning, match="'fga' member refuses this field"):
        b, m2 = la.apply_real_lens_auto(E, on_gbd_launch='route', **kw)
    assert m2 == 'gbd'
    res = la.last_numerics_fingerprint()['resolved']
    assert res['router_gbd_launch_route_on'] == 'gbd (fga refuses)', res
    assert np.asarray(a).tobytes() == np.asarray(b).tobytes()


def test_readings_are_recorded_and_change_nothing():
    """Every reading lands in the numerics record under its module default
    ('record' for the default launch: nothing is warned) -- this coarse
    64 x 10 um fixture reads a launch residual of 7.4e-3 -- and the field is
    bit for bit the one of on_launch_readings='ignore'."""
    X, Y = _grid(64, 10e-6)
    E = _beam(X, Y, w=100e-6, R=10e-3)
    kw = dict(prescription=_lens(0.6e-3), wavelength=LAM, dx=10e-6)
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        a = np.asarray(la.apply_real_lens_gbd(E, **kw))
    fp = la.last_numerics_fingerprint()
    got = {g['guard']: g for g in F.all_guards(fp)}
    for name, pol in LG.GBD_LAUNCH_READING_POLICIES.items():
        g = got['gbd:' + name]
        assert g['disposition'] == pol == 'record', g
        assert g['value'] is not None, g
    assert got['gbd:launch_residual']['fired'] is True
    assert 3.7e-3 < got['gbd:launch_residual']['value'] < 1.5e-2
    b = np.asarray(la.apply_real_lens_gbd(E, on_launch_readings='ignore', **kw))
    assert a.tobytes() == b.tobytes()
    assert fp['resolved']['gbd_launch'] == 'sampled'


def test_router_reroutes_on_the_launch_reading_and_records_it():
    """By default ('record') the readings are recorded and the zone route
    stands ('gbd'); under 'route' a field whose GBD launch reads over its
    bar -- this coarse 64 x 10 um fixture reads 7.0e-3, its smooth phase
    step 0 -- goes to 'fga'."""
    X, Y = _grid(64, 10e-6)
    E = _beam(X, Y, w=100e-6)
    kw = dict(prescription=_lens(0.6e-3), wavelength=LAM, dx=10e-6,
              output_plane_distance=5e-3, return_method=True)
    _, m = la.apply_real_lens_auto(E, **kw)
    assert m == 'gbd'
    fp = la.last_numerics_fingerprint()
    g = [x for x in F.all_guards(fp) if x['guard'] == 'auto:gbd_launch']
    assert g and g[0]['disposition'] == 'record' and g[0]['fired'], g
    assert 3.5e-3 < g[0]['value']['launch_residual'] < 1.4e-2
    _, m2 = la.apply_real_lens_auto(E, on_gbd_launch='route', **kw)
    assert m2 == 'fga'
    fp = la.last_numerics_fingerprint()
    g = [x for x in F.all_guards(fp) if x['guard'] == 'auto:gbd_launch']
    assert g and g[0]['disposition'] == 'route', g


@pytest.mark.parametrize('extra, match', [
    (dict(launch='exact'), 'launch must be one of'),
    (dict(launch='deconvolved', direction_sampling=True), 'cannot be combined'),
    (dict(launch='deconvolved', reexpand='auto'), 'reexpand'),
    (dict(launch='deconvolved', per_surface=False), 'per_surface=True'),
    (dict(on_launch_readings='loud'), 'not a valid guard policy'),
])
def test_launch_keywords_are_validated(extra, match):
    X, Y = _grid(32, 10e-6)
    with pytest.raises(ValueError, match=match):
        la.apply_real_lens_gbd(_beam(X, Y, w=60e-6), prescription=_lens(0.3e-3),
                               wavelength=LAM, dx=10e-6, **extra)


def _reference(E, dx, z=5e-3, pad=4):
    """The split-step element plus the exact angular spectrum on a grid
    zero-padded ``pad`` times (padding 4 -> 8 moves it 1.5e-7 here, half
    the pitch 3.7e-5), cropped back."""
    n = E.shape[0]
    m = n * pad
    o = (m - n) // 2
    Ep = np.zeros((m, m), complex)
    Ep[o:o + n, o:o + n] = E
    out = la.angular_spectrum_propagate(
        np.asarray(la.apply_real_lens(Ep, prescription=_lens(), wavelength=LAM,
                                      dx=dx)), z, LAM, dx)
    return np.asarray(out)[o:o + n, o:o + n]


@pytest.mark.slow                 # ~110 s: four element calls on 96 x 10 um
def test_deconvolved_launch_is_linear_and_accurate_on_a_crossing_pair():
    """Two equal w 150 um beams at +-10 mrad, 96 x 10 um, read 5 mm past the
    singlet.  The default (field-read) launch: 9.77e-2 off, power 0.818 --
    and its recorded launch residual reads the same 9.77e-2 before any
    transport.  launch='deconvolved': 5.5e-4 off, and the sum of the
    two single-beam calls equals the whole-field call (measured 5.7e-8 on
    the 128 x 8 um pair; the 1e-6 pruning of dark beamlets is all that is
    not linear)."""
    X, Y = _grid(96, 10e-6)
    b1, b2 = _beam(X, Y, tx=0.01), _beam(X, Y, tx=-0.01)
    E = b1 + b2
    ref = _reference(E, 10e-6)
    kw = dict(prescription=_lens(), wavelength=LAM, dx=10e-6,
              output_plane_distance=5e-3)
    with pytest.warns(RuntimeWarning, match='SEVERAL congruences'):
        today = np.asarray(la.apply_real_lens_gbd(E, on_multi_congruence='warn', **kw))
    fp = la.last_numerics_fingerprint()
    res = [g for g in F.all_guards(fp) if g['guard'] == 'gbd:launch_residual'][0]
    e_today = _rel_pf(today, ref)
    assert 0.07 < e_today < 0.14, e_today
    assert 0.5 < res['value'] / e_today < 2.0, (res['value'], e_today)
    new = np.asarray(la.apply_real_lens_gbd(E, launch='deconvolved', **kw))
    assert _rel_pf(new, ref) < 1.1e-3
    s = (np.asarray(la.apply_real_lens_gbd(b1, launch='deconvolved', **kw))
         + np.asarray(la.apply_real_lens_gbd(b2, launch='deconvolved', **kw)))
    assert _rel_pf(new, s) < 1e-6


def _curved_r5():
    X, Y = _grid(128, 8e-6)
    return _beam(X, Y, R=5e-3), 8e-6


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    "known limitation of the frozen-beamlet element: on a smooth diverging "
    "beam whose phase step per pixel is large it is silently off -- a w 150 um "
    "beam at R +5 mm on 128 x 8 um (smooth step 1.97 rad) came back 4.4e-2 "
    "from the split-step element on the same samples, with no warning"))
def test_fga_on_a_steeply_curved_diverging_beam_reaches_the_target():
    E, dx = _curved_r5()
    ref = _reference(E, dx)
    out = np.asarray(la.apply_real_lens_fga(E, prescription=_lens(), wavelength=LAM,
                                            dx=dx, output_plane_distance=5e-3))
    assert _rel_pf(out, ref) < 3e-3


def _reference_resolved(R, n=128, dx=8e-6, z=5e-3, pad=4, q=2):
    """The split-step element plus the exact angular spectrum on the
    analytic input at half the pitch, zero-padded ``pad`` times, read back
    on the caller's samples -- independent of the caller's sampled input."""
    m = n * pad * q
    d = dx / q
    x = (np.arange(m) - m / 2) * d
    X, Y = np.meshgrid(x, x)
    E = _beam(X, Y, R=R)
    out = np.asarray(la.angular_spectrum_propagate(
        np.asarray(la.apply_real_lens(E, prescription=_lens(), wavelength=LAM, dx=d)),
        z, LAM, d))
    o = (m - n * q) // 2
    return out[o:o + n * q, o:o + n * q][::q, ::q]


@pytest.mark.slow                 # ~80 s: one element call on 128 x 8 um
def test_router_route_keeps_gbd_past_the_measured_fga_step():
    """Under on_gbd_launch='route' this field reads over its bar (launch
    residual 1.05e-2), but its smooth phase step, 1.97 rad, is past the
    largest step FGA was measured good at (1.56): GBD is kept, with a
    warning, and returns what it returns by default -- 7.2e-3 from a
    reference built on the analytic input at half the pitch (FGA would have
    been 4.4e-2)."""
    E, dx = _curved_r5()
    with pytest.warns(RuntimeWarning, match='GBD is kept'):
        out, m = la.apply_real_lens_auto(E, prescription=_lens(), wavelength=LAM,
                                         dx=dx, output_plane_distance=5e-3,
                                         on_gbd_launch='route', return_method=True)
    assert m == 'gbd'
    e = _rel_pf(np.asarray(out), _reference_resolved(5e-3))
    assert 3.6e-3 < e < 1.45e-2, e


@pytest.mark.parametrize('what, N, dx, beam, ap, z, expect, because', [
    # launch residual 1.77e-2 sampled against 3.0e-4 deconvolved
    ('1:10 pair +-5 mrad', 128, 8e-6, 'pair', 0.9e-3, 5e-3, 'deconvolved',
     'smaller launch residual'),
    # exit-angle phase 3.39e-3 (bar 3e-3), judged first; the residual is
    # larger too (2.0e-3 sampled against 4.05e-2 deconvolved, the alias)
    ('tilt 40 mrad', 128, 8e-6, 'tilt', 0.9e-3, 5e-3, 'sampled',
     'steep exit angles'),
    # stop reading 0.135 (bar 1e-5)
    ('w 300 um, 0.6 mm stop', 128, 8e-6, 'wide', 0.6e-3, 5e-3, 'sampled',
     'a stop cuts the beam'),
    # exit-angle phase 6.30e-3 (bar 3e-3); residual 1.39e-3 against 8.9e-4
    ('converging R -5 mm', 192, 5e-6, 'conv', 0.9e-3, 5e-3, 'sampled',
     'steep exit angles'),
])
def test_auto_launch_selects_from_the_readings(what, N, dx, beam, ap, z, expect,
                                                because):
    X, Y = _grid(N, dx)
    E = {'pair': lambda: _beam(X, Y, tx=0.005) + _beam(X, Y, tx=-0.005, a=0.1 ** 0.5),
         'tilt': lambda: _beam(X, Y, tx=0.04),
         'wide': lambda: _beam(X, Y, w=300e-6),
         'conv': lambda: _beam(X, Y, R=-5e-3)}[beam]()
    chosen, why, det = LG._select_launch(E, dx, dx, LAM, _lens(ap), True, None,
                                         256, None, 'auto', 'off', True, 512.0,
                                         z, 'test')
    assert (chosen, why) == (expect, because), (chosen, why, det)


def test_auto_launch_records_its_choice_and_runs_that_launch():
    """launch='auto' on a coarse collimated beam (launch residual 7.0e-3
    sampled, 2.6e-4 deconvolved) runs the deconvolved launch: the field is
    bit for bit that launch's, and the record says why.  The combinations
    the deconvolved launch refuses select the sampled launch instead."""
    X, Y = _grid(64, 10e-6)
    E = _beam(X, Y, w=100e-6)
    kw = dict(prescription=_lens(0.6e-3), wavelength=LAM, dx=10e-6)
    a = np.asarray(la.apply_real_lens_gbd(E, launch='auto', **kw))
    res = la.last_numerics_fingerprint()['resolved']
    assert res['gbd_launch_selected'] == 'deconvolved', res
    assert res['gbd_launch_selected_because'] == 'smaller launch residual'
    sel = res['gbd_launch_selection_readings']
    assert sel['residual_deconvolved'] < 0.1 * sel['residual_sampled'], sel
    b = np.asarray(la.apply_real_lens_gbd(E, launch='deconvolved', **kw))
    assert a.tobytes() == b.tobytes()
    for extra, why in ((dict(direction_sampling=True), 'direction_sampling=True'),
                       (dict(per_surface=False), 'per_surface=False')):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            la.apply_real_lens_gbd(E, launch='auto', **extra, **kw)
        res = la.last_numerics_fingerprint()['resolved']
        assert (res['gbd_launch_selected'], res['gbd_launch_selected_because']) == \
            ('sampled', why), res
