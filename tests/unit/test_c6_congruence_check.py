"""One-congruence check in front of the stationary-phase ("C6") launch
(``C6_CONGRUENCE_CHECK``, ``_congruence_spectrum_check``; 2026-12-05).

The C6 launch steers every ray by ONE fitted residual direction field.  On a
field holding two or more congruences (beams in different directions on the
same carrier) that direction field is wrong for all of them, and the element
becomes input-adaptive: on the reviewer's two-beam fields behind an f = 10 mm
singlet (3 mm gap, 5 mm traced plate) C6-on was up to 3.2x worse than C6-off
at separations of 2-16 mrad.  The fit itself does NOT reliably decline there
(it engaged on 12 of 12 fields), so the input is measured before the fit is
used.

The measured quantity, in physical terms: de-chirp the input by the carrier
and the fitted residual potential and take its angular spectrum.  One
congruence collapses to a single compact lobe about one diffraction width
``theta_d = lambda / (pi w)`` wide, whatever its amplitude structure.  A
second congruence is a second compact lobe displaced by the direction
difference.  The check reports the power within ``theta_d`` of the strongest
spectral maximum lying more than ``C6_SECOND_LOBE_EXCL_THD`` (1.5) theta_d
from the main one, as a fraction of the power within ``theta_d`` of the main
one, and refuses above ``C6_SECOND_LOBE_FRAC_MAX`` (0.02) -- unless the
candidate lies on a RING through the main maximum (``C6_RING_RATIO_MAX``,
0.5), which is one beam (a vortex).  A ring of a flat-top, clip or annulus
spreads its power round a circle, so a theta_d-sized blob of it holds little.
The boundary: an equal pair is refused from ~2.2 theta_d (below that the ring
test reads it as a ring: ring ratio ~exp(-0.147 d^2 / theta_d^2) crosses 0.5
at 2.17 theta_d), a 0.09-power beam from ~2.6 theta_d; closer beams -- where
the two are barely resolved and C6 still helps -- pass.

Here: the detection table on analytic fields (the two-beam set at ratios 1 and
0.3, separations 0.5-16 mrad; the eight legitimate single beams), and the
policy ('error' raises before any ray is traced, 'c6_off' runs the call with
the launch off and records it, 'record' only records) through the element on
the real-geometry plate.
"""
import types
import warnings

import numpy as np
import pytest

import lumenairy as la
import lumenairy.elements._lens_traced as LT
from lumenairy.propagators.carrier import _exact_sphere_eikonal

LAM = 1.55e-6
K = 2 * np.pi / LAM
N = 1024
SPAN = 5e-3
DX = SPAN / N
CAR = -6.565e-3
x = (np.arange(N) - N // 2) * DX


@pytest.fixture(scope='module')
def grid():
    """The analytic N x N grid: X, Y, R, the carrier eikonal W and the
    Gaussian envelope G (each ~8.4 MB).  Built here, NOT as module globals: a
    module attribute outlives this file for the rest of the process, and a
    grid-sized one fails
    test_verify_perf_fixes_2026_08_10::test_no_module_global_retains_a_full_grid_after_the_lens
    whenever the two files share a worker.  A fixture's value is held by
    pytest, not by this module, and is released when the module finishes."""
    X, Y = np.meshgrid(x, x)
    R = np.hypot(X, Y)
    W = _exact_sphere_eikonal((N, N), DX, DX, LAM, CAR)
    G = np.exp(-(R / 0.44e-3) ** 2)
    return types.SimpleNamespace(X=X, Y=Y, R=R, W=W, G=G)


def _on_carrier(g, E):
    return (E * np.exp(1j * K * g.W)).astype(complex)


def _measure(g, E):
    w = float(LT._input_beam_amp_radius(E, DX, DX))
    e = LT._fit_residual_eikonal(E, g.W, LAM, DX, DX, (0.0, 0.0), w, stride=1,
                                 ray_fit_radius=2 * w)
    assert e is not None, 'the residual fit declined; the check never runs'
    return LT._congruence_spectrum_check(E, g.W, e, LAM, DX, DX, (0.0, 0.0), w)


def _two_beam(g, ratio, dth):
    return _on_carrier(g, g.G * (np.exp(1j * K * 0.5 * dth * g.X)
                                 + ratio * np.exp(-1j * K * 0.5 * dth * g.X)))


@pytest.mark.parametrize('ratio, dth', [
    (1.0, 2.75e-3), (1.0, 3e-3), (1.0, 4e-3), (1.0, 8e-3), (1.0, 16e-3),
    (0.3, 3e-3), (0.3, 4e-3), (0.3, 8e-3), (0.3, 16e-3)])
def test_resolved_two_beam_fields_are_refused(grid, ratio, dth):
    """theta_d (from the field's own amplitude radius) is 1.12-1.25 mrad.
    Measured second/main: equal beams 1.0 from 2.75 mrad (2.27 theta_d, ring
    ratio 0.48); the 0.09-power beam 0.034 at 3 mrad (2.6 theta_d), 0.071 at
    4 mrad.  The equal pair at 2.5 mrad is 2.0 theta_d on THIS fixture, below
    the ring test's floor: see the next test."""
    c = _measure(grid, _two_beam(grid, ratio, dth))
    assert c['second_to_main'] > LT.C6_SECOND_LOBE_FRAC_MAX, c
    # the lobe is where the second beam is: dth away
    assert abs(c['second_lobe_sep_thd'] * c['theta_d'] - dth) < 0.5 * c['theta_d'], c


def test_the_equal_pair_floor_of_the_ring_test_is_where_it_is_documented(grid):
    """The ring-versus-lobe test's documented cost (C6_RING_RATIO_MAX): for an
    equal pair the ring ratio is ~exp(-0.147 d^2 / theta_d^2), which crosses
    the 0.5 bar at d = 2.17 theta_d.  On this fixture 2.5 mrad is 2.0 theta_d
    -- read as a ring and passed (measured ring_to_main 1.0) -- and 2.75 mrad
    is 2.27 theta_d -- refused (ring ratio 0.48).  This pins the floor on both
    sides, so moving C6_RING_RATIO_MAX (or the ring geometry) shows up here.
    (On the review's fixture, theta_d 0.70 mrad, 2.5 mrad is 3.56 theta_d and
    is refused.)"""
    lo = _measure(grid, _two_beam(grid, 1.0, 2.5e-3))
    hi = _measure(grid, _two_beam(grid, 1.0, 2.75e-3))
    d_lo = 2.5e-3 / lo['theta_d']
    d_hi = 2.75e-3 / hi['theta_d']
    floor = np.sqrt(np.log(1.0 / LT.C6_RING_RATIO_MAX) / 0.147)
    assert d_lo < floor < d_hi, (d_lo, floor, d_hi)
    assert lo['second_to_main'] <= LT.C6_SECOND_LOBE_FRAC_MAX, lo
    assert lo['ring_to_main'] > 0.5, lo
    assert hi['second_to_main'] > LT.C6_SECOND_LOBE_FRAC_MAX, hi
    assert hi['ring_ratio'] < LT.C6_RING_RATIO_MAX, hi


@pytest.mark.parametrize('ratio', [1.0, 0.3])
@pytest.mark.parametrize('dth', [0.5e-3, 1e-3])
def test_unresolved_two_beam_fields_pass(grid, ratio, dth):
    """Separations below ~1.5 theta_d are not resolved from the main lobe;
    that is the near-degenerate regime where C6 still helps (reviewer's
    fixture: C6-on better than C6-off at 0.5 and 1 mrad).  Between ~1.5 and
    ~2.6 theta_d the verdict depends on the power ratio (equal beams are
    caught from ~2.2 theta_d, a 0.09-power beam from 2.6 theta_d); that band
    is the stated boundary (the equal-pair floor is pinned above)."""
    c = _measure(grid, _two_beam(grid, ratio, dth))
    assert c['second_to_main'] <= LT.C6_SECOND_LOBE_FRAC_MAX, c


# the parametrize ids, in order (the fields themselves need the grid fixture)
_SINGLE_NAMES = ('clean Gaussian', 'strong residual curvature', '60 mrad tilt',
                 'upstream lattice ripple', 'flat-top',
                 'core + 15 % ring at 1.8 mm', 'elliptical', 'clipped')


def _singles(g):
    X, Y, R, G = g.X, g.Y, g.R, g.G
    i = np.arange(N)
    rip = np.cos(0.5 * np.pi * i)
    out = {
        'clean Gaussian': G,
        'strong residual curvature': G * np.exp(1j * K * 2 * LAM * (R / 0.44e-3) ** 4),
        '60 mrad tilt': G * np.exp(1j * K * 0.06 * X),
        'upstream lattice ripple': G * np.exp(1j * 4e-3 * (rip[None, :] + rip[:, None])),
        'flat-top': np.exp(-(R / 0.5e-3) ** 20),
        'core + 15 % ring at 1.8 mm': G + 0.15 * np.exp(-((R - 1.8e-3) / 0.15e-3) ** 2),
        'elliptical': np.exp(-(X / 0.44e-3) ** 2 - (Y / 0.22e-3) ** 2),
        'clipped': np.exp(-(R / 0.6e-3) ** 2) * (R < 0.5e-3),
    }
    assert tuple(out) == _SINGLE_NAMES
    return out


@pytest.mark.parametrize('name', list(_SINGLE_NAMES))
def test_single_beams_are_not_refused(grid, name):
    c = _measure(grid, _on_carrier(grid, _singles(grid)[name]))
    assert c['second_to_main'] <= LT.C6_SECOND_LOBE_FRAC_MAX, (name, c)


def test_many_equal_beams_are_refused(grid):
    """N equal beams each hold only 1/N of the total: the measure is relative
    to the main lobe so that a full array is caught however large it is."""
    X, Y = grid.X, grid.Y
    E = sum(np.exp(1j * K * (a * X + b * Y)) for a in (-6e-3, -2e-3, 2e-3, 6e-3)
            for b in (-6e-3, -2e-3, 2e-3, 6e-3))
    c = _measure(grid, _on_carrier(grid, grid.G * E))
    assert c['second_to_main'] > 0.5, c
    assert c['n_resolved_lobes'] >= 8, c


# ---- policy, through the element ------------------------------------------
LAMP = 1.31e-6
NP = 1536


@pytest.fixture(scope='module')
def gap():
    nb = float(la.get_glass_index('N-BK7', LAMP))
    Rr = 2 * (nb - 1) * 8e-3
    lens = la.make_singlet(Rr, -Rr, 2e-3, 'N-BK7', aperture=4e-3)
    plate = la.make_singlet(np.inf, np.inf, 3.2e-3, 'N-BK7', aperture=4e-3)
    dx = 4e-3 / NP
    xx = (np.arange(NP) - NP // 2) * dx
    XX = np.broadcast_to(xx[None, :], (NP, NP))
    r2 = xx[None, :] ** 2 + xx[:, None] ** 2
    g = np.exp(-r2 / 0.8e-3 ** 2)
    kp = 2 * np.pi / LAMP

    def through(E0):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            El = np.asarray(la.apply_real_lens(
                E0.astype(complex), prescription=lens, wavelength=LAMP, dx=dx,
                surface_model='tangent_facet', on_screen_obliquity='silent'))
            return np.asarray(la.angular_spectrum_propagate(El, 2e-3, LAMP, dx))
    return dict(plate=plate, dx=dx, single=through(g),
                double=through(g * (np.exp(1j * kp * 2e-3 * XX)
                                    + np.exp(-1j * kp * 2e-3 * XX))))


def _plate(gap, E, d, keep=None):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        out = np.asarray(la.apply_real_lens_traced(
            E, prescription=gap['plate'], wavelength=LAMP, dx=gap['dx'],
            carrier=-5.653e-3, ray_subsample=1, n_workers=1,
            amplitude_model='ray_density', preserve_input_phase='remap',
            remap_sampling='full', _remap_launch_out=d))
    if keep is not None:
        keep.extend(str(r.message) for r in rec)
    return out


def test_default_policy_refuses_a_two_beam_input(gap):
    assert LT.C6_CONGRUENCE_CHECK == 'error'
    with pytest.raises(ValueError, match='not ONE congruence'):
        _plate(gap, gap['double'], {})


def test_c6_off_policy_runs_with_the_launch_off_and_records_it(gap, monkeypatch):
    monkeypatch.setattr(LT, 'C6_CONGRUENCE_CHECK', 'c6_off')
    d, msgs = {}, []
    Eo = _plate(gap, gap['double'], d, keep=msgs)
    assert any('not ONE congruence' in m for m in msgs), msgs
    assert not d['engaged']
    assert d['c6_congruence']['action'] == 'c6_off'
    assert d['c6_congruence']['second_to_main'] > LT.C6_SECOND_LOBE_FRAC_MAX
    assert 'refused' in d['ray_fit_disc']['c6_outcome']
    # and it IS the launch-off answer with the beam fit disc the open gate
    # already chose (C6_BEAM_FIT_DISC: 2.0 beam radii) -- the disc is decided
    # before the fit, and a chain always passes 2.0 itself
    monkeypatch.setattr(LT, 'REMAP_STATIONARY_PHASE_LAUNCH', False)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        Eref = np.asarray(la.apply_real_lens_traced(
            gap['double'], prescription=gap['plate'], wavelength=LAMP,
            dx=gap['dx'], carrier=-5.653e-3, ray_subsample=1, n_workers=1,
            amplitude_model='ray_density', preserve_input_phase='remap',
            remap_sampling='full', fit_radius_beam_factor=2.0))
    assert np.array_equal(Eo, Eref)


def test_a_single_beam_passes_and_the_record_says_so(gap):
    d = {}
    _plate(gap, gap['single'], d)
    assert d['engaged']
    assert d['c6_congruence']['action'] == 'passed'
    assert d['c6_congruence']['second_to_main'] <= LT.C6_SECOND_LOBE_FRAC_MAX
    assert d['ray_fit_disc']['c6_outcome'] == 'launch used'


def test_inside_a_chain_the_check_follows_the_chain_policy(gap):
    """D3 follow-up (2026-12-06): a chain hands its own on_multi_congruence to
    the element -- 'warn' / 'ignore' switch the launch off for that group
    (recorded, warned, the group named); 'error' refuses."""
    groups = [{'prescription': gap['plate'], 'gap_before': 0.0}]
    msgs = []
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        la.propagate_traced_carrier_chain(
            gap['double'], groups, LAMP, gap['dx'], r_in=-5.653e-3,
            ray_subsample=1, n_workers=1, final_distance=0.0,
            on_multi_congruence='ignore')
        msgs = [str(r.message) for r in rec]
    hit = [m for m in msgs if 'not ONE congruence' in m]
    assert hit, msgs
    assert 'groups[0]' in hit[0] and 'SWITCHED OFF' in hit[0], hit[0]
    with pytest.raises((ValueError, RuntimeError)):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            la.propagate_traced_carrier_chain(
                gap['double'], groups, LAMP, gap['dx'], r_in=-5.653e-3,
                ray_subsample=1, n_workers=1, final_distance=0.0,
                on_multi_congruence='error')


@pytest.mark.parametrize('chain_policy, element_policy', [
    ('warn', 'c6_off'),
    # Checked at the 1b merge: the CHAIN maps both 'warn' and 'ignore' to
    # 'c6_off' (carrier.py, the D3 setdefault: 'error' if on_multi_congruence
    # == 'error' else 'c6_off'), on 1b as on option-c.  1b's 'ignore' -> 'off'
    # mapping (check not run) belongs to the ELEMENT's public
    # on_multi_congruence, which a chain does not use (its private
    # _c6_congruence_policy takes precedence).  So the row stays: through a
    # chain, 'ignore' silences the chain's own detectors and the element
    # check still runs and switches the launch off if it fires.
    ('ignore', 'c6_off'),
    ('error', 'error')])
def test_a_chain_records_the_policy_its_element_check_ran_under(
        gap, chain_policy, element_policy):
    """The public pin for the chain's private ``_c6_congruence_policy``: the
    numerics record keeps that keyword only as given / not given, so what the
    element resolved it to must be in the element's own record --
    ``resolved['c6_congruence']`` (policy, action, call) -- whenever the check
    runs.  A single beam, so 'error' does not refuse.  The chain takes the
    ENVELOPE (carrier r_in divided out), which passes the chain's entry guard
    under 'error' (residual spread 0.004 rad; the full field reads 0.12 rad
    and is refused at entry, before any element runs)."""
    r_in = -5.653e-3
    xx = (np.arange(NP) - NP // 2) * gap['dx']
    env = gap['single'] * np.exp(
        -1j * (2 * np.pi / LAMP) * (xx[None, :] ** 2 + xx[:, None] ** 2)
        / (2 * r_in))
    groups = [{'prescription': gap['plate'], 'gap_before': 0.0}]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res = la.propagate_traced_carrier_chain(
            env, groups, LAMP, gap['dx'], r_in=r_in, ray_subsample=1,
            n_workers=1, final_distance=0.0,
            on_multi_congruence=chain_policy)
    fp = la.numerics_fingerprint(res)
    kids = [c for c in fp['children']
            if c['entry'].endswith('apply_real_lens_traced')]
    assert len(kids) == 1, [c['entry'] for c in fp['children']]
    rec = kids[0]
    assert rec['params']['_c6_congruence_policy'] == {'given': True}
    cc = rec['resolved'].get('c6_congruence')
    assert cc is not None, sorted(rec['resolved'])
    assert cc['policy'] == element_policy, cc
    assert cc['action'] == 'passed', cc
    assert cc['second_to_main'] <= LT.C6_SECOND_LOBE_FRAC_MAX, cc
    assert cc['call'].startswith('propagate_traced_carrier_chain groups[0]'), cc
    assert rec['resolved']['c6_launch']['engaged'] is True


def test_a_vortex_ring_spectrum_is_one_beam_and_passes(grid):
    """Review B2: an LG01 vortex (r e^{i phi}) has a RING angular spectrum; the
    lobe metric read it as two equal lobes 1.74 theta_d apart and refused it,
    although the launch is 5.7x better on it (C6 on 1.02e-2, off 5.81e-2 on
    the review fixture).  The ring-versus-lobe test passes it."""
    th = np.arctan2(grid.Y, grid.X)
    c = _measure(grid, _on_carrier(grid, grid.G * (grid.R / 0.44e-3)
                                   * np.exp(1j * th)))
    assert c['second_to_main'] <= LT.C6_SECOND_LOBE_FRAC_MAX, c


def test_the_check_is_not_run_above_its_memory_budget(grid, monkeypatch):
    """Review B5: the padded spectrum is estimated before it is allocated;
    above C6_CHECK_RAM_BYTES the padding drops, and if the unpadded grid alone
    does not fit the check records 'not checked' instead of allocating."""
    monkeypatch.setattr(LT, 'C6_CHECK_RAM_BYTES', 1e3)
    W = grid.W
    E = _two_beam(grid, 1.0, 8e-3)
    w = float(LT._input_beam_amp_radius(E, DX, DX))
    e = LT._fit_residual_eikonal(E, W, LAM, DX, DX, (0.0, 0.0), w, stride=1,
                                 ray_fit_radius=2 * w)
    c = LT._congruence_spectrum_check(E, W, e, LAM, DX, DX, (0.0, 0.0), w)
    assert c.get('not_checked') == 'memory', c


def test_a_refused_call_records_the_disc_and_the_launch(gap):
    """Review B7: ray_fit_disc and c6_launch are written before the refusal."""
    d = {}
    with pytest.raises(ValueError, match='not ONE congruence'):
        _plate(gap, gap['double'], d)
    assert d['c6_congruence']['action'] == 'refused (error)'
    assert 'refused' in d['ray_fit_disc']['c6_outcome']
    assert d['engaged'] is False


def test_a_check_the_memory_budget_stops_warns_and_does_not_pass(gap, monkeypatch):
    """Re-review condition: a check stopped by C6_CHECK_RAM_BYTES is recorded
    'not checked' and WARNS (it does not refuse under 'error', and it is never
    'passed')."""
    monkeypatch.setattr(LT, 'C6_CHECK_RAM_BYTES', 1e3)
    d, msgs = {}, []
    _plate(gap, gap['double'], d, keep=msgs)
    assert d['c6_congruence']['action'] == 'not checked (memory)', d['c6_congruence']
    assert any('was NOT RUN' in m for m in msgs), msgs


def test_an_under_resolved_check_warns_and_does_not_pass(gap, monkeypatch):
    """Re-review condition: when the padded spectrum has fewer than
    C6_MIN_BINS_PER_THETA_D bins per diffraction width (at N 4096 the memory
    budget drops the padding to 1, ~1.3 bins for a beam filling a third of the
    grid) the lobe test is blind; the call records 'under-resolved' and WARNS
    instead of reporting 'passed'.  Forced here by raising the bar."""
    monkeypatch.setattr(LT, 'C6_MIN_BINS_PER_THETA_D', 1e3)
    d, msgs = {}, []
    _plate(gap, gap['single'], d, keep=msgs)
    assert d['c6_congruence']['action'] == 'under-resolved', d['c6_congruence']
    assert d['c6_congruence']['bins_per_theta_d'] < 1e3
    assert any('UNDER-RESOLVED' in m for m in msgs), msgs


# ---- the decimated spectrum's band (review of 17c3b1e6) -------------------
_BL = 1.31e-6
_BK = 2 * np.pi / _BL
_BN, _BDX, _BW, _BR = 2048, 2.0e-6, 1.2e-3, -30e-3


def _band_check(extra):
    """Large beam (theta_d 0.35 mrad) so the check decimates (by 7, band
    +-46.8 mrad); ``extra`` = [(angle, amplitude)] of further beams."""
    xb = (np.arange(_BN) - _BN / 2) * _BDX
    XB, YB = np.meshgrid(xb, xb)
    Wb = (XB ** 2 + YB ** 2) / (2 * _BR)
    g = np.exp(-(XB ** 2 + YB ** 2) / _BW ** 2) * np.exp(1j * _BK * Wb)
    E = g.copy()
    for th, a in extra:
        E = E + a * g * np.exp(1j * _BK * th * XB)
    E = E.astype(complex)
    w = float(LT._input_beam_amp_radius(E, _BDX, _BDX))
    e = LT._fit_residual_eikonal(E, Wb, _BL, _BDX, _BDX, (0.0, 0.0), w, stride=4,
                                 ray_fit_radius=2 * w)
    assert e is not None
    return LT._congruence_spectrum_check(E, Wb, e, _BL, _BDX, _BDX, (0.0, 0.0), w)


def _band_edge():
    c = _band_check([])
    assert c['decimation'] > 1, c
    return c['theta_d'] * c['checked_band_thd'], c


@pytest.mark.parametrize('case', ['2x_band', '2x_band_plus_0.8thd', '120mrad'])
def test_a_beam_beyond_the_checked_band_is_refused_and_never_placed_at_an_alias(case):
    """Review of 17c3b1e6: with plain sub-sampling a 20 %-power beam at twice
    the band edge (93.6 mrad) folded onto the main lobe and PASSED (0.000;
    24ea8f8f refused it at 0.25), and a beam at 120 mrad was refused but
    reported at 76 theta_d instead of 344.  The band is now cut by cropping
    the field's own FFT (nothing folds) and the power outside it is measured:
    refused 'beyond the checked band', with no angle."""
    c0 = _band_check([])
    thd = c0['theta_d']
    dec_nyq = _BL / (2 * _BDX * c0['decimation'])
    th = {'2x_band': 2 * dec_nyq, '2x_band_plus_0.8thd': 2 * dec_nyq + 0.8 * thd,
          '120mrad': 0.12}[case]
    c = _band_check([(th, 0.5)])
    assert c['second_to_main'] > LT.C6_SECOND_LOBE_FRAC_MAX, c
    assert c['second_lobe_beyond_band'], c
    sep = c['second_lobe_sep_thd']
    assert not np.isfinite(sep) or abs(sep * thd - th) < 3 * thd, (sep * thd, th)


def test_no_gap_in_refusal_across_the_band_edge():
    """A 20 %-power second beam swept from 0.5 to 3 band widths: refused at
    every angle; inside the band at its true angle (within 3 theta_d),
    outside it 'beyond the checked band' -- never at an aliased angle."""
    edge, c0 = _band_edge()
    thd = c0['theta_d']
    bad = []
    for m in np.arange(0.5, 3.0001, 0.25):
        c = _band_check([(m * edge, 0.5)])
        sep = c['second_lobe_sep_thd']
        refused = c['second_to_main'] > LT.C6_SECOND_LOBE_FRAC_MAX
        placed = np.isfinite(sep) and abs(sep * thd - m * edge) < 3 * thd
        if not refused or (np.isfinite(sep) and not placed) or (not c['second_lobe_beyond_band']
                                                                and not placed):
            bad.append((round(float(m), 2), c['second_to_main'], sep, c['second_lobe_beyond_band']))
    assert not bad, bad


def test_a_single_large_beam_has_no_power_beyond_the_band():
    c = _band_check([])
    assert c['beyond_band_to_main'] < 1e-3 and not c['second_lobe_beyond_band'], c
    assert c['second_to_main'] <= LT.C6_SECOND_LOBE_FRAC_MAX, c


def test_a_beyond_band_refusal_says_so_and_gives_no_angle(gap, monkeypatch):
    """The element's refusal for power beyond the checked band names it as
    such and reports no angle for it (review of 17c3b1e6: a lobe must never
    be reported at an aliased angle)."""
    real = LT._congruence_spectrum_check

    def fake(*a, **k):
        c = real(*a, **k)
        c.update(second_lobe_beyond_band=True, beyond_band_to_main=0.3,
                 second_to_main=0.3, checked_band_thd=128.0,
                 second_lobe_sep_thd=float('nan'))
        return c
    monkeypatch.setattr(LT, '_congruence_spectrum_check', fake)
    with pytest.raises(ValueError, match='BEYOND THE CHECKED BAND'):
        _plate(gap, gap['single'], {})
