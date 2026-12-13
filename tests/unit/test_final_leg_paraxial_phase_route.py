"""The paraxial read-out's own phase error at the field's SUPPORT radius is
measured, recorded and warned about; a registered switch
(FINAL_LEG_PARAXIAL_PHASE_ROUTE, default off) makes 'auto' route exact on it
(2026-12-06).

Fixture: a pupil-plane stop at 1.57 w (edge softened over 2 chain pixels, so
the chain grid's edge model is not what is tested), 2 mm of N-BK7, 5 mm of
air, an N-BK7 biconvex f = 25 mm (NA 0.063 at the stop edge), focus at the
paraxial back focus.  The 1/e^2 exit NA is 0.040, below na_exact_threshold,
so before the fix 'auto' took the paraxial (Collins) read-out, which drops
k r^4 / (8 z^3) = 0.046 wave at the support radius: measured pupil defocus
0.018 wave and spherical 0.0065 wave against a converged full-wave model, and
the wing power outside 1.6 FWHM 15 % low.  With the fix the chain matches the
full-wave model to < 1 % in wing power at 1.6 / 3 / 5 / 10 FWHM and 0.0005
wave in defocus and spherical.

The full-wave reference: the same stop on a 5 um grid, exact angular spectrum
through the block and the gap, apply_real_lens tangent_facet for the singlet,
the exact angular-spectrum transfer to the focal plane evaluated on the
read-out tile by a direct DFT (converged: 2.5 um changes the wing power by
<= 0.23 %, a wider grid by 0).
"""
import warnings

import numpy as np
import pytest

import lumenairy as la
import lumenairy.propagators.carrier as CM

LAM = 1.31e-6
K = 2 * np.pi / LAM
W = 1.0e-3
A_STOP = 1.57 * W
NB = float(la.get_glass_index('N-BK7', LAM))
RL = 2 * (NB - 1) * 25e-3
LENS = la.make_singlet(RL, -RL, 4e-3, 'N-BK7', aperture=10e-3)
BLOCK = la.make_singlet(np.inf, np.inf, 2e-3, 'N-BK7', aperture=20e-3)
GAP = 5e-3
DXC, NCH = 40e-6, 256
DXO, NO = 0.5e-6, 1024
DXW, NW = 5e-6, 3200
EDGE = 2 * DXC


def _stopped(n, dx):
    x = (np.arange(n) - n // 2) * dx
    r = np.hypot(*np.meshgrid(x, x))
    u = np.clip((r - (A_STOP - EDGE / 2)) / EDGE, 0.0, 1.0)
    return (np.exp(-(r / W) ** 2) * 0.5 * (1 + np.cos(np.pi * u))).astype(complex)


def _asm(E, z, lam, dx):
    f = np.fft.fftfreq(E.shape[0], dx)
    FX, FY = np.meshgrid(f, f)
    kz = np.sqrt(np.maximum(0.0, 1 / lam ** 2 - FX ** 2 - FY ** 2))
    return np.fft.ifft2(np.fft.fft2(E) * np.exp(2j * np.pi * z * kz))


def _to_focus(E, z, dx):
    n = E.shape[0]
    f = np.fft.fftfreq(n, dx)
    FX, FY = np.meshgrid(f, f)
    kz = np.sqrt(np.maximum(0.0, 1 / LAM ** 2 - FX ** 2 - FY ** 2))
    Af = np.fft.fft2(E) * np.exp(2j * np.pi * z * kz)
    xo = (np.arange(NO) - NO // 2) * DXO
    Ey = np.exp(2j * np.pi * (xo[:, None] + (n // 2) * dx) * f[None, :])
    return (Ey @ Af @ Ey.T) / (n * n)


def _chain(z, final_leg='auto'):
    groups = [{'name': 'block', 'prescription': BLOCK, 'gap_before': 0.0},
              {'name': 'singlet', 'prescription': LENS, 'gap_before': GAP}]
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        res = la.propagate_traced_carrier_chain(
            _stopped(NCH, DXC), groups, LAM, DXC, r_in=np.inf, ray_subsample=1,
            n_workers=1, final_distance=z,
            focus_readout=dict(dx_out=DXO, N_out=NO, centre_out=(0.0, 0.0)),
            final_leg=final_leg)
    st = [s for s in res.stages if 'final_leg_route' in s][-1]
    return np.asarray(res.field), st, [str(r.message) for r in rec]


@pytest.fixture(scope='module')
def wave():
    z = -float(CM._paraxial_group_r_out(LENS, np.inf, LAM))
    E = _asm(_stopped(NW, DXW), 2e-3, LAM / NB, DXW)
    E = _asm(E, GAP, LAM, DXW)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        E = np.asarray(la.apply_real_lens(E, prescription=LENS, wavelength=LAM, dx=DXW,
                                          surface_model='tangent_facet',
                                          on_screen_obliquity='silent'))
    return z, _to_focus(E, z, DXW)


def _scores(Ea, Eb):
    xo = (np.arange(NO) - NO // 2) * DXO
    X, Y = np.meshgrid(xo, xo)
    Ib = np.abs(Eb) ** 2
    j, i = np.unravel_index(int(np.argmax(Ib)), Ib.shape)
    above = np.nonzero(Ib[j] >= 0.5 * Ib.max())[0]
    fwhm = (above.max() - above.min() + 1) * DXO
    rr = np.hypot(X - xo[i], Y - xo[j]) / fwhm
    out = {}
    for r in (1.6, 3, 5, 10):
        pa = (np.abs(Ea) ** 2)[rr > r].sum() / (np.abs(Ea) ** 2).sum()
        pb = Ib[rr > r].sum() / Ib.sum()
        out[r] = pa / pb
    # pupil decomposition of the focal fields' angular spectra
    Ah = np.fft.fftshift(np.fft.fft2(Ea))
    Bh = np.fft.fftshift(np.fft.fft2(Eb))
    f = np.fft.fftshift(np.fft.fftfreq(NO, DXO)) * LAM
    FX, FY = np.meshgrid(f, f)
    w = np.abs(Bh) ** 2
    s = w > 1e-3 * w.max()
    rho = np.hypot(FX, FY)[s]
    rho = rho / rho.max()
    q = (Ah * np.conj(Bh))[s]
    ww = w[s]
    q = q * np.exp(-1j * np.angle(np.vdot(ww, q)))
    Z = np.column_stack([np.ones(ww.size), 2 * rho ** 2 - 1, 6 * rho ** 4 - 6 * rho ** 2 + 1])
    c, *_ = np.linalg.lstsq(Z * np.sqrt(ww)[:, None], np.angle(q) * np.sqrt(ww), rcond=None)
    return out, c[1] / (2 * np.pi), c[2] / (2 * np.pi)


def test_auto_paraxial_route_warns_and_records_the_phase(wave):
    """Default (FINAL_LEG_PARAXIAL_PHASE_ROUTE off): 'auto' keeps the paraxial
    route here (na_exit 0.040), but records phi and the support radius and
    WARNS, stating phi, the predicted field error and the remedy.  The
    fail-before profile: wing power outside 1.6 FWHM 0.87 of full wave,
    pupil defocus 0.018 wave."""
    z, Fb = wave
    Fa, st, msgs = _chain(z)
    assert st['final_leg_route'] == 'paraxial'
    assert st['readout_paraxial_phase_support_waves'] > 0.02   # k z (r/|R|)^4/8
    assert abs(st['readout_support_radius'] - A_STOP) < 2.5 * DXC
    assert st['readout_paraxial_predicted_field_error'] > 0.005
    assert not st['readout_paraxial_nonfinite']
    hit = [m for m in msgs if 'PARAXIAL read-out drops' in m]
    assert hit and "final_leg='exact'" in hit[0], msgs
    ratio, defocus, _sph = _scores(Fa, Fb)
    # the wing bound discriminates at 1.6 FWHM (0.871) and barely at 3 (0.966);
    # at 5 and 10 FWHM the paraxial arm is within 1.4 % -- the discriminating
    # numbers are the pupil defocus (0.018 vs 0.0005) and the 1.6 FWHM ratio
    assert ratio[1.6] < 0.92, ratio                           # measured 0.87
    assert defocus > 0.01, defocus                            # measured 0.018


@pytest.mark.parametrize('how', ['final_leg_exact', 'route_switch'])
def test_the_exact_read_out_matches_full_wave(wave, monkeypatch, how):
    """final_leg='exact', or the registered switch that makes 'auto' route
    exact on the support phase: wing power within 3 % of the full-wave arm at
    1.6 / 3 / 5 / 10 FWHM (measured 1.003-1.008) and pupil defocus and
    spherical below 0.002 wave (measured 0.0005)."""
    z, Fb = wave
    if how == 'route_switch':
        monkeypatch.setattr(CM, 'FINAL_LEG_PARAXIAL_PHASE_ROUTE', True)
        Fa, st, _m = _chain(z)
        assert st['final_leg_route'] == 'exact'
        assert st['final_leg_route_reason'] == 'paraxial_phase'
    else:
        Fa, st, _m = _chain(z, final_leg='exact')
        assert st['final_leg_route'] == 'exact'
    ratio, defocus, spherical = _scores(Fa, Fb)
    for r, v in ratio.items():
        assert abs(v - 1.0) < 0.03, (r, ratio)
    assert abs(defocus) < 0.002 and abs(spherical) < 0.002, (defocus, spherical)


def test_a_direct_paraxial_read_out_warns_and_refuses_on_request():
    """The direct call measures the same phase: warns by default, refuses
    with on_paraxial_aberration='error'."""
    z = -float(CM._paraxial_group_r_out(LENS, np.inf, LAM))
    env = _stopped(NCH, DXC)
    with pytest.raises(RuntimeError, match='PARAXIAL read-out drops'):
        CM.carrier_referenced_focus_readout(env, -z, z, LAM, DXC, dx_out=DXO, N_out=NO,
                                            on_paraxial_aberration='error')
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        try:
            CM.carrier_referenced_focus_readout(env, -z, z, LAM, DXC, dx_out=DXO,
                                                N_out=NO)
        except RuntimeError:
            pass                       # its own Bluestein-period refusal follows
    assert any('PARAXIAL read-out drops' in str(r.message) for r in rec)


def _sphere_fixture(A, R, n=768, dx=8e-6):
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    rr = np.hypot(X, Y)
    S = np.sign(R) * (np.sqrt(rr ** 2 + R ** 2) - abs(R))
    U = (A(X, Y) * np.exp(1j * K * S)).astype(complex)
    return U, (U * np.exp(-1j * K * rr ** 2 / (2 * R))).astype(complex), dx


def _measured(U, env, R, z, dx, dxo=1e-6, no=512):
    F0 = np.asarray(la.angular_spectrum_propagate_mft(U, z, LAM, dx, dxo, no, bandlimit=False))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        Fp = np.asarray(CM.carrier_referenced_focus_readout(
            env, R, z, LAM, dx, dx_out=dxo, N_out=no, on_focus_containment='ignore',
            on_replica='ignore', on_paraxial_aberration='ignore'))
    c = np.vdot(Fp, F0) / np.vdot(Fp, Fp)
    return float(np.linalg.norm(c * Fp - F0) / np.linalg.norm(F0))


@pytest.mark.parametrize('case', ['at_focus', 'decentred'])
def test_the_predicted_error_tracks_the_measured_one(case):
    """Review fixtures (R -20 mm read at its focus): the prediction (power-
    weighted rms of k z (theta^4/8 + theta^6/16), piston removed, theta = the
    carrier slope plus the envelope's direction) within 1.5x of the measured
    field error (measured 0.95-1.01 on all eight review fixtures), including a
    beam decentred 0.4 mm off the carrier axis (the centroid-based version
    under-predicted it 8.5x)."""
    x0 = 0.4e-3 if case == 'decentred' else 0.0
    U, env, dx = _sphere_fixture(lambda X, Y: np.exp(-((X - x0) ** 2 + Y ** 2) / 0.6e-3 ** 2), -20e-3)
    m = CM._paraxial_readout_measure(env, -20e-3, 20e-3, LAM, dx, dx,
                                     window=(256e-6, 256e-6, 0.0, 0.0))
    meas = _measured(U, env, -20e-3, 20e-3, dx)
    assert meas > 1e-3, meas
    assert 1 / 1.5 < meas / m['predicted_field_error'] < 1.5, (meas, m)


def test_a_beam_read_far_from_its_focus_does_not_warn():
    """R -200 mm read at 20 mm (the leg-only formula warned 0.08 wave there;
    measured error 1.8e-10): the angles are small, nothing is predicted."""
    U, env, dx = _sphere_fixture(lambda X, Y: np.exp(-(X ** 2 + Y ** 2) / 0.75e-3 ** 2), -200e-3)
    m = CM._paraxial_readout_measure(env, -200e-3, 20e-3, LAM, dx, dx)
    assert m['predicted_field_error'] < 1e-4, m


def test_a_non_finite_field_is_reported_not_read_as_zero():
    _U, env, dx = _sphere_fixture(lambda X, Y: np.exp(-(X ** 2 + Y ** 2) / 0.4e-3 ** 2), -20e-3)
    env[100, 100] = np.nan
    m = CM._paraxial_readout_measure(env, -20e-3, 20e-3, LAM, dx, dx)
    assert m['nonfinite'] and np.isnan(m['predicted_field_error'])
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        CM._check_paraxial_readout(env, -20e-3, 20e-3, LAM, dx, dx, (0.0, 0.0), 'warn', 'test')
    assert any('NOT FINITE' in str(r.message) for r in rec)


def test_a_faint_ghost_does_not_move_the_support_radius():
    """Power-weighted support radius: a ghost of 2.5e-5 of the power at 2.4 mm
    (the amplitude criterion moved the radius to 2.48 mm and warned 0.45 wave)."""
    _U, env, dx = _sphere_fixture(
        lambda X, Y: (np.exp(-(X ** 2 + Y ** 2) / 0.4e-3 ** 2)
                      + 0.02 * np.exp(-((X - 2.4e-3) ** 2 + Y ** 2) / 0.05e-3 ** 2)), -20e-3)
    m = CM._paraxial_readout_measure(env, -20e-3, 20e-3, LAM, dx, dx)
    assert m['support_radius'] < 1.0e-3, m


def test_the_support_radius_is_power_weighted():
    x = (np.arange(512) - 256) * 10e-6
    X, Y = np.meshgrid(x, x)
    g = np.exp(-(X ** 2 + Y ** 2) / 0.5e-3 ** 2)
    m = CM._paraxial_readout_measure(g.astype(complex), -20e-3, 20e-3, LAM, 10e-6)
    assert abs(m['support_radius'] / 0.5e-3 - 2.15) < 0.1, m


@pytest.mark.parametrize('period_px', [8, 4])
def test_a_fast_weak_phase_ripple_is_not_read_as_rays(period_px):
    """Re-check of 24ea8f8f (R1, R2).  At n = 2048 the measurement is strided
    by 8.  A 0.3 rad phase ripple whose period equals the stride was read at
    the same ripple phase on every sample (the review's n = 4096 / stride 16 /
    period 16 case: 0.51 predicted, 0.0106 measured -- exactly the clean
    beam's error), and a period-4 ripple was over-predicted 9x even
    unstrided: a weak modulation keeps almost all its power in the
    undeflected order, so it must not be read as rays at its own slope.  The
    direction is now the wrapped increments summed over >= the stride and
    >= 1/8 beam radius; both ripples must predict what the clean beam does."""
    def amp(X, Y):
        return np.exp(-(X ** 2 + Y ** 2) / 0.6e-3 ** 2)
    _U, env0, dx = _sphere_fixture(amp, -20e-3, n=2048, dx=3e-6)
    i = np.arange(2048)
    rip = np.exp(1j * 0.3 * np.sin(2 * np.pi * i / period_px))[None, :]
    win = (256e-6, 256e-6, 0.0, 0.0)
    m0 = CM._paraxial_readout_measure(env0, -20e-3, 20e-3, LAM, dx, dx, window=win)
    m1 = CM._paraxial_readout_measure(env0 * rip, -20e-3, 20e-3, LAM, dx, dx, window=win)
    assert m1['stride'] == 8 and m1['dir_span_px'][0] >= 8, m1
    assert 0.9 < m1['predicted_field_error'] / m0['predicted_field_error'] < 1.1, (m0, m1)


def test_rays_landing_outside_the_tile_are_flagged_not_hidden():
    """Re-check of 24ea8f8f (R3).  The prediction counts only rays landing in
    the read-out tile.  A tile holding the centre of a beam read before focus
    (0.49 of the power lands; predicted 1.8e-3 against measured 8.5e-3) is
    flagged 'window_partial' and warns; a tile off the spot where (almost)
    nothing lands (1.7e-4 of the power; it predicted a meaningless 0.36
    against 0.067) is 'not measurable' (NaN) and warns -- neither refuses
    under 'error'."""
    _U, env, dx = _sphere_fixture(lambda X, Y: np.exp(-(X ** 2 + Y ** 2) / 1.0e-3 ** 2), -20e-3,
                                  n=1536, dx=4e-6)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        m = CM._check_paraxial_readout(env, -20e-3, 20e-3, LAM, dx, dx, (0.0, 0.0), 'error',
                                       'test', window=(32e-6, 32e-6, 40e-6, 0.0))
    assert not m['measurable'] and np.isnan(m['predicted_field_error']), m
    assert m['window_power_frac'] < 1e-2, m
    assert any('NOT MEASURABLE' in str(r.message) for r in rec)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        m = CM._check_paraxial_readout(env, -20e-3, 14e-3, LAM, dx, dx, (0.0, 0.0), 'ignore',
                                       'test', window=(150e-6, 150e-6, 0.0, 0.0))
    assert m is None and not rec
    m = CM._paraxial_readout_measure(env, -20e-3, 14e-3, LAM, dx, dx,
                                     window=(150e-6, 150e-6, 0.0, 0.0))
    assert m['measurable'] and m['window_partial'], m
    assert 0.01 < m['window_power_frac'] < CM._PARAXIAL_WINDOW_POWER_MIN, m
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        CM._check_paraxial_readout(env, -20e-3, 14e-3, LAM, dx, dx, (0.0, 0.0), 'warn', 'test',
                                   window=(150e-6, 150e-6, 0.0, 0.0))
    assert any('lands in the read-out tile' in str(r.message) for r in rec)


def test_a_tilted_carrier_adds_the_cubic_term_in_quadrature():
    """Re-check of 24ea8f8f (R4).  Expanding about a tilt s0 also drops
    ~k z s0 s^3 / 2; without it the prediction was 2.15x low at 25 mrad (4.67x
    at 50 mrad).  Its power-weighted rms is added in quadrature (validated at
    25 and 50 mrad only: 1.12x / 1.37x low).  Review fixture: w 0.8 mm,
    R -20 mm read at its focus, 25 mrad."""
    n, dx, R, z, L = 1536, 4e-6, -20e-3, 20e-3, 0.025
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    rr = np.hypot(X, Y)
    S = np.sign(R) * (np.sqrt(rr ** 2 + R ** 2) - abs(R))
    U = (np.exp(-(rr / 0.8e-3) ** 2) * np.exp(1j * K * S) * np.exp(1j * K * L * X)).astype(complex)
    env = (U * np.exp(-1j * K * rr ** 2 / (2 * R)) * np.exp(-1j * K * L * X)).astype(complex)
    dxo, no = 1e-6, 512
    xc = L * z / np.sqrt(1 - L * L)
    F0 = np.asarray(la.angular_spectrum_propagate_mft(U, z, LAM, dx, dxo, no, centre_out=(xc, 0.0),
                                                      bandlimit=False))
    pd = {}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        Fp = np.asarray(CM.carrier_referenced_focus_readout(
            env, R, z, LAM, dx, dx_out=dxo, N_out=no, tilt=(L, 0.0), _period_out=pd,
            on_focus_containment='ignore', on_replica='ignore'))
    u = (np.arange(no) - no // 2) * dxo + xc
    Fp = Fp * np.exp(1j * K * L * u)[None, :]
    c = np.vdot(Fp, F0) / np.vdot(Fp, Fp)
    meas = float(np.linalg.norm(c * Fp - F0) / np.linalg.norm(F0))
    m = pd['paraxial_readout']
    c3 = 2 * np.pi * m['tilt_cubic_rms_waves']
    assert c3 > 0.0
    assert abs(m['predicted_field_error'] - np.hypot(m['predicted_field_error_untilted'], c3)) < 1e-12, m
    assert meas / m['predicted_field_error_untilted'] > 1.8, (meas, m)   # the old prediction: 2.15x low
    assert 1 / 1.5 < meas / m['predicted_field_error'] < 1.5, (meas, m)


def test_a_hard_amplitude_edge_is_flagged_as_a_lower_bound():
    """Review of 17c3b1e6: the prediction reads directions from the phase and
    misses light diffracted by a pixel-hard amplitude edge (flat aperture:
    predicted 4.6e-2, measured 1.85e-1; on a Gaussian 1.94e-2 vs 1.42e-1).
    Such a field is flagged and the read-out warns that the prediction is a
    LOWER BOUND.  Measured: a cos taper over 1.5 px acts as hard (4.0x low,
    indicator 0.91) and is flagged; over 2 / 3 px it is predicted within
    1.06x (indicator 0.80 / 0.66) and is not; a pixel-hard edge on a sloping
    amplitude (3.9x low) is flagged; a smooth beam is not."""
    n, dx = 1536, 4e-6
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    rr = np.hypot(X, Y)

    def soft(a, e):
        u = np.clip((rr - (a - e / 2)) / e, 0, 1)
        return 0.5 * (1 + np.cos(np.pi * u))
    cases = {'hard flat': (rr <= 1.2e-3) * 1.0,
             'hard on Gaussian': np.exp(-(rr / 1.2e-3) ** 2) * (rr <= 1.0e-3),
             'hard on a sloping amplitude': (1 + 0.4 * X / 1.2e-3) * (rr <= 1.2e-3),
             'hard-acting 1.5 px taper': soft(1.2e-3, 1.5 * dx),
             'soft 2 px': soft(1.2e-3, 2 * dx), 'soft 3 px': soft(1.2e-3, 3 * dx),
             'Gaussian': np.exp(-(rr / 0.6e-3) ** 2)}
    for name, A in cases.items():
        env = A.astype(complex)
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter('always')
            m = CM._check_paraxial_readout(env, -20e-3, 20e-3, LAM, dx, dx, (0.0, 0.0), 'warn',
                                           'test', window=(384e-6, 384e-6, 0.0, 0.0))
        warned = any('LOWER BOUND' in str(r.message) for r in rec)
        hard = name.startswith('hard')
        assert m['hard_edge'] is hard and warned is hard, (name, m['hard_edge_ratio'], warned)
        assert m['measurable'] and np.isfinite(m['predicted_field_error'])   # a warning, not a refusal


def test_an_out_of_range_estimate_routes_exact_and_records_none(wave,
                                                                monkeypatch):
    """The route switch on, and the estimate OUT OF ITS RANGE (``valid``
    False, predicted error NaN).  ``NaN > tol`` is False, so such a leg used
    to stay paraxial on an estimate that verified nothing; it now routes
    exact under reason 'paraxial_phase', and the record carries None for the
    error and ``route_decision_estimate_valid`` False.  The out-of-range
    measurement is a STAND-IN (the real one, marked out of range on its first
    call): this fixture's field is in range, and the subject is the switch's
    reading of the measurement.  The switch itself is tested only here, on
    the stand-in; test_s1_readout_guards.py takes real out-of-range fields
    through the readout's on_paraxial_aberration refusal, not through this
    switch."""
    z, _Fb = wave
    real = CM._paraxial_readout_measure
    calls = []

    def out_of_range(*a, **k):
        m = dict(real(*a, **k))
        if not calls:
            m.update(valid=False, predicted_field_error=float('nan'))
        calls.append(1)
        return m
    monkeypatch.setattr(CM, 'FINAL_LEG_PARAXIAL_PHASE_ROUTE', True)
    monkeypatch.setattr(CM, '_paraxial_readout_measure', out_of_range)
    _Fa, st, _m = _chain(z)
    assert calls, 'the switch never measured'
    assert st['final_leg_route'] == 'exact'
    assert st['final_leg_route_reason'] == 'paraxial_phase'
    assert st['route_decision_predicted_field_error'] is None
    assert st['route_decision_estimate_valid'] is False
