"""Gap-transport FRAME observable + arm C (spec
``docs/audits/SPEC_EXACT_SPHERE_GAP_TRANSPORT_2026_08_05.md`` Stages 0-1).

WHAT THIS PINS, AND WHY IT IS NOT THE SPEC'S OWN FRAMING
--------------------------------------------------------
The spec asks for an "exact sphere-referenced" gap transport (its M1) to
replace the paraxial Sziklas-Siegman step, and asserts in its Sec 4 that "**No
guard covers B**" (B = the paraxial FRAME approximation, as opposed to A = the
Fresnel kernel).  That assertion is **false against the code**:
``_check_gap_paraxial`` already had TWO arms, and arm B trips on the gap NA
with a calibration measured against an independent band-limited ASM
(``_GAP_NA_TOL``, and ``test_niche_c3_gap_paraxial_guard.py``'s inline
Matsushima oracle).  Niche C3 shipped that guard in direct response to the same
roadmap P7 sentence the spec quotes as unfulfilled.

What IS genuinely missing is narrower: arm B's trip variable is the CARRIER's
geometry (``w/|R|``), which is only a PROXY for the quantity the frame's
validity actually rests on -- the ENVELOPE's own residual angular content.  For
a slowly-varying envelope the two track; for an envelope carrying real
non-spherical content (an aberrated intermediate wavefront, or a carrier
mismatched to the beam) the proxy under-reports.  So these tests pin the
DIRECT observable and the arm that trips on it, and deliberately do NOT pin any
claim about M1, which was not implemented (see the audit's "declined" section).

Self-contained; no ``.zmx``, no design-willow dependency.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

import lumenairy as la
from lumenairy.propagators import carrier as C

_WL = 1.31e-6
_K = 2.0 * np.pi / _WL


def _gauss(n, dx, w):
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    return np.exp(-(X ** 2 + Y ** 2) / w ** 2).astype(np.complex128), X, Y


def _singlet(R1, R2, d, glass, ap, name='s'):
    return {'name': name, 'aperture_diameter': ap, 'thicknesses': [d],
            'surfaces': [
                {'radius': R1, 'glass_before': 'air', 'glass_after': glass,
                 'conic': 0.0, 'radius_y': None, 'conic_y': None,
                 'aspheric_coeffs': None, 'aspheric_coeffs_y': None},
                {'radius': R2, 'glass_before': glass, 'glass_after': 'air',
                 'conic': 0.0, 'radius_y': None, 'conic_y': None,
                 'aspheric_coeffs': None, 'aspheric_coeffs_y': None}]}


_RELAY = [
    {'prescription': _singlet(200e-3, -200e-3, 3e-3, 'N-BK7', 8e-3, 'g1'),
     'gap_before': 0.0},
    {'prescription': _singlet(200e-3, -200e-3, 3e-3, 'N-BK7', 8e-3, 'g2'),
     'gap_before': 40e-3},
]

# A LEADING gap, so the leg is genuinely collimated (R = inf) rather than
# carrying the first group's convergence.  Needed because the 40 mm leg in
# ``_RELAY`` sits AFTER a +200 mm singlet, where R ~ -198 mm.
_LEADING_GAP = [
    {'prescription': _singlet(200e-3, -200e-3, 3e-3, 'N-BK7', 8e-3, 'g1'),
     'gap_before': 30e-3},
]

# Grid sized so the beam FITS: half-width N*dx/2 must comfortably exceed w0,
# else the envelope is truncated at the grid edge and the hard edge's spectral
# content is (correctly) read as angular content -- a real effect, but not the
# one these tests are about.  768 * 4 um / 2 = 1.536 mm against w0 = 1.5 mm was
# marginal; 1024 gives 2.048 mm = 1.37x w0.
_N, _DX, _W0 = 1024, 4e-6, 1.5e-3


#: The arm-C input: the Gaussian times exp(i k _A4 r^4).  It was 2e7 (~485 rad
#: at w0, up to ~5 rad of phase per pixel at the rim): ALIASED on this grid --
#: 20.8 % of its power at phase advances >= 0.5 pi rad/px -- and the traced
#: element propagated it as a different field (75 % exit field error;
#: refactor 1b input-sampling guard, which now refuses it; see
#: ``test_the_aliased_arm_c_input_is_refused``).  2e6 is resolved (0.11 % of
#: the power so fast; the traced singlet's exit field is 3.8e-3 from the
#: same input on a 4x finer grid) and still trips arm C by a wide margin
#: (envelope spread 112 mrad, frame drop 4.7 rad against 0.30 rad).
_A4 = 2e6

#: s1-gap-guard.  The arm-C input (envelope spread 112 mrad on a 7 mrad
#: carrier) reads Q_eff 0.161 and envelope-spread fraction 0.682 against
#: F(N_w) 0.303 on the relay's gap; both gap guards refuse it by default.
#: The arm-C tests are about the gap-FRAME guard on exactly that envelope,
#: so they run the two gap guards at 'warn' (their own tests are in
#: test_gap_spread_guard.py).  The Gaussian input passes them and runs at
#: the defaults.
_ARM_C_GAP_WARN = {'on_gap_spread': 'warn', 'on_gap_q_eff': 'warn'}


#: THE RELAY'S 40 mm GAP WRAPS (2026-12-16): the window reaches 1.37 beam
#: radii, and the gap reads 0.14 on the Gaussian input and 1.7 on the arm-C
#: input (window / route guard), so the default chain refuses it
#: (test_the_relay_gap_is_refused_by_the_window_guard_by_default).  The tests
#: below are about the frame diagnostic and arm C, so they pass
#: ``_window_max`` (twice today's reading): the gap runs under
#: on_comoving_window='warn' and its warning and reading are asserted.
_WINDOW_MAX_GAUSS, _WINDOW_MAX_ARM_C = 0.28, 3.4


def _chain(env0, dx, groups=None, _policy=None, _seen=None, _window_max=None,
           **kw):
    from lumenairy._math.field_resample import policy_scope
    if _window_max is not None:
        kw.setdefault('on_comoving_window', 'warn')
    # refactor 1b: the arm-C input (local tilt up to ~0.11 rad) is read by the
    # multi-congruence gate as outside the single-congruence envelope
    # (residual angular spread 0.052 rad > 0.02 rad) and refused by default.
    # These tests are about the GAP-FRAME guard on exactly such an envelope,
    # so that gate is skipped.
    kw.setdefault('on_multi_congruence', 'ignore')
    with warnings.catch_warnings(record=True) as rec, policy_scope(_policy):
        warnings.simplefilter('always')
        res = la.propagate_traced_carrier_chain(
            env0, _RELAY if groups is None else groups, _WL, dx,
            r_in=np.inf, ray_subsample=4, n_workers=1,
            traced_kwargs=dict(parallel_amp=False), final_distance=0.0, **kw)
    if _seen is not None:
        _seen.extend(rec)
    if _window_max is not None:
        reads = [float(str(w.message).split('field error ')[1].split(' ')[0])
                 for w in rec if 'on_comoving_window' in str(w.message)
                 and 'field error ' in str(w.message)]
        assert reads and 1e-3 < max(reads) < _window_max, (reads, _window_max)
    frame = [w for w in rec
             if 'SZIKLAS-SIEGMAN FRAME' in str(w.message)]
    return res, frame


# ===========================================================================
# The observable itself
# ===========================================================================
def test_flat_envelope_spread_is_the_diffractive_floor_not_zero():
    """A real-valued Gaussian envelope has ZERO phase gradient but NON-zero
    angular content -- its own diffractive spectrum, ~lambda/(pi w).  The
    shipped (spectral) estimator must report that floor rather than 0, because
    that content is real and does drive the frame term.  This is the concrete
    difference from a phase-difference estimator, which reads 0 here."""
    n, dx, w = 256, 2e-6, 200e-6
    env, _, _ = _gauss(n, dx, w)
    theta, frac = C._gap_envelope_angular_spread(env, dx, _WL)
    floor = _WL / (np.pi * w)                       # Gaussian far-field angle
    assert theta > 0.0, "a finite Gaussian is not angularly a delta"
    # 99.9 % power radius sits a few x above the 1/e amplitude angle
    assert floor < theta < 12.0 * floor, (theta, floor)
    assert 0.0 <= frac < 0.5


def test_spread_grows_with_injected_non_spherical_content():
    """Monotone response to a deliberately injected quartic residual -- the
    envelope content the carrier does NOT describe."""
    n, dx, w = 256, 2e-6, 200e-6
    env0, X, Y = _gauss(n, dx, w)
    r2 = X ** 2 + Y ** 2
    prev = -1.0
    for a4 in (0.0, 1e8, 4e8, 1.6e9):
        env = (np.abs(env0) * np.exp(1j * _K * a4 * r2 ** 2)).astype(
            np.complex128)
        theta, _ = C._gap_envelope_angular_spread(env, dx, _WL)
        assert theta > prev, (a4, theta, prev)
        prev = theta


def test_spread_flags_its_own_undersampling():
    """The estimator cannot see past the grid Nyquist tilt -- that is a
    property of the SAMPLING, not of the estimator.  It must therefore publish
    a Nyquist fraction that rises into the flag band rather than returning a
    confident small number.  (The audit records the failure mode this avoids:
    a wrapped gradient folds over-Nyquist content back to a small reading.)"""
    n, dx, w = 256, 2e-6, 200e-6
    env0, X, _ = _gauss(n, dx, w)
    nyq = _WL / (2.0 * dx)
    # a tilt at ~0.9x Nyquist is representable but marginal -> must flag
    env = (np.abs(env0) * np.exp(1j * _K * 0.9 * nyq * X)).astype(
        np.complex128)
    _, frac = C._gap_envelope_angular_spread(env, dx, _WL)
    assert frac > C._GAP_ENV_NYQUIST_FRAC, frac


def _full_sort_radius(E, dx, wl):
    """The DEFINITION of the reading: the radius holding 99.9 % of |FFT|^2,
    by one full sort of the spectrum (affordable on small grids only)."""
    P = np.abs(np.fft.fft2(E)) ** 2
    ny, nx = E.shape
    fy, fx = np.fft.fftfreq(ny, d=dx), np.fft.fftfreq(nx, d=dx)
    s = wl * np.sqrt(fx[None, :] ** 2 + fy[:, None] ** 2)
    o = np.argsort(s.ravel(), kind='stable')
    c = np.cumsum(P.ravel()[o]) / P.sum()
    return float(s.ravel()[o[min(int(np.searchsorted(c, 0.999)), o.size - 1)]])


def test_the_spread_reading_does_not_depend_on_the_witness_constant(
        monkeypatch):
    """s1-gap-guard review B2: the spread has no size switch (grids above
    4096 used to fall back to a phase-increment tilt).  The one grid-size
    limit left in the module belongs to the stop-plane wrap witness
    (``_WRAP_WITNESS_SPECTRAL_MAX_N``); lowering it far below these grids
    leaves every spread reading bitwise unchanged."""
    dx, w = 2e-6, 200e-6
    envs = []
    for ny, nx in ((256, 256), (200, 320)):
        x = (np.arange(nx) - nx / 2) * dx
        y = (np.arange(ny) - ny / 2) * dx
        X, Y = np.meshgrid(x, y)
        r2 = (X ** 2 + Y ** 2) / w ** 2
        envs.append((np.exp(-r2) * np.exp(1j * 3.0 * r2 ** 2)).astype(
            np.complex128))
    before = [C._gap_envelope_angular_spread(e, dx, _WL, return_kind=True)
              for e in envs]
    monkeypatch.setattr(C, '_WRAP_WITNESS_SPECTRAL_MAX_N', 64)
    after = [C._gap_envelope_angular_spread(e, dx, _WL, return_kind=True)
             for e in envs]
    assert after == before


def test_one_estimator_at_every_grid_size():
    """s1-gap-guard review B2: there is no size switch any more (grids above
    4096 used to fall back to a phase-increment tilt, an uncalibrated
    quantity).  The banded estimator returns the full-sort definition itself
    -- on square and non-square grids, flat, aberrated and tilted envelopes --
    and always reports the spectral route."""
    rng = np.random.default_rng(3)
    dx, w = 2e-6, 200e-6
    for ny, nx in ((256, 256), (200, 320), (384, 256)):
        x = (np.arange(nx) - nx / 2) * dx
        y = (np.arange(ny) - ny / 2) * dx
        X, Y = np.meshgrid(x, y)
        A = np.exp(-(X ** 2 + Y ** 2) / w ** 2)
        r2 = (X ** 2 + Y ** 2) / w ** 2
        for ph in (0.0 * X, 3.0 * r2 ** 2, 0.4 * _K * (_WL / (2 * dx)) * X,
                   0.3 * rng.standard_normal(X.shape)):
            env = (A * np.exp(1j * ph)).astype(np.complex128)
            theta, frac, spectral = C._gap_envelope_angular_spread(
                env, dx, _WL, return_kind=True)
            assert spectral is True
            assert theta == _full_sort_radius(env, dx, _WL), (ny, nx)
            assert frac == pytest.approx(theta / (_WL / (2 * dx)), rel=1e-12)


def _aberrated(n, dx, w, w40):
    """One beam on an n-point grid at pitch dx, built in row bands."""
    x = (np.arange(n) - n // 2) * dx
    env = np.empty((n, n), dtype=np.complex128)
    for r0 in range(0, n, 512):
        r2 = (x[None, :] ** 2 + x[r0:r0 + 512, None] ** 2) / w ** 2
        env[r0:r0 + 512] = np.exp(-r2) * np.exp(2j * np.pi * w40 * r2 ** 2)
    return env


def test_reading_is_continuous_across_the_old_size_switch():
    """The same beam at the same pitch on N 4096 and N 4160 (either side of
    the removed 4096 switch, where the old fallback read about 4x lower) gives
    the same reading.  TOLERANCE, stated: the reading is a radius on the
    frequency lattice, so two grids may differ by up to one frequency quantum
    of the coarser one, lambda / (N dx).  (Measured: 1e-6 rad apart, the
    quantum is 8e-5 rad; the same beam reads the same at N 8192, 16384 and
    28672 -- validation/refactor/gap_spread_estimator_cost.py.)"""
    dx, w = 4e-6, 2e-3
    for w40 in (1.0, 5.0):
        t1, f1 = C._gap_envelope_angular_spread(_aberrated(4096, dx, w, w40),
                                                dx, _WL)
        t2, f2 = C._gap_envelope_angular_spread(_aberrated(4160, dx, w, w40),
                                                dx, _WL)
        assert abs(t1 - t2) <= _WL / (4096 * dx), (w40, t1, t2)
        assert f1 == pytest.approx(t1 / (_WL / (2 * dx)), rel=1e-12)


# ===========================================================================
# Publication into stages
# ===========================================================================
def test_every_gap_leg_publishes_the_frame_diagnostic():
    """Read-off-without-catching-a-warning, matching the convention arms A/B
    already follow."""
    n, dx, w0 = _N, _DX, _W0
    env0, _, _ = _gauss(n, dx, w0)
    seen = []
    # the relay's beam reaches the grid edge; this test checks the published diagnostic
    res, _ = _chain(env0, dx, _policy='warn', _seen=seen,
                    _window_max=_WINDOW_MAX_GAUSS)
    assert any(issubclass(m.category, RuntimeWarning)
               and 'OUTSIDE THE SAMPLED FIELD' in str(m.message) for m in seen)
    legs = [s for s in res.stages if 'gap_env_theta' in s]
    assert legs, "the 40 mm inter-group leg must publish a frame diagnostic"
    for s in legs:
        for key in ('gap_env_theta', 'gap_env_nyq_frac', 'gap_env_phi_drop',
                    'gap_z_eff', 'gap_env_spectral'):
            assert key in s, key
        assert s['gap_env_theta'] >= 0.0
        assert np.isfinite(s['gap_env_phi_drop'])


def test_healthy_relay_does_not_trip_arm_c():
    """No false alarm on a benign near-collimated relay -- the regime the
    library is validated in.  (Measured margin at the audit date: frame drop
    ~2e-4 rad against the 0.30 rad threshold.)"""
    n, dx, w0 = _N, _DX, _W0
    env0, _, _ = _gauss(n, dx, w0)
    seen = []
    # the relay's beam reaches the grid edge; this test checks arm C stays silent
    res, frame = _chain(env0, dx, _policy='warn', _seen=seen,
                    _window_max=_WINDOW_MAX_GAUSS)
    assert any(issubclass(m.category, RuntimeWarning)
               and 'OUTSIDE THE SAMPLED FIELD' in str(m.message) for m in seen)
    assert not frame, [str(w.message)[:200] for w in frame]
    legs = [s for s in res.stages if 'gap_env_theta' in s]
    assert all(s['gap_env_phi_drop'] < 0.30 for s in legs), \
        [s['gap_env_phi_drop'] for s in legs]


# ===========================================================================
# The point of the whole exercise: the arm-B blind spot
# ===========================================================================
def test_arm_c_catches_what_the_carrier_na_proxy_misses():
    """THE load-bearing test.  A carrier-mismatched envelope (strong injected
    quartic, ``r_in=inf`` so the carrier does not describe it) leaves the
    CARRIER NA -- arm B's trip variable -- small, while the ENVELOPE's own
    angular content is large.  Arm B stays silent; arm C must fire.  This is
    what makes the direct observable worth having rather than a duplicate of
    arm B."""
    n, dx, w0 = _N, _DX, _W0
    env0, X, Y = _gauss(n, dx, w0)
    r2 = X ** 2 + Y ** 2
    env = (np.abs(env0) * np.exp(1j * _K * _A4 * r2 ** 2)).astype(
        np.complex128)
    seen = []
    # the relay's beam reaches the grid edge; this test checks which arm fires
    res, frame = _chain(env, dx, _policy='warn', _seen=seen,
                    _window_max=_WINDOW_MAX_ARM_C, **_ARM_C_GAP_WARN)
    assert any(issubclass(m.category, RuntimeWarning)
               and 'OUTSIDE THE SAMPLED FIELD' in str(m.message) for m in seen)
    legs = [s for s in res.stages if 'gap_env_theta' in s]
    assert legs
    s = legs[0]
    # arm B's proxy is small ...
    assert s['gap_na'] < C._GAP_NA_TOL, s['gap_na']
    # ... while the measured envelope content is large, and arm C fired.
    assert s['gap_env_theta'] > 10.0 * 1e-3, s['gap_env_theta']
    assert s['gap_env_phi_drop'] > 0.30, s['gap_env_phi_drop']
    assert frame, "arm C must fire where arm B's carrier-NA proxy cannot"


# ===========================================================================
# Knob separation + collimated coverage (two defects found in review)
# ===========================================================================
def test_arm_c_has_its_own_knob_and_does_not_silence_arms_a_b():
    """Arm C is uncalibrated by construction (its threshold is carried across
    from ``gap_sag_tol`` by dimensional analogy), so silencing it must NOT also
    silence the two ASM-calibrated carrier-geometry arms.  Pinning the knob
    separation directly: ``on_gap_frame='ignore'`` suppresses arm C while
    ``on_gap_paraxial`` is untouched."""
    n, dx, w0 = _N, _DX, _W0
    env0, X, Y = _gauss(n, dx, w0)
    r2 = X ** 2 + Y ** 2
    env = (np.abs(env0) * np.exp(1j * _K * _A4 * r2 ** 2)).astype(
        np.complex128)
    seen = []
    # the relay's beam reaches the grid edge; this test checks knob separation
    _, frame_on = _chain(env, dx, _policy='warn', _seen=seen,
                    _window_max=_WINDOW_MAX_ARM_C, **_ARM_C_GAP_WARN)
    assert any(issubclass(m.category, RuntimeWarning)
               and 'OUTSIDE THE SAMPLED FIELD' in str(m.message) for m in seen)
    assert frame_on, "precondition: arm C fires by default here"
    res_off, frame_off = _chain(env, dx, on_gap_frame='ignore',
                                _policy='warn', _window_max=_WINDOW_MAX_ARM_C,
                                **_ARM_C_GAP_WARN)
    assert not frame_off, "on_gap_frame='ignore' must silence arm C"
    # ... and the diagnostic is still published, so silencing != going blind
    legs = [s for s in res_off.stages if 'gap_env_theta' in s]
    assert legs and legs[0]['gap_env_theta'] > 0.0


def test_collimated_leg_is_covered_by_arm_c():
    """A COLLIMATED inter-group leg (R = inf) took no arm at all before this
    work: the whole guard was gated on ``isfinite(R)``.  That is exactly
    backwards for the frame arm -- with no co-moving reduction ``z_eff = z``,
    its LARGEST value, so the frame term is maximal there, and roadmap P8
    names "a fast final group after a collimated space" as the most common
    relay architecture.  ``r_in=inf`` + the 40 mm leg is that geometry."""
    n, dx, w0 = _N, _DX, _W0
    env0, _, _ = _gauss(n, dx, w0)
    res, _ = _chain(env0, dx, groups=_LEADING_GAP)
    legs = [s for s in res.stages if 'gap_env_theta' in s]
    assert legs, "a collimated leg must still publish the frame diagnostic"
    s = legs[0]
    # collimated => no reduction => z_eff is the full geometric gap
    assert s['gap_z_eff'] == pytest.approx(30e-3, rel=1e-9), s['gap_z_eff']
    # arms A/B self-silence on a collimated leg; the diagnostic still runs
    assert s['gap_na'] == 0.0
    assert s['gap_phi_drop'] == 0.0


def test_gap_env_phi_tol_zero_disables_the_trip_but_keeps_the_number():
    """``0`` is the documented escape hatch: report, do not trip."""
    n, dx, w0 = _N, _DX, _W0
    env0, X, Y = _gauss(n, dx, w0)
    r2 = X ** 2 + Y ** 2
    env = (np.abs(env0) * np.exp(1j * _K * _A4 * r2 ** 2)).astype(
        np.complex128)
    seen = []
    # the relay's beam reaches the grid edge; this test checks the escape hatch
    res, frame = _chain(env, dx, gap_env_phi_tol=0.0, _policy='warn',
                        _seen=seen, _window_max=_WINDOW_MAX_ARM_C,
                        **_ARM_C_GAP_WARN)
    assert any(issubclass(m.category, RuntimeWarning)
               and 'OUTSIDE THE SAMPLED FIELD' in str(m.message) for m in seen)
    assert not frame
    legs = [s for s in res.stages if 'gap_env_theta' in s]
    assert legs and legs[0]['gap_env_phi_drop'] > 0.0


def test_the_aliased_arm_c_input_is_refused():
    """The arm-C input as it was (quartic 2e7, aliased on this grid) is refused
    at the chain's first group front by the input-sampling guard (refactor
    1b), before any frame diagnostic is computed from it."""
    n, dx, w0 = _N, _DX, _W0
    env0, X, Y = _gauss(n, dx, w0)
    r2 = X ** 2 + Y ** 2
    env = (np.abs(env0) * np.exp(1j * _K * 2e7 * r2 ** 2)).astype(
        np.complex128)
    with pytest.raises(ValueError, match='on_input_sampling') as ei:
        _chain(env, dx)
    assert 'groups[0] (g1) front vertex is not resolved' in str(ei.value)


def test_the_relay_gap_is_refused_by_the_window_guard_by_default():
    """The relay's 40 mm gap on the Gaussian input (reading 0.14, window
    reaching 1.37 beam radii) is refused at defaults, naming
    on_comoving_window."""
    env0, _, _ = _gauss(_N, _DX, _W0)
    with pytest.raises(RuntimeError, match='on_comoving_window'):
        _chain(env0, _DX, _policy='warn')


def test_the_arm_c_relay_gap_is_refused_by_the_window_guard_by_default():
    """The relay's 40 mm gap on the arm-C input (reading 1.7) is refused by
    the window guard at its default.  The gap guards run at 'warn' as in the
    arm-C tests above (at their own defaults they refuse this envelope too;
    their tests are in test_gap_spread_guard.py)."""
    env0, X, Y = _gauss(_N, _DX, _W0)
    r2 = X ** 2 + Y ** 2
    env = (np.abs(env0) * np.exp(1j * _K * _A4 * r2 ** 2)).astype(
        np.complex128)
    with pytest.raises(RuntimeError, match='on_comoving_window'):
        _chain(env, _DX, _policy='warn', **_ARM_C_GAP_WARN)


def test_invalid_knobs_are_refused():
    n, dx, w0 = 128, _DX, 100e-6
    env0, _, _ = _gauss(n, dx, w0)
    with pytest.raises(ValueError):
        la.propagate_traced_carrier_chain(
            env0, _RELAY, _WL, dx, r_in=np.inf, on_gap_frame='shout')
    with pytest.raises(ValueError):
        la.propagate_traced_carrier_chain(
            env0, _RELAY, _WL, dx, r_in=np.inf, gap_env_phi_tol=-1.0)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
