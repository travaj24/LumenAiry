"""Known propagation defects as STRICT expected failures (refactor stage 1, step 3).

Each test states the CORRECT behaviour and is marked ``xfail(strict=True)`` with
the defect id and its reproducer.  It fails today; the day the defect is fixed it
XPASSes, which the strict mark turns into a hard failure, so the fix must also
remove the mark (and the test becomes a permanent invariant).  Ids: D1-D10 =
``reports/PROPAGATION_METHOD_AUDIT.md`` (method-matrix audit, campaign
larch); "conv-N" = ``reports/PROPAGATION_CONVENTIONS_AUDIT.md``
finding N; "debug-7.x" = ``reports/FASTPATH_DEBUG_REPORT.md`` section 7.x.
Reproducers live on branch ``audit/propagation-method-matrix``,
``validation/method_matrix/`` (written ``MM/`` below).

Every accuracy assertion is a profile assertion against the exact-ray reference
(``tests/support/propagation_invariants.py``); power never stands alone.  Tests
whose fixture needs N >= 1024, a Monte-Carlo-like slow method or the design-larch
prescription (local only, skipped when absent) carry the slow marker.
"""
from __future__ import annotations

import functools
import os
import warnings

import numpy as np
import pytest

import lumenairy as la
from lumenairy._math.field_resample import policy_scope
from tests.support import propagation_invariants as PI
from tests.support.syspath_guard import design_data_path, import_tree_module, tree_path

LAM = PI.LAM
TC = la.TiltedCarrier
NW = 2   # Newton pool size: the test boxes are shared; results do not depend on it
SLOW = pytest.mark.slow
CASES = PI.make_cases()
MM = 'branch audit/propagation-method-matrix, validation/method_matrix/'


_DID_NOT_RAISE = pytest.fail.Exception      # what pytest.raises raises when nothing raised
# The complex resampler's refusal / warning at the traced element's reads: site and cause.
_TRACED_INTERP = (r'^apply_real_lens_traced: the complex residual is under-resolved'
                  r'(?s:.*)Most of it is lost by the INTERPOLATOR')


def known(defect, repro, why, raises=AssertionError, where=MM):
    """Strict expected failure that must fail FOR THE STATED REASON: an
    assertion (or a missing refusal) -- any other exception (a broken call, a
    renamed keyword) is a real failure, not an expected one.  ``where``: the
    reproducer's location (default the method-matrix branch)."""
    return pytest.mark.xfail(strict=True, raises=raises,
                             reason=f'{defect}: {why} (reproducer: {where}{repro})')


class FixtureCheckError(RuntimeError):
    """A strict expected failure's own fixture check failed: deliberately NOT
    an AssertionError, so the xfail mark (raises=AssertionError) cannot absorb
    it -- a fixture that no longer reads as stated is a real failure."""


def _run_warned(call, required, allowed=()):
    """Run an element call recording every warning.  Every text in ``required``
    must be warned and no RuntimeWarning outside ``required + allowed`` may
    be; returns (result, resolved record).  Raises FixtureCheckError."""
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        out = call()
    msgs = [str(w.message) for w in rec if issubclass(w.category, RuntimeWarning)]
    texts = tuple(required) + tuple(allowed)
    if not (all(any(t in m for m in msgs) for t in required)
            and all(any(t in m for t in texts) for m in msgs)):
        raise FixtureCheckError(f'warnings {[m[:100] for m in msgs]}; '
                                f'required {required}, allowed {allowed}')
    return out, (la.last_numerics_fingerprint() or {}).get('resolved', {})


def _within(rec, **bounds):
    """Each recorded reading inside its (low, high); 'T' is the largest stop
    reading.  Raises FixtureCheckError."""
    for key, (lo, hi) in bounds.items():
        v = (max(c['T'] for c in rec['fga_clip_readings']) if key == 'T'
             else rec[key])
        if not lo <= v <= hi:
            raise FixtureCheckError(f'{key} {v} outside [{lo}, {hi}]')


@functools.lru_cache(maxsize=32)
def _ref(case, N, L):
    return PI.oracle(CASES[case], N, L)


def _score(case, N, L, out, E):
    O, rays = _ref(case, N, L)
    return PI.score(np.asarray(out), E, CASES[case]['span'] / N, O, rays, CASES[case]['w'],
                    plate='plate' in case)


def _beam(case, N, L=0.0, **kw):
    cs = CASES[case]
    dx = cs['span'] / N
    return cs, dx, PI.gauss(N, dx, cs['w'], L=L, **kw)


def _assert_profile(s, I=1e-3, wing=3.0, ee1=1e-3, P=1e-3, label=''):
    de = s['EE1'] - s['EE1_ref']
    bad = []
    if abs(s['P'] - 1) > P:
        bad.append(f"power {s['P']:.6f}")
    if s['I_err'] > I:
        bad.append(f"focal intensity-profile relL2 {s['I_err']:.2e}")
    wv = PI.wing_verdict(s, wing)               # the one wing convention
    if wv:
        bad.append(wv)
    if abs(de) > ee1:
        bad.append(f"EE(1 spot radius) {s['EE1']:.4f} vs {s['EE1_ref']:.4f}")
    assert not bad, label + ': ' + '; '.join(bad)


_CHAIN_KW = dict(preserve_input_phase='remap', amplitude_model='ray_density',
                 remap_sampling='full')


# ---------------------------------------------------------------------------
# D1: traced element truncates its output at ~2 w with a carrier at rs > 1
# ---------------------------------------------------------------------------
def test_D1_traced_carrier_does_not_truncate_the_beam():
    """FIXED (audit D1: output support = traced landing hull, ring filled by
    the element's Newton; debug branch, merged into the integration branch).
    Before: P 0.999909, focal intensity-profile relL2 8.85e-3, wing -64.1 dB
    vs reference -76.8 dB, 21339 dark pixels.  After: P 0.999999, relL2
    1.70e-4, wing within bound, 10 dark pixels.  Strict mark removed."""
    cs, dx, E = _beam('fs', 320, 0.01)
    out = la.apply_real_lens_traced(E, prescription=cs['presc'], wavelength=LAM, dx=dx, n_workers=NW,
                                    carrier=TC(np.inf, 0.01, 0.0), ray_subsample=4,
                                    fit_radius_beam_factor=2.0, **_CHAIN_KW)
    O, _ = _ref('fs', 320, 0.01)
    assert PI.dark_pixels(out, O) < 1000
    _assert_profile(_score('fs', 320, 0.01, out, E), I=1e-3, wing=3.0, label='D1')


def test_D1_absent_at_ray_subsample_1():
    """The production chain's element setting (ray_subsample 1, fit_radius_beam_
    factor 2, the beam's own carrier, remap): NO truncation -- a regression
    guard for the configuration that is right today."""
    cs, dx, E = _beam('fs', 320, 0.01)
    out = la.apply_real_lens_traced(E, prescription=cs['presc'], wavelength=LAM, dx=dx, n_workers=NW,
                                    carrier=TC(np.inf, 0.01, 0.0), ray_subsample=1,
                                    fit_radius_beam_factor=2.0, **_CHAIN_KW)
    O, _ = _ref('fs', 320, 0.01)
    assert PI.dark_pixels(out, O) < 200
    _assert_profile(_score('fs', 320, 0.01, out, E), I=5e-4, wing=1.0, ee1=3e-4, P=1e-5,
                    label='rs=1')


# ---------------------------------------------------------------------------
# D2: Newton on the order-6 polynomial forward fit (inverse map off / rs 1)
# ---------------------------------------------------------------------------
@SLOW
def test_D2_traced_ray_subsample_1_default_fit():
    """FIXED by refactor 1b (on_poly_fit_residual='auto': at ray_subsample=1
    the forward fit is consumed, it misses by 0.0279 waves rms where the beam
    is, so the call rebuilds with the spline).  Before (the polynomial, now
    on_poly_fit_residual='ignore'): exit-field error 0.133.  After: 9.1e-4.
    Strict mark removed."""
    cs, dx, E = _beam('s8', 1024)
    out = la.apply_real_lens_traced(E, prescription=cs['presc'], wavelength=LAM, dx=dx, n_workers=NW,
                                    ray_subsample=1)
    O, _ = _ref('s8', 1024, 0.0)
    assert PI.field_err(out, O)[0] < 1e-2


@SLOW
@known('D9 (inversion fit)', 'repro_defects.py fit_inv',
       "inversion_method='fit' fits the inverse map over the same unrestricted domain: "
       'exit-field error 0.10, focus -24..-30 um on an f/8 singlet')
def test_D9_traced_inversion_fit():
    cs, dx, E = _beam('s8', 1024)
    out = la.apply_real_lens_traced(E, prescription=cs['presc'], wavelength=LAM, dx=dx, n_workers=NW,
                                    ray_subsample=4, inversion_method='fit')
    O, _ = _ref('s8', 1024, 0.0)
    assert PI.field_err(out, O)[0] < 1e-2


# ---------------------------------------------------------------------------
# D3: the bug-3 class in remap 'lattice' and in the displaced remap
# ---------------------------------------------------------------------------
def test_D3_traced_remap_lattice_tilted_residual():
    """FIXED for the traced paths (audit D3: lattice residual sampled at
    wave-grid resolution with the shared fixed-order complex resampler).
    Before: P 0.997613, relL2 0.877, EE1 0.1069 vs 0.8546, wing -27.1 dB vs
    -82.8 dB.  After: P 0.999999, relL2 2.19e-4, EE1 0.8545 vs 0.8546, wing
    within bound.  Strict mark removed; the displaced-remap half (next test)
    stays a strict expected failure (stage 2)."""
    cs, dx, E = _beam('fplate', 256, 0.015)
    out = la.apply_real_lens_traced(E, prescription=cs['presc'], wavelength=LAM, dx=dx, n_workers=NW,
                                    carrier=TC(np.inf, 0.0, 0.0), ray_subsample=4,
                                    preserve_input_phase='remap', amplitude_model='ray_density',
                                    remap_sampling='lattice')
    _assert_profile(_score('fplate', 256, 0.015, out, E), I=5e-3, label='D3 lattice')


@known('D3', 'mm_run.py (fsw, disp_remap)',
       "surface_model='displaced', displaced_mode='remap' transports the residual by a "
       'bilinear resample: P 0.80, EE1 0.68 vs 0.85 at 30 mrad, pitch dependent, no warning')
def test_D3_displaced_remap_tilted_beam():
    cs, dx, E = _beam('fsw', 320, 0.03)
    out = la.apply_real_lens(E, prescription=cs['presc'], wavelength=LAM, dx=dx,
                             surface_model='displaced', displaced_mode='remap')
    _assert_profile(_score('fsw', 320, 0.03, out, E), I=5e-3, label='D3 displaced remap')


# ---------------------------------------------------------------------------
# D4: the remap transport on an on-axis carrier at large residual tilt
# ---------------------------------------------------------------------------
@known('D4', 'probe_answers_d1_d4.py ii',
       'a beam 30 mrad off an on-axis carrier, residual sampled at 4.3 px per fringe: '
       'with the fixed-order quintic transport P 0.99835, relL2 2.2e-3 (element) / 2.6e-3 '
       '(chain), wings +4.5 dB over the reference (bound 3 dB); before it P 0.980, relL2 '
       '2.1e-2, wings +19 dB; converges with pitch -- a samples-per-fringe refusal case')
@pytest.mark.parametrize('entry', ['element', 'chain'])
def test_D4_remap_residual_tilt_on_axis_carrier(entry):
    cs, dx, E = _beam('ss', 256, 0.03)

    def run(on_resample=None):
        if entry == 'element':
            return la.apply_real_lens_traced(E, prescription=cs['presc'], wavelength=LAM, dx=dx,
                                             n_workers=NW, carrier=TC(np.inf, 0.0, 0.0),
                                             ray_subsample=4, on_resample=on_resample,
                                             **_CHAIN_KW)
        # on_multi_congruence='warn' (refactor 1b chain-entry gate): the 30 mrad
        # residual on the on-axis carrier reads 0.030 rad > the 0.02 rad envelope
        # and is refused by default; the subject here is the D4 transport.
        with policy_scope(on_resample):
            return np.asarray(la.propagate_traced_carrier_chain(
                E, [cs['presc']], LAM, dx, on_multi_congruence='warn').field)
    with pytest.raises(ValueError, match=_TRACED_INTERP):
        run()
    # the D4 read (4.3 px per fringe) is the one the resampler refuses; under 'warn' the defect shows
    with pytest.warns(RuntimeWarning, match=_TRACED_INTERP):
        out = run('warn')
    _assert_profile(_score('ss', 256, 0.03, out, E), I=5e-3, P=2e-3, label='D4 ' + entry)


# ---------------------------------------------------------------------------
# D5, D6
# ---------------------------------------------------------------------------
def test_D5_tilt_aware_rays_at_30_mrad():
    """FIXED by s1-opl-upsample (ordinary regression test from then on, name
    kept).  It was the strict expected failure 'D5: tilt_aware_rays=True:
    focal profile error 0.097 at 30 mrad (0.35 at 50 mrad), not a sampling
    effect'.  It WAS a sampling effect: the per-pixel tilt-aware launch is
    excluded from the carrier (R7) route, so its coarse ray-lattice OPL was
    upsampled bilinearly -- the lattice-periodic phase ripple.  On this
    fixture (ray_subsample 8) before / after the one cubic upsample
    (reference-subtracted, nearest-residual NaN fill): focal intensity
    relL2 6.28e-3 -> 3.50e-4, EE1 0.8466 -> 0.8518 (reference 0.8518), exit
    field 0.0785 -> 0.0021; at 50 mrad 7.77e-3 -> 2.80e-3, EE1 0.7970 ->
    0.8025 (0.8024), field 0.0807 -> 0.0122.  Strict mark removed."""
    cs, dx, E = _beam('fsw', 320, 0.03)
    out = la.apply_real_lens_traced(E, prescription=cs['presc'], wavelength=LAM, dx=dx, n_workers=NW,
                                    tilt_aware_rays=True)
    _assert_profile(_score('fsw', 320, 0.03, out, E), I=5e-3, label='D5')


@known('D6', 'probe_tilt_ladder.py fs (tr_mb)',
       'apply_real_lens_traced_multibranch with input_carrier=None ignores the input '
       'direction: P 0.89, profile error 0.11 at 10 mrad; no warning')
def test_D6_multibranch_tilted_input():
    cs, dx, E = _beam('fs', 320, 0.01)
    out = la.apply_real_lens_traced_multibranch(E, prescription=cs['presc'], wavelength=LAM,
                                                dx=dx)
    _assert_profile(_score('fs', 320, 0.01, out, E), I=5e-3, label='D6')


# ---------------------------------------------------------------------------
# D7: the system walker's 'real_lens' element drops keys
# ---------------------------------------------------------------------------
def test_D7_system_real_lens_forwards_or_refuses_surface_model():
    """FIXED by refactor 1b (the system walker's 'real_lens' element forwards
    every apply_real_lens keyword and refuses unknown keys).  Before:
    surface_model dropped, the thin model ran (1.6e-3 from tangent_facet on
    this fixture).  After: rel L2 0.0 against apply_real_lens(surface_model=
    'tangent_facet').  Strict mark removed."""
    cs, dx, E = _beam('ss', 256, 0.01)
    try:
        a, _ = la.propagate_through_system(
            E, [dict(type='real_lens', prescription=cs['presc'],
                     surface_model='tangent_facet')], LAM, dx)
    except (TypeError, ValueError):
        return                       # refusing the key is acceptable
    b = la.apply_real_lens(E, prescription=cs['presc'], wavelength=LAM, dx=dx,
                           surface_model='tangent_facet')
    assert PI.rel_l2(a, b) < 1e-12


@known('D7-tf', 'mm_run.py (sys_real_tf, case fpair, 10 mrad, N 320)',
       "tangent_facet points a TILTED beam without a carrier worse than the thin "
       "model: two f~30 mm singlets 5 mm apart, w 0.47 mm, 10 mrad, N 320, through "
       "the system walker -- pointing error 1.5e-6 rad (tangent_facet) vs 5.1e-7 "
       "(thin), focal intensity-profile relL2 2.9e-3 vs 1.2e-3, while the exit "
       "field error is better (0.0097 vs 0.0128).  Before refactor 1b the walker "
       "silently ran 'thin' when 'tangent_facet' was requested, so this showed up "
       "as a change of result in the method matrix")
def test_tangent_facet_points_a_tilted_beam_without_carrier_like_thin():
    """The right answer is the exact-ray reference's pointing; the thin model
    on the same input is the bar (it meets it to 5.1e-7 rad).  Premise: the
    thin-model reading and the fact that tangent_facet's exit FIELD error is
    the better one are checked first with pytest.fail, so the expected failure
    can only be the pointing / focal-profile comparison."""
    cs, dx, E = _beam('fpair', 320, 0.01)

    def run(model):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            out, _ = la.propagate_through_system(
                E, [dict(type='real_lens', prescription=cs['presc'],
                         surface_model=model)], LAM, dx)
        return _score('fpair', 320, 0.01, out, E)
    thin = run('thin')
    tf = run('tangent_facet')
    if not (abs(thin['dpoint'] - 5.077e-7) < 0.05e-7
            and abs(thin['I_err'] - 1.167e-3) < 0.01e-3):
        pytest.fail(f"premise: the thin-model reading moved "
                    f"(dpoint {thin['dpoint']:.4e}, I_err {thin['I_err']:.4e})")
    if not tf['err'] < thin['err']:
        pytest.fail(f"premise: tangent_facet's exit field error "
                    f"{tf['err']:.4g} is no longer the better one "
                    f"(thin {thin['err']:.4g})")
    assert tf['dpoint'] <= thin['dpoint'] and tf['I_err'] <= thin['I_err'], (
        f"pointing {tf['dpoint']:.3e} vs {thin['dpoint']:.3e} rad, focal "
        f"I relL2 {tf['I_err']:.3e} vs {thin['I_err']:.3e}")


# ---------------------------------------------------------------------------
# D8, D10: phase-space / beamlet family
# ---------------------------------------------------------------------------
def test_D8_maslov_stationary_phase_tilted():
    """D8, FIXED (stage 2): apply_real_lens_maslov(integration_method=
    'stationary_phase') with a tilted input lost power -- P 0.915, profile
    error 0.085 at 15 mrad (rescaling off) -- because the element read its
    input BILINEARLY at the ray entrance points.  The read now goes through
    the shared resampler (order 5): P 1.0000201 (the on-axis excess of D11,
    on a tilted input), focal intensity-profile relL2 1.3e-4.  Kept as a
    regression test with its original bounds."""
    cs, dx, E = _beam('ss', 256, 0.015)
    out = la.apply_real_lens_maslov(E, prescription=cs['presc'], wavelength=LAM, dx=dx,
                                    integration_method='stationary_phase',
                                    normalize_output='none')
    _assert_profile(_score('ss', 256, 0.015, out, E), I=5e-3, label='D8')


@known('D11', 'measure_maslov_sp_power.py',
       "apply_real_lens_maslov(integration_method='stationary_phase') on axis returns "
       'MORE power than it was given: P 1.0000167 at N 256 and 1.0000167 at N 512 '
       '(rescaling off, bound 1 + 1e-6; P 1.0000201 with a 15 mrad tilt, the D8 '
       'fixture); with the input read replaced by the analytic '
       'beam P is the same to 7e-12, so the excess is the integrator\'s own',
       where='validation/probe_field_resampler/')
def test_D11_maslov_stationary_phase_energy_bound_on_axis():
    cs, dx, E = _beam('ss', 256)
    out = la.apply_real_lens_maslov(E, prescription=cs['presc'], wavelength=LAM, dx=dx,
                                    integration_method='stationary_phase',
                                    normalize_output='none')
    s = _score('ss', 256, 0.0, out, E)
    assert s['P'] <= 1.0 + 1e-6, s['P']


def test_D10_fga_energy_bound_tilted():
    """D10 (FGA), FIXED: apply_real_lens_fga
    with a tilted input on a coarse but Nyquist-sampled grid returned MORE
    power than it was given (P 1.46 at 15 mrad), because its uniform momentum
    sum of spacing 0.008 put the reconstruction's periodic replicas (period
    wavelength / dp) a few beamlet widths away.  The spacing is now also
    bounded by wavelength / (6.8 w0) (replica level 1e-5).  Kept as a
    regression test with its original bounds (energy bound and focal
    intensity profile)."""
    cs, dx, E = _beam('ss', 256, 0.015)
    # The subject is the energy bound; this fixture reads D 1.20e-4 (bar
    # 2.2e-4), pinned to its measured band to keep it the same call.  The
    # same fixture at 1 um is the tilted-and-bent limitation's own example
    # (test_fga_tilted_beam_the_lens_bends_is_off_by_its_measured_error).
    out, rec = _run_warned(lambda: la.apply_real_lens_fga(
        E, prescription=cs['presc'], wavelength=LAM, dx=dx, normalize_output='none',
        on_power_gain='ignore'), required=())
    _within(rec, fga_bend_D=(1.1e-4, 1.3e-4))
    s = _score('ss', 256, 0.015, out, E)
    assert s['P'] <= 1.0 + 1e-6, s['P']
    _assert_profile(s, I=5e-3, label='D10 fga')



def test_fga_tilted_beam_the_lens_bends_is_off_by_its_measured_error():
    """Known limit, pinned at its measured value: the f/32 singlet (2.5 mm
    aperture), a w 0.47 mm beam tilted 15 mrad, 1 um, 256 x 10.2 um, read at
    the exit plane, is 3.21e-3 relative L2 off the split-step element
    (zero-padded 4x), silently, with the deflection reading at 1.20e-4 (bar
    2.2e-4) -- the same reading as the centred beam, which is 2.21e-3 off.
    The element carries the slope-to-direction factor as an isotropic
    scalar; the terms it drops grow with the square of the absolute ray
    slope while the rays are bent, which the reading does not count."""
    pytest.importorskip('numba')
    from lumenairy.propagators import fga as _F
    lam, N = 1e-6, 256
    nb = float(la.get_glass_index('N-BK7', lam))
    R = 2.0 * (nb - 1.0) * 30e-3
    presc = la.make_singlet(R, -R, 2e-3, 'N-BK7', aperture=2.5e-3)
    dx = 2.6e-3 / N
    x = (np.arange(N) - N // 2) * dx
    E = (np.exp(-(x[None, :] ** 2 + x[:, None] ** 2) / (30e-3 / 64) ** 2)
         * np.exp(1j * 2 * np.pi / lam * 0.015 * x[None, :])).astype(complex)
    pad = 3 * N // 2
    ref = np.asarray(la.apply_real_lens(np.pad(E, pad), prescription=presc,
                                        wavelength=lam, dx=dx))[pad:pad + N, pad:pad + N]
    out, rec = _run_warned(lambda: la.apply_real_lens_fga(
        E, prescription=presc, wavelength=lam, dx=dx), required=())
    # D measured 1.20e-4 (bar 2.2e-4); the other readings far under theirs
    _within(rec, fga_bend_D=(1.1e-4, 1.3e-4),
            T=(0.0, _F._FGA_CLIP_BAR / 5), fga_grid_edge_amplitude=(0.0, _F._FGA_GRID_EDGE_BAR / 5),
            power_ratio_unscaled=(0.995, 1.005))
    out = np.asarray(out)
    err = float(np.linalg.norm(out - ref) / np.linalg.norm(ref))
    assert 2.9e-3 < err < 3.5e-3, err


def test_fga_output_beam_leaving_its_grid_is_off_by_its_measured_error():
    """Known limit, pinned at its measured value: a w 150 um beam through the
    R +-20 mm singlet (2.5 mm stop), 1 um, 128 x 8 um, read 60 mm past it
    with the centre spacing stated at 6 px, is 3.76e-3 relative L2 off the
    split-step element plus the exact angular spectrum on a grid zero-padded
    8x (which contains the beam), with 28 % of the beamlet power landing off
    the output grid -- warned, not refused.  The frame-focus phase reads
    0.90 pi (refused at pi), so it is bounded to keep this the same call."""
    pytest.importorskip('numba')
    from lumenairy.propagators import fga as _F
    lam, N, dx, z = 1e-6, 128, 8e-6, 60e-3
    x = (np.arange(N) - N / 2) * dx
    X, Y = np.meshgrid(x, x)
    E = np.exp(-(X ** 2 + Y ** 2) / (150e-6) ** 2).astype(complex)
    p = la.make_singlet(R1=0.02, R2=-0.02, d=2e-3, glass='N-BK7', aperture=2.5e-3)
    o = 7 * N // 2
    P = np.zeros((8 * N, 8 * N), complex)
    P[o:o + N, o:o + N] = E
    a = np.asarray(la.apply_real_lens(P, prescription=p, wavelength=lam, dx=dx))
    ref = np.asarray(la.angular_spectrum_propagate(a, z, lam, dx))[o:o + N, o:o + N]
    out, rec = _run_warned(lambda: la.apply_real_lens_fga(
        E, prescription=p, wavelength=lam, dx=dx, output_plane_distance=z, dq_step=6),
        required=('lands off the output grid',))
    _within(rec, fga_power_off_grid_frac=(0.25, 0.31), fga_bend_D=(0.0, _F._FGA_BEND_BAR / 5),
            fga_frame_focus_phase=(0.85, 0.95), power_ratio_unscaled=(0.99, 1.01))
    out = np.asarray(out)
    err = float(np.linalg.norm(out - ref) / np.linalg.norm(ref))
    assert 3.4e-3 < err < 4.2e-3, err

def test_D10_maslov_collimated_input():
    """Was a strict expected failure: with collimated_input=True the pupil
    chart was the lens term alone, a point (rank-deficient canonical fit, raw
    power 0.083, profile error 0.996).  The chart is now the lens NA plus four
    Fresnel widths of the element's kernel: measured power 1.0004 and focal
    intensity-profile error 2.8e-4 (bars 1e-3 and 5e-3); kept as a
    regression test."""
    cs, dx, E = _beam('ss', 256)
    out = la.apply_real_lens_maslov(E, prescription=cs['presc'], wavelength=LAM, dx=dx,
                                    collimated_input=True, normalize_output='none')
    _assert_profile(_score('ss', 256, 0.0, out, E), I=5e-3, label='D10 maslov collimated')


_REVIEW_S1MN = ('reproducer: larch reports/review_s1_maslov_norm/'
                'probe_defects.py')


def test_maslov_applies_the_clear_aperture():
    """The power the element transmits is the power the stopped reference
    transmits (the scalar Maslov element models no Fresnel loss).

    FIXED (review of s1-maslov-norm round 3, B3): Maslov now masks its input
    with the element's entrance clear aperture.  It was a strict expected
    failure ("Maslov has no stop", review round 2 finding 1): BEFORE P 0.9987
    against the traced element's 0.4636; AFTER P 0.4643 (|dP| 7e-4, inside
    the 5e-3 reference spread).  The focal profile matches too: intensity
    relative L2 1.97e-2 against a reference spread of 3.30e-2
    (test_maslov_aperture_spill.py).

    TARGET AND TOLERANCE, set on principle (review round 2, ruling C1): the
    target of an expected failure is an independent REFERENCE, and its
    tolerance is the spread between independent references -- this is not a
    bound moved to make a test pass.  The reference is the traced element
    (applies the clear aperture).  The independent references measured on this
    fixture: traced element 0.4636, the in-aperture integral of the input
    0.4668 (a pixelised hard edge), Maslov on the input masked by the aperture
    0.4633: spread 3.5e-3, so the tolerance is 5e-3.  (The round-1 bound, 1e-3
    against the in-aperture integral, would have kept failing after a correct
    fix: the mutation check in the review measured 3.5e-3.)"""
    cs, dx, E = _beam('ss', 256, x0=0.9e-3, y0=0.9e-3)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        out = la.apply_real_lens_maslov(E, prescription=cs['presc'], wavelength=LAM, dx=dx,
                                        integration_method='stationary_phase',
                                        normalize_output='none')
        ref = la.apply_real_lens_traced(E, prescription=cs['presc'], wavelength=LAM, dx=dx,
                                        ray_subsample=4, n_workers=NW)
    pin = float(np.sum(np.abs(E) ** 2))
    T = float(np.sum(np.abs(np.asarray(ref)) ** 2)) / pin
    P = float(np.sum(np.abs(np.asarray(out)) ** 2)) / pin
    assert abs(P - T) < 5e-3, f'P {P:.4f} vs the stopped (traced) reference {T:.4f}'


def _tiny_quadrature():
    """The no-rescale test file's tiny fixture: f ~ 6 mm, 0.15 mm aperture
    singlet, w = 40 um Gaussian on a 48 x 48, 4 um grid, uniform quadrature."""
    N, dx = 48, 4.0e-6
    x = (np.arange(N) - N / 2) * dx
    E = np.exp(-(x[None, :] ** 2 + x[:, None] ** 2) / (40e-6) ** 2).astype(np.complex128)
    rx = la.make_singlet(6e-3, -6e-3, 0.7e-3, 'N-BK7', aperture=1.5e-4)
    kw = dict(prescription=rx, wavelength=1.0e-6, dx=dx, integration_method='quadrature',
              n_v2=16, poly_order=3, ray_field_samples=8, ray_pupil_samples=8)
    return E, kw


@pytest.mark.xfail(
    strict=True, raises=AssertionError,
    reason='Maslov uniform quadrature gains power on a small chart (review of '
           's1-maslov-norm, finding 2): unscaled P 2.639 at n_v2 = 16, 2.636 at 64 '
           "(converged, so not under-resolution), no warning; 'auto' picks it; "
           f'local_quadrature 1.38 ({_REVIEW_S1MN} gain).  REFUSED by default since '
           'the passivity guard (on_power_gain); evaluated here with it off')
def test_maslov_quadrature_is_passive_on_a_small_chart():
    E, kw = _tiny_quadrature()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        # on_power_gain='ignore': the default now REFUSES this result
        # (test_power_gain_guard.py); the evaluator defect itself remains.
        out = np.asarray(la.apply_real_lens_maslov(E, normalize_output='none',
                                                   on_power_gain='ignore', **kw))
    P = float(np.sum(np.abs(out) ** 2) / np.sum(np.abs(E) ** 2))
    assert P <= 1.0 + 1e-3, f'unscaled P {P:.4f}: a passive element gained power'


_REVIEW_S1MN_R2 = 'reproducer: larch reports/review_s1_maslov_norm/r2/'


def _anamorphic_fixture():
    """test_audit_lens_models_2026_07's anamorphic fixture: a circular
    w = 1.5 mm beam on a dy = 2 dx grid (40 x 80 um, N = 160) through an
    f ~ 140 mm, 6 mm-aperture N-BK7 singlet."""
    N, dx, dy = 160, 40e-6, 80e-6
    xa = (np.arange(N) - N // 2) * dx
    ya = (np.arange(N) - N // 2) * dy
    E = np.exp(-(xa[None, :] ** 2 + ya[:, None] ** 2) / (1.5e-3) ** 2).astype(np.complex128)
    p = {'name': 'singlet', 'aperture_diameter': 6e-3,
         'surfaces': [{'radius': 140e-3, 'conic': 0.0, 'glass_before': 'air',
                       'glass_after': 'N-BK7', 'semi_diameter': 3e-3},
                      {'radius': -140e-3, 'conic': 0.0, 'glass_before': 'N-BK7',
                       'glass_after': 'air', 'semi_diameter': 3e-3}],
         'thicknesses': [4e-3]}
    return E, p, dx, dy


def test_maslov_anamorphic_grid_conserves_power():
    """Was a strict expected failure: on this anamorphic grid (dy = 2 dx) the
    field-sized chart (1.0 Fresnel widths of the kernel) returned unscaled P
    1.0258.  The default chart is now four widths: P 0.99967 against the
    analytic element's 0.99968 (measured); kept as a regression test.  The
    output is evaluated on every fourth pixel (output_subsample=4, then
    upsampled; P 0.99967 at 2 as well): the full-resolution call needs 153 v2
    samples per axis and took minutes.  Target: the analytic element on the
    same anamorphic grid (independent, applies the stop).  Tolerance 1e-2 =
    the passivity margin."""
    E, p, dx, dy = _anamorphic_fixture()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        mas = np.asarray(la.apply_real_lens_maslov(
            E, prescription=p, wavelength=LAM, dx=dx, dy=dy, ray_field_samples=14,
            ray_pupil_samples=14, poly_order=6, on_power_gain='ignore',
            output_subsample=4))
        ana = np.asarray(la.apply_real_lens(E, prescription=p, wavelength=LAM, dx=dx, dy=dy))
    pin = float(np.sum(np.abs(E) ** 2))
    P, T = float(np.sum(np.abs(mas) ** 2)) / pin, float(np.sum(np.abs(ana) ** 2)) / pin
    assert abs(P - T) < 1e-2, f'Maslov P {P:.4f} vs the analytic element {T:.4f}'


def test_fga_wide_cone_uniform_conserves_power():
    """Was a strict expected failure: FGA, uniform momentum sampling, a wide
    cone (p_max 0.30, n_p 15) on a concentrated spectrum through free space
    returned unscaled P 1.0257.
    That grid's spacing is too coarse for any beamlet width the 200 um path
    allows -- wavelength / (spacing x width) 4.2 at the 5-pixel floor, whose
    Rayleigh range is 0.30 of the path -- and the call is now refused, which
    is asserted.  The same cone on a grid that meets the replica bound
    conserves power: kept as a regression test.  Target: the exact
    angular-spectrum propagation over the same 200 um (lossless; its power is
    the reference).  Tolerance 1e-2 = the passivity margin."""
    pytest.importorskip('numba')
    N, dx, wl = 256, 0.7e-6, 0.633e-6
    k = 2 * np.pi / wl
    xs = (np.arange(N) - N / 2) * dx
    r2 = xs[None, :] ** 2 + xs[:, None] ** 2
    # w 32 um (40 um reached the 179 um aperture at a stop reading 9.9e-5,
    # bar 4.7e-5) and a momentum grid of spacing 0.01 (p_max 0.15, n_p 31):
    # the old 0.30 / 15 is too coarse for the matched 9 um beamlets and is
    # refused.
    E = (np.exp(-r2 / (32e-6) ** 2) * np.exp(1j * k * r2 / (2 * 800e-6))).astype(np.complex128)
    flat = {'name': 'flat', 'aperture_diameter': N * dx,
            'surfaces': [{'radius': np.inf, 'conic': 0.0, 'glass_before': 'air',
                          'glass_after': 'air', 'semi_diameter': N * dx / 2}],
            'thicknesses': []}
    with pytest.raises(ValueError, match='Rayleigh range|stated momentum grid'):
        la.apply_real_lens_fga(E, prescription=flat, wavelength=wl, dx=dx,
                               output_plane_distance=200e-6, p_max=0.30, n_p=15,
                               dq_step=2, momentum_sampling='uniform')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        out = np.asarray(la.apply_real_lens_fga(
            E, prescription=flat, wavelength=wl, dx=dx, output_plane_distance=200e-6,
            p_max=0.15, n_p=31, dq_step=2, momentum_sampling='uniform'))
        ref = np.asarray(la.angular_spectrum_propagate(E, 200e-6, wl, dx))
    pin = float(np.sum(np.abs(E) ** 2))
    P, T = float(np.sum(np.abs(out) ** 2)) / pin, float(np.sum(np.abs(ref) ** 2)) / pin
    assert abs(P - T) < 1e-2, f'FGA P {P:.4f} vs exact angular spectrum {T:.4f}'


@pytest.mark.xfail(
    strict=True, raises=AssertionError,
    reason='apply_real_lens_fga does not apply the clear aperture: a w 0.47 mm beam at '
           '(0.9, 0.9) mm through the 2.5 mm aperture keeps P 0.430 where the traced '
           'element transmits 0.464 (the published code kept 0.716); the default call is '
           'refused by the stop reading.  A stop alone does not make this pass: on the '
           'aperture-masked input the element is also off '
           '(test_fga_hard_edged_input_is_passive).  Reproducer: this test')
def test_fga_applies_the_clear_aperture():
    """Target: the traced element's transmitted power; tolerance 5e-3, the spread
    of the independent stopped references on this fixture (see
    test_maslov_applies_the_clear_aperture).  The default call is now refused
    (the stop cuts 0.53 of the beamlet weight; test_fga_refuses_the_beams_its_stop_cuts);
    the defect is measured with that reading on 'warn'."""
    pytest.importorskip('numba')
    cs, dx, E = _beam('ss', 256, x0=0.9e-3, y0=0.9e-3)
    # Every FGA reading fires on this beam and is on 'warn', each warning
    # required and its reading bounded (measured: stop 0.53, grid edge 0.50,
    # deflection D 1.3e-3, power 0.922 of what the geometry passes).
    out, rec = _run_warned(
        lambda: la.apply_real_lens_fga(E, prescription=cs['presc'], wavelength=LAM,
                                       dx=dx, on_power_gain='warn',
                                       on_aperture_clip='warn', on_ray_bending='warn'),
        required=('the entrance aperture cuts the beam', 'cut by its own grid edge',
                  'changes the direction', 'the unscaled output carries'))
    _within(rec, T=(0.4, 0.7), fga_grid_edge_amplitude=(0.3, 0.7),
            fga_bend_D=(6e-4, 3e-3), power_ratio_unscaled=(0.35, 0.5))
    out = np.asarray(out)
    with warnings.catch_warnings():
        # the reference's own readings are not under test here
        warnings.simplefilter('ignore')
        ref = np.asarray(la.apply_real_lens_traced(E, prescription=cs['presc'], wavelength=LAM,
                                                   dx=dx, ray_subsample=4, n_workers=NW))
    pin = float(np.sum(np.abs(E) ** 2))
    P, T = float(np.sum(np.abs(out) ** 2)) / pin, float(np.sum(np.abs(ref) ** 2)) / pin
    assert abs(P - T) < 5e-3, f'FGA P {P:.4f} vs the stopped (traced) reference {T:.4f}'


@pytest.mark.xfail(
    strict=True, raises=AssertionError,
    reason='apply_real_lens_fga on a HARD-EDGED input (the beam at (0.9, 0.9) mm masked '
           'by the 2.5 mm aperture, 0.4668 of its power kept) returns 0.4215 of the '
           'original power, 0.903 of what it is given, where the traced element returns '
           '0.4636 (the published code returned 0.5753, 1.23x what it was given); the '
           'default call is refused by the stop reading.  Reproducer: this test')
def test_fga_hard_edged_input_is_passive():
    """Target: the traced element on the same masked input; tolerance 5e-3, the
    stopped references' spread (see test_maslov_applies_the_clear_aperture)."""
    pytest.importorskip('numba')
    cs, dx, E = _beam('ss', 256, x0=0.9e-3, y0=0.9e-3)
    x = PI.grid(256, dx)
    a = 0.5 * float(cs['presc']['aperture_diameter'])
    Em = np.where(x[None, :] ** 2 + x[:, None] ** 2 <= a * a, E, 0)
    # The stop reading is required (measured 0.057); the deflection (D 1.3e-3)
    # and the power balance (0.982 of what the geometry passes, near its 0.99
    # bar) may warn and are bounded.
    out, rec = _run_warned(
        lambda: la.apply_real_lens_fga(Em, prescription=cs['presc'], wavelength=LAM,
                                       dx=dx, on_power_gain='warn',
                                       on_aperture_clip='warn', on_ray_bending='warn'),
        required=('the entrance aperture cuts the beam',),
        allowed=('changes the direction', 'the unscaled output carries'))
    _within(rec, T=(0.03, 0.12), fga_bend_D=(6e-4, 3e-3),
            power_ratio_unscaled=(0.85, 0.96))
    out = np.asarray(out)
    with warnings.catch_warnings():
        # the reference's own readings are not under test here
        warnings.simplefilter('ignore')
        ref = np.asarray(la.apply_real_lens_traced(Em, prescription=cs['presc'],
                                                   wavelength=LAM, dx=dx, ray_subsample=4,
                                                   n_workers=NW))
    pin = float(np.sum(np.abs(E) ** 2))
    P, T = float(np.sum(np.abs(out) ** 2)) / pin, float(np.sum(np.abs(ref) ** 2)) / pin
    assert abs(P - T) < 5e-3, f'FGA P {P:.4f} vs the traced element on the masked input {T:.4f}'


def test_fga_refuses_the_beams_its_stop_cuts():
    """The two inputs of the clear-aperture defects above: the default call no
    longer returns them silently -- the stop reading (the beamlet weight whose
    frozen footprint lies beyond the 2.5 mm aperture) is 0.53 on the
    decentred beam and 0.057 on the masked one, against the bar 4.7e-5."""
    pytest.importorskip('numba')
    cs, dx, E = _beam('ss', 256, x0=0.9e-3, y0=0.9e-3)
    x = PI.grid(256, dx)
    a = 0.5 * float(cs['presc']['aperture_diameter'])
    Em = np.where(x[None, :] ** 2 + x[:, None] ** 2 <= a * a, E, 0)
    for field in (E, Em):
        with pytest.raises(ValueError, match='cuts the beam'):
            la.apply_real_lens_fga(field, prescription=cs['presc'], wavelength=LAM, dx=dx)


@pytest.mark.xfail(
    strict=True, raises=AssertionError,
    reason='apply_real_lens_fga on a strongly diverging Gaussian (w 16 um, radius of '
           'curvature 90 um, 0.633 um, 192 x 0.7 um, 50 um past a flat plate), stated '
           'momentum grid p_max 0.35 / n_p 31 that meets the replica condition: 8.9e-3 '
           'relative L2 off the exact angular spectrum zero-padded 4x (published code '
           '9.0e-3), and no reading refuses or warns (stop 1.5e-15, grid edge 3.1e-8, '
           'deflection 2e-34 (bar 2.2e-4), Rayleigh-range ratio 1.59, replica ratio 6.79, power '
           '1.0001).  Reproducer: this test')
def test_fga_strongly_diverging_beam_reproduces_the_angular_spectrum():
    """Target: the exact angular-spectrum propagation over the same 50 um on a
    grid zero-padded 4x (2x against 4x agree to 2.8e-5); tolerance the 3e-3
    accuracy target."""
    pytest.importorskip('numba')
    N, dx, wl, z = 192, 0.7e-6, 0.633e-6, 50e-6
    xs = (np.arange(N) - N / 2) * dx
    r2 = xs[None, :] ** 2 + xs[:, None] ** 2
    E = (np.exp(-r2 / (16e-6) ** 2)
         * np.exp(1j * 2 * np.pi / wl * r2 / (2 * 90e-6))).astype(np.complex128)
    flat = {'name': 'flat', 'aperture_diameter': N * dx,
            'surfaces': [{'radius': np.inf, 'conic': 0.0, 'glass_before': 'air',
                          'glass_after': 'air', 'semi_diameter': N * dx / 2}],
            'thicknesses': []}
    M = 4 * N
    o = (M - N) // 2
    P = np.zeros((M, M), complex)
    P[o:o + N, o:o + N] = E
    ref = np.asarray(la.angular_spectrum_propagate(P, z, wl, dx))[o:o + N, o:o + N]
    # every guard on its default, and none warns: the defect is silent
    out, rec = _run_warned(lambda: la.apply_real_lens_fga(
        E, prescription=flat, wavelength=wl, dx=dx, output_plane_distance=z,
        p_max=0.35, n_p=31, dq_step=2, mem_budget_mb=2000), required=())
    _within(rec, fga_rayleigh_ratio=(1.0, 2.5), fga_momentum_replica_ratio=(3.0, 12.0),
            power_ratio_unscaled=(0.995, 1.005))
    out = np.asarray(out)
    err = float(np.linalg.norm(out - ref) / np.linalg.norm(ref))
    assert err < 3e-3, err


def _fga_collimated_f50(N):
    """A w 0.6 mm beam on a 3.6 mm grid through an f ~ 50 mm N-BK7 singlet
    (3.2 mm aperture) at 1.31 um, and the split-step element on a 2x grid."""
    lam = 1.31e-6
    nb = float(la.get_glass_index('N-BK7', lam))
    p = la.make_singlet(2 * (nb - 1) * 50e-3, -2 * (nb - 1) * 50e-3, 2e-3, 'N-BK7',
                        aperture=3.2e-3)
    dx = 3.6e-3 / N
    x = (np.arange(N) - N // 2) * dx
    X, Y = np.meshgrid(x, x)
    E = np.exp(-(X ** 2 + Y ** 2) / 0.6e-3 ** 2).astype(complex)
    S = np.fft.fftshift(np.fft.fft2(E))
    P = np.zeros((2 * N, 2 * N), complex)
    P[N // 2:N // 2 + N, N // 2:N // 2 + N] = S
    up = np.fft.ifft2(np.fft.ifftshift(P)) * 4
    a = np.asarray(la.apply_real_lens(up, prescription=p, wavelength=lam, dx=dx / 2))
    S = np.fft.fftshift(np.fft.fft2(a))
    ref = np.fft.ifft2(np.fft.ifftshift(S[N // 2:N // 2 + N, N // 2:N // 2 + N])) / 4
    return E, dict(prescription=p, wavelength=lam, dx=dx), ref


@pytest.mark.parametrize('N', [288])
@pytest.mark.xfail(
    strict=True, raises=AssertionError,
    reason="apply_real_lens_fga with momentum_sampling='adaptive' and "
           "normalize_output='power' runs by default and returns a field 8.8e-3 "
           "relative L2 off the split-step element (288 x 12.5 um; 2.4e-3 after the "
           "best complex scale), on this tree and the published one; its swarm is "
           "complete.  The non-adaptive call on the same input: 1.2e-3.  (On 384 x "
           "9.375 um the auto sampler sizes the swarm to the field's content, "
           "under-complete, and every normalisation is refused -- "
           "test_fga_none_means_none.py; the published code ran it at 1.86e-2.)  "
           "Reproducer: this test")
def test_fga_adaptive_power_reproduces_the_split_step_element(N):
    """Target: the split-step element on a 2x grid (converged to 1.1e-4 on the
    384 grid); tolerance the 3e-3 accuracy target."""
    pytest.importorskip('numba')
    E, kw, ref = _fga_collimated_f50(N)
    # runs by default with no warning (the unscaled power, 1.68 here, is not
    # judged on the adaptive swarm under 'power' by design)
    out, rec = _run_warned(lambda: la.apply_real_lens_fga(
        E, momentum_sampling='adaptive', normalize_output='power', **kw), required=())
    _within(rec, power_ratio_unscaled=(1.2, 2.2))
    out = np.asarray(out)
    err = float(np.linalg.norm(out - ref) / np.linalg.norm(ref))
    assert err < 3e-3, err


def _decentred_stop_singlet(stop_index=None):
    """The review's decentred-stop fixture (s1-maslov-norm round 4, B4): the
    f/32 N-BK7 singlet, 2.5 mm aperture, both surfaces decentred by
    (0.9, 0.9) mm; N 256 on a 2.6 mm grid; w = 0.47 mm beams."""
    nb = float(la.get_glass_index('N-BK7', LAM))
    R = 2 * (nb - 1) * 30e-3
    s = [{'radius': R, 'conic': 0.0, 'glass_before': 'air', 'glass_after': 'N-BK7',
          'decenter': (0.9e-3, 0.9e-3)},
         {'radius': -R, 'conic': 0.0, 'glass_before': 'N-BK7', 'glass_after': 'air',
          'decenter': (0.9e-3, 0.9e-3)}]
    p = {'name': 'dec', 'aperture_diameter': 2.5e-3, 'surfaces': s, 'thicknesses': [2e-3]}
    if stop_index is not None:
        p['stop_index'] = stop_index
    return p


@pytest.mark.parametrize('stop_index', [None, 0])
@pytest.mark.xfail(
    strict=True, raises=AssertionError,
    reason='apply_real_lens_traced does not apply a DECENTRED entrance stop: its aperture is '
           'centred on the axis whatever the first surface decenter.  Beam on axis / beam at the '
           'decentre (in-stop fractions 0.4241 / 1.0000): traced P 1.0000 / 0.4579 without '
           'stop_index, 0.4241 / 0.4668 with stop_index=0 (the amplitude path then applies the '
           'decentred stop, but the shared ray trace, raytrace/intersection.py, vignettes every '
           "surface's semi_diameter about the AXIS and ignores field_decenter).  "
           'apply_real_lens with stop_index=0 gives 0.4241 / 1.0000.  Review of s1-maslov-norm '
           'round 4, B4; ledger line for s1-apertures.  Reproducer: this test')
def test_traced_applies_a_decentred_entrance_stop(stop_index):
    """Target: the in-stop fraction of the input about the decentre (the
    analytic element with stop_index=0 returns the same 0.4241 / 1.0000 to 4
    digits); tolerance 5e-3, the stopped references' spread on the centred
    version of this fixture (see test_maslov_applies_the_clear_aperture)."""
    N, dx = 256, 2.6e-3 / 256
    x = PI.grid(N, dx)
    a = 1.25e-3
    rx = _decentred_stop_singlet(stop_index)
    bad = []
    for b in ((0.0, 0.0), (0.9e-3, 0.9e-3)):
        E = np.exp(-((x[None, :] - b[0]) ** 2 + (x[:, None] - b[1]) ** 2)
                   / (30e-3 / 64) ** 2).astype(np.complex128)
        I = np.abs(E) ** 2
        inside = (x[None, :] - 0.9e-3) ** 2 + (x[:, None] - 0.9e-3) ** 2 <= a * a
        T = float(I[inside].sum() / I.sum())
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            out = np.asarray(la.apply_real_lens_traced(E, prescription=rx, wavelength=LAM,
                                                       dx=dx, ray_subsample=4, n_workers=NW))
        P = float(np.sum(np.abs(out) ** 2) / I.sum())
        if abs(P - T) >= 5e-3:
            bad.append(f'beam at {b}: traced P {P:.4f} vs in-stop fraction {T:.4f}')
    assert not bad, '; '.join(bad)


@SLOW
@known('D10 (paraxial GBD)', 'probe_defect_cases.py gbdpres',
       'propagate_gbd_through_prescription default (per_surface=False, whole-system ABCD): '
       'on a singlet P 0.88 and profile error 0.995 -- not an aberration-free version of '
       'the right answer (per_surface=True is fine)')
def test_D10_gbd_through_prescription_paraxial_default():
    cs, dx, E = _beam('ss', 256)
    out = la.propagate_gbd_through_prescription(E, dx, cs['presc'], wavelength=LAM)
    _assert_profile(_score('ss', 256, 0.0, out, E), I=1e-2, wing=6.0, label='D10 gbd paraxial')


# ---------------------------------------------------------------------------
# D9: smaller items
# ---------------------------------------------------------------------------
@known('D9 (dispatcher)', 'repro_defects.py dispatch_sas',
       "propagate(method='auto') returns a tuple (SAS) instead of an array once the grid "
       'is refined at fixed span')
def test_D9_dispatcher_return_type_stable_under_refinement():
    for N in (1024, 2048):
        dx = 6.4e-3 / N
        out = la.propagate(PI.gauss(N, dx, 0.4e-3), z=20e-3, wavelength=LAM, dx=dx,
                           method='auto', return_result=False)
        assert isinstance(out, np.ndarray), (N, type(out))


# D9 (fit radius) FIXED in refactor stage 2: the default estimator is the
# library's one local-direction estimator (it read R_fit/R = 1.047 at 1.22 rad
# per pixel with the former central-difference default); no longer xfail.
def test_D9_fit_radius_default_estimator_unbiased():
    from lumenairy.propagators.carrier import carrier_referenced_fit_radius
    w, R, N = 0.5e-3, -20e-3, 512
    dx = 2.6e-3 / N
    x = PI.grid(N, dx)
    r2 = x[None, :] ** 2 + x[:, None] ** 2
    E = np.exp(-r2 / w ** 2 + 1j * PI.K0 * r2 / (2 * R))
    assert abs(carrier_referenced_fit_radius(E, LAM, dx) / R - 1) < 1e-3


def test_D9_fit_radius_increment_estimator_exact():
    from lumenairy.propagators.carrier import carrier_referenced_fit_radius
    w, R, N = 0.5e-3, -20e-3, 512
    dx = 2.6e-3 / N
    x = PI.grid(N, dx)
    r2 = x[None, :] ** 2 + x[:, None] ** 2
    E = np.exp(-r2 / w ** 2 + 1j * PI.K0 * r2 / (2 * R))
    assert abs(carrier_referenced_fit_radius(E, LAM, dx, estimator='increment') / R - 1) < 1e-4


@known('D9 (Fresnel MFT)', 'mm_freespace.py (fresnel_mft)',
       'fresnel_propagate_mft with an output window outside the faithful zone warns and '
       'returns 3 x 3 replicas (P = 9.0) instead of refusing', raises=_DID_NOT_RAISE)
def test_D9_fresnel_mft_refuses_replicated_window():
    N = 512
    dx = 6.4e-3 / N
    E = PI.gauss(N, dx, 0.4e-3)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises((ValueError, RuntimeError)):
            la.fresnel_propagate_mft(E, 20e-3, LAM, dx, dx, N)


@known('D9 (GBD free-space default)', 'mm_freespace.py (gbd)',
       'propagate_gbd_freespace defaults to direction_sampling=False (warns): a beam at '
       '10 mrad keeps 0.83-0.96 of its power, pitch dependent (apply_real_lens_gbd '
       "defaults to 'auto')")
def test_D9_gbd_freespace_default_tilted_power():
    N = 512
    dx = 6.4e-3 / N
    E = PI.gauss(N, dx, 0.4e-3, L=0.01)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        out = np.asarray(la.propagate_gbd_freespace(E, dx, z=20e-3, wavelength=LAM))
    assert abs(PI.power(out, dx) / PI.power(E, dx) - 1) < 1e-3
    ref = PI.analytic_gaussian(N, dx, 0.4e-3, 0.01, 20e-3)
    assert PI.rel_l2(np.abs(out) ** 2, np.abs(ref) ** 2) < 1e-2


@known('D9 (ray density linearity)', 'mm_run.py (tr_rd)',
       "apply_real_lens_traced(amplitude_model='ray_density') with the default "
       'preserve_input_phase=True transports amplitude and phase separately: '
       'relL2 1.1e-2 for two beams at +-3 mrad')
def test_D9_ray_density_linearity():
    cs = CASES['fs']
    N = 320
    dx = cs['span'] / N
    E1, E2 = PI.gauss(N, dx, cs['w'], L=3e-3), PI.gauss(N, dx, cs['w'], L=-3e-3)

    def f(E):
        return la.apply_real_lens_traced(E, prescription=cs['presc'], wavelength=LAM, dx=dx, n_workers=NW,
                                         amplitude_model='ray_density')
    assert PI.rel_l2(f(E1 + E2), f(E1) + f(E2)) < 1e-10


# ---------------------------------------------------------------------------
# (c) per-beam against summed: a one-direction model must refuse a two-beam field
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('entry', [
    pytest.param('tangent_facet', marks=known(
        'one-direction (method audit A1; debug report 5)', 'mm_run.py linearity of *_own rows',
        'a screen evaluated for ONE ray direction per pixel is handed a field holding two '
        'beams 20 mrad apart with one beam\'s carrier: it neither refuses nor reproduces the '
        'per-beam sum (no multi-direction detector on the element)')),
    'traced',
])
def test_one_direction_model_refuses_or_matches_two_beams(entry):
    """[traced] FIXED by the one-congruence check (C6_CONGRUENCE_CHECK, default
    'error' on a direct element call), merged into the integration branch.
    Before: the element ran, intensity relL2 against the per-beam sum 1.536e-3.
    After: refused -- a second compact lobe 22.7 diffraction widths from the
    main one holding 1.000 of its power (limit 0.02).  Strict mark removed for
    [traced]; [tangent_facet] keeps it (the screen model has no detector).
    Refactor 1b had fixed [traced] earlier with its own launch-site detector
    (local spectral purity 0.501 > 0.2 here); on the merged tree the element
    keeps ONE check at that site, this one, selected by on_multi_congruence."""
    cs = CASES['ss']
    N = 256
    dx = cs['span'] / N
    L1, L2 = 0.01, -0.01
    E1, E2 = PI.gauss(N, dx, cs['w'], L=L1), PI.gauss(N, dx, cs['w'], L=L2)

    def f(E, L):
        if entry == 'tangent_facet':
            return la.apply_real_lens(E, prescription=cs['presc'], wavelength=LAM, dx=dx,
                                      surface_model='tangent_facet', carrier=TC(np.inf, L, 0.0),
                                      on_screen_obliquity='silent')
        return la.apply_real_lens_traced(E, prescription=cs['presc'], wavelength=LAM, dx=dx, n_workers=NW,
                                         carrier=TC(np.inf, L, 0.0), ray_subsample=1,
                                         fit_radius_beam_factor=2.0, **_CHAIN_KW)
    ref = f(E1, L1) + f(E2, L2)
    try:
        out = f(E1 + E2, L1)
    except (ValueError, RuntimeError):
        return                       # refusal is the required behaviour
    assert PI.rel_l2(np.abs(out) ** 2, np.abs(ref) ** 2) < 1e-4


# ---------------------------------------------------------------------------
# chain-level items
# ---------------------------------------------------------------------------
def test_multi_congruence_detector_at_10_mrad_spread():
    """FIXED by refactor 1b (detectors C / D: local spectral purity and
    separated components).  Before: two beams 10 mrad apart on one carrier
    ran (the phase-gradient detectors A / B refuse from about 30 mrad).
    After: refused at chain entry, local spectral impurity 0.356 > 0.2.
    Strict mark removed."""
    cs = CASES['ss']
    N = 256
    dx = cs['span'] / N
    E = PI.gauss(N, dx, cs['w'], L=0.005) + PI.gauss(N, dx, cs['w'], L=-0.005)
    with pytest.raises((ValueError, RuntimeError)):
        la.propagate_traced_carrier_chain(E, [cs['presc']], LAM, dx, on_multi_congruence='error')


def test_multi_congruence_detector_at_30_mrad_spread():
    """What the detector does catch today (regression guard)."""
    cs = CASES['ss']
    N = 256
    dx = cs['span'] / N
    E = PI.gauss(N, dx, cs['w'], L=0.015) + PI.gauss(N, dx, cs['w'], L=-0.015)
    with pytest.raises((ValueError, RuntimeError)):
        la.propagate_traced_carrier_chain(E, [cs['presc']], LAM, dx, on_multi_congruence='error')


def _c6_chain(sep, N=512):
    """Smallest chain that shows it: an f = 8 mm N-BK7 singlet, then a 3.2 mm
    N-BK7 plate 2 mm behind it (the shape of a window near focus), final leg
    1 mm; two collimated beams +-sep/2 on the chain's one carrier."""
    from lumenairy.elements import _lens_traced as T
    nb = float(la.get_glass_index('N-BK7', LAM))
    R = 2 * (nb - 1) * 8e-3
    groups = [{'prescription': la.make_singlet(R, -R, 2e-3, 'N-BK7', aperture=4e-3),
               'gap_before': 0.0},
              {'prescription': la.make_singlet(np.inf, np.inf, 3.2e-3, 'N-BK7', aperture=4e-3),
               'gap_before': 2.0e-3}]
    dx = 4.0e-3 / N
    E = PI.gauss(N, dx, 0.8e-3, L=sep / 2)
    if sep:
        E = E + PI.gauss(N, dx, 0.8e-3, L=-sep / 2)
    return T, groups, dx, E


def _c6_run(c6, sep=0.01):
    """Run the C6 chain with the switch FORCED to ``c6`` (restored after) on
    the two-beam field AND on each beam alone.  Returns the power ratio and
    the field linearity error ``||T(E1 + E2) - T(E1) - T(E2)|| / ||T(E1 + E2)||``
    -- the field-level statement of "two beams on one carrier": with the
    launch fitted to the INPUT (C6) the chain stops being linear.  (A field
    comparison against an exact composition is not usable on this f/5 case:
    the chain's free leg near focus was itself 0.12 off when this was written --
    test_chain_free_leg_after_a_fast_group below, fixed since by s1-opl-upsample;
    the linearity statement does not need the exact composition.)

    ONE OUTPUT LATTICE.  The chain's gap and final legs on the default Collins
    transport resolve their output pitch from each field's measured
    phase-space box, so the three runs could land on three lattices and the
    subtraction would compare different points.  The lattice is therefore
    PINNED -- ``transport='sziklas'``, whose co-moving pitch m*dx depends on
    the carrier and the leg only -- and checked (``PI.assert_same_lattice``
    refuses with a RuntimeError, which the strict mark below does not absorb).
    Measured on dc9858b6: on this fixture the Collins legs fall back to the
    same transfer-function step, so before (Collins, as written) and after
    (Sziklas, pinned) agree to every digit -- dx 4.1336 um, 512^2 for all three
    runs; C6 on: P 0.999910, linearity 0.4570; C6 off: P 0.999904, linearity
    8.3e-16."""
    T, groups, dx, E = _c6_chain(sep)
    N = E.shape[0]
    E1, E2 = PI.gauss(N, dx, 0.8e-3, L=sep / 2), PI.gauss(N, dx, 0.8e-3, L=-sep / 2)
    old = T.REMAP_STATIONARY_PHASE_LAUNCH
    try:
        T.REMAP_STATIONARY_PHASE_LAUNCH = c6
        # on_multi_congruence='warn' (refactor 1b): the two-beam field reads local
        # spectral impurity 0.50 and is refused by default; 'warn' runs it, with
        # the stationary-phase launch switched off for that residual.
        # The gap guards run at their defaults and pass every leg here (plate
        # gap Q_eff 0.019, spread 0.15 against F 0.484; final leg Q_eff 0.042,
        # spread 0.23 against F 0.487).
        r, r1, r2 = (la.propagate_traced_carrier_chain(X, groups, LAM, dx, final_distance=1.0e-3,
                                                       n_workers=1, on_multi_congruence='warn',
                                                       transport='sziklas')
                     for X in (E, E1, E2))
    finally:
        T.REMAP_STATIONARY_PHASE_LAUNCH = old
    PI.assert_same_lattice(r, r1, r2, label=f'C6={c6} two-beam chain')
    F, F1, F2 = (np.asarray(x.field) for x in (r, r1, r2))
    return PI.power(F, r.dx) / PI.power(E, dx), PI.rel_l2(F1 + F2, F)


@known('C6 two-beam nonlinearity (debug agent; method audit 7)',
       'probe_defect_cases2.py c6chain2',
       'with REMAP_STATIONARY_PHASE_LAUNCH on (the launch is fitted to each INPUT), two beams '
       '10 mrad apart on one carrier through a lens + near-focus plate chain are no longer '
       'linear: field 0.457 off the sum of the single-beam runs, measured on ONE pinned output '
       "lattice (transport 'sziklas', dx 4.134 um for all three runs; dc9858b6).  Power is "
       'conserved there today (0.99991; an earlier measurement at N = 512 recorded a 1.6 % '
       'gain); C6 off: power 0.99990, linear to 8e-16.  Refactor 1b refuses the two-beam '
       "field by default (local spectral impurity 0.50); with on_multi_congruence='warn' the "
       'launch is switched off for the pair: power 0.99990, linearity 0.490 (each single '
       'beam still runs with C6) -- the strict mark stays')
def test_C6_chain_two_beams_power_and_field():
    P, lin = _c6_run(True)
    assert abs(P - 1.0) < 1e-3, P               # TWO-sided: a loss fails too
    assert lin < 1e-9, lin


def test_C6_off_chain_two_beams_power_and_field():
    """Control: the same chain with the stationary-phase launch off conserves
    power and is linear in the field (two beams = the sum of each alone)."""
    P, lin = _c6_run(False)
    assert abs(P - 1.0) < 1e-3, P
    assert lin < 1e-9, lin


def test_chain_free_leg_after_a_fast_group():
    """FIXED by s1-opl-upsample (an ordinary regression test from then on; the
    name is kept so the history stays traceable).  It was the strict expected
    failure 'chain-fast-free-leg (G6 review follow-up)': "after an f = 8 mm,
    f/5 singlet a 2 mm final leg adds a defocus-like phase: field 0.12 and
    intensity 1.8e-2 off the EXACT composition; does not shrink with pitch;
    transport / gap_kernel / final_leg choices do not change it".  Root cause
    (investigation N2): the element upsampled the coarse ray-lattice OPL
    BILINEARLY for a collimated input (no engaged carrier), a phase ripple
    with a period of ray_subsample pixels -- not the free leg.  Before: field
    0.141 / 0.041 / 0.014 at ray_subsample 8 / 4 / 2 (0.041 at the chain's
    default 4).  After (one cubic upsample for every input): 0.0033 / 0.0029 /
    0.0028; the rs-1 floor is 0.0027.  Strict mark removed."""
    T, groups, dx, E = _c6_chain(0.0)
    # The gap guards run at their defaults: the leg reads Q_eff 0.0106 and
    # spread 0.113 and passes both (pinned in the test below).
    r = la.propagate_traced_carrier_chain(E, [groups[0]], LAM, dx, final_distance=2e-3,
                                          n_workers=1)
    F = np.asarray(r.field)
    Nr = 2048
    dr = 4.0e-3 / Nr
    Eb = np.asarray(la.apply_real_lens(
        PI.gauss(Nr, dr, 0.8e-3), prescription=groups[0]['prescription'], wavelength=LAM,
        dx=dr, surface_model='tangent_facet', carrier=TC(np.inf, 0.0, 0.0),
        on_screen_obliquity='silent'))
    ref = np.asarray(la.angular_spectrum_propagate_mft(Eb, 2e-3, LAM, dr, r.dx, F.shape[0],
                                                       bandlimit=False))
    assert abs(PI.power(F, r.dx) / PI.power(E, dx) - 1) < 1e-3
    assert PI.field_err(F, ref)[0] < 2e-2, PI.field_err(F, ref)[0]


def test_chain_free_leg_after_a_fast_group_runs_by_default_and_matches_the_exact_composition():
    """s1-gap-guard, the former known defect's geometry at EVERY default: the
    gap guards pass its final leg (Q_eff 0.0106 against the 0.05 warning,
    envelope-spread fraction 0.113 against F(N_w) 0.484; no gap warning), and
    the leg is right -- measured 2.9e-3 in field and 8.6e-4 in intensity off
    the exact composition (power 0.999996).  The earlier default refusal
    (Q_eff 0.209, spread 0.500 against F 0.484) read the bilinear OPL
    upsample's lattice ripple, which also made the leg 4.1 % off in field
    (7.3 % in intensity) at this fixture's ray_subsample 4 (the defect's
    0.12 was its ray_subsample-8 reading).  Measured on both sides of the
    merge of s1-opl-upsample alone (main line, no gap guards yet): 4.11 % in
    field before it, 0.29 % after.  On the gap-guard line, across the merge
    of the integration head that brought it in: Q_eff 0.209 / spread 0.500
    (refused; 4.11 % when forced) before, 0.0106 / 0.113 (passing; 0.29 %)
    after.  Bars: field 1e-2, intensity 5e-3."""
    T, groups, dx, E = _c6_chain(0.0)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        r = la.propagate_traced_carrier_chain(E, [groups[0]], LAM, dx,
                                              final_distance=2e-3, n_workers=1)
    gap_msgs = [str(m.message) for m in rec if '(on_gap_' in str(m.message)]
    assert gap_msgs == [], gap_msgs[:1]
    fin = [g for g in la.numerics_fingerprint(r)['resolved']['gap_legs']
           if g['leg'] == 'final'][-1]
    assert fin['guards_applied'] is True and fin['refused_by'] is None, fin
    assert fin['verdict_q_eff'] == 'pass' and fin['verdict_spread'] == 'pass', fin
    F = np.asarray(r.field)
    Nr = 2048
    dr = 4.0e-3 / Nr
    Eb = np.asarray(la.apply_real_lens(
        PI.gauss(Nr, dr, 0.8e-3), prescription=groups[0]['prescription'], wavelength=LAM,
        dx=dr, surface_model='tangent_facet', carrier=TC(np.inf, 0.0, 0.0),
        on_screen_obliquity='silent'))
    ref = np.asarray(la.angular_spectrum_propagate_mft(Eb, 2e-3, LAM, dr, r.dx, F.shape[0],
                                                       bandlimit=False))
    e_field = PI.field_err(F, ref)[0]
    I, Ir = np.abs(F) ** 2, np.abs(ref) ** 2
    e_int = PI.rel_l2(I / I.sum(), Ir / Ir.sum())
    assert abs(PI.power(F, r.dx) / PI.power(E, dx) - 1) < 1e-3
    assert e_field < 1e-2, e_field                     # measured 2.9e-3
    assert e_int < 5e-3, e_int                         # measured 8.6e-4


# ---------------------------------------------------------------------------
# polynomial ray-map fit misses where the beam is (debug report 7.5-7.7)
# ---------------------------------------------------------------------------
def _polyfit_call(**kw):
    env, dx, presc = PI.relay_singlet_fixture()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return np.asarray(la.apply_real_lens_traced(
            env, prescription=presc, wavelength=LAM, dx=dx,
            ray_subsample=16, n_workers=NW, on_undersample='silent',
            on_noncollimated='silent', on_aperture_beam='silent', **kw))


def test_traced_default_fit_returns_the_beam_restricted_answer():
    """FIXED by refactor 1b (debug-7.6; on_poly_fit_residual='auto'): the
    order-6 fit misses by 0.011 waves rms where the beam is; on this fixture
    the inverse map refuses (G7), so the forward fit is consumed and the
    call rebuilds with the spline.  Before (the polynomial, now
    on_poly_fit_residual='ignore'): complex field 5.63e-2 from the spline
    answer, intensity identical.  After: field 6.9e-17, intensity 0.0.
    Strict mark removed."""
    ref = _polyfit_call(newton_fit='spline')
    out = _polyfit_call()
    c = np.vdot(out, ref)
    err = np.linalg.norm(out * c / abs(c) - ref) / np.linalg.norm(ref)
    # the miss is a WAVEFRONT error (exit intensity agrees to 3e-16, field 5.6 %):
    # the complex-field profile is the assertion; intensity is checked as well
    ierr = PI.rel_l2(np.abs(out) ** 2, np.abs(ref) ** 2)
    assert err < 1e-3 and ierr < 1e-3, (err, ierr)


# ---------------------------------------------------------------------------
# paraxial focus readout, default Collins transport, ELLIPTICAL beam
# ---------------------------------------------------------------------------
def test_paraxial_focus_readout_collins_elliptical_beam():
    """FIXED (the focus readout and chain keep both axes of a per-axis Collins
    leg; debug branch, merged into the integration branch).  Elliptical beam
    0.30 x 0.20 mm, R = -20 mm, read at its focus against the exact ASM zoom.
    Before: power ratio 1.023634, field relL2 2.37e-2, focal intensity relL2
    3.96e-2.  After: power ratio 1.000000, field 3.71e-4, intensity 1.79e-4.
    Strict mark removed."""
    N, dx, R = 1024, 2e-6, -20e-3
    g = PI.grid(N, dx)
    X, Y = np.meshgrid(g, g)
    env = np.exp(-(X ** 2 / 0.30e-3 ** 2 + Y ** 2 / 0.20e-3 ** 2)).astype(np.complex128)
    E = env * np.exp(1j * PI.K0 * (X ** 2 + Y ** 2) / (2 * R))
    out = np.asarray(la.carrier_referenced_focus_readout(env, R, abs(R), LAM, dx, dx_out=1e-6,
                                                         N_out=256, bandlimit=False))
    ref = np.asarray(la.angular_spectrum_propagate_mft(E, abs(R), LAM, dx, 1e-6, 256,
                                                       bandlimit=False))
    assert abs(PI.power(out, 1e-6) / PI.power(ref, 1e-6) - 1) < 1e-4
    assert PI.field_err(out, ref)[0] < 2e-3


# ---------------------------------------------------------------------------
# analytic element on an under-sampled converging input (plate2 probe)
# ---------------------------------------------------------------------------
def _plate2_input(N=2048, span=6.0e-3):
    """Decentred (x0 = 2 mm), steeply converging (exact sphere, R = -6.48 mm,
    chief direction -0.154) Gaussian, w = 0.33 mm, and a 3.2 mm N-BK7 plate."""
    Rb, x0, w = -6.48e-3, 2.0e-3, 0.33e-3
    L0 = -x0 / abs(Rb) * 0.5
    nz = np.sqrt(1 - L0 ** 2)
    xs = x0 + abs(Rb) * L0 / nz
    dx = span / N
    g = PI.grid(N, dx)
    X, Y = np.meshgrid(g, g)
    r = np.sqrt((X - xs) ** 2 + Y ** 2 + Rb ** 2)
    E = np.exp(-((X - x0) ** 2 + Y ** 2) / w ** 2) * np.exp(-1j * PI.K0 * (r - abs(Rb) / nz))
    plate = la.make_singlet(np.inf, np.inf, 3.2e-3, 'N-BK7', aperture=25.4e-3)
    return E, dx, plate


@known('plate2 (method audit section 10b)', 'plate2_oracle.py 2048 / 4096 / 6144',
       'apply_real_lens on an input whose local direction exceeds the grid Nyquist angle '
       '(dx 2.93 um: 0.2 % of the power beyond 0.224) returns a field 6.4e-2 off the exact-ray '
       'reference at the exit (the traced element, which removes the converging phase with its '
       'carrier, is 1.6e-4 off; at dx 1.47 / 0.98 um the analytic element and an explicit slab '
       'ASM agree with the reference to the diffraction level 6.1e-3) with NO warning: it must '
       'refuse or warn')
def test_analytic_lens_flags_an_undersampled_input():
    E, dx, plate = _plate2_input()
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        try:
            la.apply_real_lens(E, prescription=plate, wavelength=LAM, dx=dx)
        except ValueError as exc:            # a refusal naming the sampling is correct too
            assert any(s in str(exc).lower() for s in ('sampl', 'alias', 'nyquist')), exc
            return
    msgs = [str(w.message).lower() for w in wl]
    assert any(('sampl' in m or 'alias' in m or 'nyquist' in m) and 'aperture' not in m
               for m in msgs), msgs


# ---------------------------------------------------------------------------
# (e) misuse cases of the conventions audit (c02, c03): must be refused once the
# guard package lands
# ---------------------------------------------------------------------------
_GUARD = ('refused once the guard package (refactor stage 1, package 1b / decision D8a) '
          'lands; today it runs with no warning')
_CONV = 'larch/conventions/'


def _readout_fixture():
    from lumenairy.propagators import carrier as Cm
    lam, N, dx, w, R = 1.0e-6, 512, 2.0e-6, 200e-6, -20e-3
    x = (np.arange(N) - N / 2) * dx
    env = np.exp(-(x[None, :] ** 2 + x[:, None] ** 2) / w ** 2).astype(np.complex128)
    full = Cm.carrier_referenced_reconstruct(env, R, lam, dx)
    return Cm, env, full, lam, dx, R


def test_conv4_paraxial_readout_refuses_full_field():
    """FIXED by refactor 1b (on_field_kind).  Before: ran with no warning.
    After: refused -- the full field's own curvature 1/R_fit = -49.9 1/m sits
    at the carrier's -50 1/m (6.3 rad of carrier phase over the beam).
    Strict mark removed."""
    Cm, env, full, lam, dx, R = _readout_fixture()
    with pytest.raises((ValueError, RuntimeError)):
        Cm.carrier_referenced_focus_readout(full, R, abs(R), lam, dx, dx_out=0.5e-6, N_out=128)


def test_conv4_exact_readout_refuses_envelope():
    """FIXED by refactor 1b (on_field_kind).  Before: ran with no warning.
    After: refused -- the envelope's own curvature 1/R_fit = 0 against the
    carrier's -50 1/m (6.3 rad of carrier phase over the beam).  Strict mark
    removed."""
    Cm, env, full, lam, dx, R = _readout_fixture()
    with pytest.raises((ValueError, RuntimeError)):
        Cm.carrier_referenced_exact_focus_readout(env, R, abs(R), lam, dx, dx_out=0.5e-6,
                                                  N_out=128)


def _chain_frame_fixture():
    lam, N, dx, w, R, x0 = 1.0e-6, 256, 4.0e-6, 60e-6, 5e-3, 100e-6
    x = (np.arange(N) - N / 2) * dx
    X, Y = x[None, :], x[:, None]
    plate = la.make_singlet(float('inf'), float('inf'), 0.5e-3, 'N-BK7', aperture=0.9e-3)
    groups = [{'prescription': plate, 'gap_before': 0.5e-3}]
    env_c = np.exp(-(X ** 2 + Y ** 2) / w ** 2).astype(np.complex128)
    env_lab = np.exp(-((X - x0) ** 2 + Y ** 2) / w ** 2).astype(np.complex128)
    return lam, dx, R, x0, groups, env_c, env_lab


def test_conv1_chain_refuses_double_offset_launch():
    """conv-1 / D8a (c03, the double-offset launch) is REFUSED.  Before:
    strict expected failure on option-c 58695ce3 (ran with no warning).
    After: the decentred-carrier frame guard (0bff99ce, merged into option-c
    at d8666b05) refuses it; the XPASS removed the mark (G6 review F3) and
    this is a permanent invariant."""
    lam, dx, R, x0, groups, env_c, env_lab = _chain_frame_fixture()
    with pytest.raises((ValueError, RuntimeError)):
        la.propagate_traced_carrier_chain(env_lab, groups, lam, dx,
                                          r_in=TC(R, 0.0, 0.0, x0, 0.0), final_distance=2e-3,
                                          n_workers=1)


def test_conv1_chain_accepts_tracking_frame_launch():
    """The correct launch (envelope centred, carrier decentred) is accepted,
    LANDS where the chief ray goes (plate + air, untilted: x_c = x0, the beam
    at the centre of the tracking frame), keeps its power and reproduces the
    COMPOSITION of its own pieces -- exact gap, the production traced plate
    element, exact final leg -- on its output grid (measured 1.9e-4 field,
    2e-5 intensity; bound from the pieces: element 1.6e-4 against the ray
    reference, legs 5e-5).  Against EXACT physics the traced plate is off by
    its in-glass diffraction (1.38e-2 here): separate known red below."""
    lam, dx, R, x0, groups, env_c, env_lab = _chain_frame_fixture()
    res = la.propagate_traced_carrier_chain(env_c, groups, lam, dx,
                                            r_in=TC(R, 0.0, 0.0, x0, 0.0), final_distance=2e-3,
                                            n_workers=1)
    F = np.asarray(res.field)
    st = res.stages[-1]
    I = np.abs(F) ** 2
    g = PI.grid(F.shape[0], res.dx)
    cx, cy = float((I.sum(0) * g).sum() / I.sum()), float((I.sum(1) * g).sum() / I.sum())
    assert abs(st['x_c'] - x0) < 1e-8 and abs(st['y_c']) < 1e-8, (st['x_c'], st['y_c'])
    assert abs(cx) < 0.2e-6 and abs(cy) < 0.2e-6, (cx, cy)
    # composition in the tracking frame (plate and air are translation invariant)
    N = env_c.shape[0]
    X, Y = np.meshgrid(PI.grid(N, dx), PI.grid(N, dx))
    W, _, _ = PI.tilted_eikonal(X, Y, R, 0.0, 0.0)
    gap = groups[0]['gap_before']
    E = la.angular_spectrum_propagate(env_c * np.exp(1j * 2 * np.pi / lam * W), gap, lam, dx,
                                      bandlimit=False)
    E = la.apply_real_lens_traced(np.asarray(E), prescription=groups[0]['prescription'],
                                  wavelength=lam, dx=dx, carrier=R + gap, n_workers=1, **_PROD_KW)
    ref = np.asarray(la.angular_spectrum_propagate_mft(np.asarray(E), 2e-3, lam, dx, res.dx,
                                                       F.shape[0], bandlimit=False))
    assert abs(PI.power(F, res.dx) / PI.power(env_c, dx) - 1) < 1e-3
    err = PI.field_err(F, ref)[0]
    assert err < CONV1_FIELD_BOUND, err


CONV1_FIELD_BOUND = 1e-3
_PROD_KW = dict(preserve_input_phase='remap', amplitude_model='ray_density',
                remap_sampling='full', ray_subsample=1, fit_radius_beam_factor=2.0)


@known('traced-in-glass-diffraction (G6 re-check R1)', 'repro_chain_free_leg.py conv1 (a)',
       'the traced element transports geometrically INSIDE the element (like the ray '
       'reference): a w = 60 um beam diverging from R = 5 mm through a 0.5 mm N-BK7 plate '
       '(lam 1 um) is 1.38e-2 off the exact slab; the error follows t / (2 n z_R) (1.47e-2; '
       '0.25 mm: 7.1e-3; w = 120 um: 3.4e-3) and equals the ray reference error (traced vs '
       'ray reference 1.6e-4).  This, not the chain free leg (5e-5 there), is the 1.1e-2 the '
       'conv1 chain showed against exact physics.  Inherent until the element models in-glass '
       'diffraction')
def test_traced_plate_matches_the_exact_slab_for_a_small_beam():
    lam, dx, R, x0, groups, env_c, env_lab = _chain_frame_fixture()
    N = env_c.shape[0]
    X, Y = np.meshgrid(PI.grid(N, dx), PI.grid(N, dx))
    W, _, _ = PI.tilted_eikonal(X, Y, R, 0.0, 0.0)
    E = env_c * np.exp(1j * 2 * np.pi / lam * W)
    plate = groups[0]['prescription']
    out = np.asarray(la.apply_real_lens_traced(E, prescription=plate, wavelength=lam, dx=dx,
                                               carrier=R, n_workers=1, **_PROD_KW))
    ex = PI.slab_field(E, dx, plate, lam=lam, apertures=False)
    assert PI.field_err(out, ex)[0] < 2e-3, PI.field_err(out, ex)[0]


@pytest.mark.xfail(strict=True, raises=_DID_NOT_RAISE,
                   reason=f'conv-4 (c03 case C, carrier applied twice): {_GUARD}')
def test_conv4_chain_refuses_full_field_as_envelope():
    from lumenairy.propagators import carrier as Cm
    lam, dx, R, x0, groups, env_c, env_lab = _chain_frame_fixture()
    full = Cm.carrier_referenced_reconstruct(env_c, R, lam, dx)
    with pytest.raises((ValueError, RuntimeError)):
        la.propagate_traced_carrier_chain(full, groups, lam, dx, r_in=R, final_distance=2e-3,
                                          n_workers=1)


# ---------------------------------------------------------------------------
# design-larch items (local prescription; skipped where absent)
# ---------------------------------------------------------------------------
# DATA only (the design-data folder named by LUMENAIRY_PRIVATE_DESIGNS; see
# tests/support/design_data.py).  The design runner is THIS tree's copy, imported
# with sys.path / LUMENAIRY_ROOT restored afterwards (see the g4 test): a
# runner from another checkout put that checkout's library on sys.path, and
# every spawn child started later in the session imported it.
_ZMX = design_data_path('designs', 'larch',
                        'larch_doe.zmx')
NEEDS_LARCH = pytest.mark.skipif(not os.path.exists(_ZMX),
                               reason='design-larch prescription not present (local only)')


@NEEDS_LARCH
def test_conv3_dgrating_import_deflects_like_zemax():
    """FIXED (conv-3: the loader gives a DGRATING the grating vector Zemax
    uses).  Zemax (ZOS-API, STUDY83 sec. 1-2): config 2 (SURF 10 order -4, SURF
    12 order -2) lands at x = -0.957635, y = -1.915270 mm with a positive relay
    B, i.e. kicks (dL, dM) = (-2, -4) lambda / |period|.  Before: (dL, dM) =
    (-4, +2) lambda / |period| (axes swapped).  After: (-2, -4) lambda /
    |period| = (-0.02304, -0.04608).  The expected value now uses |period|:
    the design file's lines/um are negative, and the signed period had flipped
    the expected kick's sign.  Strict mark removed."""
    from lumenairy.propagators.carrier import _normalise_doe_entry
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        rx = la.load_zemax_zmx(_ZMX)
    difs = rx['diffractives']
    tot = np.zeros(2)
    period = None
    for d, m in zip(difs[:2], (-4, -2)):
        out = _normalise_doe_entry({'doe': dict(d), 'gap_before': 0.0, 'gap_after': 0.0,
                                    'order': m}, 0, LAM, 'test')
        tot += (out[3], out[4])
        period = abs(1e-6 / float(d['lines_per_um']))
    want = np.array([-2.0, -4.0]) * LAM / period
    assert np.allclose(tot, want, atol=1e-9), (tot, want)


@SLOW
@NEEDS_LARCH
@pytest.mark.xfail(strict=True, raises=AssertionError, reason='debug report open item 4 / method audit 6b: '
                   'tangent_facet with the order\'s chief-ray carrier on design larch\'s last '
                   'powered group at the corner order points 1.5 mrad off (EE1 0.60 vs 0.85). '
                   'Reproducer: ' + MM + 'mm_d_larch.py run g4 "-2,-4" 3072 2.6667 1.0 tf_own')
def test_d_larch_g4_corner_order_tangent_facet_pointing():
    try:
        D = import_tree_module('_d_larch_common', tree_path(
            'validation', 'repro_traced_carrier_larch'))
        pre, post, _g, period = D.geometry()
        groups, _trail = D.relay_split(post)
    except Exception as exc:          # noqa: BLE001  (glass tables / runner absent)
        pytest.skip(f'design-larch scaffolding unavailable: {exc}')
    from tests.support.propagation_invariants import (oracle_field, oracle_rays,
                                                      focus_compare, ray_bundle)
    import dataclasses
    from lumenairy.raytrace import Surface
    from lumenairy.raytrace.trace import surfaces_from_prescription, trace

    def flat(t):
        return Surface(radius=np.inf, conic=0.0, semi_diameter=np.inf, glass_before='air',
                       glass_after='air', is_mirror=False, thickness=float(t), label='f')
    j, (mx, my), w, N, dx = 4, (-2, -4), 1.0e-3, 3072, 2.6667e-6
    L, M = mx * LAM / period, my * LAM / period
    to_ent = [flat(groups[0]['gap_before'])]
    for i in range(j):
        sf = surfaces_from_prescription(groups[i]['prescription'])
        sf[-1] = dataclasses.replace(sf[-1], thickness=float(groups[i + 1]['gap_before']))
        to_ent += sf
    to_ent.append(flat(0.0))
    thr = surfaces_from_prescription(groups[j]['prescription'])
    thr[-1] = dataclasses.replace(thr[-1], thickness=0.0)
    thr = thr + [flat(0.0)]
    t = np.linspace(-3, 3, 241) * w
    TX, TY = np.meshgrid(t, t)
    ent = trace(ray_bundle(TX.ravel(), TY.ravel(), L, M), to_ent, LAM,
                output_filter='last').image_rays
    sh = TX.shape
    I0 = np.exp(-2 * (TX ** 2 + TY ** 2) / w ** 2)
    lat_in = dict(x=ent.x.reshape(sh), y=ent.y.reshape(sh), S=(ent.opd + L * TX.ravel()
                  + M * TY.ravel()).reshape(sh), I0=I0, ok=np.asarray(ent.alive).reshape(sh),
                  h=float(t[1] - t[0]), L=ent.L.reshape(sh), M=ent.M.reshape(sh))
    E = oracle_field(lat_in, N, dx)
    b = ray_bundle(ent.x, ent.y, 0.0, 0.0)
    b.L, b.M, b.N = ent.L.copy(), ent.M.copy(), ent.N.copy()
    b.opd = (ent.opd + L * TX.ravel() + M * TY.ravel()).copy()
    b.alive = np.asarray(ent.alive, bool).copy()
    ex = trace(b, thr, LAM, output_filter='last').image_rays
    lat_out = dict(lat_in, x=ex.x.reshape(sh), y=ex.y.reshape(sh), L=ex.L.reshape(sh),
                   M=ex.M.reshape(sh), S=ex.opd.reshape(sh),
                   ok=(np.asarray(ex.alive) & np.asarray(ent.alive)).reshape(sh))
    rays = oracle_rays(lat_out)
    ch = trace(ray_bundle(np.zeros(1), np.zeros(1), L, M), to_ent, LAM,
               output_filter='last').image_rays
    hp = trace(ray_bundle(np.array([1e-5]), np.zeros(1), 0.0, 0.0), to_ent, LAM,
               output_filter='last').image_rays
    Rp = float(hp.x[0] / (hp.L[0] / hp.N[0]))
    car = TC(Rp, float(ch.L[0]), float(ch.M[0]), float(ch.x[0]), float(ch.y[0]))
    out = la.apply_real_lens(E, prescription=groups[j]['prescription'], wavelength=LAM, dx=dx,
                             surface_model='tangent_facet', carrier=car,
                             on_screen_obliquity='silent')
    fc = focus_compare(np.asarray(out), dx, rays)
    assert fc['dpoint'] < 0.1e-3, fc['dpoint']


# ---------------------------------------------------------------------------
# A strongly diffracting envelope on the transfer-function step: its exact
# kernel acts on the reduced frame and leaves part of the envelope's own
# non-paraxial phase (one leg in 3488 measured)
# ---------------------------------------------------------------------------
@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    'the transfer-function (Sziklas) step applies its exact kernel to the '
    'envelope over the reduced distance in the co-moving frame; for an '
    'envelope with large angles of its own it carries only part of the '
    'envelope\'s non-paraxial phase, silently (an open limitation)'))
def test_a_small_clipped_spot_on_the_transfer_function_step_is_exact():
    """A 100 um hard-clipped spot (Gaussian w 50 um clipped at 1.7 w) on a
    NA 0.02 carrier (R -2.5 mm), 0.25 mm onward, N 256 on a window of 8 w.
    The default Collins leg takes the transfer-function route (Kelly K1
    2.449, K3 6.870) and applies the reduced-frame exact kernel; MEASURED
    against the exact angular spectrum of the same input (parabolic carrier,
    self-check 2.5e-5): 3.60e-3 with 'auto' and 'exact', 5.67e-3 with
    'fresnel'.  The full field's non-paraxial expectation is 4.8e-3, the
    carrier reading 2.4e-5 (the error is the envelope's, not the carrier's),
    and the window guard reads it under its bar.  A paraxial direct-sum
    reference has no valid self-check on this leg, so there is no
    same-kernel number.  The leg is returned at defaults with no warning.
    The correct behaviour asserted: within 1e-3 of the exact reference."""
    from lumenairy.propagators import carrier as C
    from tests.unit import test_chain_y_pitch as TY
    lam = TY.LAM
    w, na, n = 50e-6, 0.02, 256
    R = -w / na
    z = 0.1 * abs(R)
    dx = 16 * w / n
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    env = (np.exp(-(X ** 2 + Y ** 2) / w ** 2)
           * (X ** 2 + Y ** 2 <= (1.7 * w) ** 2)).astype(complex)
    assert C._paraxial_carrier_reading(env, R, z, lam, dx, dx) < 1e-4
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        cr = la.propagate_carrier_referenced(env, R, z, lam, dx)
    p = cr.dx
    dxo, dyo = (p if isinstance(p, tuple) else (p, p))
    F = np.asarray(la.carrier_referenced_reconstruct(
        cr.env, cr.R, lam, float(dxo), float(dyo)))
    ref, sc = TY._exact_xy_parabolic_carrier(env, R, z, dx, n, float(dxo),
                                             float(dyo))
    assert sc < 1e-4, sc
    c = np.vdot(ref, F) / np.vdot(ref, ref)
    err = float(np.linalg.norm(F - c * ref) / np.linalg.norm(c * ref))
    assert err < 1e-3, err


# ---------------------------------------------------------------------------
# Two carrier-step limitations no guard reads (measured, previous release the
# same): an astigmatic carrier's step past one of its foci, and an envelope
# pointed off its carrier
# ---------------------------------------------------------------------------
def _fresnel_1d(g, d, z, xo, R, lam, up=None, pad=4):
    """Paraxial reference on one axis: the direct Fresnel sum, over ``z``, of
    the band-limited interpolant of the zero-padded samples ``g`` times the
    parabolic carrier ``exp(i k x^2 / 2R)``, at the output points ``xo``.
    Sampled so the integrand's phase moves under 0.7 rad per fine sample."""
    from scipy.signal import resample
    n = g.size
    k = 2 * np.pi / lam
    inv = (1 / R if np.isfinite(R) else 0.0) + 1 / z
    xs_in = 0.5 * n * d + 3 * d
    rate = k * abs(inv) * xs_in + k * np.abs(xo).max() / abs(z) + np.pi / d
    up = up or int(min(4096, max(4, np.ceil(rate * d / 0.7))))
    gp = np.zeros(n * pad, complex)
    o = (n * pad - n) // 2
    gp[o:o + n] = g
    gf = resample(gp, n * pad * up)
    df = d / up
    xf = (np.arange(n * pad * up) - n * pad * up / 2) * df
    keep = np.abs(xf) <= xs_in
    xf, gf = xf[keep], gf[keep]
    out = np.empty(xo.size, complex)
    blk = max(1, 2 ** 21 // xf.size)
    for i0 in range(0, xo.size, blk):
        xs = xo[i0:i0 + blk]
        ph = 0.5 * k * (xf[None, :] ** 2 * inv - 2 * xs[:, None] * xf[None, :] / z
                        + xs[:, None] ** 2 / z)
        out[i0:i0 + blk] = (np.exp(1j * ph) * gf[None, :]).sum(axis=1)
    return out * df / np.sqrt(1j * lam * z), up


def _rel(F, ref):
    c = np.vdot(ref, F) / np.vdot(ref, ref)
    return float(np.linalg.norm(F - c * ref) / np.linalg.norm(c * ref))


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    'on an astigmatic carrier the step past one of its foci is off its own '
    'paraxial model by more than 1e-3 while no guard reads it (an open '
    'limitation; the previous release gives the same numbers)'))
def test_an_astigmatic_step_past_its_x_focus_is_right_or_read():
    """A round Gaussian (w 3 mm) on an astigmatic carrier (R_x -100 mm,
    R_y -120 mm, NA 0.03), carried 103.5 mm, i.e. ten Rayleigh ranges past
    the x focus and before the y focus; N 128 on a window of 8 w.  Graded
    against the same model's own reference (the separable paraxial direct
    sum of the same input, kernel 'fresnel' on both sides), so the carrier's
    non-paraxial term is not part of the comparison.  MEASURED: 8.2e-3 off
    (the same at N 256), with no warning.  The correct behaviour asserted:
    within 1e-3 of its own paraxial model, or a warning."""
    lam, w, R, n = 1e-6, 3e-3, -0.1, 128
    Ry = 1.2 * R
    w0 = lam * abs(R) / (np.pi * w)
    z = abs(R) + 10 * np.pi * w0 * w0 / lam
    dx = 8 * w / n
    x = (np.arange(n) - n / 2) * dx
    g = np.exp(-x ** 2 / w ** 2)
    env = (g[:, None] * g[None, :]).astype(complex)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        # graded against a paraxial direct sum on purpose: the carrier's own
        # non-paraxial term is not what this test is about
        a = la.propagate_carrier_referenced(env, (R, Ry), z, lam, dx,
                                            gap_kernel='fresnel',
                                            on_paraxial_carrier='ignore')
    p = a.dx
    dxa, dya = (p if isinstance(p, tuple) else (p, p))
    xo = (np.arange(n) - n / 2) * float(dxa)
    yo = (np.arange(n) - n / 2) * float(dya)
    F = np.asarray(la.carrier_referenced_reconstruct(
        a.env, a.R, lam, float(dxa), float(dya)))
    ry, uy = _fresnel_1d(g, dx, z, yo, Ry, lam)
    rx, ux = _fresnel_1d(g, dx, z, xo, R, lam)
    # the reference's own self-check: twice the fine sampling
    ry2, _ = _fresnel_1d(g, dx, z, yo, Ry, lam, up=2 * uy)
    rx2, _ = _fresnel_1d(g, dx, z, xo, R, lam, up=2 * ux)
    ref = ry[:, None] * rx[None, :]
    assert _rel(ref, ry2[:, None] * rx2[None, :]) < 1e-6
    err = _rel(F, ref)
    assert err < 1e-3, err


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    'the envelope\'s own direction is not read: a beam pointed off its '
    'carrier is returned off the exact propagation with no warning (an open '
    'limitation; the previous release gives the same numbers)'))
def test_an_envelope_pointed_off_its_collimated_carrier_is_right_or_read():
    """A 20 um Gaussian pointed 0.05 rad by a phase ramp in its envelope, on
    a collimated carrier, carried 2 mm by the default public step; N 128.
    MEASURED against the exact angular spectrum of the same input (self-check
    3.8e-8): 8.0e-3 off, with no warning.  The correct behaviour asserted:
    within 1e-3 of the exact reference, or a warning."""
    from tests.unit import test_chain_y_pitch as TY
    lam = TY.LAM
    k = 2 * np.pi / lam
    n, w, tilt, z = 128, 20e-6, 0.05, 2e-3
    dx = 12 * w / n
    x = (np.arange(n) - n / 2) * dx
    gx = np.exp(-x ** 2 / w ** 2) * np.exp(1j * k * tilt * x)
    gy = np.exp(-x ** 2 / w ** 2)
    env = (gy[:, None] * gx[None, :]).astype(complex)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        cr = la.propagate_carrier_referenced(env, np.inf, z, lam, dx)
    p = cr.dx
    dxo, dyo = (p if isinstance(p, tuple) else (p, p))
    F = np.asarray(la.carrier_referenced_reconstruct(
        cr.env, cr.R, lam, float(dxo), float(dyo)))
    ref, sc = TY._exact_xy_parabolic_carrier(env, np.inf, z, dx, n,
                                             float(dxo), float(dyo))
    assert sc < 1e-6, sc
    err = _rel(F, ref)
    assert err < 1e-3, err


def test_fga_one_wave_of_spherical_aberration_is_off_by_its_measured_error():
    """Known limit, pinned at its measured value: a w 150 um Gaussian with one
    wave of spherical aberration at r = 2 w (low-NA singlet, 128 x 8 um, 5
    mm) is 5.93e-3 relative L2 off the split-step element (zero-padded
    reference), silently, every reading at least five times under its bar;
    the published code refused it (power gain 1.023 at its narrower width)."""
    pytest.importorskip('numba')
    n, dx, z, w = 128, 8e-6, 5e-3, 150e-6
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    r = np.sqrt(X ** 2 + Y ** 2) / (2 * w)
    E = (np.exp(-(X ** 2 + Y ** 2) / w ** 2) * np.exp(1j * 2 * np.pi * r ** 4)).astype(complex)
    p = la.make_singlet(R1=0.02, R2=-0.02, d=2e-3, glass='N-BK7', aperture=0.9e-3)
    pad = 3 * n // 2
    a = np.asarray(la.apply_real_lens(np.pad(E, pad), prescription=p, wavelength=1e-6, dx=dx))
    ref = np.asarray(la.angular_spectrum_propagate(a, z, 1e-6, dx))[pad:pad + n, pad:pad + n]
    # silent; every reading well under its bar (measured: stop 1.8e-6, grid
    # edge 1.3e-5, deflection 2.9e-5, Rayleigh-range ratio 2.0, power 0.99998)
    out, rec = _run_warned(lambda: la.apply_real_lens_fga(
        E, prescription=p, wavelength=1e-6, dx=dx, output_plane_distance=z), required=())
    from lumenairy.propagators import fga as _F
    _within(rec, T=(0.0, _F._FGA_CLIP_BAR / 5), fga_grid_edge_amplitude=(0.0, _F._FGA_GRID_EDGE_BAR / 5),
            fga_bend_D=(0.0, _F._FGA_BEND_BAR / 5), fga_rayleigh_ratio=(2 * _F._FGA_ZR_RATIO_MIN, 10.0),
            power_ratio_unscaled=(0.995, 1.005))
    out = np.asarray(out)
    err = float(np.linalg.norm(out - ref) / np.linalg.norm(ref))
    assert 5.4e-3 < err < 6.5e-3, err


def test_fga_tilted_beam_with_half_a_wave_of_spherical_aberration_is_off_by_its_measured_error():
    """Known limit, pinned at its measured value (not a pass / fail on the
    target): a w 140 um Gaussian tilted 3 mrad, carrying 0.5 wave of
    spherical aberration at r = 2 w, through an R +-25 mm singlet (2.5 mm,
    3 mm aperture), 128 x 10 um, 1 um, read 10 mm past it, is 3.44e-3
    relative L2 off the split-step element plus the exact angular spectrum
    (zero-padded 4x), with no reading near its bar (D 1.6e-5); the same beam
    is 3.94e-3 / 4.32e-3 / 5.94e-3 off at 40 / 60 / 75 mm (only the last is
    warned, for its output grid).  The 0.5-wave row of the published
    low-NA fixture (1.14e-3) is inside the target; this one is not."""
    pytest.importorskip('numba')
    n, dx, z, w, lam = 128, 10e-6, 10e-3, 140e-6, 1e-6
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    r2 = (X ** 2 + Y ** 2) / (2 * w) ** 2
    E = (np.exp(-(X ** 2 + Y ** 2) / w ** 2) * np.exp(1j * 2 * np.pi / lam * 3e-3 * X)
         * np.exp(1j * 2 * np.pi * 0.5 * r2 ** 2)).astype(complex)
    p = la.make_singlet(R1=0.025, R2=-0.025, d=2.5e-3, glass='N-BK7', aperture=3e-3)
    pad = 3 * n // 2
    a = np.asarray(la.apply_real_lens(np.pad(E, pad), prescription=p, wavelength=lam, dx=dx))
    ref = np.asarray(la.angular_spectrum_propagate(a, z, lam, dx))[pad:pad + n, pad:pad + n]
    out, rec = _run_warned(lambda: la.apply_real_lens_fga(
        E, prescription=p, wavelength=lam, dx=dx, output_plane_distance=z), required=())
    from lumenairy.propagators import fga as _F
    _within(rec, fga_bend_D=(0.0, _F._FGA_BEND_BAR / 5))
    err = float(np.linalg.norm(np.asarray(out) - ref) / np.linalg.norm(ref))
    assert 3.1e-3 < err < 3.8e-3, err


def test_auto_router_on_a_crossing_pair_through_a_fast_singlet_is_off_by_its_measured_error():
    """Known miss, pinned at its measured value: apply_real_lens_auto sends a
    pair of w 80 um beams at +-15 mrad through an R +-4 mm singlet (NA 0.33,
    128 x 4 um, 1 mm) to GBD, which returns it 3.74e-2 relative L2 off the
    split-step element (zero-padded 4x), power 0.929 of the reference,
    silently: the router does not read the pair as multi-valued and the GBD
    crossing-beam guard does not fire (the same on the published code)."""
    pytest.importorskip('numba')
    n, dx, z, lam = 128, 4e-6, 1e-3, 1e-6
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    g = np.exp(-(X ** 2 + Y ** 2) / (80e-6) ** 2)
    E = (g * (np.exp(1j * 2 * np.pi / lam * 15e-3 * X)
              + np.exp(-1j * 2 * np.pi / lam * 15e-3 * X))).astype(complex)
    p = la.make_singlet(R1=0.004, R2=-0.004, d=1.5e-3, glass='N-BK7', aperture=2.4e-3)
    pad = 3 * n // 2
    a = np.asarray(la.apply_real_lens(np.pad(E, pad), prescription=p, wavelength=lam, dx=dx))
    ref = np.asarray(la.angular_spectrum_propagate(a, z, lam, dx))[pad:pad + n, pad:pad + n]
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        out, method = la.apply_real_lens_auto(E, prescription=p, wavelength=lam, dx=dx,
                                              output_plane_distance=z, return_method=True)
    warned = [str(w.message)[:100] for w in wl if issubclass(w.category, RuntimeWarning)]
    out = np.asarray(out)
    err = float(np.linalg.norm(out - ref) / np.linalg.norm(ref))
    P = float(np.sum(np.abs(out) ** 2) / np.sum(np.abs(ref) ** 2))
    assert method == 'gbd' and not warned, (method, warned)
    assert 3.4e-2 < err < 4.1e-2, err
    assert 0.91 < P < 0.95, P


def _gbd_guard_value(name):
    for g in (la.last_numerics_fingerprint() or {}).get('guards') or []:
        if g.get('guard') == name:
            return g.get('value')
    raise FixtureCheckError(f'no {name} reading recorded')


@pytest.mark.parametrize('label', ['elliptical 220 x 60 um', 'decentred 250 um'])
@pytest.mark.xfail(
    strict=True, raises=AssertionError,
    reason='apply_real_lens_gbd on flat-wavefront inputs (96 x 10 um, low-NA singlet, '
           '5 mm): an elliptical 220 x 60 um Gaussian 1.2e-2 and a w 150 um one decentred '
           '250 um 9.9e-3 relative L2 off the split-step element (zero-padded reference), '
           'no reading refusing -- the same on the published code.  Reproducer: this test')
def test_gbd_flat_wavefront_inputs_reproduce_the_split_step_element(label):
    n, dx, z = 96, 10e-6, 5e-3
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    if label.startswith('elliptical'):
        E = np.exp(-X ** 2 / (220e-6) ** 2 - Y ** 2 / (60e-6) ** 2)
    else:
        E = np.exp(-((X - 250e-6) ** 2 + Y ** 2) / (150e-6) ** 2)
    E = E.astype(complex)
    p = la.make_singlet(R1=0.02, R2=-0.02, d=2e-3, glass='N-BK7', aperture=0.9e-3)
    pad = 3 * n // 2
    a = np.asarray(la.apply_real_lens(np.pad(E, pad), prescription=p, wavelength=1e-6, dx=dx))
    ref = np.asarray(la.angular_spectrum_propagate(a, z, 1e-6, dx))[pad:pad + n, pad:pad + n]
    # silent; the multi-beam reading far under its warning band (from 0.10)
    out, _ = _run_warned(lambda: la.apply_real_lens_gbd(
        E, prescription=p, wavelength=1e-6, dx=dx, output_plane_distance=z), required=())
    v = _gbd_guard_value('gbd:multi_congruence')
    if not 0.0 <= v <= 0.05:
        raise FixtureCheckError(f'multi-congruence reading {v} outside [0, 0.05]')
    out = np.asarray(out)
    err = float(np.linalg.norm(out - ref) / np.linalg.norm(ref))
    assert err < 3e-3, err
