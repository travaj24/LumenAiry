"""FGA: ``normalize_output='none'`` means none (conventions audit item 9).

User decision 2026-12-05: no rescaling by default for EVERY method.  FGA
defaulted to ``'none'`` but rescaled to the input power anyway -- even under an
explicit ``'none'``, with the numerics record saying ``'none'`` -- on two paths:
the auto sampler's near-collimated content-sizing path (H5; a collimated beam
into a fast lens) and ``momentum_sampling='adaptive'``.  These tests pin that
the unscaled field is returned, that ``'power'`` is exactly that field times
the recorded scale, and that the record says what was applied.

The physically right power on the content-sized path is a strict expected
failure: the unscaled power there is NOT the transmitted power and depends on
the pitch (measured on the fixture below, f ~ 6 mm, 2 mm aperture, w = 0.6 mm,
2.4 mm grid: P = 0.293 at N = 256, 0.134 at N = 384, 0.065 at N = 512, where
the traced element transmits 0.993-0.996).  Since review round 2 (C2) an
explicit or default 'none' on the content-sized and adaptive paths is REFUSED
(on_uncalibrated_scale, default 'error'); the tests that pin "'none' returns
the unscaled field" pass on_uncalibrated_scale='ignore'.

ASCII only.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

import lumenairy as la

pytest.importorskip('numba')

LAM = 1.31e-6


def _singlet(f, t, ap):
    nb = float(la.get_glass_index('N-BK7', LAM))
    R = 2.0 * (nb - 1.0) * f
    return la.make_singlet(R, -R, t, 'N-BK7', aperture=ap)


def _beam(N, span, w):
    dx = span / N
    x = (np.arange(N) - N // 2) * dx
    X, Y = np.meshgrid(x, x)
    return np.exp(-(X ** 2 + Y ** 2) / w ** 2).astype(np.complex128), dx, X, Y


def _run(E, dx, presc, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        out = np.asarray(la.apply_real_lens_fga(E, prescription=presc, wavelength=LAM,
                                                dx=dx, **kw))
    return out, (la.last_numerics_fingerprint() or {}).get('resolved', {})


def _P(a, E):
    return float(np.sum(np.abs(a) ** 2) / np.sum(np.abs(E) ** 2))


#: Lets a test evaluate the unscaled content-sized / adaptive field, which the
#: default refuses (on_uncalibrated_scale='error').
_SCALE_GUARD_OFF = {'on_uncalibrated_scale': 'ignore'}

# content-sized (H5) path: collimated beam into a fast lens
_FAST = dict(N=256, span=2.4e-3, w=0.6e-3, f=6e-3, ap=2e-3)


@pytest.mark.parametrize('explicit', [False, True])
def test_content_override_path_returns_the_unscaled_field(explicit):
    c = _FAST
    E, dx, _, _ = _beam(c['N'], c['span'], c['w'])
    presc = _singlet(c['f'], 2e-3, c['ap'])
    kw = dict(normalize_output='none') if explicit else {}
    n, rn = _run(E, dx, presc, **kw, **_SCALE_GUARD_OFF)
    p, rp = _run(E, dx, presc, normalize_output='power')
    assert rn['fga_content_override'] is True, rn          # the path under test ran
    assert rn['normalize_output_applied'] == 'none'
    assert rn['normalize_scale'] == 1.0
    # before: P == 1.000000000 under 'none' (rescaled anyway)
    assert abs(_P(n, E) - 1.0) > 1e-2, _P(n, E)
    assert rn['power_ratio_unscaled'] == pytest.approx(_P(n, E), rel=1e-12)
    # 'power' is exactly the unscaled field times the recorded scale
    assert rp['normalize_output_applied'] == 'power'
    assert abs(_P(p, E) - 1.0) < 1e-12
    np.testing.assert_allclose(p, n * rp['normalize_scale'], rtol=1e-12, atol=0.0)


def test_adaptive_momentum_sampling_returns_the_unscaled_field():
    E, dx, _, _ = _beam(192, 2.4e-3, 0.6e-3)
    presc = _singlet(6e-3, 2e-3, 2e-3)
    # on_power_gain='ignore': the unscaled adaptive field carries 1.63x the input
    # (uncalibrated scale), which the passivity guard refuses by default.
    n, rn = _run(E, dx, presc, momentum_sampling='adaptive', normalize_output='none',
                 on_power_gain='ignore', **_SCALE_GUARD_OFF)
    p, rp = _run(E, dx, presc, momentum_sampling='adaptive', normalize_output='power')
    assert rn['fga_momentum_sampling'] == 'adaptive'
    assert rn['normalize_output_applied'] == 'none'
    assert abs(_P(n, E) - 1.0) > 1e-2, _P(n, E)             # before: exactly 1
    np.testing.assert_allclose(p, n * rp['normalize_scale'], rtol=1e-12, atol=0.0)


def test_fga_vector_none_means_none_on_the_content_override_path():
    c = _FAST
    E, dx, _, _ = _beam(c['N'], c['span'], c['w'])
    Ev = np.stack([E, 0.3 * E])
    presc = _singlet(c['f'], 2e-3, c['ap'])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        out = np.asarray(la.apply_real_lens_fga_vector(Ev, prescription=presc,
                                                       wavelength=LAM, dx=dx,
                                                       **_SCALE_GUARD_OFF))
    r = (la.last_numerics_fingerprint() or {}).get('resolved', {})
    P = float(np.sum(np.abs(out) ** 2) / np.sum(np.abs(Ev) ** 2))
    assert r['normalize_output_applied'] == 'none' and r['fga_content_override'] is True
    assert abs(P - 1.0) > 1e-2, P
    assert r['power_ratio_unscaled'] == pytest.approx(P, rel=1e-12)


@pytest.mark.parametrize('kw', [{}, {'normalize_output': 'none'}])
def test_content_sized_path_refuses_none_by_default(kw):
    """Review round 2, C2: the default FGA call on a collimated beam into a fast
    lens returned a field with 0.065-0.29 of the right power (pitch dependent).
    It now refuses, naming the remedies, and records why."""
    from lumenairy._passivity import UncalibratedScaleError
    c = _FAST
    E, dx, _, _ = _beam(c['N'], c['span'], c['w'])
    presc = _singlet(c['f'], 2e-3, c['ap'])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(UncalibratedScaleError) as ei:
            la.apply_real_lens_fga(E, prescription=presc, wavelength=LAM, dx=dx, **kw)
    msg = str(ei.value)
    assert "normalize_output='power'" in msg and 'explicit p_max >=' in msg
    fp = getattr(ei.value, 'numerics_fingerprint', None) or la.last_numerics_fingerprint()
    assert fp['resolved']['normalize_output_applied'] == 'refused'
    g = [x for x in fp['guards'] if x['guard'] == 'fga:uncalibrated_scale'][-1]
    assert g['fired'] is True and g['value'] == 'content-sized' and g['disposition'] == 'error'


def test_content_sized_path_remedies_are_not_refused():
    """'power' and an explicit complete swarm (p_max at the beamlet floor) both
    run; the complete swarm's unscaled power is physical (0.9915 here, traced
    element 0.9926)."""
    from lumenairy.propagators import fga as F
    c = _FAST
    E, dx, _, _ = _beam(c['N'], c['span'], c['w'])
    presc = _singlet(c['f'], 2e-3, c['ap'])
    _run(E, dx, presc, normalize_output='power')
    floor = F._PMAX_BEAMLET_C / ((2 * np.pi / LAM) * 5.0 * dx)
    n, r = _run(E, dx, presc, p_max=floor)
    assert r['fga_content_override'] is False and r['normalize_output_applied'] == 'none'
    assert abs(_P(n, E) - 0.9926) < 1e-2


def test_adaptive_none_refused_and_warn_returns_with_a_warning():
    from lumenairy._passivity import UncalibratedScaleError
    E, dx, _, _ = _beam(192, 2.4e-3, 0.6e-3)
    presc = _singlet(6e-3, 2e-3, 2e-3)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(UncalibratedScaleError, match="momentum_sampling='uniform'"):
            la.apply_real_lens_fga(E, prescription=presc, wavelength=LAM, dx=dx,
                                   momentum_sampling='adaptive')
    with pytest.warns(RuntimeWarning, match='absolute power scale is not calibrated'):
        la.apply_real_lens_fga(E, prescription=presc, wavelength=LAM, dx=dx,
                               momentum_sampling='adaptive', on_uncalibrated_scale='warn',
                               on_power_gain='ignore')
    with pytest.raises(ValueError, match='on_uncalibrated_scale'):
        la.apply_real_lens_fga(E, prescription=presc, wavelength=LAM, dx=dx,
                               on_uncalibrated_scale='raise')


@pytest.mark.xfail(
    strict=True, raises=AssertionError,
    reason='FGA content-sized swarm (near-collimated input into a fast lens) is '
           'under-complete: unscaled power 0.293 / 0.194 / 0.134 / 0.093 / 0.065 at '
           'N = 256 / 320 / 384 / 448 / 512 (falls as dx^2.15) where the traced element '
           'transmits 0.993-0.996; before the change it was hidden by an automatic rescale '
           'to P = 1.  Ledger: STATUS_REFACTOR.md, package s1-maslov-norm, FINDING "FGA '
           'content-sized swarm"; review of s1-maslov-norm round 2, section 3.  Reproducer: '
           'larch reports/review_s1_maslov_norm/r2/r2_fga.py')
def test_content_override_unscaled_power_is_the_transmitted_power():
    """TARGET AND TOLERANCE, set on principle (review round 2, ruling C1): the
    target is the traced element's transmitted power (an independent
    reference that applies the clear aperture), and the tolerance is the
    spread between independent references -- not a bound moved to make a test
    pass.  Measured on this fixture: traced element 0.9926, FGA with an
    explicit complete momentum swarm (p_max = the beamlet completeness floor)
    0.9915, the in-aperture integral of the input 0.99625; FGA's own accuracy
    on this lens is ~1e-2 (0.9935 at N = 384), so the tolerance is 1e-2.  The
    round-1 bound (1e-3 against the in-aperture integral) would have kept
    failing after a correct fix (the review's mutation check: 4.7e-3)."""
    c = _FAST
    E, dx, X, Y = _beam(c['N'], c['span'], c['w'])
    presc = _singlet(c['f'], 2e-3, c['ap'])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        ref = np.asarray(la.apply_real_lens_traced(E, prescription=presc, wavelength=LAM,
                                                   dx=dx, ray_subsample=4))
    T = _P(ref, E)
    n, _ = _run(E, dx, presc, normalize_output='none', **_SCALE_GUARD_OFF)
    assert abs(_P(n, E) - T) < 1e-2, f'P {_P(n, E):.5f} vs the traced reference {T:.5f}'


@pytest.mark.parametrize('p_max,expected', [(0.00366, 0.2925), (0.005, 0.593)])
def test_explicit_p_max_below_the_completeness_floor_is_refused(p_max, expected):
    """Review round 3, B1: the refusal judges the SWARM, not who chose it.  An
    EXPLICIT p_max below 0.75 of the beamlet completeness floor (0.0133 here)
    returned the same wrong power silently (measured 0.2925 / 0.593 where the
    traced element transmits 0.9926).  Criterion and convergence table:
    ``fga.PMAX_COMPLETE_FRACTION`` (from 0.75 of the floor up the unscaled
    power sits on its plateau to <= 1.1e-3; at 0.70 it is 4e-3 low, at 0.5
    0.13 low)."""
    from lumenairy._passivity import UncalibratedScaleError
    from lumenairy.propagators import fga as F
    assert F.PMAX_COMPLETE_FRACTION == 0.75
    c = _FAST
    E, dx, _, _ = _beam(c['N'], c['span'], c['w'])
    presc = _singlet(c['f'], 2e-3, c['ap'])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(UncalibratedScaleError, match='under-complete'):
            la.apply_real_lens_fga(E, prescription=presc, wavelength=LAM, dx=dx, p_max=p_max)
    g = [x for x in la.last_numerics_fingerprint()['guards']
         if x['guard'] == 'fga:uncalibrated_scale'][-1]
    assert g['value'] == 'under-complete' and g['detail']['p_max_over_floor'] < 0.75
    n, _ = _run(E, dx, presc, p_max=p_max, **_SCALE_GUARD_OFF)
    assert _P(n, E) == pytest.approx(expected, abs=2e-3)      # what it would have returned


def test_the_printed_p_max_remedy_is_accepted_when_passed_back():
    """Review round 4, B5: the refusal printed "explicit p_max >= 0.01" (0.75 x
    the floor 0.013344 = 0.010008, rounded to nearest), and p_max=0.01 is
    itself refused (ratio 0.7494).  The message now prints the value rounded
    UP to 3 significant figures, 0.0101, and that value runs."""
    import re

    from lumenairy._passivity import UncalibratedScaleError
    from lumenairy.propagators import fga as F
    c = _FAST
    E, dx, _, _ = _beam(c['N'], c['span'], c['w'])
    presc = _singlet(c['f'], 2e-3, c['ap'])
    floor = F._PMAX_BEAMLET_C / ((2 * np.pi / LAM) * (5.0 * dx))
    assert floor == pytest.approx(0.013344, rel=1e-4)
    msgs = []
    for p_max in (0.005, 0.01):                   # 0.01: the old printed remedy
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            with pytest.raises(UncalibratedScaleError, match='under-complete') as ei:
                la.apply_real_lens_fga(E, prescription=presc, wavelength=LAM, dx=dx,
                                       p_max=p_max)
        msgs.append(str(ei.value))
    printed = [re.search(r'explicit p_max >= (\S+) ', m).group(1) for m in msgs]
    assert printed == ['0.0101', '0.0101'], printed
    assert '0.7494 of the beamlet completeness floor' in msgs[1]
    n, r = _run(E, dx, presc, p_max=float(printed[0]))
    assert r['normalize_output_applied'] == 'none'
    g = [x for x in la.last_numerics_fingerprint()['guards']
         if x['guard'] == 'fga:uncalibrated_scale'][-1]
    assert g['fired'] is False and g['detail']['p_max_over_floor'] > 0.75
    assert abs(_P(n, E) - 0.9926) < 1e-2           # complete swarm: physical power


@pytest.mark.parametrize('floor', [0.013344, 1.0e-2, 3.0e-3, 0.4, 7.5e-6])
def test_the_printed_remedy_is_the_smallest_passing_3_figure_value(floor):
    """Guard-level (no propagation): the printed value passes the guard's own
    comparison, it is at most one unit in the third significant figure above
    0.75 x floor, and the value one unit below it is refused.  Includes floors
    where 0.75 x floor is itself a 3-figure number (1e-2 -> 0.0075 is AT the
    bound, refused, so 0.00751 is printed)."""
    from lumenairy.propagators import fga as F
    s = F._pmax_remedy(floor)
    v = float(s)
    thr = 0.75 * floor
    step = 10.0 ** (np.floor(np.log10(thr)) - 2)
    assert not F._pmax_refused(v, floor)
    assert thr < v <= thr + 1.0001 * step
    assert F._pmax_refused(float(f'{v - step:.3g}'), floor)


def test_the_bound_is_inclusive_at_exactly_three_quarters_of_the_floor():
    """Review round 4, B5: 0.75 x floor was refused or accepted depending on one
    ulp of round-off.  The bound is now inclusive and stated so ("at or below
    0.75 of the floor is refused"): 0.75 x floor however it is rounded is
    refused, 0.75 (1 + 1e-9) x floor runs.  Guard-level call, no propagation."""
    from lumenairy._passivity import UncalibratedScaleError
    from lumenairy.propagators import fga as F
    w0 = 5.0 * (2.4e-3 / 256)
    floor = F._PMAX_BEAMLET_C / ((2.0 * np.pi / LAM) * w0)
    at = 0.75 * floor
    for p in (at, np.nextafter(at, 0.0), np.nextafter(at, 1.0), at * (1 + 5e-13)):
        with pytest.raises(UncalibratedScaleError, match='at or below 0.75'):
            F._fga_uncalibrated_scale_guard('none', False, 'uniform', 'error', LAM, w0, p,
                                            'test')
    F._fga_uncalibrated_scale_guard('none', False, 'uniform', 'error', LAM, w0,
                                    at * (1 + 1e-9), 'test')


@pytest.mark.parametrize('frac', [0.8, 1.0])
def test_explicit_p_max_above_the_threshold_runs_and_is_physical(frac):
    """At 0.8 / 1.0 of the floor the swarm is complete: not refused, and the
    unscaled power is the transmitted power (traced element 0.9926) within 1e-2."""
    from lumenairy.propagators import fga as F
    c = _FAST
    E, dx, _, _ = _beam(c['N'], c['span'], c['w'])
    presc = _singlet(c['f'], 2e-3, c['ap'])
    floor = F._PMAX_BEAMLET_C / ((2 * np.pi / LAM) * 5.0 * dx)
    n, r = _run(E, dx, presc, p_max=frac * floor)
    assert r['normalize_output_applied'] == 'none'
    assert abs(_P(n, E) - 0.9926) < 1e-2

