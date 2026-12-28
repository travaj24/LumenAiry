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

FIXTURE MOVED.  The f ~ 6 mm, 2 mm-aperture
fixture above is now refused by default for a reason that is not this file's
subject: its stop cuts the w 0.6 mm beam (stop reading 4.0e-3, bar 4.7e-5),
and the content-sized swarm there is 0.51 relative L2 off in SHAPE after the
best complex scale, on this tree and the published one alike (so
normalize_output='power' was never a remedy; the refusal no longer names it).
These tests now run a w 0.6 mm beam on 384 x 9.375 um (the same pitch, so the
same beamlet floor 0.013344 and printed remedy) through an f ~ 50 mm singlet
with a 3.2 mm aperture: stop reading 7.9e-7, grid edge 1.4e-4, deflection
7.2e-5; the traced element transmits 1.0000; the content-sized swarm carries
0.53 of the power the geometry passes, which the power balance now refuses
too (PowerLossError), shape 5.8e-3 after the best complex scale; a complete
swarm (p_max at 0.76 - 1.0 of the floor) 0.9991 - 0.9995, shape 1.0e-3,
against the split-step element converged to 1.1e-4.

The tests whose subject is the bookkeeping -- what 'none' / 'power' return
and record, not whether the field is right -- run the refused content-sized
swarm with the power balance on 'warn' and assert its warning; no assertion
in them is on the field's values.  test_content_sized_path_refuses_none_by_default
and test_content_sized_power_is_refused_by_the_power_balance pin that the
default calls are refused.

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

# content-sized (H5) path: a near-collimated beam (see the module docstring)
_FAST = dict(N=384, span=3.6e-3, w=0.6e-3, f=50e-3, ap=3.2e-3)
#: the power balance refuses the content-sized swarm (0.53 of the power the
#: geometry passes); the bookkeeping tests run it on 'warn' and assert the warning
_BALANCE_WARN = {'on_power_gain': 'warn'}
#: the traced element's transmitted power on _FAST (measured, ray_subsample 4)
_T_TRACED = 1.0000


def _run_warned(E, dx, presc, **kw):
    """_run with the power balance on 'warn', asserting that it warned."""
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        out = np.asarray(la.apply_real_lens_fga(E, prescription=presc, wavelength=LAM,
                                                dx=dx, **_BALANCE_WARN, **kw))
    assert any("of the power the element's own geometry passes" in str(r.message)
               for r in rec), [str(r.message)[:80] for r in rec]
    return out, (la.last_numerics_fingerprint() or {}).get('resolved', {})


@pytest.mark.parametrize('explicit', [False, True])
def test_content_override_path_returns_the_unscaled_field(explicit):
    c = _FAST
    E, dx, _, _ = _beam(c['N'], c['span'], c['w'])
    presc = _singlet(c['f'], 2e-3, c['ap'])
    kw = dict(normalize_output='none') if explicit else {}
    n, rn = _run_warned(E, dx, presc, **kw, **_SCALE_GUARD_OFF)
    p, rp = _run_warned(E, dx, presc, normalize_output='power', **_SCALE_GUARD_OFF)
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
    # 288 x 12.5 um (the pitch of the earlier 192 x 2.4 mm fixture), f ~ 50 mm
    E, dx, _, _ = _beam(288, 3.6e-3, 0.6e-3)
    presc = _singlet(50e-3, 2e-3, 3.2e-3)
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
    # the vector entry does not judge the power balance's loss side (its
    # transport keeps no beamlet power budget), so the
    # content-sized swarm runs here with only the scale refusal set aside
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
    """An explicit complete swarm (p_max at the beamlet floor) runs and its
    unscaled power is physical (measured 0.9995, traced element 1.0000)."""
    from lumenairy.propagators import fga as F
    c = _FAST
    E, dx, _, _ = _beam(c['N'], c['span'], c['w'])
    presc = _singlet(c['f'], 2e-3, c['ap'])
    floor = F._PMAX_BEAMLET_C / ((2 * np.pi / LAM) * 5.0 * dx)
    n, r = _run(E, dx, presc, p_max=floor)
    assert r['fga_content_override'] is False and r['normalize_output_applied'] == 'none'
    assert abs(_P(n, E) - _T_TRACED) < 1e-2


def test_content_sized_power_is_refused_by_the_power_balance():
    """normalize_output='power' rescales the same under-complete swarm, whose
    shape is off too (5.8e-3 here after the best complex scale, 0.51 on the
    earlier f ~ 6 mm fixture on this tree and the published one): it is no
    remedy: the under-completeness refusal now refuses it before the
    transport, as it refuses 'none'; with that set aside the power balance
    refuses it too (0.53 of the power the geometry passes); the refusal does
    not name 'power' as a remedy."""
    from lumenairy._passivity import PowerLossError, UncalibratedScaleError
    c = _FAST
    E, dx, _, _ = _beam(c['N'], c['span'], c['w'])
    presc = _singlet(c['f'], 2e-3, c['ap'])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(UncalibratedScaleError, match="normalize_output='power' only"):
            la.apply_real_lens_fga(E, prescription=presc, wavelength=LAM, dx=dx,
                                   normalize_output='power')
        with pytest.raises(PowerLossError, match=r'carries 0\.53'):
            la.apply_real_lens_fga(E, prescription=presc, wavelength=LAM, dx=dx,
                                   normalize_output='power', **_SCALE_GUARD_OFF)
        with pytest.raises(UncalibratedScaleError) as ei:
            la.apply_real_lens_fga(E, prescription=presc, wavelength=LAM, dx=dx)
    assert "normalize_output='power' does not fix it" in str(ei.value)


def test_adaptive_none_refused_and_warn_returns_with_a_warning():
    from lumenairy._passivity import UncalibratedScaleError
    E, dx, _, _ = _beam(288, 3.6e-3, 0.6e-3)
    presc = _singlet(50e-3, 2e-3, 3.2e-3)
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
           'to P = 1.  On the current fixture (f ~ 50 mm, 384 x 9.375 um): 0.53 against the '
           'traced 1.0000.  Ledger: STATUS_REFACTOR.md, package s1-maslov-norm, FINDING "FGA '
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
    # the power balance would refuse the under-complete swarm (PowerLossError);
    # set aside here to measure the defect itself
    n, _ = _run(E, dx, presc, normalize_output='none', on_power_gain='ignore',
                **_SCALE_GUARD_OFF)
    assert abs(_P(n, E) - T) < 1e-2, f'P {_P(n, E):.5f} vs the traced reference {T:.5f}'


@pytest.mark.parametrize('p_max,expected', [(0.00366, 0.458), (0.005, 0.771)])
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
    # with the scale refusal set aside the power balance refuses it as well,
    # reading what it would have returned (0.2925 / 0.593 on the earlier
    # f ~ 6 mm fixture)
    import re

    from lumenairy._passivity import PowerLossError
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(PowerLossError) as pl:
            la.apply_real_lens_fga(E, prescription=presc, wavelength=LAM, dx=dx,
                                   p_max=p_max, **_SCALE_GUARD_OFF)
    got = float(re.search(r'carries (\S+) of the power', str(pl.value)).group(1))
    assert got == pytest.approx(expected, abs=2e-3)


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
    assert abs(_P(n, E) - _T_TRACED) < 1e-2        # complete swarm: physical power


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
    unscaled power is the transmitted power (traced element 1.0000) within 1e-2."""
    from lumenairy.propagators import fga as F
    c = _FAST
    E, dx, _, _ = _beam(c['N'], c['span'], c['w'])
    presc = _singlet(c['f'], 2e-3, c['ap'])
    floor = F._PMAX_BEAMLET_C / ((2 * np.pi / LAM) * 5.0 * dx)
    n, r = _run(E, dx, presc, p_max=frac * floor)
    assert r['normalize_output_applied'] == 'none'
    assert abs(_P(n, E) - _T_TRACED) < 1e-2



def _split_step_2x(E, dx, presc):
    """The split-step element on a 2x band-limited grid (converged to 1.1e-4
    on _FAST against a 4x one)."""
    n = E.shape[0]
    S = np.fft.fftshift(np.fft.fft2(E))
    P = np.zeros((2 * n, 2 * n), complex)
    P[n // 2:n // 2 + n, n // 2:n // 2 + n] = S
    a = np.asarray(la.apply_real_lens(np.fft.ifft2(np.fft.ifftshift(P)) * 4,
                                      prescription=presc, wavelength=LAM, dx=dx / 2))
    S = np.fft.fftshift(np.fft.fft2(a))
    return np.fft.ifft2(np.fft.ifftshift(S[n // 2:n // 2 + n, n // 2:n // 2 + n])) / 4


@pytest.mark.parametrize('entry', ['scalar', 'coarse_stride', 'vector', 'adaptive'])
@pytest.mark.parametrize('norm', ['power', 'none'])
def test_an_under_complete_swarm_is_refused_on_every_entry_and_normalisation(entry, norm):
    """The content-sized swarm is under-complete (p_max 0.29 of the beamlet
    completeness floor here): its shape is wrong as well as its power (5.8e-3
    relative L2 after the best complex scale on this fixture, 0.51 on an
    f ~ 6 mm singlet), so it is refused whatever normalize_output asks for, on
    the scalar entry, its coarse-trace path and the vector entry alike, naming
    the complete swarm.  'warn' runs it with the warning."""
    from lumenairy._passivity import UncalibratedScaleError
    c = _FAST
    E, dx, _, _ = _beam(c['N'], c['span'], c['w'])
    presc = _singlet(c['f'], 2e-3, c['ap'])
    kw = dict(prescription=presc, wavelength=LAM, dx=dx, normalize_output=norm)
    if entry == 'coarse_stride':
        kw['coarse_stride'] = 2
    if entry == 'adaptive':
        kw['momentum_sampling'] = 'adaptive'
    fn = la.apply_real_lens_fga
    field = E
    if entry == 'vector':
        fn = la.apply_real_lens_fga_vector
        field = np.stack([E, 0.3 * E])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(UncalibratedScaleError, match=r'explicit p_max >= 0\.0101') as ei:
            fn(field, **kw)
    assert 'content' in str(ei.value)
    g = [x for x in la.last_numerics_fingerprint()['guards']
         if x['guard'] == 'fga:uncalibrated_scale'][-1]
    assert g['fired'] is True and g['detail']['p_max_over_floor'] < 0.75 / 2


def test_a_complete_swarm_on_the_same_fixture_is_accurate():
    """The remedy the refusal names, p_max at the beamlet completeness floor,
    on the same input: within the 3e-3 target of the split-step element
    (measured: see the bar)."""
    from lumenairy.propagators import fga as F
    c = _FAST
    E, dx, _, _ = _beam(c['N'], c['span'], c['w'])
    presc = _singlet(c['f'], 2e-3, c['ap'])
    floor = F._PMAX_BEAMLET_C / ((2 * np.pi / LAM) * 5.0 * dx)
    n, r = _run(E, dx, presc, p_max=floor)
    ref = _split_step_2x(E, dx, presc)
    err = float(np.linalg.norm(n - ref) / np.linalg.norm(ref))
    assert err < 3e-3, err
