"""Passivity guard: Maslov and FGA refuse an output with more power than the input.

A passive (lossless, reflection-free) element cannot return more power than it
was given.  ``on_power_gain`` (default ``'error'``) refuses an UNSCALED output
power above ``1 + PASSIVITY_MARGIN`` (1e-2) of the input, whichever
``normalize_output`` was asked for; ``'warn'`` returns it with a warning,
``'ignore'`` records only.  The cases the guard turns into refusals, measured
(review of package s1-maslov-norm):

* Maslov uniform quadrature on a small chart: 2.64x (converged in n_v2);
* Maslov uniform quadrature on an under-resolved chart: 22.3x at n_v2 = 24;
* Maslov on an identity leg (one air/air flat): 3.1x at 0.1 mm behind it
  ('auto'), 2e277 relative at 0 mm (stationary phase);
* FGA, a beam 15 mrad off axis on a coarse grid: 1.46x.

The margin is justified in ``lumenairy/_passivity.py`` from the measured
on-axis and unit-fixture evaluator errors (largest accepted over-shoot
0.93 %).

ASCII only.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

import lumenairy as la
from lumenairy._passivity import PASSIVITY_MARGIN, PowerGainError

LAM = 1.31e-6


def _tiny_quadrature():
    N, dx = 48, 4.0e-6
    x = (np.arange(N) - N / 2) * dx
    E = np.exp(-(x[None, :] ** 2 + x[:, None] ** 2) / (40e-6) ** 2).astype(np.complex128)
    rx = la.make_singlet(6e-3, -6e-3, 0.7e-3, 'N-BK7', aperture=1.5e-4)
    kw = dict(prescription=rx, wavelength=1.0e-6, dx=dx, integration_method='quadrature',
              n_v2=16, poly_order=3, ray_field_samples=8, ray_pupil_samples=8)
    return E, kw


def _guard(name):
    fp = la.last_numerics_fingerprint() or {}
    hits = [g for g in fp.get('guards', []) if g.get('guard') == name]
    assert hits, f'guard {name!r} not recorded: {fp.get("guards")}'
    return hits[-1]


def _identity(N=256, dx=10e-6, w=0.25e-3):
    x = (np.arange(N) - N // 2) * dx
    E = np.exp(-(x[None, :] ** 2 + x[:, None] ** 2) / w ** 2).astype(np.complex128)
    rx = {'surfaces': [{'radius': np.inf, 'conic': 0.0, 'glass_before': 'air',
                        'glass_after': 'air'}],
          'thicknesses': [], 'aperture_diameter': 8e-3, 'name': 'identity'}
    return E, rx, dx


def test_margin_is_the_stated_value():
    assert PASSIVITY_MARGIN == 1e-2


@pytest.mark.parametrize('norm', ['none', 'power'])
def test_maslov_quadrature_gain_is_refused_by_default(norm):
    """2.64x on the small chart; refused whatever normalize_output asks for
    (a 'power' rescale would hide it)."""
    E, kw = _tiny_quadrature()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(PowerGainError, match='passive element cannot return more'):
            la.apply_real_lens_maslov(E, normalize_output=norm, **kw)
    assert issubclass(PowerGainError, ValueError)


def test_maslov_quadrature_gain_warn_and_ignore_are_recorded():
    E, kw = _tiny_quadrature()
    p_in = float(np.sum(np.abs(E) ** 2))
    with pytest.warns(RuntimeWarning, match='passive element'):
        out = np.asarray(la.apply_real_lens_maslov(E, on_power_gain='warn', **kw))
    g = _guard('maslov:power_gain')
    ratio = float(np.sum(np.abs(out) ** 2)) / p_in
    assert g['fired'] is True and g['disposition'] == 'warn'
    assert g['value'] == pytest.approx(ratio, rel=1e-12) and ratio > 2.0
    assert g['threshold'] == pytest.approx(1.0 + PASSIVITY_MARGIN)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        la.apply_real_lens_maslov(E, on_power_gain='silent', **kw)   # alias of ignore
    assert not [w for w in rec if 'passive element' in str(w.message)]
    g = _guard('maslov:power_gain')
    assert g['fired'] is True and g['disposition'] == 'ignore'
    assert la.last_numerics_fingerprint()['params']['on_power_gain'] == 'silent'


def test_maslov_policy_is_validated():
    E, kw = _tiny_quadrature()
    with pytest.raises(ValueError, match='on_power_gain'):
        la.apply_real_lens_maslov(E, on_power_gain='raise', **kw)


def test_maslov_sound_call_is_not_refused_and_is_recorded():
    E, kw = _tiny_quadrature()
    kw['integration_method'] = 'stationary_phase'
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        la.apply_real_lens_maslov(E, **kw)
    g = _guard('maslov:power_gain')
    assert g['fired'] is False and g['disposition'] == 'error' and g['value'] < 1.0


def test_maslov_vector_legs_are_guarded():
    E, kw = _tiny_quadrature()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(PowerGainError):
            la.apply_real_lens_maslov_vector(np.stack([E, 0.5 * E]), **kw)


@pytest.mark.parametrize('integ,z,expected', [
    ('auto', 1e-4, '3.1x'), ('stationary_phase', 0.0, '2e277 relative')])
def test_maslov_identity_leg_gain_is_refused(integ, z, expected):
    # The chart is stated as the field-sized one (the element's own
    # statistic, bit for bit): the subject is the refusal of a call that
    # gains power.  By default the 'auto' call's chart is now widened to four
    # Fresnel widths of the kernel (a chart of three widths measured 0.988 of
    # the power, 6.0e-3 off, instead of 3.1x), and the raised count takes
    # minutes.
    from lumenairy.elements.lenses_maslov import _measured_input_na
    E, rx, dx = _identity()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(PowerGainError):
            la.apply_real_lens_maslov(
                E, prescription=rx, wavelength=LAM, dx=dx,
                integration_method=integ, output_plane_distance=z,
                input_na=_measured_input_na(E, LAM, dx, dx, E.shape[0])[0])


@pytest.mark.slow
def test_maslov_under_resolved_quadrature_is_refused():
    """The n1 fixture (f ~ 100 mm singlet, 12 mm aperture, N 192): 22.3x at
    n_v2 = 24 and 6.69x at 48 are refused; 96 (0.99984) is not."""
    from tests.unit.test_audit_lens_models_2026_07 import _MASLOV_KW, _gauss, _singlet
    E = _gauss(192, 70e-6)
    kw = dict(prescription=_singlet(), wavelength=LAM, dx=70e-6,
              integration_method='quadrature', **dict(_MASLOV_KW))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for nv in (24, 48):
            with pytest.raises(PowerGainError):
                la.apply_real_lens_maslov(E, **dict(kw, n_v2=nv))


def _fga_tilted():
    pytest.importorskip('numba')
    nb = float(la.get_glass_index('N-BK7', LAM))
    R = 2.0 * (nb - 1.0) * 30e-3
    presc = la.make_singlet(R, -R, 2e-3, 'N-BK7', aperture=2.5e-3)
    N, dx = 256, 2.6e-3 / 256
    x = (np.arange(N) - N // 2) * dx
    k = 2 * np.pi / LAM
    E = (np.exp(-(x[None, :] ** 2 + x[:, None] ** 2) / (30e-3 / 64) ** 2)
         * np.exp(1j * k * 0.015 * x[None, :])).astype(np.complex128)
    return E, presc, dx


#: The tilted fixture and the wide one below read a deflection D of 1.20e-4
#: (bar 2.2e-4, a warning).  These tests are about the power balance, so
#: their calls state the deflection reading's default ('warn') and pin D to
#: its measured band, which keeps each fixture the same call.
_BEND = dict(on_ray_bending='warn')


def _bend_bounded():
    D = (la.last_numerics_fingerprint() or {}).get('resolved', {}).get('fga_bend_D')
    assert D is not None and 1.1e-4 < D < 1.3e-4, D


def _released_fga_spacing(monkeypatch):
    """The FGA momentum spacing as released (0.008, without the replica
    bound ``wavelength / (6.8 w0)`` that now keeps the tilted fixture below
    passive): the guard still needs a call that gains to be exercised."""
    from lumenairy.propagators import fga
    monkeypatch.setattr(fga, '_DP_REPLICA_FACTOR', 1e-12)


def test_fga_tilted_gain_is_refused_by_default(monkeypatch):
    """f/32 singlet, w 0.47 mm, 15 mrad, N 256, at the released momentum
    spacing: unscaled 1.457x.  (At the default spacing the same call is
    passive -- the replica bound removed the gain.)"""
    _released_fga_spacing(monkeypatch)
    E, presc, dx = _fga_tilted()
    with pytest.raises(PowerGainError, match='passive element'):
        la.apply_real_lens_fga(E, prescription=presc, wavelength=LAM, dx=dx, **_BEND)
    _bend_bounded()
    with pytest.warns(RuntimeWarning, match='passive element'):
        la.apply_real_lens_fga(E, prescription=presc, wavelength=LAM, dx=dx,
                               on_power_gain='warn', **_BEND)
    _bend_bounded()
    g = _guard('fga:power_gain')
    assert g['fired'] is True and 1.4 < g['value'] < 1.5


def test_fga_vector_is_guarded(monkeypatch):
    _released_fga_spacing(monkeypatch)
    E, presc, dx = _fga_tilted()
    with pytest.raises(PowerGainError):
        la.apply_real_lens_fga_vector(np.stack([E, 0.2 * E]), prescription=presc,
                                      wavelength=LAM, dx=dx, **_BEND)
    _bend_bounded()


def test_fga_adaptive_power_is_recorded_not_judged():
    """The adaptive swarm's unscaled scale is uncalibrated by design (1.4-1.7x
    on smooth beams); with 'power' asked for it is recorded as not judged,
    with 'none' (the unscaled field is returned) it is judged."""
    pytest.importorskip('numba')
    nb = float(la.get_glass_index('N-BK7', LAM))
    R = 2.0 * (nb - 1.0) * 30e-3
    presc = la.make_singlet(R, -R, 2e-3, 'N-BK7', aperture=2.5e-3)
    N, dx = 256, 2.6e-3 / 256
    x = (np.arange(N) - N // 2) * dx
    E = np.exp(-(x[None, :] ** 2 + x[:, None] ** 2) / (30e-3 / 64) ** 2).astype(np.complex128)
    la.apply_real_lens_fga(E, prescription=presc, wavelength=LAM, dx=dx,
                           momentum_sampling='adaptive', normalize_output='power', **_BEND)
    _bend_bounded()
    g = _guard('fga:power_gain')
    assert g['fired'] is None and g['value'] > 1.0 + PASSIVITY_MARGIN
    # 'none' on the adaptive swarm is refused first by on_uncalibrated_scale
    # (test_fga_none_means_none.py); with that guard recording only, the
    # passivity guard judges the 1.4-1.7x unscaled power and refuses it.
    with pytest.raises(PowerGainError):
        la.apply_real_lens_fga(E, prescription=presc, wavelength=LAM, dx=dx,
                               momentum_sampling='adaptive', on_uncalibrated_scale='ignore',
                               **_BEND)
    _bend_bounded()


def test_a_refused_call_records_what_happened():
    """Record gap (review round 2): a refused call carried an empty resolved
    entry.  It now says nothing was applied, by which guard, and the ratio."""
    E, kw = _tiny_quadrature()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(PowerGainError) as ei:
            la.apply_real_lens_maslov(E, **kw)
    fp = getattr(ei.value, 'numerics_fingerprint', None) or la.last_numerics_fingerprint()
    r = fp['resolved']
    assert r['normalize_output_applied'] == 'refused'
    assert r['refused_by'] == 'maslov:power_gain' and r['power_ratio_unscaled'] > 2.0


def test_fold_split_records_the_composite_power_ratio():
    """Record gap (review round 2): a fold_split call had no top-level ratio,
    only its legs.  The window fixture of test_v5_21_maslov_jax_caustic."""
    from tests.unit.test_v5_21_maslov_jax_caustic import _folded_rx
    N, dx = 80, 5e-6
    xs = (np.arange(N) - N // 2) * dx
    E = np.exp(-(xs[None, :] ** 2 + xs[:, None] ** 2) / (2.0e-3) ** 2).astype(np.complex128)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        # the 2 mm beam fills the 0.4 mm grid; this test checks the record
        out = np.asarray(la.apply_real_lens_maslov(
            E, prescription=_folded_rx(float('inf')), wavelength=0.633e-6, dx=dx,
            integration_method='auto', fold_split=True, on_resample='warn'))
    assert any(issubclass(m.category, RuntimeWarning)
               and 'OUTSIDE THE SAMPLED FIELD' in str(m.message) for m in rec)
    r = la.last_numerics_fingerprint()['resolved']
    ratio = float(np.sum(np.abs(out) ** 2) / np.sum(np.abs(E) ** 2))
    assert r['fold_split_legs'] == 3
    assert r['normalize_output_applied'] == 'none (per leg)'
    assert r['power_ratio_unscaled'] == pytest.approx(ratio, rel=1e-12)
    assert r['fold_split_power_ratio'] == pytest.approx(ratio, rel=1e-12)
