"""apply_real_lens_traced in the CHAIN configuration (ray_density + 'remap'
+ 'full', explicit carrier) must be LINEAR in the input field and must not
attenuate a residual tilt the carrier does not absorb.

Before 2026-12-04 the element transported |E_in| and the residual UNIT
PHASOR separately, both bilinearly sampled, and renormalised the phasor --
not linear, and lossy for any residual tilt: two beams +-2.85 mrad about the
carrier on a 102 um grid (4.5 samples per residual fringe) kept 0.743 of
their power and T(E1+E2) differed from T(E1)+T(E2) by 16.7 % (relative L2).
A traced CHAIN carrying several beams against one carrier (an emitter array)
lost power group by group this way.  ``remap_interp='field'`` transports the
complex residual field with a B-spline instead -- since 2026-12-05 (audit D4)
the shared QUINTIC (lumenairy._math.complex_resample), a fixed order, so the
default transport is exactly linear AND keeps the residual tilt's power
(cubic: 0.9857 on this fixture).
See validation/probe_fastpath_field_curvature/traced_linearity.py.
"""
import re
import warnings

import numpy as np
import pytest

import lumenairy as la

LAM = 1.31e-6
TH = 2.85e-3
W = 6.0e-3
X0 = 1.5e-3
N, DX = 448, 102e-6
KW = dict(amplitude_model='ray_density', preserve_input_phase='remap',
          remap_sampling='full', ray_subsample=1, on_noncollimated='ignore')
# The complex resampler's verdict on this fixture's read: site and cause.
INTERP = (r'^apply_real_lens_traced: the complex residual is under-resolved'
          r'(?s:.*)Most of it is lost by the INTERPOLATOR')


def _lens():
    n = la.get_glass_index('N-BK7', LAM)
    R = 2 * (n - 1) * 0.2
    return la.make_singlet(R, -R, 6e-3, 'N-BK7', aperture=50e-3)


def _beam(L, x0):
    x = (np.arange(N) - N // 2) * DX
    k = 2 * np.pi / LAM
    g = np.exp(-((x - x0) ** 2) / W ** 2) * np.exp(1j * k * L * x)
    gy = np.exp(-(x ** 2) / W ** 2)
    return (gy[:, None] * g[None, :]).astype(np.complex128)


def _T(E, quintic=True, warns=None, **kw):
    """``warns``: a pattern a RuntimeWarning of the call must match."""
    import lumenairy.elements._lens_traced as LT
    old = LT.REMAP_RESIDUAL_QUINTIC
    LT.REMAP_RESIDUAL_QUINTIC = quintic
    try:
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter('always')
            out = np.asarray(la.apply_real_lens_traced(
                E, prescription=_lens(), wavelength=LAM, dx=DX,
                carrier=la.TiltedCarrier(np.inf, 0.0, 0.0), **KW, **kw))
    finally:
        LT.REMAP_RESIDUAL_QUINTIC = old
    if warns is not None:
        assert any(issubclass(m.category, RuntimeWarning)
                   and re.search(warns, str(m.message)) for m in rec), warns
    return out


def _P(F):
    return float(np.sum(np.abs(F) ** 2))


@pytest.fixture(scope='module')
def fields():
    """The DEFAULT path (quintic field transport)."""
    E1 = _beam(+TH, -X0)
    E2 = _beam(-TH, +X0)
    # 4.5 samples per residual fringe IS this fixture's subject; the resampler warns on it
    T = [_T(E, on_resample='warn', warns=INTERP) for E in (E1, E2, E1 + E2)]
    return (E1, E2, *T)


def test_chain_config_traced_element_is_linear(fields):
    E1, E2, T1, T2, T12 = fields
    rel = np.sqrt(_P(T12 - T1 - T2) / _P(T1 + T2))
    # legacy (remap_interp='phasor'): 1.667e-01 on this fixture
    assert rel < 1e-12, rel


def test_residual_tilt_not_attenuated(fields):
    E1, E2, T1, T2, T12 = fields
    # legacy phasor: 0.743; cubic field transport: 0.9857; quintic (the
    # default since audit D4): see the module docstring of complex_resample
    # (0.9988 at 4.5 samples per fringe on a synthetic tilted Gaussian)
    assert _P(T1) / _P(E1) > 0.998
    assert _P(T2) / _P(E2) > 0.998
    assert _P(T12) / _P(E1 + E2) > 0.998


def test_cubic_transport_is_linear_but_lossier():
    """The comparison arm: the cubic order is linear too (any fixed order is)
    but keeps 0.9857 of the power at this sampling."""
    E1 = _beam(+TH, -X0)
    E2 = _beam(-TH, +X0)
    with pytest.raises(ValueError, match=INTERP):
        _T(E1, quintic=False)
    # the cubic's loss at this sampling is what the resampler refuses; under 'warn' it is measured
    T1, T2, T12 = (_T(E, quintic=False, on_resample='warn', warns=INTERP)
                   for E in (E1, E2, E1 + E2))
    assert np.sqrt(_P(T12 - T1 - T2) / _P(T1 + T2)) < 1e-12
    assert 0.98 < _P(T1) / _P(E1) < 0.99


def test_legacy_phasor_mode_still_available():
    E1 = _beam(+TH, -X0)
    T1 = _T(E1, remap_interp='phasor')
    assert _P(T1) / _P(E1) < 0.8      # the historical attenuation, kept opt-in


def test_bad_remap_interp_raises():
    with pytest.raises(ValueError, match='remap_interp'):
        _T(_beam(0.0, 0.0), remap_interp='bogus')
