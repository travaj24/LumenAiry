"""Audit D1 (2026-12-05): apply_real_lens_traced's OUTPUT SUPPORT must be the
support of the traced rays, independent of the fit domain.

Before: with a carrier or fit_radius_beam_factor (the chain's settings) at
ray_subsample > 1 the inverse-characteristic model -- fitted on the
RESTRICTED fit samples -- also bounded the output, which was zero beyond
~2 beam radii.  Power and enclosed energy passed; the focal wings were up to
14 dB high.  Now pixels inside the traced landing hull but outside the
model's domain get the element's own Newton inversion (REMAP_RING_FILL).

Scored on focal PROFILES against the exact ray-trace oracle
(tests/unit/_exact_ray_oracle.py), f/16 singlet, two pitches.  Measured
(N = 320 / 448), before -> after:

    own carrier, 10 mrad        wing -68.3/-66.2 -> -76.9/-82.1 dB (ref -76.5/-80.6)
                                I_err 3.7e-3/6.0e-3 -> 4.4e-4/4.7e-4
    fit_radius_beam_factor=2    wing -69.3/-66.4 -> -81.1/-82.1 dB (ref -80.2/-80.6)
                                I_err 3.4e-3/5.8e-3 -> 4.4e-4/4.7e-4
    chain settings, 10 mrad     wing -68.4/-66.2 -> -76.7/-81.1 dB, I_err 1.2e-4

See validation/probe_fastpath_field_curvature/d1_ring_fill_profiles.py.
"""
import warnings

import numpy as np
import pytest

import lumenairy as la
import lumenairy.elements._lens_traced as LT
from tests.unit import _exact_ray_oracle as O

W, SPAN = 0.47e-3, 2.6e-3
CASES = {
    'own_carrier_10mrad': (0.01, lambda: dict(
        carrier=la.TiltedCarrier(np.inf, 0.01, 0.0))),
    'fit_radius_on_axis': (0.0, lambda: dict(fit_radius_beam_factor=2.0)),
}


def _scores(N, case, fill=True):
    L, kwf = CASES[case]
    dx = SPAN / N
    E = O.gauss(N, dx, W, L=L)
    old = LT.REMAP_RING_FILL
    LT.REMAP_RING_FILL = fill
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            out = np.asarray(la.apply_real_lens_traced(
                E, prescription=O.fast_singlet(), wavelength=O.LAM, dx=dx,
                **kwf()))
    finally:
        LT.REMAP_RING_FILL = old
    lat = O.oracle(O.fast_singlet(), W, L=L)
    ref = O.oracle_field(lat, N, dx)
    P = float(np.sum(np.abs(E) ** 2) * dx * dx)
    return O.profile_scores(out, ref, dx, lat, P), \
        float(np.sum(np.abs(out) ** 2) * dx * dx) / P


@pytest.mark.parametrize('N', [320, 448])
@pytest.mark.parametrize('case', sorted(CASES))
def test_focal_profile_matches_the_exact_reference(N, case):
    s, p = _scores(N, case)
    assert abs(s['wing_dB'] - s['wing_dB_ref']) < 2.5, s     # before: +8..+14 dB
    assert s['I_err'] < 1.5e-3, s                             # before: 3.4e-3..6.0e-3
    for r in ('EE1', 'EE2', 'EE3'):
        assert abs(s[r] - s[r + '_ref']) < 1e-3, (r, s)
    assert s['point'] < 0.02, s
    assert p > 0.99999


def test_the_truncation_is_what_the_fill_removes():
    """Negative control: with the fill switched off the old truncation is
    back, so the profile test above is not vacuous."""
    s, _p = _scores(448, 'fit_radius_on_axis', fill=False)
    assert s['wing_dB'] - s['wing_dB_ref'] > 8.0, s
