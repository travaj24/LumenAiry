"""An explicit newton_fit='polynomial' overridden by the default fit policy is
never overridden quietly.

Refactor stage 1, package 1b (G2 follow-up).  Under the default
``on_poly_fit_residual='auto'`` the fit-residual guard rebuilds a call whose
polynomial misses the traced rays with the spline -- also when the caller
asked for ``newton_fit='polynomial'`` EXPLICITLY.  Measured on the method
matrix's fs / tr_tilt cell (N 448, 10 mrad): the polynomial misses by 0.030
waves OPL and 0.56 px (tolerances 0.01 / 0.1), the call is rebuilt and its
answer is the spline's.  The warning used to read like the default route's
("'warn' keeps the polynomial") and did not say that an explicit request had
been overridden; it now does, naming 'ignore' / 'warn' (keep) and 'error'
(refuse), and the record states it (``fit_route['requested']`` /
``['forward_fit']`` / ``['explicit_request_overridden']``).
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

import lumenairy as la

LAM = 1.31e-6


def _fs_tilted():
    """The method matrix's fs case: N-BK7 biconvex f ~ 15 mm, w = f/32, a 10
    mrad beam on 448 x 5.8 um, through the tilt-aware traced element."""
    nb = float(la.get_glass_index('N-BK7', LAM))
    f = 15e-3
    R = 2 * (nb - 1) * f
    presc = la.make_singlet(R, -R, 2e-3, 'N-BK7', aperture=2.5e-3)
    N, span, w, L = 448, 2.6e-3, f / 32, 0.01
    dx = span / N
    x = (np.arange(N) - N / 2) * dx
    X, Y = np.meshgrid(x, x)
    E = (np.exp(-(X ** 2 + Y ** 2) / w ** 2)
         * np.exp(1j * 2 * np.pi / LAM * L * X)).astype(complex)
    return presc, E, dx


def _call(**kw):
    presc, E, dx = _fs_tilted()
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        with la.recording_numerics() as recs:
            la.apply_real_lens_traced(E, prescription=presc, wavelength=LAM,
                                      dx=dx, tilt_aware_rays=True, **kw)
    msgs = [str(r.message) for r in rec
            if 'polynomial ray-map fit misses' in str(r.message)]
    return msgs, recs[0]['resolved']


def test_an_overridden_explicit_polynomial_is_announced_and_recorded():
    msgs, r = _call(newton_fit='polynomial')
    assert len(msgs) == 1, msgs
    m = msgs[0]
    assert "YOUR EXPLICIT newton_fit='polynomial' WAS OVERRIDDEN" in m, m
    assert "on_poly_fit_residual='ignore'" in m and "'error'" in m, m
    fr = r['fit_route']
    assert fr['requested'] == 'polynomial' and fr['forward_fit'] == 'spline'
    assert fr['route'] == 'spline fallback'
    assert fr['explicit_request_overridden'] is True
    assert fr['residual']['opl_rms_waves'] == pytest.approx(0.0300, abs=5e-4)
    assert r['explicit_newton_fit_overridden'] is True


def test_the_default_route_does_not_claim_an_explicit_request():
    msgs, r = _call()
    assert len(msgs) == 1, msgs
    assert 'EXPLICIT' not in msgs[0], msgs[0]
    assert r['fit_route']['requested'] == 'auto'
    assert r['fit_route']['explicit_request_overridden'] is False
    assert 'explicit_newton_fit_overridden' not in r


def test_ignore_keeps_the_explicit_polynomial_silently():
    msgs, r = _call(newton_fit='polynomial', on_poly_fit_residual='ignore')
    assert msgs == [], msgs
    fr = r['fit_route']
    assert fr['route'] == 'polynomial kept' and fr['forward_fit'] == 'polynomial'
    assert fr['explicit_request_overridden'] is False
