"""The FGA element's error grows with how strongly the lens bends the rays
(the transport carries the bending through a scalar part of the beamlets'
direction Jacobian), a flat plate shows no growth, and the released code
has the same error.  The element reads D, the power-weighted mean squared
change of slope the prescription gives the input field's own rays, before
the transport, records it on every call and warns over 2.2e-4
(``on_ray_bending``; 'error' refuses).  D does not order the error across
lenses, so the default is a warning.  Fixtures sit at least a factor 2 from
that bar.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

import lumenairy as la
from lumenairy.propagators import fga

LAM = 1e-6


def _beam(n, dx, x0=0.0, w=150e-6):
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    return np.exp(-((X - x0) ** 2 + Y ** 2) / w ** 2).astype(complex)


def _rec():
    return (la.last_numerics_fingerprint() or {}).get('resolved', {})


def test_a_weakly_bending_lens_runs_and_records_its_deflection():
    """A centred beam through an f ~ 40 mm singlet: D 7.1e-6, a thirtieth
    of the bar."""
    p = la.make_singlet(R1=0.04, R2=-0.04, d=2e-3, glass='N-BK7', aperture=3e-3)
    la.apply_real_lens_fga(_beam(256, 4e-6), prescription=p, wavelength=LAM,
                           dx=4e-6, output_plane_distance=5e-3)
    D = _rec()['fga_bend_D']
    assert 0.0 < D < 0.5 * fga._FGA_BEND_BAR


def test_a_strongly_bent_beam_is_warned_and_the_warning_is_deserved():
    """A W 150 um beam 500 um off the axis of an f ~ 20 mm singlet (3 mm
    stop, untouched): D 6.5e-4, three times the bar; measured 9.9e-3 off
    the split-step element at 5 mm.  The default call warns and runs;
    ``on_ray_bending='error'`` refuses it before the transport."""
    n, dx, z = 512, 4e-6, 5e-3
    E = _beam(n, dx, x0=500e-6)
    p = la.make_singlet(R1=0.02, R2=-0.02, d=2e-3, glass='N-BK7', aperture=3e-3)
    kw = dict(prescription=p, wavelength=LAM, dx=dx, output_plane_distance=z)
    with pytest.raises(ValueError, match='changes the direction'):
        la.apply_real_lens_fga(E, on_ray_bending='error', **kw)
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        out = np.asarray(la.apply_real_lens_fga(E, **kw))
    assert any('changes the direction' in str(w.message) for w in wl)
    assert _rec()['fga_bend_D'] >= 2 * fga._FGA_BEND_BAR
    ref = np.asarray(la.angular_spectrum_propagate(
        np.asarray(la.apply_real_lens(E, prescription=p, wavelength=LAM,
                                      dx=dx)), z, LAM, dx))
    err = float(np.linalg.norm(out - ref) / np.linalg.norm(ref))
    assert err > 3e-3, err
