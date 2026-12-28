"""Shared, RESOLVED fixtures for tests that call the FGA element.

The FGA element refuses a beam its stops cut (``on_aperture_clip``: the
beamlet footprint beyond a stop, and the field's amplitude on its own grid
edge), a beamlet width far under its optical path (``on_beamlet_width``) and
a stated momentum grid too coarse for the width, and warns where the lens
changes the direction of the input field's rays strongly
(``on_ray_bending``).
Tests whose SUBJECT is something else (config identity, polarization
bookkeeping, routing, ...) run on this fixture, where the element is
accurate.  Its accuracy against the split-step element plus the exact
angular spectrum is asserted ONCE, in tests/unit/test_fga_resolved_fixtures.py,
so a later change that degrades it fails there and not in every test that
uses it.

``singlet_fixture()`` -- R +-20 mm N-BK7 singlet (2 mm, 0.9 mm aperture),
1 um, a centred w 150 um Gaussian on 128 x 8 um (``dy`` optional).  Measured
(default call, against a band-limited split-step ladder converged to 1e-5):
6.4e-4 / 6.5e-4 / 3.9e-4 / 7.5e-4 relative L2 at 0 / 1 / 2 / 5 mm past the
lens, 7.3e-4 / 5.4e-4 at 1 / 2 mm on 8 x 10 um pixels; the deflection
reading D 2.8e-5 on 128 x 8 um (bar 2.2e-4), the stop reading under 2e-6 (bar
4.7e-5), the grid-edge amplitude 1.3e-5 (bar 1.04e-2).

ASCII only.
"""
from __future__ import annotations

import numpy as np

import lumenairy as la

LAM = 1e-6
N, DX = 128, 8e-6


def low_na_singlet():
    return la.make_singlet(R1=0.02, R2=-0.02, d=2e-3, glass='N-BK7',
                           aperture=0.9e-3)


def beam(n=N, dx=DX, dy=None, w=150e-6):
    dy = dx if dy is None else dy
    x = (np.arange(n) - n / 2) * dx
    y = (np.arange(n) - n / 2) * dy
    X, Y = np.meshgrid(x, y)
    return np.exp(-(X ** 2 + Y ** 2) / w ** 2).astype(np.complex128)


def singlet_fixture(dy=None, output_plane_distance=None):
    """``(E, kwargs)`` for apply_real_lens_fga (see the module docstring);
    ``dy`` and ``output_plane_distance`` are added to the keywords only when
    given."""
    kw = dict(prescription=low_na_singlet(), wavelength=LAM, dx=DX)
    if dy is not None:
        kw['dy'] = dy
    if output_plane_distance is not None:
        kw['output_plane_distance'] = output_plane_distance
    return beam(dy=dy), kw


def split_step_reference(E, kw):
    """The split-step element plus the exact angular spectrum on the same
    grid (converged to 1e-5 on this fixture against a band-limited 2x / 4x
    ladder)."""
    dx = kw['dx']
    extra = {'dy': kw['dy']} if 'dy' in kw else {}
    a = np.asarray(la.apply_real_lens(E, prescription=kw['prescription'],
                                      wavelength=kw['wavelength'], dx=dx,
                                      **extra))
    z = float(kw.get('output_plane_distance', 0.0) or 0.0)
    if z:
        a = np.asarray(la.angular_spectrum_propagate(
            a, z, kw['wavelength'], dx, **extra))
    return a
