"""The FGA position-lattice stride follows the beamlet width (0.30 w0, whole
pixels, at least 2) unless the caller states ``dq_step``.

With the stride fixed at 2 pixels the number of beamlet centres at the
matched width grows with the square of the pixel count (5 mm past a low-NA
singlet on a 1.024 mm grid: 4096 / 9216 / 16384 at 128 / 192 / 256 px); at
0.30 w0 it is 4096 on all three.  The fraction is the largest at which every
measured row stays within max(2e-3, 1.25x its error at 0.20 w0) (the table
is in the comment of ``fga._FGA_SPACING_FRACTION``).
"""
from __future__ import annotations

import numpy as np
import pytest

import lumenairy as la
from lumenairy.propagators import fga

LAM = 1e-6


def _low_na():
    return la.make_singlet(R1=0.02, R2=-0.02, d=2e-3, glass='N-BK7',
                           aperture=0.9e-3)


def _beam(n, dx, w=150e-6, tilt=0.0):
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    return (np.exp(-(X ** 2 + Y ** 2) / w ** 2)
            * np.exp(1j * 2 * np.pi / LAM * tilt * X)).astype(complex)


def _rec():
    return (la.last_numerics_fingerprint() or {}).get('resolved', {})


@pytest.mark.parametrize('n,dx,tilt', [(128, 8e-6, 0.0), (128, 8e-6, 0.005),
                                       (96, 10e-6, 0.0)])
def test_where_the_width_floor_binds_the_lattice_is_the_published_one(n, dx,
                                                                       tilt):
    """At the exit plane the matched width (29 um) is under the 5-pixel
    floor, so w0 = 5 dx and the stride is the published 2 px: bitwise the
    call with dq_step=2 stated."""
    E = _beam(n, dx, tilt=tilt)
    kw = dict(prescription=_low_na(), wavelength=LAM, dx=dx)
    a = np.asarray(la.apply_real_lens_fga(E, **kw))
    rec = _rec()
    assert rec['fga_w0_source'] == 'floor'
    assert rec['fga_dq_step'] == 2 and rec['fga_dq_step_source'] == 'default'
    b = np.asarray(la.apply_real_lens_fga(E, dq_step=2, **kw))
    assert _rec()['fga_dq_step_source'] == 'stated'
    assert np.array_equal(a, b)


@pytest.mark.parametrize('dx', np.linspace(0.5e-6, 20e-6, 77))
def test_the_floor_width_never_rounds_below_two_pixels(dx):
    assert fga._lattice_stride(5.0 * dx, dx, dx) == 2


@pytest.mark.parametrize('dx', np.linspace(0.5e-6, 20e-6, 77))
def test_a_width_of_ten_pixels_gives_three_whatever_the_pixel(dx):
    """0.30 of a 10-pixel width is exactly 3 pixels: the stride does not
    fall to 2 by float rounding of the product."""
    assert fga._lattice_stride(10.0 * dx, dx, dx) == 3


def test_the_default_stride_is_as_accurate_as_two_pixels():
    """5 mm past the low-NA singlet, 192 x 5.33 um, matched width 63.5 um:
    default stride 3 px (0.25 w0) against 2 px stated, both against the
    split-step element plus the exact angular spectrum (measured 7.46e-4
    against 7.03e-4, ratio 1.06)."""
    n, dx, z = 192, 1.024e-3 / 192, 5e-3
    E = _beam(n, dx)
    p = _low_na()
    ref = np.asarray(la.angular_spectrum_propagate(
        np.asarray(la.apply_real_lens(E, prescription=p, wavelength=LAM,
                                      dx=dx)), z, LAM, dx))
    kw = dict(prescription=p, wavelength=LAM, dx=dx, output_plane_distance=z)
    d = np.asarray(la.apply_real_lens_fga(E, **kw))
    assert _rec()['fga_dq_step'] == 3
    s = np.asarray(la.apply_real_lens_fga(E, dq_step=2, **kw))
    err_d = np.linalg.norm(d - ref) / np.linalg.norm(ref)
    err_s = np.linalg.norm(s - ref) / np.linalg.norm(ref)
    # each in a band around its measured value (7.46e-4 / 7.03e-4)
    assert 6.7e-4 < err_d < 8.2e-4, err_d
    assert 6.3e-4 < err_s < 7.8e-4, err_s


def test_the_beamlet_count_follows_the_width_not_the_pixel():
    """The lattice the memory estimate counts (the same helper as the run):
    at 256 x 4 um the default stride (4 px) has a quarter of the centres of
    a 2-pixel stride (counted: 4096 against 16384)."""
    kw = dict(output_plane_distance=5e-3)
    d = la.fga_memory_estimate(256, 4e-6, _low_na(), LAM, **kw)
    s = la.fga_memory_estimate(256, 4e-6, _low_na(), LAM, dq_step=2, **kw)
    assert d['dq_step'] == 4 and s['dq_step'] == 2
    assert s['Nq_full'] == 4 * d['Nq_full']


def test_a_stated_stride_is_honoured():
    # a 1.024 mm grid: the W 150 um beam is dark at its edge
    E = _beam(128, 8e-6)
    la.apply_real_lens_fga(E, prescription=_low_na(), wavelength=LAM,
                           dx=8e-6, output_plane_distance=5e-3, dq_step=4)
    rec = _rec()
    assert rec['fga_dq_step'] == 4 and rec['fga_dq_step_source'] == 'stated'
