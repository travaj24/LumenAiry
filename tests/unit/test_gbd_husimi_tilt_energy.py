"""GBD Husimi launch on a TILTED input: the launch direction must be the
field's true local wavevector, not the complex-central-difference estimate.

Before the fix ``decompose_field_to_beamlets(direction_sampling=True)`` read
the tilt as ``Im(grad E / E) = sin(k L dx) / dx``.  On an 8 um grid that
under-reads a 34.5 mrad tilt by 27 %, every beamlet is launched off the
field's direction, and a collimated tilted Gaussian lost 63 % of its power
crossing a FLAT 5 mm plate (0.3666 of the input survived; 0.9306 at 4 um,
0.1535 at 16 um -- grid-dependent, i.e. a numerical defect, not physics).
See validation/probe_fastpath_field_curvature/gbd_tilt_power*.py.
"""
import numpy as np
import pytest

import lumenairy as la
from lumenairy.propagators.gbd import (_local_wavevector,
                                       decompose_field_to_beamlets)

LAM = 1.31e-6


def _tilted_gauss(N, dx, w, L):
    x = (np.arange(N) - N // 2) * dx
    k = 2 * np.pi / LAM
    g = np.exp(-(x ** 2) / w ** 2)
    return (g[:, None] * (g * np.exp(1j * k * L * x))[None, :]).astype(np.complex128)


@pytest.mark.parametrize('L', [0.0115, 0.0345, 0.046])
def test_local_wavevector_exact_on_plane_wave(L):
    dx = 8e-6
    E = _tilted_gauss(64, dx, 1e-3, L)
    kx, ky = _local_wavevector(E, dx, dx, np)
    k = 2 * np.pi / LAM
    assert np.allclose(kx / k, L, rtol=0, atol=1e-12)
    assert np.allclose(ky, 0.0, atol=1e-6)


def test_husimi_launch_direction_matches_tilt():
    dx = 8e-6
    L = 0.0345
    E = _tilted_gauss(128, dx, 0.25e-3, L)
    b = decompose_field_to_beamlets(E, dx, wavelength=LAM, sample_step=4,
                                    waist_factor=4.0, direction_sampling=True)
    amp = np.abs(b.amplitude)
    lit = amp > 0.05 * amp.max()
    # the old estimator gave 0.0252 here (sin(k L dx)/(k dx))
    assert np.allclose(b.directions[lit, 0], L, atol=1e-9)


@pytest.mark.parametrize('L', [0.023, 0.0345, 0.046])
def test_gbd_flat_plate_conserves_power_for_tilted_input(L):
    N, dx, w = 256, 8e-6, 0.35e-3
    plate = la.make_singlet(np.inf, np.inf, 5e-3, 'N-BK7', aperture=25.4e-3)
    E0 = _tilted_gauss(N, dx, w, L)
    E1 = la.apply_real_lens_gbd(E0, prescription=plate, wavelength=LAM, dx=dx)
    ratio = float(np.sum(np.abs(E1) ** 2) / np.sum(np.abs(E0) ** 2))
    # main @ 6752ebae: 0.9934 / 0.9387 / 0.7353 ; fixed: >= 0.999
    assert ratio > 0.997, ratio
