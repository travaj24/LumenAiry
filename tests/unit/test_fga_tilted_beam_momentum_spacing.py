"""FGA momentum spacing on coarse grids: ONE tilted Gaussian beam.

Released behaviour: the auto momentum spacing was a fixed 0.008 (direction
cosine), so on coarse grids (frozen width w0 = 5 dx of 40-50 um at 1 um) the
uniform momentum sum's position-space replicas, ``wavelength / dp`` apart,
sat only 2.9-3.8 beamlet widths away.  ONE Gaussian beam (w 150 um) tilted by
10 mrad through a low-NA singlet came back 0.139 (96 x 10 um) / 0.054
(128 x 8 um) relative L2 off the wave-exact answer, silently; 15 mrad was
refused by the gain guard.  The spacing is now also bounded by
``wavelength / (6.8 w0)`` (replica level 1e-5).

Reference: the split-step element plus the exact angular spectrum, wave-exact
at this NA (about 0.02) for a single beam.
"""
from __future__ import annotations

import numpy as np
import pytest

import lumenairy as la

LAM = 1e-6
K0 = 2 * np.pi / LAM
Z = 5e-3


def _fixture(n, dx):
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    presc = la.make_singlet(R1=0.02, R2=-0.02, d=2e-3, glass='N-BK7',
                           aperture=0.9e-3)
    return X, Y, presc


def _rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


@pytest.mark.parametrize('n,dx', [(96, 10e-6), (128, 8e-6)])
@pytest.mark.parametrize('tilt', [0.0, 0.005, 0.010, 0.015])
def test_tilted_beam_matches_the_wave_exact_answer(n, dx, tilt):
    X, Y, presc = _fixture(n, dx)
    E = (np.exp(-(X ** 2 + Y ** 2) / (150e-6) ** 2)
         * np.exp(1j * K0 * tilt * X)).astype(complex)
    e = np.asarray(la.apply_real_lens(E, prescription=presc, wavelength=LAM,
                                      dx=dx))
    ref = np.asarray(la.angular_spectrum_propagate(e, Z, LAM, dx))
    out = np.asarray(la.apply_real_lens_fga(
        E, prescription=presc, wavelength=LAM, dx=dx,
        output_plane_distance=Z))
    # field and centre-row intensity profile (measured at the matched width
    # and the default centre spacing: <= 7.5e-4 / 5.8e-4 on these fixtures)
    assert _rel(out, ref) < 5e-3
    row_o, row_r = np.abs(out[n // 2]) ** 2, np.abs(ref[n // 2]) ** 2
    assert _rel(row_o, row_r) < 5e-3


def test_fine_grids_keep_the_released_spacing():
    """w0 below about 18 wavelengths: the beamlet bound is looser than the
    fixed 0.008, so the auto n_p is unchanged."""
    from lumenairy.propagators import fga
    n, dx = 128, 2e-6
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    E = np.exp(-(X ** 2 + Y ** 2) / (40e-6) ** 2).astype(complex)
    presc = la.make_singlet(R1=0.02, R2=-0.02, d=2e-3, glass='N-BK7',
                           aperture=0.2e-3)
    p_max, n_p = fga._resolve_sampling(E, dx, dx, LAM, 5 * dx, presc, None,
                                       None)
    want = int(min(61, max(7, int(np.ceil(2 * p_max / fga._DP_TARGET)) | 1)))
    assert n_p == want
