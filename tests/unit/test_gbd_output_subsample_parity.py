"""The GBD element's band-limited upsample (``output_subsample``) on odd
coarse grids.

``_fft_upsample`` zero-pads the coarse field's spectrum to the fine grid.
The coarse spectrum's zero frequency (index ``n // 2`` after ``fftshift``)
must land on the fine spectrum's (index ``k n // 2``).  Placing the block at
``(k n - n) // 2`` instead puts it one bin off whenever the coarse size ``n``
is odd and the factor ``k`` even, which shifts the whole spectrum by one
fine bin: measured 0.50-0.53 relative L2 against the analytic field, at the
coarse samples themselves too, for n = 61 / 63 / 65 and k = 2 / 4.  Through
``apply_real_lens_gbd(output_subsample=2)`` on a 62- or 126-pixel grid the
returned field was 0.66 / 0.34 off the ``output_subsample=1`` field.
"""
from __future__ import annotations

import numpy as np
import pytest

import lumenairy as la
from lumenairy.elements.lenses_gbd import _fft_upsample


def _field(X, Y):
    # band-limited on an 8 um pitch: a w 60 um Gaussian with a mild chirp
    return (np.exp(-(X ** 2 + Y ** 2) / (60e-6) ** 2)
            * np.exp(1j * 2e7 * (X ** 2 + 0.5 * Y ** 2)))


@pytest.mark.parametrize('n', [63, 64, 65])
@pytest.mark.parametrize('k', [2, 3, 4])
def test_upsample_reproduces_the_analytic_field_for_every_parity(n, k):
    """Measured after the fix: 8.2e-10 to 2.5e-9 against the analytic field
    on the fine grid and below 5e-16 at the coarse samples, for every n and
    k here (before it: 0.50-0.51 for odd n with k 2 or 4)."""
    d = 8e-6
    xc = (np.arange(n) - n / 2) * d
    Ec = _field(*np.meshgrid(xc, xc))
    up = _fft_upsample(Ec, k, k)
    xf = (np.arange(n * k) - n * k / 2) * (d / k)
    ref = _field(*np.meshgrid(xf, xf))
    assert np.linalg.norm(up - ref) / np.linalg.norm(ref) < 2e-8
    assert np.linalg.norm(up[::k, ::k] - Ec) / np.linalg.norm(Ec) < 1e-13


@pytest.mark.parametrize('N', [62, 64])
def test_output_subsample_two_agrees_with_the_full_grid_on_an_odd_coarse_grid(N):
    """A w 100 um beam through a low-NA singlet, exit plane, 10 um pitch:
    output_subsample=2 against output_subsample=1 measured 4.7e-5 at N 62
    (coarse 31, odd) and 4.9e-5 at N 64 (coarse 32) -- the exit field's own
    band limit at the coarse pitch; 0.66 at N 62 before the fix."""
    dx = 10e-6
    x = (np.arange(N) - N / 2) * dx
    X, Y = np.meshgrid(x, x)
    E = np.exp(-(X ** 2 + Y ** 2) / (100e-6) ** 2).astype(complex)
    lens = la.make_singlet(R1=0.02, R2=-0.02, d=2e-3, glass='N-BK7', aperture=0.6e-3)
    kw = dict(prescription=lens, wavelength=1e-6, dx=dx)
    a = np.asarray(la.apply_real_lens_gbd(E, output_subsample=1, **kw))
    b = np.asarray(la.apply_real_lens_gbd(E, output_subsample=2, **kw))
    assert np.linalg.norm(b - a) / np.linalg.norm(a) < 2e-4
