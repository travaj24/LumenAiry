"""The chirp-Z field resampler (``mft._resample_field_chirpz``) with a pitch of
its own per axis.

It evaluates the trigonometric interpolant of the samples, so on a field that
IS a trigonometric polynomial of the input grid (every frequency an input DFT
bin below Nyquist) it is exact at any output point.  Checked against that
analytic field: separate x / y input and output pitches, an axis left on its
own pitch (its samples back), ratios 0.7 - 3, even and odd sizes, the
caller's own spectrum, and the zero-outside option.  The single-pitch call is
unchanged.
"""
import numpy as np
import pytest

from lumenairy.propagators import mft


def _trig_field(nx, ny, dx, dy, seed=3, kmax=None):
    """A trigonometric polynomial of the (nx dx) x (ny dy) period and a
    callable for its exact value at any (x, y)."""
    rng = np.random.default_rng(seed)
    kx = rng.integers(-(nx // 2) + 3, nx // 2 - 3, 6)
    ky = rng.integers(-(ny // 2) + 3, ny // 2 - 3, 6)
    c = rng.standard_normal(6) + 1j * rng.standard_normal(6)

    def f(x, y):
        X, Y = np.meshgrid(x, y)
        return sum(cc * np.exp(2j * np.pi * (a * X / (nx * dx)
                                             + b * Y / (ny * dy)))
                   for cc, a, b in zip(c, kx, ky))
    x = (np.arange(nx) - nx / 2) * dx
    y = (np.arange(ny) - ny / 2) * dy
    return f(x, y), f


@pytest.mark.parametrize('n', [64, 65, 128, 129])
@pytest.mark.parametrize('rx, ry', [(1.0, 1.7), (0.7, 1.0), (3.0, 1.3),
                                    (1.0, 1.0)])
def test_per_axis_pitch_matches_the_analytic_interpolant(n, rx, ry):
    dx, dy = 1.0e-6, 1.4e-6
    E, f = _trig_field(n, n + 2, dx, dy)
    dxo, dyo = rx * dx, ry * dy
    out = mft._resample_field_chirpz(E, dx, dxo, n + 2, n, dy_in=dy,
                                     dy_out=dyo)
    xo = (np.arange(n) - n / 2) * dxo
    yo = (np.arange(n + 2) - (n + 2) / 2) * dyo
    ref = f(xo, yo)
    assert float(np.abs(out - ref).max()) < 1e-10 * float(np.abs(ref).max())
    if rx == 1.0:
        # the axis left on its own pitch returns its samples: compare the
        # samples of the same rows on the y lattice
        assert np.allclose(out, f((np.arange(n) - n / 2) * dx, yo),
                           atol=1e-10 * float(np.abs(ref).max()))


def test_the_callers_spectrum_gives_the_same_samples():
    n = 96
    E, _ = _trig_field(n, n, 1e-6, 1.2e-6)
    A = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(E)))
    a = mft._resample_field_chirpz(E, 1e-6, 1.3e-6, n, n, dy_in=1.2e-6,
                                   dy_out=1.3e-6)
    b = mft._resample_field_chirpz(None, 1e-6, 1.3e-6, n, n, dy_in=1.2e-6,
                                   dy_out=1.3e-6, spectrum=A)
    assert float(np.abs(a - b).max()) < 1e-12 * float(np.abs(a).max())


def test_zero_outside_the_input_window():
    """A grown window reads the periodic continuation unless told the field
    is dark beyond its grid."""
    n, dx = 64, 1e-6
    E, _ = _trig_field(n, n, dx, dx)
    d2 = 1.5 * dx
    per = mft._resample_field_chirpz(E, dx, d2, n, n)
    dark = mft._resample_field_chirpz(E, dx, d2, n, n, zero_outside=True)
    xo = (np.arange(n) - n / 2) * d2
    out = np.abs(xo) > n * dx / 2
    assert np.all(dark[:, out] == 0) and np.all(dark[out, :] == 0)
    inside = ~out
    assert np.array_equal(dark[np.ix_(inside, inside)],
                          per[np.ix_(inside, inside)])
    assert float(np.abs(per[:, out]).max()) > 0.1


def test_the_single_pitch_call_is_unchanged():
    """No new keyword: the historical arithmetic (one pitch both axes)."""
    n = 80
    E, f = _trig_field(n, n, 2e-6, 2e-6)
    a = mft._resample_field_chirpz(E, 2e-6, 2.6e-6, n, n)
    b = mft._resample_field_chirpz(E, 2e-6, 2.6e-6, n, n, dy_in=2e-6,
                                   dy_out=2.6e-6)
    assert np.array_equal(a, b)
