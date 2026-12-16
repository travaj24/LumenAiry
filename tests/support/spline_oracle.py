"""An INDEPENDENT construction of the interpolating B-spline of a sampled field,
zero outside its grid, for checking the library's resampler
(lumenairy._math.field_resample) against something it does not share.

The library computes its coefficients with scipy's recursive (IIR) prefilter
on a zero-padded copy and evaluates them with ``map_coordinates``.  This
module instead SOLVES the collocation system ``sum_j beta(i - j) c_j = f_i``
as a banded linear system (``scipy.linalg.solve_banded``) on a much wider zero
pad, one axis at a time, and evaluates the tensor sum ``sum c_ij beta(r - i)
beta(s - j)`` explicitly with the basis function from
``scipy.interpolate.BSpline.basis_element``.  Two different algorithms for the
same mathematical object: they agree to rounding (about 1e-14 of the peak).
"""
import numpy as np
from scipy.interpolate import BSpline
from scipy.linalg import solve_banded


def beta(order, x):
    """Centred cardinal B-spline of ``order`` (support ``|x| < (order+1)/2``)."""
    knots = np.arange(order + 2, dtype=np.float64) - (order + 1) / 2.0
    b = BSpline.basis_element(knots, extrapolate=False)
    return np.nan_to_num(b(np.asarray(x, dtype=np.float64)))


def coefficients(f, order, pad=160):
    """Coefficients of the order-``order`` interpolating spline of the real
    2-D array ``f`` extended by zeros (``pad`` zero samples per side)."""
    g = np.pad(np.asarray(f, dtype=np.float64), pad)
    h = (order - 1) // 2 if order % 2 else order // 2
    taps = beta(order, np.arange(-h, h + 1))
    n0, n1 = g.shape

    def _solve(a, n):
        ab = np.zeros((2 * h + 1, n))
        for k in range(-h, h + 1):
            ab[h - k] = taps[k + h]
        return solve_banded((h, h), ab, a)
    c = _solve(g, n0)                     # along axis 0 (columns at once)
    c = _solve(c.T, n1).T                 # along axis 1
    return c


def evaluate(c, order, rows, cols, pad=160):
    """The spline with coefficients ``c`` at fractional pixel coordinates of
    the ORIGINAL grid (``rows``, ``cols``, same shape)."""
    r = np.asarray(rows, dtype=np.float64) + pad
    s = np.asarray(cols, dtype=np.float64) + pad
    reach = (order + 1) // 2 + 1
    out = np.zeros(r.shape)
    r0 = np.floor(r).astype(int)
    s0 = np.floor(s).astype(int)
    n0, n1 = c.shape
    for di in range(-reach, reach + 1):
        i = r0 + di
        wi = beta(order, r - i)
        oki = (i >= 0) & (i < n0)
        for dj in range(-reach, reach + 1):
            j = s0 + dj
            wj = beta(order, s - j)
            ok = oki & (j >= 0) & (j < n1)
            out += np.where(ok, wi * wj * c[np.clip(i, 0, n0 - 1),
                                            np.clip(j, 0, n1 - 1)], 0.0)
    return out


def interpolate(F, order, rows, cols, pad=160):
    """Complex convenience: the real and imaginary parts, independently."""
    F = np.asarray(F)
    return (evaluate(coefficients(F.real, order, pad), order, rows, cols, pad)
            + 1j * evaluate(coefficients(F.imag, order, pad), order, rows,
                            cols, pad))
