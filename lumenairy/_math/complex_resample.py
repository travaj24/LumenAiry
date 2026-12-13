"""ONE complex resampler for transported residual fields (2026-12-05).

Every remap in the lens elements carries the input field's residual against a
reference congruence -- a complex field whose phase can advance quickly per
pixel -- to new coordinates.  Resampling it as ``|E|`` times a bilinearly
interpolated, renormalised unit phasor is not linear in the field and
attenuates any residual tilt (measured: 0.743 of the power kept and 16.7 %
non-linearity at 4.5 samples per residual fringe; the method audit's D3 found
the same class in the traced ``remap_sampling='lattice'`` path and in the
analytic displaced remap: power 0.54-0.89 at 30-50 mrad).  This module is the
single replacement: the complex field itself, as prefiltered B-spline
coefficients of order :data:`SPLINE_ORDER` (``mode='grid-constant'``: zero
outside the grid, the physical value there), sampled with
``prefilter=False``.

EXACTLY LINEAR IN THE FIELD for every input: nothing in the resampler reads
the field's content -- the order is a module constant, the coefficients are a
fixed linear filter of the samples.  (A variant that demodulated the field's
own mean linear phase recovered the power too but was non-linear at 1e-2 for
two beams, i.e. it re-introduced a small copy of the defect this module
exists to remove; it was withdrawn.)

WHY QUINTIC.  The cubic B-spline attenuates a residual sampled near Nyquist
(the audit's D4).  Measured on a tilted Gaussian, random off-node samples
(relative L2 error / power kept):

    samples per fringe     3.2            4.5            6.4            9.0
    cubic   (order 3)   6.1e-2/0.916   1.1e-2/0.984   2.1e-3/0.997   5.1e-4/0.9993
    quintic (order 5)   1.3e-2/0.983   8.9e-4/0.9988  7.5e-5/0.9999  8.8e-6/0.99999

Cost: a 6x6 stencil against 4x4 (about 2x the sampling time; the prefilter
is the same O(N^2) recursive pass), no extra memory.
"""
import numpy as np

#: B-spline order of the shared complex resampler (field-independent).
SPLINE_ORDER = 5


def complex_spline_coeffs(F, order=None):
    """Prefiltered B-spline coefficients ``(re, im, order)`` of a complex 2-D
    field, zero outside the grid.  ``order`` defaults to
    :data:`SPLINE_ORDER`."""
    from scipy.ndimage import spline_filter
    o = int(SPLINE_ORDER if order is None else order)
    F = np.asarray(F)
    return (spline_filter(np.real(F).astype(np.float64), order=o,
                          mode='grid-constant'),
            spline_filter(np.imag(F).astype(np.float64), order=o,
                          mode='grid-constant'),
            o)


def complex_spline_sample(coeffs, rows, cols, shape=None):
    """Sample the field whose coefficients are ``coeffs`` at fractional PIXEL
    coordinates ``(rows, cols)`` (row from y, column from x); zero outside the
    grid.  Returns a complex128 array of ``shape`` (default: the coordinates'
    own shape)."""
    from scipy.ndimage import map_coordinates
    cr, ci = coeffs[0], coeffs[1]
    o = int(coeffs[2]) if len(coeffs) > 2 else 3
    rc = np.vstack([np.asarray(rows, dtype=np.float64).ravel(),
                    np.asarray(cols, dtype=np.float64).ravel()])
    z = (map_coordinates(cr, rc, order=o, mode='grid-constant', cval=0.0,
                         prefilter=False)
         + 1j * map_coordinates(ci, rc, order=o, mode='grid-constant',
                                cval=0.0, prefilter=False))
    if shape is None:
        shape = np.shape(rows)
    return z.reshape(shape)


def complex_resample(F, rows, cols, shape=None, order=None):
    """One-shot :func:`complex_spline_coeffs` + :func:`complex_spline_sample`.

    NOTE the B-spline prefilter is GLOBAL: every coefficient feels every
    sample.  On the library's even-N axis convention a field that reaches the
    grid edge therefore does not resample mirror-exactly (2e-4 .. 7e-3 on the
    displaced remap's mirror tests), which is why that remap keeps its local
    bilinear resample by default."""
    return complex_spline_sample(complex_spline_coeffs(F, order), rows, cols,
                                 shape)


def residual_samples_per_fringe(F, rel_floor=1e-3):
    """Intensity-weighted samples per fringe of a residual field's phase
    (``2 pi / |phase-step vector per pixel|``, rms over pixels above
    ``rel_floor`` of the peak intensity); ``inf`` for a flat phase.  A
    DIAGNOSTIC (reported, never used to choose the transport)."""
    F = np.asarray(F)
    I = np.abs(F) ** 2
    if not (I.max() > 0):
        return np.inf
    m = I > rel_floor * I.max()
    sx = np.angle(F[:, 1:] * np.conj(F[:, :-1]))
    sy = np.angle(F[1:, :] * np.conj(F[:-1, :]))
    mx = m[:, 1:] & m[:, :-1]
    my = m[1:, :] & m[:-1, :]
    msx = (float((I[:, 1:][mx] * sx[mx] ** 2).sum() / I[:, 1:][mx].sum())
           if mx.any() else 0.0)
    msy = (float((I[1:, :][my] * sy[my] ** 2).sum() / I[1:, :][my].sum())
           if my.any() else 0.0)
    step = np.sqrt(msx + msy)
    return (2 * np.pi / step) if step > 0 else np.inf
