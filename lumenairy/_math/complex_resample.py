"""Former shared complex resampler -- now thin names over the ONE kernel.

The implementation lives in :mod:`lumenairy._math.field_resample` (prefiltered
B-spline of the de-chirped complex residual, zero-padded so the interpolant
passes through every sample, with a recorded residual-step guard).  These names
keep working for existing callers (decision D5); they interpolate in PIXEL
coordinates with no reference phase, as before.

Behaviour change against the version these names first shipped with: the
coefficients used to be computed with the recursive prefilter's MIRROR
boundary and then sampled as if the field were zero outside the grid, so the
interpolant did not pass through the samples within a few pixels of the grid
edge (measured on unit-variance random data, 32 x 32: 4.16 at the edge row,
1.16 three rows in, 1e-14 in the interior).  The kernel computes them on the
zero-padded field, which is the zero-outside field these names always
described.
"""
from .field_resample import (
    SPLINE_ORDER,
    prepare_field_spline,
    sample_field_spline_index,
)

__all__ = ['SPLINE_ORDER', 'complex_spline_coeffs', 'complex_spline_sample',
           'complex_resample', 'residual_samples_per_fringe']


def complex_spline_coeffs(F, order=None, *, where='complex_resample',
                          on_undersampled=None):
    """Prefiltered spline of a complex 2-D field on a unit-pitch grid (zero
    outside).  Returns the kernel's :class:`~lumenairy._math.field_resample.
    FieldSpline` (the former ``(re, im, order)`` tuple's successor; pass it to
    :func:`complex_spline_sample`)."""
    return prepare_field_spline(F, dx=1.0, dy=1.0, order=order, where=where,
                                on_undersampled=on_undersampled)


def complex_spline_sample(coeffs, rows, cols, shape=None):
    """Sample the field behind ``coeffs`` at fractional PIXEL coordinates
    ``(rows, cols)`` (row from y, column from x); zero beyond the spline tail
    outside the grid.  complex128 of ``shape`` (default: the coordinates')."""
    return sample_field_spline_index(coeffs, rows, cols, shape)


def complex_resample(F, rows, cols, shape=None, order=None, *,
                     where='complex_resample', on_undersampled=None):
    """One-shot :func:`complex_spline_coeffs` + :func:`complex_spline_sample`."""
    return complex_spline_sample(
        complex_spline_coeffs(F, order, where=where,
                              on_undersampled=on_undersampled),
        rows, cols, shape)


def residual_samples_per_fringe(F, rel_floor=1e-3):
    """Intensity-weighted samples per fringe of a residual field's phase
    (``2 pi / |phase-step vector per pixel|``, rms over pixels above
    ``rel_floor`` of the peak intensity); ``inf`` for a flat phase.  A
    DIAGNOSTIC (reported, never used to choose the transport).  Unchanged;
    the kernel's own per-axis report is
    :func:`~lumenairy._math.field_resample.residual_step_report`."""
    import numpy as np
    F = np.asarray(F)
    I = np.abs(F) ** 2
    if not (I.max() > 0):
        return np.inf
    m = I > rel_floor * I.max()
    # the library's one phase-step reading (lumenairy._math.local_direction)
    from .local_direction import phase_steps
    sx = phase_steps(F, -1, xp=np)
    sy = phase_steps(F, -2, xp=np)
    mx = m[:, 1:] & m[:, :-1]
    my = m[1:, :] & m[:-1, :]
    msx = (float((I[:, 1:][mx] * sx[mx] ** 2).sum() / I[:, 1:][mx].sum())
           if mx.any() else 0.0)
    msy = (float((I[1:, :][my] * sy[my] ** 2).sum() / I[1:, :][my].sum())
           if my.any() else 0.0)
    step = np.sqrt(msx + msy)
    return (2 * np.pi / step) if step > 0 else np.inf
