"""ONE local-direction estimator for sampled complex fields.

Every place in the library that reads a local direction, a local
wavevector or a local wavefront curvature off a sampled field
``E = A exp(i phi)`` reads it from the phase advance between neighbouring
samples.  This module is the single implementation of that reading.

THE RULE.  The phase step between two neighbours is the ANGLE of the
product of a sample with the conjugate of its neighbour,

    s[i + 1/2] = angle(E[i + 1] * conj(E[i]))        (rad per pixel),

and the local wavevector along that axis is ``s / d`` with ``d`` that
axis's OWN pitch.  For a linear phase ``phi = kappa x`` this is EXACT for
every step ``|kappa d| < pi``, whatever the amplitude does: the amplitudes
only scale the product, they do not rotate it.  The two forms it replaces
are not:

* the gradient form ``Im(conj(E) dE/dx) / |E|^2`` (or ``Im(dE/dx / E)``)
  with a central difference reads ``sin(kappa d) / d`` instead of
  ``kappa`` on a plane wave -- an under-read of 1 - sin(h)/h at a step of
  ``h`` rad per pixel: 3.6 % at 0.5, 16 % at 1.0, 33 % at 1.5, 70 % at 2.5;
* a y difference divided by the x pitch is wrong by ``dy / dx`` on any
  non-square grid.

Both pitches are therefore REQUIRED arguments, with no default.

WHERE THE READING SITS.  ``s[i + 1/2]`` belongs to the MIDPOINT between the
two samples.  ``at='midpoint'`` returns it there (one fewer sample along
the differenced axis).  ``at='node'`` returns a full-shape grid: at every
sample the CIRCULAR mean of the two steps either side of it -- the
direction of the sum of their two unit phasors, computed as
``left + wrap(right - left) / 2`` -- which equals their arithmetic mean
whenever the two steps differ by less than pi (then it is bit for bit
``(left + right) / 2``).  For a phase that is quadratic along the axis (a
parabolic wavefront) the node reading is the exact derivative at the node;
storing the midpoint step at the lower node instead (a layout several
copies used) moves every reading half a pixel and biases a curved
wavefront's local direction by ``d / (2 R)``.  The circular form also keeps
a node whose true derivative is below pi but whose two steps straddle it:
steps 2.90 and 3.20 rad (the second reads -3.083 wrapped) give 3.05, where
an arithmetic mean of the wrapped steps gives -0.092.  Two steps exactly pi
apart have unit phasors that cancel and no circular mean; the node then
reads their arithmetic mean (a deterministic choice: both readings are a
quarter fringe from either step).

UNUSABLE PAIRS.  A pair carries no direction, and the node takes the one
usable step beside it (0 where neither is usable), when its product is
EXACTLY zero (a sample of zero amplitude) or is SIGN-LESS: real and negative
up to rounding, ``Re p < 0`` and ``|Im p| <= tol |Re p|`` with ONE
``tol`` for every dtype, ``sqrt(eps)`` of single precision (3.45e-4;
:data:`_SIGNLESS_TOL`).  A step of pi, at the grid limit, has no sign, and a
real field that changes sign makes one at every zero crossing; a field that
is real only up to rounding (a global phase factor, an FFT round trip, data
stored in single precision) makes the same steps with an imaginary part of
order eps * peak / a at a crossing of local amplitude a.  The tolerance does
not follow the dtype because the dtype does not say how the data were made:
a real field stored in single precision and upcast to double escaped a
double-precision tolerance (a decentred real HG10, 128 x 1 um, w 20 um:
fitted 1/R -2.4e-3 /m and FGA marginal 1/R -0.110 /m with the dtype-based
value, 6.9e-7 and 5.1e-7 /m with this one).  Measured
(validation/refactor/direction_estimator_round3.py and _round4.py 'tol'),
ON THESE FIXTURES ONLY -- a decentred real HG10 and a cos fringe under a
Gaussian (256 x 2 um) and a decentred HG10 and a cos fringe (128 x 1 um),
each through a global phase, an FFT round trip or both, in double
precision: mean tilt at most 7e-18, fitted 1/R at most 1e-13 /m, FGA
marginal 1/R at most 7e-13 /m; the same data in single precision read
tilts up to 1.5e-10 and 1/R up to 8e-6 /m (the phase rounding of the data
itself).  What it gives up: a genuine step within about 3.45e-4 rad of pi
reads as sign-less, in both precisions (``pi - 3.4e-4`` reads no direction,
``pi - 3.6e-4`` is read).  It removes ROUNDING, not noise: a real field with
complex noise of relative size ``s`` carries the noise's direction at its
crossings, read in proportion to ``s`` (decentred HG10, 128 x 1 um: FGA
marginal 1/R 1e-11 /m at s 1e-12, 1e-8 /m at 1e-9, 3.7e-4 /m at 1e-6,
0.11 /m at 1e-5).  :func:`pair_usable` gives the rule to callers that weight
midpoint steps; :func:`phase_steps` itself still returns about ``+-pi`` for
such a pair.

NOT FINITE.  A NaN or infinite sample makes every reading that depends on
it NaN (midpoint and node alike), and :func:`mean_wavevector` returns NaN
when any product it would sum is not finite.  Nothing here turns a
non-finite field into a finite answer.

VALIDITY.  Past ``|step| = pi`` the angle wraps and NO estimator built on
the samples can recover the direction: the grid does not represent it
(``lambda / (2 d)`` is the largest direction cosine a pitch ``d`` carries).
The circular node form recovers a node derivative below pi from two steps
that straddle it, but not a derivative beyond pi.  Callers that can meet
such fields check the step magnitude (:func:`phase_steps`) and refuse or
warn.

ARRAY BACKEND.  Every function takes ``xp`` (``None``: inferred from the
input with :func:`lumenairy.backend.array_namespace`, i.e. NumPy, CuPy or
``jax.numpy``) and uses only ``angle`` / ``conj`` / ``abs`` / ``where`` /
``concatenate`` / ``sum``, with no in-place writes, so the same code runs
on the three backends.  The array readings (:func:`neighbour_products`,
:func:`phase_steps`, :func:`pair_usable`, :func:`local_phase_slope`,
:func:`local_wavevector`, :func:`local_direction_cosines`) are
``jax.jit`` / ``jax.grad`` traceable away from exact zeros of the field
(the pitches and the wavelength must be concrete numbers);
:func:`mean_wavevector` returns Python floats and is NOT traceable.

OUTPUT DTYPE.  The readings have the real dtype that ``angle`` gives the
input: float64 for complex128, float32 for complex64 (a relative
resolution of about 1e-7 of the step).  Callers that need float64 cast the
field first; the Maslov launch cosines cast their result to float64.  The axis arguments accept negative indices
only (``-1`` = x, the column index; ``-2`` = y, the row index), so a stack
of fields ``(..., Ny, Nx)`` is handled unchanged.
"""
from __future__ import annotations

import math
from typing import Any, Optional, Tuple

__all__ = [
    'neighbour_products',
    'phase_steps',
    'pair_usable',
    'local_phase_slope',
    'local_wavevector',
    'local_direction_cosines',
    'mean_wavevector',
]


def _xp_of(E, xp):
    if xp is not None:
        return xp
    from ..backend.array import array_namespace
    return array_namespace(E)


def _check_axis(axis):
    axis = int(axis)
    if axis >= 0:
        raise ValueError(
            "local_direction: axis must be a negative index (-1 = x / "
            f"columns, -2 = y / rows), got {axis}.")
    return axis


def _check_pitch(d, name):
    try:
        v = float(d)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            f"local_direction: the {name} pitch must be a real number, got "
            f"{d!r}.") from exc
    if not (v > 0.0) or v == float('inf'):
        raise ValueError(
            f"local_direction: the {name} pitch must be finite and > 0, got "
            f"{d!r}.")
    return v


def _take(E, axis, start, stop):
    """``E`` sliced ``[start:stop]`` along the negative ``axis``."""
    sl = [slice(None)] * E.ndim
    sl[E.ndim + axis] = slice(start, stop)
    return E[tuple(sl)]


def neighbour_products(E, axis, *, xp=None):
    """``E[i + 1] * conj(E[i])`` along ``axis`` (``-1`` x, ``-2`` y).

    The complex quantity every reading below is built on: its angle is the
    phase step, its modulus ``|E[i + 1]| |E[i]|`` the pair's power-like
    weight, and the angle of a SUM of them is a wrapping-safe circular mean
    of the steps.  Shape: one fewer sample along ``axis``."""
    xp = _xp_of(E, xp)
    axis = _check_axis(axis)
    return _take(E, axis, 1, None) * xp.conj(_take(E, axis, None, -1))


def _steps_of(p, xp):
    """``angle(p)``, NaN where ``p`` is not finite."""
    return xp.where(xp.isfinite(p), xp.angle(p), xp.nan)


#: Relative tolerance of the sign-less rule, ONE value for every dtype:
#: ``sqrt(eps)`` of single precision (3.45e-4).  A dtype-based value let a
#: single-precision field upcast to double escape the rule (see the module
#: docstring).
_SIGNLESS_TOL = math.sqrt(2.0 ** -23)


def _signless_tol(p, xp):
    """Relative tolerance of the sign-less rule (:data:`_SIGNLESS_TOL`, the
    same for every dtype); see the module docstring for the measurement
    behind it."""
    return _SIGNLESS_TOL


def _usable_of(p, xp):
    """A pair carries a direction unless its product is exactly zero or
    sign-less: real and negative up to rounding (``Re p < 0`` and
    ``|Im p| <= tol |Re p|``).  A non-finite product counts as usable, so
    that its NaN reaches the reading."""
    re = xp.real(p)
    signless = xp.logical_and(
        xp.logical_and(re < 0.0, xp.isfinite(p)),
        xp.abs(xp.imag(p)) <= _signless_tol(p, xp) * xp.abs(re))
    return xp.logical_and(p != 0.0, xp.logical_not(signless))


def phase_steps(E, axis, *, xp=None):
    """Wrapped phase step per pixel ``angle(E[i + 1] conj(E[i]))`` along
    ``axis``, in rad, at the pair MIDPOINTS (one fewer sample along
    ``axis``), in ``(-pi, pi]``; NaN where a sample of the pair is not
    finite.  A real negative product reads ``pi`` here; see
    :func:`pair_usable`."""
    xp = _xp_of(E, xp)
    return _steps_of(neighbour_products(E, axis, xp=xp), xp)


#: Relative size below which the sum of a pair's two neighbouring products
#: counts as zero for the local half-plane (no reference: the pair is kept).
_LOCAL_REF_ZERO = 1e-12


def pair_usable(E, axis, *, local_half_plane=False, xp=None):
    """Boolean mask, the shape of :func:`phase_steps`: ``False`` where the
    pair carries no direction (product exactly zero, or real and negative --
    a sign-less step of exactly pi; see the module docstring).  Callers that
    weight midpoint steps multiply their weights by it.

    ``local_half_plane=True``: also ``False`` where the pair steps against
    its own surroundings by more than a quarter turn, i.e. where
    ``Re(p conj(q)) <= 0`` with ``q`` the sum of the usable neighbouring
    products on either side along ``axis`` (each weighted by its own size,
    ``|E[i+1]| |E[i]|``, as the kernel weights pairs everywhere).  On an
    interference field that is the pair across an amplitude null: its step
    of about pi takes the sign of whatever small phase rides on it, while
    its brighter neighbours carry the field's local slope.  A steep but
    smooth wavefront keeps every pair (neighbouring steps differ by its
    second derivative, a small fraction of a turn).  Rules: an edge pair
    compares with its one neighbour; a pair with no usable neighbour, or
    whose two neighbours cancel (``|q|`` at most ``_LOCAL_REF_ZERO`` times
    the sum of their sizes), is kept; a run of two or more pairs across a
    shallow null compares each with its neighbours in the run, so steps that
    share the jump (about pi/2 each) are kept; a non-finite pair is kept, so
    that its NaN reaches the reading."""
    xp = _xp_of(E, xp)
    axis = _check_axis(axis)
    p = neighbour_products(E, axis, xp=xp)
    ok = _usable_of(p, xp)
    if not local_half_plane:
        return ok
    n = p.shape[p.ndim + axis]
    pz = xp.where(xp.logical_and(ok, xp.isfinite(p)), p, 0.0)
    edge_shape = list(p.shape)
    edge_shape[p.ndim + axis] = 1
    z = xp.zeros(tuple(edge_shape), dtype=p.dtype)
    if n < 2:
        return ok
    left = xp.concatenate([z, _take(pz, axis, None, -1)], axis=axis)
    right = xp.concatenate([_take(pz, axis, 1, None), z], axis=axis)
    q = left + right
    scale = xp.abs(left) + xp.abs(right)
    has_ref = xp.abs(q) > _LOCAL_REF_ZERO * scale
    fwd = xp.real(p * xp.conj(q)) > 0.0
    keep = xp.logical_or(fwd, xp.logical_not(has_ref))
    keep = xp.logical_or(keep, xp.logical_not(xp.isfinite(p)))
    return xp.logical_and(ok, keep)


def _node_steps(E, axis, xp):
    """Per-sample circular mean of the usable steps either side (rad per
    pixel), on the full shape; see the module docstring."""
    p = neighbour_products(E, axis, xp=xp)
    s = _steps_of(p, xp)
    ok = _usable_of(p, xp)
    edge_shape = list(s.shape)
    edge_shape[s.ndim + axis] = 1
    zs = xp.zeros(tuple(edge_shape), dtype=s.dtype)
    zb = xp.zeros(tuple(edge_shape), dtype=bool)
    # step to the LEFT of sample i is s[i - 1/2] (none for the first);
    # step to the RIGHT of sample i is s[i + 1/2] (none for the last).
    s_left = xp.concatenate([zs, s], axis=axis)
    ok_left = xp.concatenate([zb, ok], axis=axis)
    s_right = xp.concatenate([s, zs], axis=axis)
    ok_right = xp.concatenate([ok, zb], axis=axis)
    pi = math.pi
    # circular mean = left + wrap(right - left) / 2: the arithmetic mean,
    # moved by pi when the two steps are more than pi apart, and brought
    # back into (-pi, pi].  Exactly pi apart: the arithmetic mean.
    d = s_right - s_left
    mean = (s_left + s_right) / 2.0
    circ = xp.where(d > pi, mean - pi, xp.where(d < -pi, mean + pi, mean))
    circ = xp.where(circ > pi, circ - 2.0 * pi,
                    xp.where(circ <= -pi, circ + 2.0 * pi, circ))
    one = xp.where(ok_left, s_left, xp.where(ok_right, s_right, 0.0))
    return xp.where(xp.logical_and(ok_left, ok_right), circ, one)


def local_phase_slope(E, d, axis=-1, *, at='node', xp=None):
    """Local phase slope ``d(phi)/d(axis)`` in rad per unit length, from the
    wrapped neighbour steps, with ``d`` the pitch ALONG ``axis``.

    ``at='node'`` (full shape, see the module docstring) or
    ``at='midpoint'`` (one fewer sample along ``axis``).  Works on 1-D rows
    (``axis=-1``) as well as on 2-D grids."""
    xp = _xp_of(E, xp)
    d = _check_pitch(d, 'axis')
    axis = _check_axis(axis)
    if at == 'node':
        return _node_steps(E, axis, xp) / d
    if at == 'midpoint':
        return phase_steps(E, axis, xp=xp) / d
    raise ValueError(
        f"local_phase_slope: at must be 'node' or 'midpoint', got {at!r}.")


def local_wavevector(E, dx, dy, *, at='node', xp=None) -> Tuple[Any, Any]:
    """Local transverse wavevector ``(k_x, k_y)`` in rad/m of a field
    ``E[..., y, x]`` with x pitch ``dx`` and y pitch ``dy`` (both required).

    ``at='node'``: two full-shape arrays.  ``at='midpoint'``: ``k_x`` of
    shape ``(..., Ny, Nx - 1)`` at the x midpoints and ``k_y`` of shape
    ``(..., Ny - 1, Nx)`` at the y midpoints."""
    xp = _xp_of(E, xp)
    dx = _check_pitch(dx, 'x')
    dy = _check_pitch(dy, 'y')
    return (local_phase_slope(E, dx, -1, at=at, xp=xp),
            local_phase_slope(E, dy, -2, at=at, xp=xp))


def local_direction_cosines(E, dx, dy, wavelength, *, at='node',
                            xp=None) -> Tuple[Any, Any]:
    """Local transverse direction cosines ``(L, M) = (k_x, k_y) / k`` with
    ``k = 2 pi / wavelength`` (``wavelength`` in the medium the field is
    sampled in; the reading is then the optical direction cosine
    ``n sin(theta)`` divided by ``n``).  Layout as :func:`local_wavevector`.
    """
    xp = _xp_of(E, xp)
    dx = _check_pitch(dx, 'x')
    dy = _check_pitch(dy, 'y')
    wl = float(wavelength)
    if not (wl > 0.0):
        raise ValueError(
            f"local_direction_cosines: wavelength must be > 0, got "
            f"{wavelength!r}.")
    k = 2.0 * math.pi / wl
    if at == 'midpoint':
        return (phase_steps(E, -1, xp=xp) / (k * dx),
                phase_steps(E, -2, xp=xp) / (k * dy))
    if at == 'node':
        return (_node_steps(E, -1, xp) / (k * dx),
                _node_steps(E, -2, xp) / (k * dy))
    raise ValueError(
        f"local_direction_cosines: at must be 'node' or 'midpoint', got "
        f"{at!r}.")


def mean_wavevector(E, dx, dy, *, kind='weighted', mask=None,
                    xp: Optional[Any] = None) -> Tuple[float, float]:
    """Mean transverse wavevector ``(k_x, k_y)`` in rad/m of a field, as
    Python floats (``0.0`` on an axis with no usable pair or no power, NaN on
    an axis with a non-finite product).  Not ``jax.jit`` traceable (it
    returns Python floats).

    ``kind='weighted'``: the mean of the wrapped steps weighted by the pair
    weight ``|E[i + 1]| |E[i]|`` over the usable pairs (:func:`pair_usable`).
    Exact on ONE plane wave at any step below pi, and exactly 0 on a real
    field; but NOT a mean of the power: on an interference field a pair
    across an amplitude null steps by about pi, and a null that is merely
    deep (not exactly zero, not sign-less) adds that step at the pair's
    weight.  Measured (validation/refactor/direction_estimator_round4.py
    'sites'): two Gaussian beams at +-0.05 rad with 1e-3 power imbalance,
    true mean 5.0e-5, read 4.2e-3.

    ``kind='circular'``: the angle of the SUM of the neighbour products, a
    circular mean that cannot wrap on a field whose steps straddle +-pi.

    ``kind='momentum'``: the local-momentum expectation, with no angle at
    all::

        k_x = sum_pairs Im(p) / (dx * sum_pairs (|E[i]|^2 + |E[i + 1]|^2) / 2)

    with ``p = E[i + 1] conj(E[i])`` (the discrete
    ``sum Im(conj(E) dE/dx) / sum |E|^2``).  Normalised so that a plane wave
    of step ``h`` rad per pixel reads ``sin(h) / dx``: an UNDER-read by
    ``sin(h) / h`` (1 - 4.1 % at 0.5, 15.9 % at 1.0, 33.5 % at 1.5 rad/px).
    In exchange it is linear in the power of each plane-wave component of a
    superposition (their cross terms oscillate and cancel in the sum), so a
    pair across an interference null adds about nothing: each component is
    counted at ``sin(h_j)`` of its own step, weighted by its own power.  A
    real field reads 0 to rounding.

    ``mask`` (boolean, the shape of ``E``) keeps only pairs whose two
    samples are both in it."""
    xp = _xp_of(E, xp)
    dx = _check_pitch(dx, 'x')
    dy = _check_pitch(dy, 'y')
    if kind not in ('circular', 'weighted', 'momentum'):
        raise ValueError(
            "mean_wavevector: kind must be 'weighted', 'circular' or "
            f"'momentum', got {kind!r}.")
    out = []
    for axis, d in ((-1, dx), (-2, dy)):
        if E.shape[E.ndim + axis] < 2:
            out.append(0.0)
            continue
        p = neighbour_products(E, axis, xp=xp)
        if mask is not None:
            m = xp.logical_and(_take(mask, axis, 1, None),
                               _take(mask, axis, None, -1))
            p = xp.where(m, p, 0.0)
        if not bool(xp.all(xp.isfinite(p))):
            out.append(float('nan'))
        elif kind == 'circular':
            out.append(float(xp.angle(xp.sum(p))) / d)
        elif kind == 'momentum':
            a2 = xp.abs(E) ** 2
            pw = (_take(a2, axis, 1, None) + _take(a2, axis, None, -1)) / 2.0
            if mask is not None:
                pw = xp.where(m, pw, 0.0)
            tot = float(xp.sum(pw))
            out.append(float(xp.sum(xp.imag(p))) / (d * tot)
                       if tot > 0.0 else 0.0)
        else:
            w = xp.where(_usable_of(p, xp), xp.abs(p), 0.0)
            tot = float(xp.sum(w))
            out.append(float(xp.sum(w * xp.angle(p))) / (d * tot)
                       if tot > 0.0 else 0.0)
    return out[0], out[1]
