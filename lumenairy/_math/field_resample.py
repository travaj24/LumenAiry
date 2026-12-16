"""ONE complex-field resampler: a prefiltered B-spline of the DE-CHIRPED residual.

Every place the library moves a sampled complex field onto new sample positions
by interpolation goes through this module.  The rule it implements:

1. De-chirp.  The caller either hands in a field that is already a residual
   against its reference (the remap elements divide out the congruence their
   rays carry) or names the reference here (``reference=``: a tilt plus a
   sphere / parabola, as the library's carrier objects describe it, or any
   callable phase).  The kernel divides ``exp(i phi_ref)`` out on the source
   grid and multiplies it back, evaluated analytically, at the target
   positions, so the quantity that is interpolated is the slow one.
2. Interpolate the complex residual with a prefiltered B-spline of a FIXED
   order (default :data:`SPLINE_ORDER` = 5).  Nothing reads the field to choose
   anything, so the transport is exactly linear in the field.  The field is
   zero outside its grid: the spline coefficients are computed on the field
   zero-padded by :data:`PAD` samples per side, which makes the prefilter's
   boundary transient (``|z_1|^(2 PAD)``, below 1e-17 for every order) invisible
   and the interpolant pass through EVERY sample, including the edge ones.
3. Predict, for EVERY read and for the targets that read actually asks for,
   the change of power it makes.  The prepared field is cut into cells
   (:data:`LOCAL_CELL`); each cell's spectrum (a Hann-windowed tile twice
   the cell, centred on it) is weighted by the interpolator's response to a
   tone at each spatial frequency for the sub-pixel offsets of the targets
   that land in that cell (targets on the nodes contribute exactly
   nothing), and the cells are weighted by the power those targets carry --
   so a loss confined to one region of cells is charged to the reads that
   land there.  The guard resolves loss at the scale of a CELL (64
   samples): a read that selects structure smaller than a cell is scored
   with its cell's average (a tilted patch of 1.5 - 6 samples read on its
   own targets: predicted 0.01 - 0.33 of the measured loss, e.g. 2.2e-4
   against 4.3e-3, 4.7e-3 against 4.4e-2; a 4-sample patch in a 512 box
   2.1e-4 against 2.7e-3; spreading each cell's loss over its samples by a
   local high-frequency density brought those within 2x but moved 14 rows
   of the acceptance table by 6 - 32 %, and was not kept).  Several reads
   that split one logical read (row bands of a remap, chunks of an
   integral) are judged together within :func:`one_logical_read`.
   Added to it: an edge term for targets in the last samples before a grid
   edge (the zero extension rings there; a continued extension misses the
   field's own continuation), and every target OUTSIDE the sampled field,
   charged along the edge's own decay (or at the edge level where the field
   does not decay towards its edge, and the message says the power outside
   is not known).  A field that decays towards its edge and then rises
   again beyond the grid cannot be known from the samples and is charged
   along the decay (an example: predicted 4.0e-3 against a measured
   1.67e-2).  Targets a caller discards with its own stop are passed as
   ``keep`` and are neither read nor judged.  The guard
   ``resample:residual_step`` judges the magnitude of the predicted change
   against :data:`DEFICIT_BAR`; the record carries it signed (a GAIN --
   the interpolant overshooting -- is negative) with the predicted relative
   L2 error, which is named in the message and does not refuse.  It is
   recorded on the active numerics record for every read whatever the
   disposition (``'error'`` / ``'warn'`` / ``'ignore'``, default
   :data:`ON_UNDERSAMPLED` = ``'error'``: an under-resolved resample is a
   wrong answer).  The message says whether the change is content ALIASED in
   the samples (above 0.8 of the band limit: a hard edge, a point, an
   under-sampled upstream field; on a hard edge the interpolant changes the
   field the samples define, which there includes the samples' own
   band-limited ringing -- a statement about the resample, not that the
   optical answer is wrong; cured by a soft edge, finer sampling where the
   field is made, or 'warn'), lost by the
   INTERPOLATOR (cured by a reference, a higher order or a finer grid), at
   the GRID EDGE, or by targets OUTSIDE THE SAMPLED FIELD (cured by a larger
   input window or a field dark at its grid edge).  What is predicted is
   the change against the band-limited field the SAMPLES carry; how far the
   samples themselves miss a continuous object (a hard-edged disc's lattice
   count: its samples carry 0.998 - 1.004 of the disc's area at radius 20
   - 60 samples, and the sign flips with a 0.37-sample shift of its centre)
   is upstream of any interpolator and not predicted.  Measured, order 5,
   random targets (validation/probe_field_resampler/measure_guard_discs.py):
   a hard disc of radius 20 / 60 / 150 / 400 samples loses 2.6e-3 - 3.0e-3
   / 8.5e-4 - 9.8e-4 / 3.1e-4 - 3.3e-4 / 0.9e-4 - 1.3e-4 of its samples'
   power and is predicted at 0.56 - 1.51 of that (refused at 20 and 60:
   a hard aperture 120 samples across or smaller is refused at the
   default; cures: a soft edge -- rolled off over 3 samples the loss is
   1.5e-5 or less --, finer sampling, or 'warn'); rolled-off discs are
   predicted at 0.53 - 2.6 of losses of 4e-7 - 1.5e-5.  Chirped content
   (a curved Gaussian) is over-predicted by up to about 1.5x.  A
   grid-filling Maslov coarse output at sub-sampling 4 is predicted 5.1e-3
   against 1.9e-3 measured (refused).
4. Refuse a non-finite input (NaN or inf) outright, as every other entry of
   the library does: a single NaN reaches every output sample of a global
   spline.

Why it exists.  Interpolating a field whose phase turns quickly from pixel to
pixel removes power and lifts the wings: a bilinear sample of a phasor that
advances ``phi`` per pixel has modulus ``|cos(phi / 2)|`` midway between
nodes.  The library had about eight such sites with three policies (bilinear on
a residual, cubic on a de-chirped field, splines without de-chirp, amplitude
and phase interpolated separately).  Their measured loss laws, against an
exact analytic reference, are in
``validation/probe_field_resampler/measure_resample_policies.py``.

Coordinates.  The source grid is ``x_i = x0 + i dx``, ``y_j = y0 + j dy`` with
SEPARATE pitches; targets are physical ``(x, y)``
(:func:`sample_field_spline`) or fractional pixel indices ``(row, col)``
(:func:`sample_field_spline_index`, row from y, column from x).

Support.  ``support='grid'`` interpolates every sample.  ``support='centred'``
drops the one unpaired sample of an even-length axis (index 0 of the
library's ``(arange(N) - N/2) d`` axis) before the prefilter, so the
interpolant of a mirror-symmetric field is mirror-symmetric about the grid
centre to rounding.  A global prefilter otherwise carries that one sample's
asymmetry tens of pixels inwards.

Extension past the grid, per site (one default for all is a later change):

* ``'zero'`` -- the field is dark outside its grid, the physical statement
  for a sampled field: every remap (rotationally symmetric, 2-D input read,
  tangent-facet), the traced residual transport, ``resample_field`` and the
  gap / system resample-backs.  A target past the last sample reads the
  interpolant's own tail and is charged as a read outside the field.
* ``'linear'`` (odd reflection about the edge sample) -- the Maslov
  element's input read (its entrance points run past the grid of inputs
  that are not dark at their edge, where the zero extension rang at 1.12 of
  the edge value) and the 2-D remap's legacy launch-lattice read (the fan
  simply stops; it is not dark beyond).
* ``'edge'`` (constant) -- the Maslov output upsample (the fine grid reaches
  at most a fraction of a coarse sample past the coarse grid's last node).

A continued extension is read up to :data:`CONTINUED_REACH` (half a sample)
past the last sample and is exactly 0 beyond.

Backends.  The prefilter and the stencil evaluation are ``scipy.ndimage``'s
on NumPy arrays and ``cupyx.scipy.ndimage``'s (the same API) on CuPy arrays;
``xp`` is taken from the field unless given.  JAX has no prefiltered spline
and is refused with a message rather than silently copied to the host.
"""
from __future__ import annotations

import contextlib
import contextvars
import functools
import math
import warnings
from typing import Any, Callable, Dict, Iterator, Optional

import numpy as np

from .. import _row_pool as _rp

#: Default B-spline order of the resampler (field-independent).  Quintic: its
#: near-Nyquist attenuation is about ten times below the cubic's (kept power
#: for a tone at 1.40 rad/px, 4.5 samples per fringe: quintic 0.9988, cubic
#: 0.984).
SPLINE_ORDER = 5

#: Zero samples added on every side before the prefilter.  The recursive
#: prefilter's boundary transient decays as ``|z_1|^n`` (quintic
#: ``|z_1| = 0.4306``, cubic 0.2679); a transient that runs to the pad's far
#: end and back has fallen by ``|z_1|^(2 PAD)`` = 2.6e-18 (quintic), so the
#: coefficients are those of the zero-extended field to rounding.  A
#: continued extension (``extend='edge'`` / ``'linear'``) uses twice this.
PAD = 24

#: Default disposition of the ``resample:residual_step`` guard when a call
#: site does not pass one: a resample predicted to miss the field by more
#: than the bar is a wrong answer, so it refuses.  A module constant, so it
#: is in the numerics fingerprint; the per-call value is recorded with the
#: guard.
ON_UNDERSAMPLED = 'error'

#: The per-call disposition an entry point hands to every kernel call it
#: makes (:func:`policy_scope`); ``None`` outside such a call.
_SCOPED_POLICY: contextvars.ContextVar = contextvars.ContextVar(
    'lumenairy_resample_policy', default=None)


@contextlib.contextmanager
def policy_scope(on_resample: Optional[str]) -> Iterator[None]:
    """Within the block, kernel calls that are not given ``on_undersampled``
    use ``on_resample`` (``None`` leaves :data:`ON_UNDERSAMPLED` in force).
    How a public entry point (``apply_real_lens(on_resample=...)``) reaches
    every resample its call makes without threading the keyword through each
    internal helper.  A context variable: per thread and per task, so a
    concurrent call keeps its own."""
    if on_resample is None:
        # an entry point called with the default leaves an outer scope (a
        # system or chain call that set one) in force
        yield
        return
    tok = _SCOPED_POLICY.set(on_resample)
    try:
        yield
    finally:
        _SCOPED_POLICY.reset(tok)

#: The read groups of the active :func:`one_logical_read` block (``None``
#: outside one): per prepared field, the statistics its reads accumulate.
_READ_GROUPS: contextvars.ContextVar = contextvars.ContextVar(
    'lumenairy_resample_read_groups', default=None)


@contextlib.contextmanager
def one_logical_read() -> Iterator[None]:
    """Within the block, the reads of each prepared field are judged
    TOGETHER, once, when the block ends: their targets' statistics are
    summed and the guard takes one disposition per field.  For a site whose
    reads split one logical read (the row bands of a remap, the chunks of an
    integral), so that one chunk over the bar does not refuse a call whose
    whole read is under it, nor one under it hide the rest.  Reads made in
    another thread, or of a field prepared without the guard, are judged as
    usual.  A nested block joins the outer one; on an exception nothing is
    judged."""
    if _READ_GROUPS.get() is not None:
        yield
        return
    groups: Dict[int, Any] = {}
    tok = _READ_GROUPS.set(groups)
    try:
        yield
    except BaseException:
        _READ_GROUPS.reset(tok)
        raise
    _READ_GROUPS.reset(tok)
    for fs, st in groups.values():
        if st.n:
            _judge_targets(fs, st)


def judged_as_one_read(fn: Callable) -> Callable:
    """Decorator: the call runs inside :func:`one_logical_read`."""
    @functools.wraps(fn)
    def _wrapped(*args, **kwargs):
        with one_logical_read():
            return fn(*args, **kwargs)
    return _wrapped


def _group_stats(fs):
    """The statistics the active :func:`one_logical_read` block keeps for
    ``fs``, or ``None`` outside one."""
    groups = _READ_GROUPS.get()
    if groups is None:
        return None
    ent = groups.get(id(fs))
    if ent is None:
        ent = groups[id(fs)] = (fs, _TargetStats(fs))
    return ent[1]


def scoped_policy() -> Optional[str]:
    """The disposition the active :func:`policy_scope` hands down, or
    ``None`` when the entry point's caller passed none."""
    return _SCOPED_POLICY.get()


#: Bar on the PREDICTED POWER DEFICIT of the resample (1 - power the
#: interpolant returns at the targets / power the field has there), the
#: quantity the guard judges: the former kept-power bar (0.9995), now taken
#: from the spectrum of the residual and the targets' offsets instead of one
#: tone.  A single tone trips at 1.25 / 0.64 / 0.055 rad per pixel at orders
#: 5 / 3 / 1.  Measured on refused calls of the test suite (independent
#: review): between this bar and a relative L2 error of 1e-2 the power is
#: right within 1e-4 and only profile wings at -45 to -67 dB move, where a
#: relative L2 bar refused inherent edge content.
DEFICIT_BAR = 5.0e-4

#: The predicted RELATIVE L2 ERROR of the interpolated field at which a
#: single tone loses :data:`DEFICIT_BAR` of its power (3.40e-4 quintic,
#: 3.06e-4 cubic, 2.76e-4 bilinear): recorded and named in the message as
#: information; it does not refuse and does not warn.
REL_L2_BAR = 3.5e-4

#: The former bar, kept as information: the tone kept power at the step the
#: report quotes (:func:`tone_kept_power`).
KEPT_POWER_BAR = 0.9995

#: Pixel pairs whose product ``|E_i E_(i+1)|`` is below this fraction of the
#: peak intensity carry no phase worth scoring (a dark pixel's phase is noise).
STEP_FLOOR = 1.0e-6

_GUARD = 'resample:residual_step'
_SUPPORTS = ('grid', 'centred')

# ---------------------------------------------------------------------------
# backend
# ---------------------------------------------------------------------------


def _namespace(F, xp):
    if xp is not None:
        return xp
    try:
        from ..backend.array import array_namespace
        return array_namespace(F)
    except ImportError:                                  # pragma: no cover
        return np


def _ndimage(xp):
    """``scipy.ndimage`` for NumPy, ``cupyx.scipy.ndimage`` for CuPy (the same
    ``spline_filter`` / ``map_coordinates`` API); anything else is refused."""
    if xp is np:
        import scipy.ndimage as ndi
        return ndi
    name = getattr(xp, '__name__', '')
    if name.startswith('cupy'):
        import cupyx.scipy.ndimage as ndi  # pragma: no cover
        return ndi                                     # pragma: no cover
    raise NotImplementedError(
        f"field_resample: no prefiltered B-spline for the array backend "
        f"{name or xp!r} (JAX's ndimage interpolates at order <= 1 only).  "
        f"Convert the field with lumenairy.backend.to_numpy before "
        f"resampling; the library does not copy it to the host silently.")


# ---------------------------------------------------------------------------
# closed-form kept power of the B-spline interpolator for a tone
# ---------------------------------------------------------------------------

def _bspline(x, n):
    """Centred cardinal B-spline of order ``n`` at ``x`` (NumPy)."""
    x = np.asarray(x, dtype=np.float64)
    if n == 0:
        # the box: 0 ** 0 is 1 in the general formula, which made the old
        # order-0 table NaN
        return ((x >= -0.5) & (x < 0.5)).astype(np.float64)
    out = np.zeros_like(x)
    h = 0.5 * (n + 1)
    for j in range(n + 2):
        t = x + h - j
        out += ((-1.0) ** j) * math.comb(n + 1, j) * np.where(t > 0.0, t, 0.0) ** n
    return out / math.factorial(n)


@functools.lru_cache(maxsize=8)
def _kept_table(order: int):
    """``(phi, K)`` on ``[0, pi]``: the power a B-spline interpolant of
    ``order`` keeps for the tone ``exp(i phi k)``, averaged over the fractional
    offset of the target (exact at the nodes, lowest midway)."""
    phi, K, _C = _gain_tables(order)
    return phi, K


#: Phase step grid of the gain tables (radians per sample, ``[0, pi]``).
_PHI = np.linspace(0.0, np.pi, 1025)
_PHI.setflags(write=False)


@functools.lru_cache(maxsize=8)
def _gain_basis(order: int):
    half = order // 2 + 2
    m = np.arange(-half, half + 1, dtype=np.float64)
    # H(phi) = sum_m beta(m) cos(phi m): the prefilter's transfer function
    H = (_bspline(m, order)[None, :]
         * np.cos(_PHI[:, None] * m[None, :])).sum(axis=1)
    return m, H


def _offset_gains(order: int, us, ws):
    """``(K, C)`` on :data:`_PHI` for targets at fractional offsets ``us``
    (weights ``ws``, summing to 1): for the tone ``exp(i phi k)`` the
    order-``order`` interpolant at offset ``u`` returns the tone times
    ``G(u, phi) = sum_m beta(u - m) exp(i phi (m - u)) / H(phi)``;
    ``K = sum w |G|^2``, ``C = sum w G`` (complex; ``G(u, -phi)`` is the
    conjugate of ``G(u, phi)``).  A target ON a node (``u == 0``) has
    ``G = 1`` exactly, so targets all on nodes predict exactly zero."""
    m, H = _gain_basis(int(order))
    us = np.asarray(us, dtype=np.float64).reshape(-1)
    ws = np.asarray(ws, dtype=np.float64).reshape(-1)
    node = us == 0.0
    B = _bspline(us[:, None] - m[None, :], int(order))      # (nu, nm)
    dm = m[None, :] - us[:, None]
    K = np.empty(_PHI.size, dtype=np.float64)
    C = np.empty(_PHI.size, dtype=np.complex128)
    for c0 in range(0, _PHI.size, 128):
        ph = _PHI[c0:c0 + 128]
        G = (B[None, :, :] * np.exp(1j * ph[:, None, None] * dm[None, :, :])
             ).sum(axis=2) / H[c0:c0 + 128, None]
        if node.any():
            G[:, node] = 1.0
        K[c0:c0 + 128] = (G.real ** 2 + G.imag ** 2) @ ws
        C[c0:c0 + 128] = G @ ws
    return K, C


@functools.lru_cache(maxsize=8)
def _gain_tables(order: int):
    """``(phi, K, C)`` on ``[0, pi]`` averaged UNIFORMLY over the target
    offset (``K = <|G|^2>_u``, ``C = <G>_u``, real for the symmetric
    B-splines).  The offset-averaged squared error of a tone is then
    ``K - 2 Re C + 1`` (per axis; the tensor spline multiplies the axes'
    gains).  ``|G(u)|^2`` is a polynomial of degree ``2 order`` in ``u``
    between the B-spline knots (integers for odd orders, half-integers for
    even ones), so 8-point Gauss-Legendre on each half of ``[0, 1]``
    integrates it exactly.  A pure function of ``order``; the arrays are
    read-only."""
    g, gw = np.polynomial.legendre.leggauss(8)
    u = np.concatenate([0.25 * (g + 1.0), 0.5 + 0.25 * (g + 1.0)])
    uw = np.concatenate([0.25 * gw, 0.25 * gw])
    K, C = _offset_gains(order, u, uw)
    C = C.real.astype(np.complex128)
    K.setflags(write=False)
    C.setflags(write=False)
    return _PHI, K, C


def tone_error(step, order: int = SPLINE_ORDER):
    """Offset-averaged relative L2 error of the ``order`` interpolant of a
    unit tone advancing ``step`` radians per pixel along one axis."""
    phi, K, C = _gain_tables(int(order))
    s = np.abs(np.asarray(step, dtype=np.float64))
    s = np.where(s > np.pi, np.pi, s)
    e2 = np.interp(s, phi, K) - 2.0 * np.interp(s, phi, C.real) + 1.0
    return np.sqrt(np.maximum(e2, 0.0))


def tone_kept_power(step, order: int = SPLINE_ORDER):
    """Kept power of the ``order`` B-spline interpolant of a unit tone that
    advances ``step`` radians per pixel, averaged over target offsets.  Exact
    1 at ``step = 0``; ``|step|`` is folded into ``[0, pi]``."""
    phi, K = _kept_table(int(order))
    s = np.abs(np.asarray(step, dtype=np.float64))
    s = np.where(s > np.pi, np.pi, s)
    return np.interp(s, phi, K)


# ---------------------------------------------------------------------------
# reference phases
# ---------------------------------------------------------------------------

def reference_from_carrier(carrier, wavelength: float) -> Callable:
    """A ``reference=`` callable ``(x, y) -> phase (rad)`` from the library's
    carrier descriptions: a :class:`~lumenairy.propagators.carrier_field.
    CarrierSpec` (anything with ``eikonal_at``), a ``TiltedCarrier``
    (``R, L, M, x0, y0``) or a float ``R`` (on-axis exact sphere; ``inf`` is
    the identity).  ABSOLUTE coordinates, metres; phase ``k0 * eikonal``."""
    k0 = 2.0 * np.pi / float(wavelength)
    if hasattr(carrier, 'eikonal_at'):
        spec = carrier
    else:
        from ..propagators.carrier_field import CarrierSpec
        if all(hasattr(carrier, a) for a in ('R', 'L', 'M', 'x0', 'y0')):
            spec = CarrierSpec(R=float(carrier.R),
                               centre=(float(carrier.x0), float(carrier.y0)),
                               tilt=(float(carrier.L), float(carrier.M)))
        else:
            spec = CarrierSpec(R=float(carrier))

    def _phase(x, y):
        # the carrier objects evaluate on the host; coordinates on another
        # backend go through it and come back on that backend
        if isinstance(x, np.ndarray) or np.isscalar(x):
            return k0 * np.asarray(spec.eikonal_at(x, y), dtype=np.float64)
        from ..backend.array import array_namespace, to_backend, to_numpy
        xpb = array_namespace(x)
        return to_backend(k0 * np.asarray(
            spec.eikonal_at(to_numpy(x), to_numpy(y)), dtype=np.float64), xpb)
    _phase._reference_kind = 'carrier'
    return _phase


def quadratic_reference(c0=0.0, d0=0.0, c1=0.0, c2=0.0, d2=0.0, *,
                        k0=1.0) -> Callable:
    """``k0 * (c0 x + d0 y + c1 x^2 / 2 + c2 x y + d2 y^2 / 2)``: a tilt plus a
    general (astigmatic) parabola, the form the tangent-facet remap fits."""
    c0, d0, c1, c2, d2, k0 = (float(c0), float(d0), float(c1), float(c2),
                              float(d2), float(k0))

    def _phase(x, y):
        return k0 * (c0 * x + d0 * y + (0.5 * c1) * x * x + c2 * x * y
                     + (0.5 * d2) * y * y)
    _phase._reference_kind = 'quadratic'
    return _phase


def far_field_chirp_reference(z: float, wavelength: float, window_x: float,
                              window_y: float) -> Optional[Callable]:
    """The output chirp ``exp(i k (x^2 + y^2) / (2 z))`` of a single-FFT
    Fresnel / scalable-angular-spectrum step of length ``z`` (``wavelength``
    in the medium) as a ``reference=`` -- decided from the geometry alone,
    never from the field: only in the FAR field of the input window (window
    Fresnel number ``(window_x / 2) (window_y / 2) / (wavelength z)`` below
    1), where every field the window can hold leaves as that chirp times a
    slowly varying envelope; ``None`` otherwise, where the near field of the
    input is not that chirp and dividing it out ADDS phase to interpolate
    (measured: a Gaussian of waist 40 um after 2 mm in glass, predicted
    error 1.9e-6 without the chirp, 1.06e-4 with it).  The resample-back
    gates that call this take their spline leg only when the output window
    exceeds one period of the input sampling, which for the window sizes in
    use is the near field, so there the reference is normally ``None``."""
    z = float(z)
    if not (z > 0.0 and math.isfinite(z)):
        return None
    nf = (0.5 * float(window_x)) * (0.5 * float(window_y)) / (
        float(wavelength) * z)
    if not (nf < 1.0):
        return None
    ref = quadratic_reference(c1=1.0 / z, d2=1.0 / z,
                              k0=2.0 * np.pi / float(wavelength))
    return ref


# ---------------------------------------------------------------------------
# the residual-step report
# ---------------------------------------------------------------------------

class _AxisAcc:
    """Running weighted phase-step statistics for one axis."""

    nbins = 4096

    def __init__(self):
        self.hist = np.zeros(self.nbins, dtype=np.float64)
        self.hist_s = np.zeros(self.nbins, dtype=np.float64)
        self.sws2 = 0.0
        self.smax = 0.0

    def merge(self, other):
        """Add the statistics of ``other`` (a partial accumulator)."""
        self.hist += other.hist
        self.hist_s += other.hist_s
        self.sws2 += other.sws2
        self.smax = max(self.smax, other.smax)

    def add(self, w, s, smax_floor, xp):
        """``w`` weights (0 for dark pairs), ``s`` steps in [0, pi]."""
        self.sws2 += float(xp.sum(w * (s * s), dtype=xp.float64))
        self.smax = max(self.smax,
                        float(xp.max(s * (w > smax_floor))))
        idx = xp.minimum((s * (self.nbins / np.pi)).astype(xp.int32),
                         self.nbins - 1).reshape(-1)
        h = xp.bincount(idx, weights=w.reshape(-1), minlength=self.nbins)
        hs = xp.bincount(idx, weights=(w * s).reshape(-1),
                         minlength=self.nbins)
        self.hist += np.asarray(h.get() if hasattr(h, 'get') else h,
                                dtype=np.float64)
        self.hist_s += np.asarray(hs.get() if hasattr(hs, 'get') else hs,
                                  dtype=np.float64)

    def result(self, phi_t, K_t):
        sw = float(self.hist.sum())
        if not (sw > 0.0):
            return None
        c = np.cumsum(self.hist)
        i999 = int(np.searchsorted(c, 0.999 * c[-1]))
        # kept power: the tone's closed form at each bin's weighted-mean step
        # (the bin is pi / 4096 wide, so the error is second order in it)
        on = self.hist > 0.0
        s_bin = self.hist_s[on] / self.hist[on]
        kept = float((self.hist[on] * np.interp(s_bin, phi_t, K_t)).sum()) / sw
        return {'rms': math.sqrt(max(self.sws2, 0.0) / sw),
                'p999': (i999 + 1) * np.pi / self.nbins,
                'max': self.smax, 'kept': kept}


def _wrap(d, xp):
    """Phase difference folded into ``[0, pi]`` (its magnitude)."""
    d = xp.abs(d)
    return xp.where(d > np.pi, np.float32(2.0 * np.pi) - d, d)


def _dct2(A, xp):
    """Orthonormal 2-D DCT-II of a real array (the spectrum of the array's
    even, mirror extension: no wrap-around jump at the box edges)."""
    if xp is np:
        import scipy.fft as sfft
        return sfft.dctn(A, type=2, norm='ortho', workers=-1)
    import cupyx.scipy.fft as cfft  # pragma: no cover
    return cfft.dctn(A, type=2, norm='ortho')            # pragma: no cover


def _fft2(A, xp):
    if xp is np:
        import scipy.fft as sfft
        return sfft.fft2(A, workers=-1)
    return xp.fft.fft2(A)                                # pragma: no cover


#: Spatial frequency (fraction of the band limit, per axis) above which the
#: predicted loss is counted as content ALIASED in the samples themselves
#: (an edge, a point, an under-sampled upstream field) rather than lost by
#: the interpolator.
HF_EDGE = 0.8

#: Tile side of the tiled (Welch-type) estimate.  A box of at most
#: ``_TILE_MIN_ELEMS`` samples is scored whole.
TILE = 256
_TILE_MIN_ELEMS = 4 * TILE * TILE

#: Strata of the tile sample, as boundaries of the cumulative power of the
#: tiles ranked bright to dim: four equal strata over the brighter half, then
#: halving towards the dim end (the last at 1 - 2**-16), so the flanks of a
#: beam -- where a curvature's or an aperture's interpolation error lives,
#: at little power -- are sampled as finely as its core.
_TILE_STRATA_EDGES = tuple([0.0, 0.125, 0.25, 0.375]
                           + [1.0 - 2.0 ** -k for k in range(1, 17)] + [1.0])

#: Width (samples) of the band inside the grid edge where the edge term
#: (:func:`_edge_response`) is counted for the targets that land there.
EDGE_BAND = 3.0


def _tile_starts(n, t):
    if n <= t:
        return [0], n
    s = list(range(0, n - t + 1, t))
    if s[-1] + t < n:
        s.append(n - t)                  # the last tile ends on the box edge
    return s, t


def _tile_col_bounds(nx):
    """Column bounds of the tile lattice of :func:`_tile_plan`."""
    sx, tx = _tile_starts(nx, TILE)
    return list(sx) + [x0 + tx for x0 in sx]


def _tile_plan(R, xp, RS=None, col_bounds=None):
    """Deterministic tile sample of the box ``R``: the tiles (a lattice of
    ``TILE`` squares covering the box, the last row / column flush with its
    edge) are ranked by power, the ranking is cut into the strata of
    :data:`_TILE_STRATA_EDGES` (fractions of the cumulative power), and each
    stratum is represented by the tile at its middle, with the stratum's
    share of the power as weight.  So the bright core, the flanks and the dim
    edge of a beam (where an aperture's edge content sits) each get tiles,
    whatever the beam's shape; no random numbers.  ``RS`` / ``col_bounds``:
    the box's row-segment power table (:func:`_row_segment_power`) when the
    caller has one (its bounds must include :func:`_tile_col_bounds`).
    Returns ``[((y0, x0, ty, tx), weight, tile_power), ...]`` and the total
    power of the tile lattice."""
    ny, nx = int(R.shape[0]), int(R.shape[1])
    sy, ty = _tile_starts(ny, TILE)
    sx, tx = _tile_starts(nx, TILE)
    if RS is None:
        col_bounds = _seg_bounds(nx, _tile_col_bounds(nx))
        RS = _row_segment_power(R, col_bounds, xp, _guard_threads(xp, ny * nx))
    seg = {int(v): k for k, v in enumerate(col_bounds)}
    pw = np.zeros((len(sy), len(sx)), dtype=np.float64)
    for i, y0 in enumerate(sy):
        rs = RS[y0:y0 + ty].sum(axis=0)
        for j, x0 in enumerate(sx):
            pw[i, j] = float(rs[seg[x0]:seg[x0 + tx]].sum())
    flat = pw.ravel()
    rank = np.argsort(-flat, kind='stable')
    cum = np.cumsum(flat[rank])
    tot = float(cum[-1]) if cum.size else 0.0
    if not (tot > 0.0):
        return [], 0.0
    picks: Dict[int, float] = {}
    edges = _TILE_STRATA_EDGES
    for lo, hi in zip(edges[:-1], edges[1:]):
        mid = 0.5 * (lo + hi) * tot
        t = int(rank[min(int(np.searchsorted(cum, mid)), rank.size - 1)])
        picks[t] = picks.get(t, 0.0) + (hi - lo)
    out = []
    for t in sorted(picks):
        i, j = divmod(t, len(sx))
        out.append(((sy[i], sx[j], ty, tx), picks[t], float(flat[t])))
    return out, tot


def _spectral_prediction(R, order, xp, plan=None):
    """Offset-averaged prediction for the whole box ``R`` (no targets
    known): the local estimator with every cell weighted by its own power
    and the targets spread uniformly over the offsets.  ``rel_l2``,
    ``deficit`` and the aliased fractions of each.  (``plan`` is accepted
    for older callers and not used.)"""
    st = _local_state(xp.asarray(R), int(order), xp)
    wu = np.full(_NOFF + 1, 1.0 / _NOFF)
    wu[0] = 0.0
    d, da, e2, ea = _local_eval(st, wu, wu, st['pw'])
    return {'rel_l2': math.sqrt(max(e2, 0.0)), 'deficit': d,
            'hf_frac': (ea / e2) if e2 > 0.0 else 0.0,
            'hf_frac_deficit': (da / d) if d > 0.0 else 0.0}


def _spectral_rel_l2(R, order, xp):
    """The offset-averaged predicted relative L2 error of the whole box."""
    return _spectral_prediction(R, order, xp)['rel_l2']


def _accumulate_steps(R, acc, floor, sfl, scale, band, xp):
    """Add the phase steps of ``R`` to the axis accumulators, pair weights
    ``|R_i R_(i+1)|`` times ``scale``.  One pass: |R| and arg R once per band
    (one row of overlap for the y steps), every step a wrapped difference of
    real arrays.  Single precision: these are statistics of the steps
    (resolved to ~1e-7 rad), and the band arithmetic is memory-bound."""
    ny = int(R.shape[0])
    for r0 in range(0, ny, band):
        r1 = min(ny, r0 + band + 1)
        blk = R[r0:r1].astype(xp.complex64)
        a = xp.abs(blk)
        ph = xp.angle(blk)
        last = r1 == ny
        ax_rows = slice(0, a.shape[0] if last else a.shape[0] - 1)
        if blk.shape[1] > 1:
            w = a[ax_rows, 1:] * a[ax_rows, :-1]
            w = xp.where(w > floor, w, 0.0)
            if scale != 1.0:
                w = w * np.float32(scale)
            acc['x'].add(w, _wrap(ph[ax_rows, 1:] - ph[ax_rows, :-1], xp),
                         sfl * scale, xp)
        if a.shape[0] > 1:
            w = a[1:] * a[:-1]
            w = xp.where(w > floor, w, 0.0)
            if scale != 1.0:
                w = w * np.float32(scale)
            acc['y'].add(w, _wrap(ph[1:] - ph[:-1], xp), sfl * scale, xp)
        del a, ph
        if last:
            break


#: Side of the cells of the LOCAL estimator (samples).  The box is cut into
#: non-overlapping square cells (the last row / column of cells flush with
#: the box edge); each cell's tile spectrum gives its own predicted loss,
#: and a read weights the cells by the power its targets carry there, so a
#: loss confined to one region of cells is charged to the reads that land
#: there and not diluted by the rest of the box.  The cell is the scale
#: the guard resolves: a read selecting structure smaller than a cell is
#: scored with its cell's average (module docstring, item 3).  A box with
#: a side below :data:`_LOCAL_MIN_SIDE` is one cell (the whole box);
#: below ``2 * LOCAL_CELL`` the cells are :data:`_LOCAL_CELL_SMALL`.
LOCAL_CELL = 64
_LOCAL_CELL_SMALL = 32
_LOCAL_MIN_SIDE = 64

#: Offset basis of the local estimator: a target's fractional offset ``u``
#: is folded onto ``[0, 1/2]`` (``|G(u)| = |G(1 - u)|``) and binned into
#: :data:`_NOFF` bins, plus the node ``u = 0`` (``G = 1``: targets on the
#: nodes predict exactly zero).  Each cell keeps the bilinear form of its
#: kept power in the per-axis offset weights, so a read costs one small
#: quadratic form per cell.
_NOFF = 8


def _local_cell_side(n_min):
    if n_min < _LOCAL_MIN_SIDE:
        return None
    return LOCAL_CELL if n_min >= 2 * LOCAL_CELL else _LOCAL_CELL_SMALL


#: Each cell's spectrum is taken over a tile this many times the cell side,
#: centred on the cell, under a Hann window, so the cell's own content sits
#: in the window's central half (a cell-sized window weighs the content near
#: the cell's border towards zero, and a loss confined there -- a hard edge,
#: a speckle -- is under-read).  Past the box the tile is padded by
#: :data:`_LOCAL_PAD_MODE`.
_LOCAL_TILE_FACTOR = 2
_LOCAL_PAD_MODE = 'symmetric'

#: The spectra each cell is scored on: the FFT under the Hann window of the
#: centred tile alone.  Adding the DCT-II (mirror) spectrum, the
#: smaller-error one per cell, lowered the prediction on localized content
#: (speckles 1.03 -> 0.47 of the measured deficit, a weak tilted beam beside
#: a strong one 1.05 -> 0.77) and changed nothing else.
_LOCAL_KINDS = ('fft',)

#: Resolution of the local estimator: a predicted power change or squared
#: relative error below this (relative L2 1e-6) is reported as 0.  The cell
#: spectra are single precision, whose rounding puts about 1e-14 of a
#: cell's power on every line; a flat field read off its nodes showed it as
#: a relative L2 of 5e-8.  Eight orders of magnitude under the bar.
SPECTRUM_FLOOR = 1.0e-12

#: A box of at least this many samples builds its statistics (power passes,
#: cell spectra, phase-step tiles) on the library's row threads.
_LOCAL_THREADS_MIN_ELEMS = 1 << 20


def _guard_threads(xp, n_elems):
    """Threads for the guard's statistics of a box of ``n_elems`` samples:
    the library's row-thread count on NumPy, outside a row-thread worker (no
    nested pool), for a box of at least :data:`_LOCAL_THREADS_MIN_ELEMS`
    samples; else 1.  Every threaded loop writes per-item results that are
    combined in a fixed order, so the statistics do not depend on it."""
    if xp is not np or int(n_elems) < _LOCAL_THREADS_MIN_ELEMS:
        return 1
    import threading
    if threading.current_thread().name.startswith(_ROW_POOL_PREFIX):
        return 1
    return int(_rp._row_threads())


def _guard_map(fn, items, nt):
    """``fn(item)`` for every item, on the row threads when ``nt > 1``."""
    items = list(items)
    if nt > 1 and len(items) > 1:
        _rp._rows_map(fn, items)
    else:
        for it in items:
            fn(it)


def _reflect_index(i0, n_take, n):
    """Indices ``i0 .. i0 + n_take - 1`` of an axis of length ``n`` extended
    by mirror reflection with the edge sample repeated (NumPy's
    ``'symmetric'`` padding), as an index array; ``None`` when the range lies
    inside ``[0, n)`` (a plain slice)."""
    if i0 >= 0 and i0 + n_take <= n:
        return None
    m = np.mod(np.arange(i0, i0 + n_take), 2 * n)
    return np.where(m >= n, 2 * n - 1 - m, m)


def _axis_cells(n, t):
    """``(tile starts in the padded box, tile side, cell side, n cells,
    pad)``: non-overlapping cells of side ``t`` (cell ``i`` covers ``[i t,
    min((i + 1) t, n))``; one cell when ``n <= t``), each read through a
    tile of :data:`_LOCAL_TILE_FACTOR` cell sides centred on it in the box
    padded by ``pad`` on each side."""
    c = n if (t is None or n <= t) else t
    k = -(-n // c)
    T = _LOCAL_TILE_FACTOR * c
    pad = T
    starts = [int(pad + i * c + c // 2 - T // 2) for i in range(k)]
    return starts, T, c, k, pad


@functools.lru_cache(maxsize=16)
def _offset_basis_gains(order: int):
    """``(us, K, C)``: the basis offsets (node, then the bin centres on
    ``(0, 1/2]``), ``K(u, phi) = |G(u, phi)|^2`` and ``Re G(u, phi)`` on
    :data:`_PHI` for each (shape ``(_NOFF + 1, len(_PHI))``).  ``Re G`` is
    even under ``u -> 1 - u`` (``Im G`` is odd and averages out over a
    symmetric set of offsets; the error uses the real part)."""
    us = [0.0] + [(b + 0.5) / (2 * _NOFF) for b in range(_NOFF)]
    g = [_offset_gains(order, [u], [1.0]) for u in us]
    Ks = np.array([v[0] for v in g])
    Cs = np.array([v[1].real for v in g])
    Ks.setflags(write=False)
    Cs.setflags(write=False)
    return np.array(us), Ks, Cs


@functools.lru_cache(maxsize=64)
def _cell_axis_tables(order: int, n: int):
    """Per axis of a cell spectrum of length ``n`` (FFT frequencies,
    signed): the basis gains ``KB`` (shape ``(_NOFF + 1, n)``), the basis
    ``Re G`` (``CB``) and the mask of frequencies at or below
    :data:`HF_EDGE` of the band limit."""
    phi = 2.0 * np.pi * np.fft.fftfreq(n)
    a = np.abs(phi)
    m = (a <= HF_EDGE * np.pi).astype(np.float64)
    # the Hann window spreads a line over its neighbouring bins: content
    # within one bin of DC is not resolved by the tile and is scored as DC
    # (else a flat field read at order 0 showed the window's own lobe as a
    # 2 % error)
    a = np.where(np.abs(np.fft.fftfreq(n) * n) <= 1.0, 0.0, a)
    _us, Ks, Cs = _offset_basis_gains(int(order))
    KB = np.array([np.interp(a, _PHI, K) for K in Ks])
    CB = np.array([np.interp(a, _PHI, C) for C in Cs])
    out = (KB, CB, m)
    for v in out:
        v.setflags(write=False)
    return out


def _taper(n):
    """The Hann window over a cell's tile: a cell cut through a beam has no
    edge of its own, and the window's leakage (sidelobes falling at 18 dB
    per octave) keeps the cut out of the spectrum -- with an 8-sample Tukey
    ramp a tilted Gaussian's predicted error was 60x high, with the Hann
    window it is within 1.6x where above 1e-5."""
    return np.sin(np.pi * (np.arange(n) + 0.5) / n) ** 2


def _cell_spectra(W, order, xp, workers=-1):
    """The spectrum of a stack of WINDOWED tiles ``W`` ``(nt, ty, tx)``
    (single precision; :func:`_window_tiles`) reduced on the host to what a
    read needs: per tile the basis forms ``MK = KB_y P KB_x^T`` and ``MC =
    CB_y P CB_x^T`` over all frequencies and over the frequencies at or
    below :data:`HF_EDGE` (``MKlo``, ``MClo``), and their totals.  The FFT
    is single precision (its rounding is about 1e-7 of each line, weighted
    by the interpolator's loss at that line, so the predicted change moves
    by about 1e-7 of itself); ``|S|^2`` and every sum are double.  Every
    left-hand factor is stacked into ONE matrix, so the spectrum is read
    once (one matrix product); the right-hand factors act on the small
    result."""
    nt, ty, tx = (int(v) for v in W.shape)
    if xp is np:
        import scipy.fft as sfft
        S = sfft.fft2(W, axes=(1, 2), workers=workers, overwrite_x=True)
    else:                                                # pragma: no cover
        S = xp.fft.fft2(W, axes=(1, 2))
    # |S|^2 in double, contiguous; one batched matrix product over the tiles
    P = xp.square(S.real).astype(xp.float64)
    P += xp.square(S.imag)
    del S
    KBy, CBy, my = _cell_axis_tables(order, ty)
    KBx, CBx, mx = _cell_axis_tables(order, tx)
    B = KBy.shape[0]
    L = np.concatenate([KBy, CBy, KBy * my, CBy * my,
                        np.vstack([np.ones(ty), my])])
    A = xp.matmul(xp.asarray(L), P)                      # (nt, rows, tx)
    del P
    A = np.asarray(A.get() if hasattr(A, 'get') else A, dtype=np.float64)
    o = 4 * B
    return {'fft': {'MK': A[:, 0:B] @ KBx.T,
                    'MC': A[:, B:2 * B] @ CBx.T,
                    'MKlo': A[:, 2 * B:3 * B] @ (KBx * mx).T,
                    'MClo': A[:, 3 * B:4 * B] @ (CBx * mx).T,
                    'tot': A[:, o].sum(axis=1),
                    'tlo': A[:, o + 1] @ mx}}


def _window_tiles(R, r0, starts, ty, tx, xp):
    """The tiles of one tile row -- rows ``r0 .. r0 + ty - 1`` and columns
    ``c0 .. c0 + tx - 1`` for each ``c0`` in ``starts``, the box extended by
    :data:`_LOCAL_PAD_MODE` reflection past its edges -- under the Hann
    window, single precision, ``(len(starts), ty, tx)``.  Read straight
    from ``R`` (no padded copy of the box)."""
    ny, nx = int(R.shape[0]), int(R.shape[1])
    ri = _reflect_index(r0, ty, ny)
    rows = R[r0:r0 + ty] if ri is None else R[xp.asarray(ri)]
    w2 = xp.asarray((_taper(ty)[:, None] * _taper(tx)[None, :]).astype(
        np.float32))
    W = xp.empty((len(starts), ty, tx), dtype=xp.complex64)
    for j, c0 in enumerate(starts):
        ci = _reflect_index(c0, tx, nx)
        src = rows[:, c0:c0 + tx] if ci is None else rows[:, xp.asarray(ci)]
        if xp is np:
            np.multiply(src, w2, out=W[j], casting='same_kind')
        else:                                            # pragma: no cover
            W[j] = src * w2
    return W


def _seg_bounds(n, *bounds_lists):
    """Sorted union of the segment bounds in ``bounds_lists`` (each a list
    of start indices) plus ``0`` and ``n``."""
    b = {0, int(n)}
    for lst in bounds_lists:
        b.update(int(v) for v in lst if 0 <= int(v) <= n)
    return np.array(sorted(b), dtype=np.int64)


def _box_geometry(ny, nx):
    """``(column bounds, tiled steps?, cy, cx, ncy, ncx)`` of a box: the
    union of its cells' column bounds and (above :data:`_TILE_MIN_ELEMS`)
    the step-tile lattice's, and the cell geometry."""
    t = _local_cell_side(min(ny, nx))
    _s, _t, cy, ncy, _p = _axis_cells(ny, t)
    _s, _t, cx, ncx, _p = _axis_cells(nx, t)
    tiled = ny * nx > _TILE_MIN_ELEMS
    cbs = _seg_bounds(nx, [j * cx for j in range(ncx)],
                      _tile_col_bounds(nx) if tiled else [])
    return cbs, tiled, cy, cx, ncy, ncx


def _row_segment_power(R, col_bounds, xp, nt):
    """``|R|^2`` summed per row over the column segments ``[col_bounds[k],
    col_bounds[k + 1])``: ``(ny, len(col_bounds) - 1)`` float64, one pass
    over the box (row bands on the row threads)."""
    ny = int(R.shape[0])
    nx = int(R.shape[1])
    out = np.zeros((ny, len(col_bounds) - 1))
    band = max(1, (1 << 18) // max(1, nx))
    idx = col_bounds[:-1]

    def one(r0):
        blk = R[r0:r0 + band]
        a2 = blk.real * blk.real + blk.imag * blk.imag
        s = xp.add.reduceat(a2, xp.asarray(idx), axis=1)
        out[r0:r0 + blk.shape[0]] = np.asarray(
            s.get() if hasattr(s, 'get') else s, dtype=np.float64)
    _guard_map(one, range(0, ny, band), nt)
    return out


def _cell_power(RS, col_bounds, ny, nx, cy, cx, ncy, ncx):
    """Per cell the power of its own region (cells are ``[i c, (i + 1)
    c)``, the last one running to the box edge), from the row-segment table
    of :func:`_row_segment_power`."""
    seg = {int(v): k for k, v in enumerate(col_bounds)}
    rb = [i * cy for i in range(ncy)] + [ny]
    cb = [seg[j * cx] for j in range(ncx)] + [seg[nx]]
    pw = np.zeros((ncy, ncx))
    for i in range(ncy):
        rs = RS[rb[i]:rb[i + 1]].sum(axis=0)
        for j in range(ncx):
            pw[i, j] = float(rs[cb[j]:cb[j + 1]].sum())
    return pw


def _local_state(R, order, xp, oy=0, ox=0, pw=None, nt=None):
    """The local estimator's state for the box ``R`` (whose sample ``[0,
    0]`` is sample ``[oy, ox]`` of the prepared grid): the cell geometry,
    per cell the power of its own region (``pw``, computed when not given)
    and the forms of :func:`_cell_spectra`.  Built once per prepared
    field."""
    ny, nx = int(R.shape[0]), int(R.shape[1])
    t = _local_cell_side(min(ny, nx))
    sy, ty, cy, ncy, py = _axis_cells(ny, t)
    sx, tx, cx, ncx, px = _axis_cells(nx, t)
    if nt is None:
        nt = _guard_threads(xp, ny * nx)
    B = _NOFF + 1
    if pw is None:
        cbs = _seg_bounds(nx, [j * cx for j in range(ncx)])
        pw = _cell_power(_row_segment_power(R, cbs, xp, nt), cbs, ny, nx,
                         cy, cx, ncy, ncx)
    st = {'oy': int(oy), 'ox': int(ox), 'cy': cy, 'cx': cx, 'ncy': ncy,
          'ncx': ncx, 'ny': ny, 'nx': nx, 'pw': pw}
    for kind in _LOCAL_KINDS:
        st[kind] = {'MK': np.zeros((ncy, ncx, B, B)),
                    'MKlo': np.zeros((ncy, ncx, B, B)),
                    'MC': np.zeros((ncy, ncx, B, B)),
                    'MClo': np.zeros((ncy, ncx, B, B)),
                    'tot': np.zeros((ncy, ncx)), 'tlo': np.zeros((ncy, ncx))}
    rows = [i for i in range(ncy) if pw[i].sum() > 0.0]
    # tile starts in the box's own coordinates (they reach past its edges,
    # where the box is extended by reflection)
    ry = [s - py for s in sy]
    rx = [s - px for s in sx]

    def one(i):
        W = _window_tiles(R, ry[i], rx, ty, tx, xp)
        res = _cell_spectra(W, order, xp, workers=1 if nt > 1 else -1)
        del W
        for kind in _LOCAL_KINDS:
            for key, v in res[kind].items():
                st[kind][key][i] = v
    # the tile rows are independent: on NumPy they run on the library's row
    # threads (each row's FFT on one thread), else in sequence
    _guard_map(one, rows, nt if len(rows) > 1 else 1)
    return st


def _offset_bins(t, xp=np):
    """Per target, the basis bin of its fractional coordinate ``t`` along
    one axis: 0 ON a node, else ``1 + floor(2 _NOFF g)`` (capped at
    ``_NOFF``) for its offset folded onto ``[0, 1/2]``, ``g = |t -
    rint(t)|``, the distance to the nearest node.  On ``t``'s own backend
    ``xp``."""
    t = xp.asarray(t, dtype=xp.float64).reshape(-1)
    g = t - xp.rint(t)
    xp.abs(g, out=g)
    node = g == 0.0
    g *= 2 * _NOFF
    idx = g.astype(np.intp)
    del g
    xp.minimum(idx, _NOFF - 1, out=idx)
    idx += 1
    idx[node] = 0
    return idx


#: Seed of the weighting subset's jitter (:func:`_stratified_subset`): a
#: constant, so the subset of a read is the same at every call and every
#: thread count.
WEIGHT_SUBSET_SEED = 20261214


def _stratified_subset(n, p, salt=0):
    """Indices of a stratified, jittered subset of ``n`` items: one item
    drawn from each run of ``p`` consecutive items (the last run may be
    shorter), at a position drawn with the fixed seed
    :data:`WEIGHT_SUBSET_SEED` (``salt`` for a second axis).  Unlike a fixed
    stride it cannot lock onto a period of the caller's own target order or
    of the field."""
    n, p = int(n), int(p)
    if p <= 1:
        return np.arange(n)
    starts = np.arange(0, n, p)
    lens = np.minimum(p, n - starts)
    rng = np.random.default_rng((WEIGHT_SUBSET_SEED, int(salt)))
    return starts + np.minimum((rng.random(starts.size) * lens).astype(
        np.int64), lens - 1)


def _local_eval(st, wy, wx, W):
    """:func:`_local_eval_hist` for targets spread over the per-axis basis
    weights ``wy`` / ``wx`` (summing to 1) in every cell, the cells
    weighted by ``W`` (shape ``(ncy, ncx)``): the offset-averaged figures
    of the prepare report."""
    if st is None:
        return 0.0, 0.0, 0.0, 0.0
    H = (np.asarray(W, dtype=np.float64).reshape(-1)[:, None, None]
         * np.outer(wy, wx)[None, :, :])
    return _local_eval_hist(st, H)


def _local_eval_hist(st, H):
    """``(deficit, aliased deficit, rel2, aliased rel2)`` of a read whose
    returned power is ``H`` over (cell, y-offset bin, x-offset bin) (shape
    ``(ncy * ncx, B, B)`` or flat): each cell's spectrum scored at the
    offsets its own targets have, weighted by their power.  Signed: a gain
    (the interpolant's images refilling more than it attenuates) is
    negative."""
    if st is None:
        return 0.0, 0.0, 0.0, 0.0
    B = _NOFF + 1
    H = np.asarray(H, dtype=np.float64).reshape(-1, B, B)
    Wc = H.sum(axis=(1, 2))
    tw = float(Wc.sum())
    if not (tw > 0.0):
        return 0.0, 0.0, 0.0, 0.0
    act = Wc > 0.0
    q = H[act]
    Wa = Wc[act]
    S = st[_LOCAL_KINDS[0]]
    tot = S['tot'].reshape(-1)[act]
    tlo = S['tlo'].reshape(-1)[act]

    def form(k):
        return np.einsum('cab,cab->c', q, S[k].reshape(-1, B, B)[act])
    sk, lk, sc, lc = form('MK'), form('MKlo'), form('MC'), form('MClo')
    safe = np.where(tot > 0.0, tot, 1.0)
    d = np.where(tot > 0.0, (Wa * tot - sk) / safe, 0.0)
    dlo = np.where(tot > 0.0, (Wa * tlo - lk) / safe, 0.0)
    e = np.maximum(sk - 2.0 * sc + Wa * tot, 0.0)
    elo = np.maximum(lk - 2.0 * lc + Wa * tlo, 0.0)
    e2 = np.where(tot > 0.0, e / safe, 0.0)
    ea = np.where(tot > 0.0, np.maximum(e - elo, 0.0) / safe, 0.0)
    d, da, e2, ea = (float(v.sum()) / tw for v in (d, d - dlo, e2, ea))
    # below the resolution of the single-precision cell spectra: zero
    if abs(d) < SPECTRUM_FLOOR:
        d = da = 0.0
    if e2 < SPECTRUM_FLOOR:
        e2 = ea = 0.0
    return d, da, e2, ea


def residual_step_report(R, order: int = SPLINE_ORDER, *, xp=None,
                         band_elems: int = 1 << 20,
                         extend: str = 'zero',
                         _keep_state: bool = False) -> Dict[str, Any]:
    """Phase step per pixel of the residual ``R`` (what a resample of it has
    to interpolate) and its predicted interpolation error, averaged over
    target offsets (the guard itself judges the prediction for the ACTUAL
    targets, at every read of the prepared field).

    Per axis: ``step_rms`` (intensity-weighted rms of ``|angle(R_(i+1)
    conj(R_i))|``), ``step_p999`` (the step below which 99.9 % of the weight
    lies), ``step_max`` (largest step among pairs whose product is above
    1e-3 of the peak intensity); weights are ``|R_i R_(i+1)|``, pairs below
    :data:`STEP_FLOOR` of the peak intensity are dark and not scored.
    ``kept_power`` is the product over the axes of the weighted mean of
    :func:`tone_kept_power` at the local step (the separable tensor spline
    keeps ``K(s_x) K(s_y)`` of a tone).  ``rel_l2`` / ``deficit`` are the
    spectrum's predicted relative L2 error and power deficit, ``hf_frac`` /
    ``hf_frac_deficit`` the parts of each from content above
    :data:`HF_EDGE` of the band limit.  A box larger than 512 x 512 samples
    is scored on a deterministic tile sample (``tiled``).  A flat or empty
    field reports steps 0, ``kept_power`` 1 and zero error."""
    xp = _namespace(R, xp)
    R = xp.asarray(R)
    out: Dict[str, Any] = {'order': int(order)}
    band = max(1, int(band_elems) // max(1, int(R.shape[1])))
    # the peak intensity, and the box of rows / columns holding any pixel
    # above the floor; pairs entirely outside the box widened by one pixel
    # have both pixels at or below the floor, so their product is too and
    # they are never scored -- scoring the box only is exact, and on a padded
    # grid it skips most of the area
    ny0, nx0 = int(R.shape[0]), int(R.shape[1])
    nt = _guard_threads(xp, ny0 * nx0)
    rmax = np.zeros(ny0, dtype=np.float64)
    starts = list(range(0, ny0, band))
    cparts = [np.zeros(nx0, dtype=np.float64) for _ in starts]
    # the same pass fills the row-segment power table of the whole box,
    # used as it is when the box needs no trimming (a field filling its
    # grid); a trimmed box takes its own pass below
    geo0 = _box_geometry(ny0, nx0) if ny0 and nx0 else None
    RS0 = None if geo0 is None else np.zeros((ny0, len(geo0[0]) - 1))
    idx0 = None if geo0 is None else xp.asarray(geo0[0][:-1])

    def _peak_band(k):
        r0 = starts[k]
        blk = R[r0:r0 + band]
        if blk.size:
            a2 = blk.real * blk.real + blk.imag * blk.imag
            rm = xp.max(a2, axis=1)
            cm = xp.max(a2, axis=0)
            rmax[r0:r0 + band] = np.asarray(rm.get() if hasattr(rm, 'get')
                                            else rm)
            cparts[k] = np.asarray(cm.get() if hasattr(cm, 'get') else cm,
                                   dtype=np.float64)
            s = xp.add.reduceat(a2, idx0, axis=1)
            RS0[r0:r0 + blk.shape[0]] = np.asarray(
                s.get() if hasattr(s, 'get') else s, dtype=np.float64)
    _guard_map(_peak_band, range(len(starts)), nt)
    cmax = (np.max(np.stack(cparts), axis=0) if cparts
            else np.zeros(nx0, dtype=np.float64))
    peak = float(rmax.max()) if ny0 else 0.0
    if _keep_state:
        out['_peak'] = peak
    if not math.isfinite(peak):
        out.update({f'step_{q}_{a}': float('nan') for q in ('rms', 'p999', 'max')
                    for a in ('x', 'y')})
        out.update(kept_x=float('nan'), kept_y=float('nan'),
                   kept_power=float('nan'), non_finite=True)
        return out
    oy = ox = 0
    if peak > 0.0:
        on_r = np.flatnonzero(rmax > STEP_FLOOR * peak)
        on_c = np.flatnonzero(cmax > STEP_FLOOR * peak)
        oy = max(0, int(on_r[0]) - 1)
        ox = max(0, int(on_c[0]) - 1)
        R = R[oy:min(ny0, int(on_r[-1]) + 2), ox:min(nx0, int(on_c[-1]) + 2)]
    plan = None
    tile_tot = 0.0
    if peak > 0.0:
        # ONE power pass over the box gives the cells' powers and the tile
        # plan's (a row-segment table on the union of their column bounds)
        ny, nx = int(R.shape[0]), int(R.shape[1])
        nt = _guard_threads(xp, ny * nx)
        cbs, tiled_steps, cy, cx, ncy, ncx = _box_geometry(ny, nx)
        if (ny, nx) == (ny0, nx0):
            RS = RS0
        else:
            RS = _row_segment_power(R, cbs, xp, nt)
        if tiled_steps:
            # a deterministic tile sample for the phase-step statistics only
            plan, tile_tot = _tile_plan(R, xp, RS, cbs)
            if not plan:
                plan = None
        pw = _cell_power(RS, cbs, ny, nx, cy, cx, ncy, ncx)
        del RS
        # the local estimator (one cell for a small box); the box-wide
        # figures below weight the cells by their own power, for targets
        # spread uniformly over the offsets
        state = _local_state(R, int(order), xp, oy, ox, pw=pw, nt=nt)
        wu = np.full(_NOFF + 1, 1.0 / _NOFF)
        wu[0] = 0.0
        d, da, e2, ea = _local_eval(state, wu, wu, state['pw'])
        out.update(rel_l2=math.sqrt(max(e2, 0.0)), deficit=d,
                   hf_frac=(ea / e2) if e2 > 0.0 else 0.0,
                   hf_frac_deficit=(da / d) if d > 0.0 else 0.0,
                   cells=int(state['ncy'] * state['ncx']))
        out['tiled'] = out['cells'] > 1
        if _keep_state:
            out['_state'] = state
        else:
            del state
    else:
        out['tiled'] = False
        out.update(rel_l2=0.0, deficit=0.0, hf_frac=0.0, hf_frac_deficit=0.0)
        if _keep_state:
            out['_state'] = None
    phi_t, K_t = _kept_table(int(order))
    acc = {'x': _AxisAcc(), 'y': _AxisAcc()}
    if peak > 0.0:
        floor = np.float32(STEP_FLOOR * peak)
        sfl = 1.0e-3 * peak
        if plan is None:
            _accumulate_steps(R, acc, floor, sfl, 1.0, band, xp)
        else:
            # each stratum's tile stands for the stratum's power; the tiles
            # are scored independently (on the row threads) and their
            # statistics added in plan order
            parts = [{'x': _AxisAcc(), 'y': _AxisAcc()} for _ in plan]

            def _steps_tile(k):
                (y0, x0, ty, tx), w, p_t = plan[k]
                if p_t > 0.0:
                    _accumulate_steps(R[y0:y0 + ty, x0:x0 + tx], parts[k],
                                      floor, sfl, w * tile_tot / p_t, band,
                                      xp)
            _guard_map(_steps_tile, range(len(plan)), nt)
            for p in parts:
                acc['x'].merge(p['x'])
                acc['y'].merge(p['y'])
    kept = 1.0
    for nm in ('x', 'y'):
        st = acc[nm].result(phi_t, K_t)
        if st is None:
            st = {'rms': 0.0, 'p999': 0.0, 'max': 0.0, 'kept': 1.0}
        out[f'step_rms_{nm}'] = st['rms']
        out[f'step_p999_{nm}'] = st['p999']
        out[f'step_max_{nm}'] = st['max']
        out[f'kept_{nm}'] = st['kept']
        kept *= st['kept']
    out['kept_power'] = kept
    return out


# ---------------------------------------------------------------------------
# the kernel
# ---------------------------------------------------------------------------

class FieldSpline:
    """Prefiltered B-spline coefficients of a de-chirped complex field, the
    grid they live on, the reference to put back, and what the guard needs
    to judge the resample for its targets.

    Build with :func:`prepare_field_spline`; sample with
    :func:`sample_field_spline` / :func:`sample_field_spline_index` /
    :func:`sample_field_spline_grid`.  The coefficients are two float arrays
    (real and imaginary parts) of the zero-padded grid, ``(ny + 2 PAD, nx +
    2 PAD)`` -- the same two grids a real/imaginary pair of the field
    occupies, plus the pad.  ``report`` holds the prepare-time report
    (offset-averaged prediction, phase steps); every read judges the
    prediction for its own targets and updates it."""

    __slots__ = ('cr', 'ci', 'order', 'shape', 'dx', 'dy', 'x0', 'y0',
                 'reference', 'report', 'xp', 'offset', 'mode', 'state',
                 'edge', 'policy', 'where', 'judged', 'extend', 'base')

    def __init__(self, cr, ci, order, shape, dx, dy, x0, y0, reference,
                 report, xp, offset, mode='grid-constant', state=None,
                 edge=None, policy=None, where='field_resample',
                 extend='zero'):
        self.cr, self.ci = cr, ci
        self.order = order
        self.shape = shape
        self.dx, self.dy = dx, dy
        self.x0, self.y0 = x0, y0
        self.reference = reference
        self.report = report
        self.xp = xp
        self.offset = offset
        self.mode = mode
        self.state = state
        self.edge = edge
        self.policy = policy
        self.where = where
        self.judged = state is None
        self.extend = extend
        # the prepare-time report; every read is judged on its own targets
        # and leaves its verdict in ``report``
        self.base = report


def _coeffs(part, order, offset, drop, xp, ndi, extend='zero'):
    """Padded, prefiltered coefficients of one real part.  ``drop``
    ``(row, col)`` = number of leading samples left out of the support;
    ``extend`` 'zero' pads with zeros, 'edge' with the edge samples,
    'linear' with the odd reflection about the edge sample (``2 f_0 -
    f_k``), which continues a linear function exactly.  Orders
    0 and 1 have no prefilter and a stencil that never leaves the grid's own
    cells, so they need no pad (``offset`` 0): the sampler's boundary mode
    supplies the extension, and the coordinates are used as given."""
    ny, nx = int(part.shape[0]), int(part.shape[1])
    P = int(offset)
    r0, c0 = drop
    if P == 0:
        buf = xp.array(part, dtype=xp.float64)
        if r0:
            buf[:r0] = 0.0
        if c0:
            buf[:, :c0] = 0.0
        return buf
    if extend == 'edge':
        buf = xp.pad(xp.asarray(part, dtype=xp.float64), P, mode='edge')
    elif extend == 'linear':
        buf = xp.pad(xp.asarray(part, dtype=xp.float64), P, mode='reflect',
                     reflect_type='odd')
    else:
        buf = xp.zeros((ny + 2 * P, nx + 2 * P), dtype=xp.float64)
        buf[P + r0:P + ny, P + c0:P + nx] = part[r0:, c0:]
    if order >= 2:
        ndi.spline_filter(buf, order=order, output=buf, mode='mirror')
    return buf


def _offset_and_mode(order, extend):
    # a zero pad is flat to its end; a continued one (linear / constant) is
    # not, and the prefilter's mirror boundary at the pad's end is a kink
    # whose transient needs twice the distance to fall below rounding
    off = (PAD if extend == 'zero' else 2 * PAD) if order >= 2 else 0
    # orders 0 / 1 zero-extended: scipy's 'constant' mode, the arithmetic
    # every former order-0 / 1 site used (bit for bit, including the
    # half-pixel bands just outside the first and last sample)
    if off == 0:
        mode = 'nearest' if extend != 'zero' else 'constant'
    else:
        mode = 'grid-constant'
    return off, mode


#: How far past its last sample a CONTINUED extension ('edge' / 'linear')
#: is read: a target up to half a sample out lies in that sample's own cell
#: and gets the continued value; beyond it the sampler returns exactly 0 (a
#: continued extension further out is invented field).  The zero extension
#: reads its own interpolant everywhere (it is 0 one sample out).
CONTINUED_REACH = 0.5


@functools.lru_cache(maxsize=32)
def _edge_response(order: int, extend: str):
    """``(d, s, r)`` tabulated from ``d = -PAD`` to ``EDGE_BAND`` samples
    inside the last sample (``d < 0``: outside it, beyond the sampled
    extent), for the extension ``extend``:

    ``s(d)``: the interpolant of a field equal to 1 up to its last sample.
    With ``'zero'`` the prefilter sees a step there and the spline rings
    inside the last intervals (cubic 1.10, quintic 1.12 of the edge value
    half a sample in from the last sample) and falls to 0 within its
    stencil's reach outside (orders 0 and 1: one sample; the prefiltered
    orders: a tail ``|z_1|^|d|``).  With a continued extension it is 1 up to
    :data:`CONTINUED_REACH` outside and 0 beyond, where the sampler returns
    0.  The guard charges ``|F_edge|^2 |s(d) - 1|^2`` (error) and
    ``|F_edge|^2 |1 - s(d)^2|`` (power error) per target, ``F_edge`` the
    nearest edge sample.

    ``r(d)`` (continued extensions only, else zeros; shape ``(3, nd)``): the
    interpolant's error for a field equal to a unit first difference
    (``k``, ``r[0]``) and to a unit second difference (``k (k + 1) / 2``,
    ``r[1]``) and third (``k (k + 1) (k + 2) / 6``, ``r[2]``) at the edge
    (``k = -d``), against that field's own polynomial
    continuation; ``'linear'`` reproduces the first, so its ``r[0]`` is 0.
    The guard reads the field at a target as its continuation from the edge
    (Newton backward differences), ``F - D1 d + D2 d (d - 1) / 2``, and the
    read as
    that plus ``D1 r[0] + D2 r[1]`` (:func:`_edge_charge`), for targets
    inside and up to :data:`CONTINUED_REACH` outside."""
    import scipy.ndimage as ndi
    n = 96
    off, mode = _offset_and_mode(order, extend)
    d = np.linspace(-float(PAD), EDGE_BAND, int(round((PAD + EDGE_BAND)
                                                      * 100)) + 1)
    cols = (n - 1) - d + off
    rows = np.full(cols.shape, float(off))
    crd = np.stack([rows, cols])
    c = _coeffs(np.ones((1, n)), order, off, (0, 0), np, ndi, extend)
    s = ndi.map_coordinates(c, crd, order=order, mode=mode, cval=0.0,
                            prefilter=False)
    r = np.zeros((3, d.size))
    if extend != 'zero':
        s = np.where(d < -CONTINUED_REACH, 0.0, s)
        k = np.arange(n, dtype=np.float64) - (n - 1)
        # the Newton backward-difference basis at the edge: a field sampled
        # as F + D1 k + D2 k (k + 1) / 2 + D3 k (k + 1) (k + 2) / 6
        # (k <= 0 inside) is exactly that cubic, so the responses add
        for i, (g, truth) in enumerate((
                (k, -d),
                (0.5 * k * (k + 1.0), 0.5 * d * (d - 1.0)),
                (k * (k + 1.0) * (k + 2.0) / 6.0,
                 -d * (d - 1.0) * (d - 2.0) / 6.0))):
            cg = _coeffs(g[None, :], order, off, (0, 0), np, ndi, extend)
            ri = (ndi.map_coordinates(cg, crd, order=order, mode=mode,
                                      cval=0.0, prefilter=False) - truth)
            r[i] = np.where(d < -CONTINUED_REACH, 0.0, ri)
    d.setflags(write=False)
    s.setflags(write=False)
    r.setflags(write=False)
    return d, s, r


def _edge_profiles(R, drop, xp, extend='zero', peak=None):
    """The field's first and last supported rows and columns, on the host:
    ``{'x': (lo, hi, |R[:, lo]|^2, |R[:, hi]|^2, F_lo, F_hi, D_lo, D_hi,
    r_lo, r_hi), 'y': (... rows ...), 'peak': max |R|^2}``; ``F`` the
    complex edge samples, ``D`` the edge's first to third backward
    differences (``None`` for 'zero' or an axis shorter than four samples),
    ``r`` the power ratio
    per sample of the field's DECAY towards the edge, ``p_edge / p_1``, read
    from the last three samples where they fall strictly towards the edge
    (``p_2 > p_1 > p_edge > 0``), else NaN (flat, growing, noisy or too
    short: the power outside is not known).  ``peak``: ``max |R|^2`` when
    the caller has it (else it is computed)."""
    ny, nx = int(R.shape[0]), int(R.shape[1])

    def h(v):
        return np.asarray(v.get() if hasattr(v, 'get') else v)

    def cut(axis, i):
        return h(R[:, i] if axis == 'x' else R[i, :]).astype(np.complex128)

    def decay(p0, p1, p2):
        ok = (p0 > 0.0) & (p1 > p0) & (p2 > p1)
        with np.errstate(divide='ignore', invalid='ignore'):
            return np.where(ok, p0 / np.where(p1 > 0.0, p1, 1.0), np.nan)

    out = {}
    for axis, lo, hi in (('x', drop[1], nx - 1), ('y', drop[0], ny - 1)):
        f_lo, f_hi = cut(axis, lo), cut(axis, hi)
        d_lo = d_hi = None
        r_lo = r_hi = np.full(f_lo.shape, np.nan)
        if hi - lo >= 3:
            g1, g2 = cut(axis, lo + 1), cut(axis, lo + 2)
            k1, k2 = cut(axis, hi - 1), cut(axis, hi - 2)
            g3, k3 = cut(axis, lo + 3), cut(axis, hi - 3)
            r_lo = decay(np.abs(f_lo) ** 2, np.abs(g1) ** 2, np.abs(g2) ** 2)
            r_hi = decay(np.abs(f_hi) ** 2, np.abs(k1) ** 2, np.abs(k2) ** 2)
            if extend != 'zero':
                # (first difference, second difference) at each edge: the
                # field's local Taylor continuation, of which the extension
                # reproduces the first (``'edge'``: none) term(s)
                d_lo = (f_lo - g1, f_lo - 2.0 * g1 + g2,
                        f_lo - 3.0 * g1 + 3.0 * g2 - g3)
                d_hi = (f_hi - k1, f_hi - 2.0 * k1 + k2,
                        f_hi - 3.0 * k1 + 3.0 * k2 - k3)
        out[axis] = (lo, hi, np.abs(f_lo) ** 2, np.abs(f_hi) ** 2,
                     f_lo, f_hi, d_lo, d_hi, r_lo, r_hi)
    if peak is None:
        pk = xp.max(R.real * R.real + R.imag * R.imag)
        peak = float(pk.get() if hasattr(pk, 'get') else pk)
    out['peak'] = float(peak)
    return out


def _edge_tables(fs):
    """``(d, s, r)`` of :func:`_edge_response` for the spline's order and
    extension: ``s`` the interpolant of a unit field up to its last sample
    (``d`` samples inside it; ``d < 0`` outside), ``r`` the continued
    extension's response to a unit leading difference."""
    return _edge_response(fs.order, fs.extend)


def _out_cut(fs):
    """Distance past the last sample beyond which a target reads 0."""
    return 0.0 if fs.extend == 'zero' else CONTINUED_REACH


def _edge_charge(ds, pe, rr, s, fe, D, rv, xp=np):
    """Error and SIGNED power change (lost positive) charged to targets at
    signed distances ``ds`` from an edge sample of power ``pe`` (complex
    value ``fe``), ``s`` the unit-edge interpolant there, ``rr`` the edge's
    decay ratio per sample (NaN: unknown).  ``D`` = ``(D1, D2, D3)``, the
    edge's backward differences, and ``rv`` the continued extension's
    responses to them (:func:`_edge_response`); ``None`` for the zero
    extension.

    Zero extension: inside the grid the truth is the edge value and the
    interpolant rings around it (``s``); outside it reads ``s`` of the edge
    value and the truth follows the edge's own decay ``pe rr^delta``
    (``delta`` samples out), or the edge level where the decay is not known.
    Continued extension: where it is read (inside, and up to
    :data:`CONTINUED_REACH` outside) the truth is the edge's Taylor
    continuation (Newton backward differences, to the third) and the read
    is the truth plus ``D1 r1 + D2 r2 + D3 r3``; beyond it the read is 0 and
    the truth follows the decay.
    Returns ``(e, d, unknown)``, ``unknown`` marking the targets charged at
    the edge level because the decay outside is not known.  On the targets'
    own backend ``xp``."""
    out = ds < 0.0
    known = xp.isfinite(rr)
    with (np.errstate(over='ignore', invalid='ignore') if xp is np
          else contextlib.nullcontext()):
        a2 = xp.where(out & known, xp.power(xp.where(known, rr, 1.0),
                                            xp.where(out, -ds, 0.0)), 1.0)
    a = xp.sqrt(a2)
    dead = s == 0.0                    # the read returns exactly 0 there
    if D is None:
        e = pe * (a - s) ** 2
        d = pe * (a2 - s * s)
        return e, d, out & ~known
    D1, D2, D3 = D
    T = (fe - D1 * ds + 0.5 * D2 * ds * (ds - 1.0)
         - D3 * ds * (ds - 1.0) * (ds - 2.0) / 6.0)
    err = D1 * rv[0] + D2 * rv[1] + D3 * rv[2]
    ret = T + err
    e = xp.where(dead, pe * a2, xp.abs(err) ** 2)
    d = xp.where(dead, pe * a2, xp.abs(T) ** 2 - xp.abs(ret) ** 2)
    return e, d, dead & out & ~known


#: A read of more than this many targets weights the estimator's cells by
#: the power returned at a deterministic strided subset of its targets (of
#: about this size): the weights are ratios of the cells' powers, which a
#: million targets fix to well below the estimator's own accuracy, provided
#: the subset represents where the read's power is
#: (:data:`WEIGHT_SUBSET_TOL`).  The offsets and the edge terms always use
#: every target.
WEIGHT_SUBSET = 1 << 20


#: The strided subset weights a read only when it represents where the
#: read's power is: its power, scaled by the subset's share of the targets,
#: must be within this fraction of the read's exact total (a focused spot
#: on fewer targets than the stride can fall between the subset's
#: targets).  Otherwise, or when the subset carries no power, the read is
#: weighted on every target.
WEIGHT_SUBSET_TOL = 0.1


def _power_vec(z, xp):
    """``|z|^2`` as float64, flattened, on ``z``'s own backend ``xp``."""
    a2 = z.real * z.real + z.imag * z.imag
    return xp.asarray(a2, dtype=xp.float64).reshape(-1)


def _to_host(a):
    """A small, fixed-size result (a histogram, a table) on the host."""
    return a.get() if hasattr(a, 'get') else a


def _subset_represents(scaled, total):
    """Whether a weighting subset whose power, scaled to the whole read, is
    ``scaled`` represents a read of exact power ``total``
    (:data:`WEIGHT_SUBSET_TOL`)."""
    return (scaled > 0.0
            and abs(scaled - total) <= WEIGHT_SUBSET_TOL * total)


def _weight_stride(n, axes=1):
    """Stride of the weighting subset of a read of ``n`` targets: 1 up to
    :data:`WEIGHT_SUBSET`, else the smallest PRIME at least ``(n /
    WEIGHT_SUBSET) ** (1 / axes)`` (per axis of a rectilinear read), so the
    stride does not lock onto a period of the targets' own layout (a grid
    upsampled by an integer, a flattened 2-D grid)."""
    n = int(n)
    if n <= WEIGHT_SUBSET:
        return 1
    k = max(2, int(math.ceil((n / WEIGHT_SUBSET) ** (1.0 / axes))))
    while any(k % q == 0 for q in range(2, int(math.isqrt(k)) + 1)):
        k += 1
    return k


class _TargetStats:
    """Running statistics of one read's targets.

    The local estimator's weights: ONE power-weighted histogram ``H`` over
    (estimator cell, y-offset bin, x-offset bin) -- each weighting target
    adds the power the interpolant returned there to the bin of its own
    cell and its own folded sub-pixel offsets (:func:`_offset_bins`), so a
    cell is scored at the offsets ITS targets have, not at the read's
    average (a distorting remap reads different regions at different
    offsets).  A large read takes the histogram on a stratified, jittered
    subset of its targets (:func:`_stratified_subset`; for a rectilinear
    read, of its rows and of its columns) when that subset represents
    where the read's power is (:data:`WEIGHT_SUBSET_TOL`), else on every
    target.  Also the returned power in total, the node counts (whether
    every target sits on a node, the record's node fraction) and the edge
    sums -- targets within :data:`EDGE_BAND` inside a grid edge and every
    target outside the sampled extent, charged against the nearest edge
    sample and the edge's own decay (:func:`_edge_charge`; one outside both
    extents is charged once, by its column), always over every target.

    One implementation for every backend: the per-target work runs on the
    read's own array module (``fs.xp``), and only fixed-size results reach
    the host -- the histogram (its size set by the estimator's cells, not
    by the targets), counts and sums.  On a device the histogram is
    accumulated with atomic adds (``bincount``) and the sums in the device's
    own order, so a device report agrees with the host's to rounding, not
    bit for bit, and is not bit-reproducible from run to run; its verdict
    can differ from the host's only for a read within rounding of the bar."""

    def __init__(self, fs):
        self.n = 0
        st = fs.state
        B = _NOFF + 1
        self.H = (None if st is None
                  else np.zeros(st['ncy'] * st['ncx'] * B * B))
        # node counts over the weighting targets: on a node in y / in x /
        # in both, and how many weighting targets there were
        self.n_w = 0
        self.n_ny = 0
        self.n_nx = 0
        self.n_nb = 0
        self.grid = None
        self.power = 0.0
        self.edge_e = 0.0
        self.edge_d = 0.0
        self.n_out = 0
        self.out_e = 0.0
        self.out_d = 0.0
        self.out_unknown_d = 0.0
        self.out_peak = 0.0        # brightest edge sample a target outside saw

    @staticmethod
    def _cell_index(t, o, c, nc, xp=np):
        return xp.clip(xp.floor((t - o) / c), 0, nc - 1).astype(np.int64)

    @staticmethod
    def _power(z):
        xp = _namespace(z, None)
        p = xp.vdot(z.reshape(-1), z.reshape(-1)).real
        return float(p.get() if hasattr(p, 'get') else p)

    def _count_nodes(self, a, b, xp=np, mult=1):
        self.n_w += int(a.size) * mult
        self.n_ny += int(xp.count_nonzero(a == 0)) * mult
        self.n_nx += int(xp.count_nonzero(b == 0)) * mult
        self.n_nb += int(xp.count_nonzero((a == 0) & (b == 0))) * mult

    def _hist(self, fs, rr, cc, a2):
        """Add the power ``a2`` returned at the targets ``(rr, cc)`` to the
        (cell, y bin, x bin) histogram; returns the two bin arrays.  The
        binning runs on the targets' backend; only the histogram (fixed
        size) reaches the host."""
        xp = fs.xp
        st = fs.state
        B = _NOFF + 1
        a = _offset_bins(rr, xp)
        b = _offset_bins(cc, xp)
        c = (self._cell_index(rr, st['oy'], st['cy'], st['ncy'], xp)
             * st['ncx']
             + self._cell_index(cc, st['ox'], st['cx'], st['ncx'], xp))
        self.H += _to_host(xp.bincount((c * B + a) * B + b, weights=a2,
                                       minlength=self.H.size))
        return a, b

    def add(self, fs, rr, cc, z):
        """The targets ``(rr, cc)`` of a pointwise read and the values ``z``
        the interpolant returned there, all on the read's backend."""
        xp = fs.xp
        rr = xp.asarray(rr, dtype=xp.float64).reshape(-1)
        cc = xp.asarray(cc, dtype=xp.float64).reshape(-1)
        z = z.reshape(-1)
        n = int(rr.size)
        self.n += n
        ptot = self._power(z)
        self.power += ptot
        if self.H is not None and n and ptot > 0.0:
            p = _weight_stride(n)
            done = False
            if p > 1:
                S = _stratified_subset(n, p)
                if xp is not np:
                    S = xp.asarray(S)
                a2 = _power_vec(z[S], xp)
                if _subset_represents(float(a2.sum()) * (n / S.size), ptot):
                    H0 = self.H.copy()
                    a, b = self._hist(fs, rr[S], cc[S], a2)
                    if bool(xp.all((a == 0) & (b == 0))):
                        # every subset target on a node: whether EVERY
                        # target is decides an exact zero; take them all
                        self.H = H0
                    else:
                        self._count_nodes(a, b, xp)
                        done = True
            if not done:
                a, b = self._hist(fs, rr, cc, _power_vec(z, xp))
                self._count_nodes(a, b, xp)
        elif n:
            a, b = _offset_bins(rr, xp), _offset_bins(cc, xp)
            self._count_nodes(a, b, xp)
        self._add_edges(fs, rr, cc)

    def add_grid(self, fs, rr, cc):
        """The targets of a RECTILINEAR grid ``rr`` x ``cc`` (1-D): the node
        counts and the edge sums from the two axes (the edge terms per band
        column and edge sample, summed over the other axis), and the
        weighting rows and columns (:func:`_stratified_subset`).  The
        returned power is added per band (:meth:`add_grid_power`)."""
        rr = np.asarray(rr.get() if hasattr(rr, 'get') else rr,
                        dtype=np.float64).reshape(-1)
        cc = np.asarray(cc.get() if hasattr(cc, 'get') else cc,
                        dtype=np.float64).reshape(-1)
        n_r, n_c = rr.size, cc.size
        self.n += n_r * n_c
        a = _offset_bins(rr)
        b = _offset_bins(cc)
        # exact for the whole grid: the counts factor over the two axes
        ny0 = int(np.count_nonzero(a == 0))
        nx0 = int(np.count_nonzero(b == 0))
        self.n_w += n_r * n_c
        self.n_ny += ny0 * n_c
        self.n_nx += nx0 * n_r
        self.n_nb += ny0 * nx0
        if self.H is not None:
            st = fs.state
            p = _weight_stride(n_r * n_c, axes=2)
            sel_r = np.zeros(n_r, dtype=bool)
            sel_c = np.zeros(n_c, dtype=bool)
            sel_r[_stratified_subset(n_r, p)] = True
            sel_c[_stratified_subset(n_c, p, salt=1)] = True
            self.grid = {
                'rows': rr, 'a': a, 'sel_r': sel_r, 'sel_c': sel_c,
                'ci': self._cell_index(rr, st['oy'], st['cy'], st['ncy']),
                'cj': self._cell_index(cc, st['ox'], st['cx'], st['ncx']),
                'b': b, 'p': p, 'all_nodes': ny0 == n_r and nx0 == n_c}
        self._add_grid_edges(fs, rr, cc)

    def add_grid_power(self, fs, z, r0):
        """One band of a RECTILINEAR read: ``z`` of shape ``(band rows,
        len(cc))``, rows ``r0 ..`` of the whole read.  Its power in total;
        into the histogram, the band's weighting rows and the read's
        weighting columns when they represent the band's power
        (:data:`WEIGHT_SUBSET_TOL`), else every target of the band."""
        ptot = self._power(z)
        self.power += ptot
        g = self.grid
        if self.H is None or g is None or not z.size or not (ptot > 0.0):
            return
        st = fs.state
        B = _NOFF + 1
        nb, n_c = int(z.shape[0]), int(z.shape[1])
        rows = np.arange(r0, r0 + nb)
        ri = rows[g['sel_r'][r0:r0 + nb]] - r0
        cj = np.flatnonzero(g['sel_c'])
        if g['all_nodes']:
            return                     # judged exactly zero (every node)
        xp = fs.xp
        a2 = None
        if g['p'] > 1 and ri.size:
            a2 = _power_vec(z[xp.asarray(ri)][:, xp.asarray(cj)], xp)
            scale = (nb * n_c) / float(a2.size)
            if not _subset_represents(float(a2.sum()) * scale, ptot):
                a2 = None
        if a2 is None:
            ri, cj = np.arange(nb), np.arange(n_c)
            a2 = _power_vec(z, xp)
        # the per-axis tables are small; the (row, column) index is built on
        # the read's backend, and only the histogram reaches the host
        ci, cjx = xp.asarray(g['ci'][r0 + ri]), xp.asarray(g['cj'][cj])
        ga, gb = xp.asarray(g['a'][r0 + ri]), xp.asarray(g['b'][cj])
        c = (ci[:, None] * st['ncx'] + cjx[None, :])
        idx = (c * B + ga[:, None]) * B + gb[None, :]
        self.H += _to_host(xp.bincount(idx.reshape(-1),
                                       weights=a2.reshape(-1),
                                       minlength=self.H.size))

    def _accrue(self, e, d, ds, pe, unknown, cut, mult=None, xp=np):
        if mult is not None:
            e, d = e * mult, d * mult
        self.edge_e += float(e.sum())
        self.edge_d += float(d.sum())
        o = ds < -cut
        if bool(o.any()):
            self.out_e += float(e[o].sum())
            self.out_d += float(d[o].sum())
            self.out_unknown_d += float(d[o & unknown].sum())
            self.out_peak = max(self.out_peak, float(xp.max(pe[o])))

    def _add_edges(self, fs, rr, cc):
        """The edge sums of a pointwise read (every target), on the read's
        backend; the edge tables and profiles (fixed size) go to it."""
        if fs.edge is None:
            return
        xp = fs.xp
        d_t, s_t, r_t = (xp.asarray(v) for v in _edge_tables(fs))
        cut = _out_cut(fs)
        lo_x, hi_x = fs.edge['x'][0], fs.edge['x'][1]
        lo_y, hi_y = fs.edge['y'][0], fs.edge['y'][1]
        # only targets within EDGE_BAND of an edge, or past it, carry an
        # edge term: select them once (the terms below are sums over them,
        # in the same order, so the selection changes nothing)
        near = ((cc <= lo_x + EDGE_BAND) | (cc >= hi_x - EDGE_BAND)
                | (rr <= lo_y + EDGE_BAND) | (rr >= hi_y - EDGE_BAND))
        if not bool(near.all()):
            rr, cc = rr[near], cc[near]
        del near
        if not rr.size:
            return
        # a target ON a node (both axes) inside the grid is the sample
        # itself: no error
        off_node = ((rr - xp.floor(rr)) != 0.0) | ((cc - xp.floor(cc)) != 0.0)
        out_x = (cc < lo_x - cut) | (cc > hi_x + cut)
        out_any = out_x | (rr < lo_y - cut) | (rr > hi_y + cut)
        self.n_out += int(out_any.sum())
        for nm, t, other, skip in (('x', cc, rr, None), ('y', rr, cc, out_x)):
            (lo, hi, p_lo, p_hi, f_lo, f_hi, D_lo, D_hi,
             q_lo, q_hi) = fs.edge[nm]
            k = xp.clip(xp.rint(other), 0, p_lo.size - 1).astype(np.int64)
            for dist, prof, fe, De, q in ((t - lo, p_lo, f_lo, D_lo, q_lo),
                                          (hi - t, p_hi, f_hi, D_hi, q_hi)):
                sel = (dist <= EDGE_BAND) & ((dist < 0.0) | off_node)
                if skip is not None:
                    sel &= ~skip
                if not bool(sel.any()):
                    continue
                ds = dist[sel]
                kk = k[sel]
                pe = xp.asarray(prof)[kk]
                sv = xp.interp(ds, d_t, s_t)
                rv = None if De is None else tuple(
                    xp.interp(ds, d_t, r_t[i]) for i in range(3))
                e, d, unk = _edge_charge(
                    ds, pe, xp.asarray(q)[kk], sv, xp.asarray(fe)[kk],
                    None if De is None
                    else tuple(xp.asarray(v)[kk] for v in De), rv, xp)
                self._accrue(e, d, ds, pe, unk, cut, xp=xp)

    def _add_grid_edges(self, fs, rr, cc):
        """The edge sums of a rectilinear read, from its two axes."""
        if fs.edge is None:
            return
        d_t, s_t, r_t = _edge_tables(fs)
        cut = _out_cut(fs)
        node_r = (rr - np.floor(rr)) == 0.0
        node_c = (cc - np.floor(cc)) == 0.0
        in_r = (rr >= fs.edge['y'][0] - cut) & (rr <= fs.edge['y'][1] + cut)
        in_c = (cc >= fs.edge['x'][0] - cut) & (cc <= fs.edge['x'][1] + cut)
        self.n_out += rr.size * cc.size - int(in_r.sum()) * int(in_c.sum())
        for nm, t, other, node_t, node_o, keep_o in (
                ('x', cc, rr, node_c, node_r, None),
                ('y', rr, cc, node_r, node_c, in_c)):
            (lo, hi, p_lo, p_hi, f_lo, f_hi, D_lo, D_hi,
             q_lo, q_hi) = fs.edge[nm]
            k = np.clip(np.rint(other), 0, p_lo.size - 1).astype(np.int64)
            w_o = np.ones(k.size) if keep_o is None else keep_o.astype(float)
            for dist, prof, fe, De, q in ((t - lo, p_lo, f_lo, D_lo, q_lo),
                                          (hi - t, p_hi, f_hi, D_hi, q_hi)):
                sel = dist <= EDGE_BAND
                if not sel.any():
                    continue
                ds = dist[sel][:, None]
                # (band column, other-axis target) pairs; a pair on a node
                # in both axes INSIDE the grid is the sample itself
                excl = (node_t[sel][:, None] & (ds >= 0.0)
                        & node_o[None, :])
                mult = w_o[None, :] * (~excl)
                pe = prof[k][None, :] * np.ones_like(ds)
                sv = np.interp(ds, d_t, s_t)
                rv = None if De is None else tuple(
                    np.interp(ds, d_t, r_t[i]) for i in range(3))
                e, d, unk = _edge_charge(
                    ds, pe, q[k][None, :], sv, fe[k][None, :],
                    None if De is None else tuple(v[k][None, :] for v in De),
                    rv)
                self._accrue(e, d, np.broadcast_to(ds, e.shape), pe, unk,
                             cut, mult)


def prepare_field_spline(F, *, dx: float, dy: Optional[float] = None,
                         x0: float = 0.0, y0: float = 0.0,
                         reference: Optional[Callable] = None,
                         order: Optional[int] = None,
                         support: str = 'grid',
                         extend: str = 'zero',
                         on_undersampled: Optional[str] = None,
                         where: str = 'field_resample',
                         xp=None, record: bool = True) -> FieldSpline:
    """De-chirp and prefilter a complex field on the grid ``x0 + i dx``,
    ``y0 + j dy``, and keep what the guard needs to judge the resample.

    ``reference(x, y)`` -> phase in radians at ABSOLUTE coordinates (see
    :func:`reference_from_carrier`, :func:`quadratic_reference`); ``None``
    when ``F`` is already the residual to transport.  ``order`` 0..5
    (default :data:`SPLINE_ORDER`; 1 is the bilinear and 0 the nearest-sample
    interpolant, kept for legacy settings and scored like any other).
    ``extend``: 'zero' (default) -- the field is zero outside its grid, the
    physical statement for a sampled field; 'edge' -- continued by its edge
    samples; 'linear' -- continued by the odd reflection about its edge
    sample, so a field that is locally linear there is reproduced exactly
    (no kink for the global prefilter to carry inwards).  The last two are
    for a grid whose surroundings are unknown rather than dark (a launch
    lattice, a coarse grid upsampled past its last node); at orders 0 and 1
    both read the edge sample beyond the grid.
    ``on_undersampled`` 'error' / 'warn' / 'ignore' (aliases 'silent' /
    'off'); ``None`` = the per-call scope (:func:`policy_scope`) or the
    module default :data:`ON_UNDERSAMPLED`.  ``where`` names the caller in
    the record and the message.  The guard judges EVERY sampling, for that
    sampling's targets (:func:`_judge_targets`).  ``record=False``
    skips the report and the guard (for callers that resample the same field
    again and have already scored it)."""
    from .._guards import guard_policy
    xp = _namespace(F, xp)
    ndi = _ndimage(xp)
    o = int(SPLINE_ORDER if order is None else order)
    if not (0 <= o <= 5):
        raise ValueError(
            f"{where}: spline order must be an integer in [0, 5]; got "
            f"{order!r}.")
    if extend not in ('zero', 'edge', 'linear'):
        raise ValueError(f"{where}: extend must be 'zero', 'edge' or "
                         f"'linear'; got {extend!r}.")
    if extend != 'zero' and support != 'grid':
        raise ValueError(f"{where}: extend={extend!r} needs support='grid'.")
    if support not in _SUPPORTS:
        raise ValueError(
            f"{where}: support must be one of {list(_SUPPORTS)}; got "
            f"{support!r}.")
    if on_undersampled is None:
        on_undersampled = _SCOPED_POLICY.get()
    pol = guard_policy('on_undersampled',
                       ON_UNDERSAMPLED if on_undersampled is None
                       else on_undersampled, where)
    dx = float(dx)
    dy = float(dx if dy is None else dy)
    if not (dx > 0.0 and dy > 0.0 and math.isfinite(dx) and math.isfinite(dy)):
        raise ValueError(f"{where}: pitches must be positive and finite; got "
                         f"dx={dx!r}, dy={dy!r}.")
    F = xp.asarray(F)
    if F.ndim != 2:
        raise ValueError(f"{where}: the field must be 2-D; got shape "
                         f"{tuple(F.shape)}.")
    # a NaN / inf reaches every output sample of a global spline: refuse, the
    # library's one convention for it (recorded as non_finite_input)
    from .._guards import refuse_non_finite
    refuse_non_finite(F, where, 'field to resample', xp=xp)
    ny, nx = int(F.shape[0]), int(F.shape[1])
    drop = (0, 0)
    if support == 'centred':
        drop = (1 if ny % 2 == 0 else 0, 1 if nx % 2 == 0 else 0)
    R = F
    if reference is not None:
        xa = x0 + dx * np.arange(nx, dtype=np.float64)
        ya = y0 + dy * np.arange(ny, dtype=np.float64)
        ph = xp.asarray(reference(xp.asarray(xa)[None, :],
                                  xp.asarray(ya)[:, None]))
        if not bool(xp.all(xp.isfinite(ph))):
            raise ValueError(f"{where}: the reference phase is not finite on "
                             f"the source grid.")
        R = F * xp.exp(-1j * ph)
        del ph
    if drop != (0, 0):
        R = R.copy() if R is F else R
        if drop[0]:
            R[0, :] = 0
        if drop[1]:
            R[:, 0] = 0
    rep = state = edge = None
    if record:
        rep = residual_step_report(R, o, xp=xp, extend=extend,
                                   _keep_state=True)
        state = rep.pop('_state', None)
        peak = rep.pop('_peak', None)
        rep['where'] = where
        rep['support'] = support
        rep['extend'] = extend
        rep['reference'] = _reference_kind(reference)
        rep['dechirped'] = reference is not None
        rep['disposition'] = pol
        if o >= 1:
            edge = _edge_profiles(R, drop, xp, extend, peak=peak)
    off, mode = _offset_and_mode(o, extend)
    cr = _coeffs(xp.real(R), o, off, drop, xp, ndi, extend)
    ci = _coeffs(xp.imag(R), o, off, drop, xp, ndi, extend)
    del R
    fs = FieldSpline(cr, ci, o, (ny, nx), dx, dy, float(x0), float(y0),
                     reference, rep, xp, off, mode, state=state, edge=edge,
                     policy=pol, where=where, extend=extend)
    if record and state is None:
        # nothing to score (a dark field): record the verdict now
        _judge_report(fs, rep)
    return fs


def _reference_kind(reference):
    if reference is None:
        return 'none'
    return getattr(reference, '_reference_kind', 'callable')


def _judge_targets(fs: FieldSpline, stats: _TargetStats):
    """The guard, for the targets of ONE read of ``fs`` (every read is
    judged on its own and takes its own disposition): the local estimator's
    cells weighted by the power this read's targets carry in each, each
    cell at the gains of the sub-pixel offsets of ITS targets (targets all
    on nodes predict exactly zero), plus the edge term for targets in the last
    :data:`EDGE_BAND` samples before a grid edge and for every target
    outside the sampled field.  Judged on the magnitude of the predicted
    power change (:data:`DEFICIT_BAR`); signed in the record (a gain is
    negative); the relative L2 error is recorded and named."""
    fs.judged = True
    rep = dict(fs.base or {})
    n = stats.n
    if n and stats.n_w and stats.n_nb == stats.n_w:
        # every target on a node: the interpolant returns the samples (a
        # subset all on nodes is replaced by every target, so this holds
        # for the whole read)
        d = da = e2 = ea = 0.0
    elif n and stats.H is not None:
        d, da, e2, ea = _local_eval_hist(fs.state, stats.H)
    else:
        d = da = e2 = ea = 0.0
    # the power the targets should have carried: what the interpolant
    # returned plus what the targets outside the sampled field lost
    tot = stats.power + max(stats.out_d, 0.0)
    if tot > 0.0:
        ee = stats.edge_e / tot
        de = stats.edge_d / tot
        do = stats.out_d / tot
        du = stats.out_unknown_d / tot
    else:
        ee = de = do = du = 0.0
    peak = (fs.edge or {}).get('peak', 0.0)
    dtot = d + de
    rep.update(rel_l2=math.sqrt(max(e2 + ee, 0.0)), deficit=dtot,
               deficit_aliased=da, deficit_interpolator=d - da,
               deficit_edge=de - do, deficit_outside=do,
               deficit_outside_unknown=du,
               rel_l2_edge=math.sqrt(max(ee, 0.0)),
               hf_frac=(ea / e2) if e2 > 0.0 else 0.0,
               hf_frac_deficit=(da / d) if d != 0.0 else 0.0,
               n_targets=n, n_outside=stats.n_out,
               outside_share=(do / dtot) if dtot > 0.0 else 0.0,
               outside_level=(math.sqrt(stats.out_peak / peak)
                              if peak > 0.0 else 0.0),
               node_fraction=(min(stats.n_ny, stats.n_nx) / stats.n_w)
               if stats.n_w else 0.0,
               targets=True)
    fs.report = rep
    _judge_report(fs, rep)


def _judge_report(fs: FieldSpline, rep):
    from .. import _fingerprint as _fpr
    pol, where = fs.policy, fs.where
    dfc = float(rep.get('deficit', 0.0))
    err = float(rep.get('rel_l2', 0.0))
    kept = float(rep.get('kept_power', 1.0))
    fired = not (abs(dfc) <= DEFICIT_BAR)         # NaN fires
    msg = None
    if fired:
        parts = {'aliased': float(rep.get('deficit_aliased', 0.0)),
                 'interpolator': float(rep.get('deficit_interpolator', 0.0)),
                 'edge': float(rep.get('deficit_edge', 0.0)),
                 'outside': float(rep.get('deficit_outside', 0.0))}
        # the cause is the part that carries the change's sign the most
        sgn = 1.0 if dfc >= 0.0 else -1.0
        cause = max(parts, key=lambda q: sgn * parts[q])
        if cause == 'aliased':
            why = ("most of it is content above "
                   f"{HF_EDGE:g} of the band limit in the SAMPLES themselves "
                   "(a hard edge, a point, a field already under-sampled "
                   "upstream).  On a hard edge this is what the guard "
                   "means: the interpolant changes the field the samples "
                   "define, which there includes the samples' own "
                   "band-limited ringing -- it is not a statement that the "
                   "optical answer is wrong.  A higher order, a reference or "
                   "finer targets do not cure it; a soft edge (rolled off "
                   "over a few samples), sampling the field more finely "
                   "where it is made, or on_resample='warn' does")
        elif cause == 'interpolator':
            why = ("most of it is lost by the INTERPOLATOR on resolved "
                   "content: pass the reference / carrier the field is "
                   "written against, raise the spline order, or sample the "
                   "field more finely")
        elif cause == 'edge':
            why = ("most of it is at the GRID EDGE, where the field is not "
                   "small and the zero extension makes the interpolant ring "
                   "in the last samples: pad the grid so the field falls off "
                   "before its edge")
        else:
            unk = (float(rep.get('deficit_outside_unknown', 0.0))
                   > 0.5 * parts['outside'])
            why = (f"most of it is OUTSIDE THE SAMPLED FIELD: "
                   f"{int(rep.get('n_outside', 0))} targets lie outside the "
                   f"sampled field, where it is "
                   f"{float(rep.get('outside_level', 0.0)):.3g} of peak (in "
                   f"amplitude) at its edge, and read 0 there"
                   + ("; the field does not decay towards its edge, so the "
                      "power outside is not known and is charged at the "
                      "edge level" if unk else
                      ", charged along the edge's own decay")
                   + ": give the input a larger window, or a field that is "
                     "dark at its grid edge")
        msg = (f"{where}: the complex residual is under-resolved for "
               f"this resample: the order-{rep.get('order')} spline is "
               f"predicted, from the local spectrum where its targets lie "
               f"and their sub-pixel offsets, to "
               f"{'lose' if dfc >= 0.0 else 'GAIN'} "
               f"{abs(dfc):.3g} of the power (bar {DEFICIT_BAR:g} either "
               f"way; relative L2 error {err:.3g}): aliased samples "
               f"{parts['aliased']:.3g}, "
               f"interpolator {parts['interpolator']:.3g}, grid edge "
               f"{parts['edge']:.3g}, outside the sampled field "
               f"{parts['outside']:.3g}.  {why[0].upper() + why[1:]}.  Phase "
               f"step per pixel (99.9 % of the power below) "
               f"{float(rep.get('step_p999_x', 0.0)):.3g} rad in x, "
               f"{float(rep.get('step_p999_y', 0.0)):.3g} rad in y.  "
               f"on_resample='warn' / 'ignore' accepts it (recorded).")
    _fpr.note_guard(_GUARD, fired=fired, disposition=pol, value=dfc,
                    threshold=DEFICIT_BAR, message=msg, where=where,
                    order=rep.get('order'), support=rep.get('support'),
                    extend=rep.get('extend'), reference=rep.get('reference'),
                    rel_l2=err, kept_power=kept,
                    dechirped=rep.get('dechirped'),
                    deficit_aliased=rep.get('deficit_aliased'),
                    deficit_interpolator=rep.get('deficit_interpolator'),
                    deficit_edge=rep.get('deficit_edge'),
                    deficit_outside=rep.get('deficit_outside'),
                    deficit_outside_unknown=rep.get(
                        'deficit_outside_unknown'),
                    hf_frac=rep.get('hf_frac'),
                    n_targets=rep.get('n_targets'),
                    n_outside=rep.get('n_outside'),
                    outside_share=rep.get('outside_share'),
                    node_fraction=rep.get('node_fraction'),
                    tiled=rep.get('tiled'), cells=rep.get('cells'),
                    step_rms_x=rep.get('step_rms_x'),
                    step_rms_y=rep.get('step_rms_y'),
                    step_p999_x=rep.get('step_p999_x'),
                    step_p999_y=rep.get('step_p999_y'),
                    step_max_x=rep.get('step_max_x'),
                    step_max_y=rep.get('step_max_y'))
    rep['fired'] = fired
    rep['disposition'] = pol
    if fired and pol == 'error':
        raise ValueError(msg)
    if fired and pol == 'warn':
        from ..elements._lens_kernels import caller_stacklevel
        warnings.warn(msg, RuntimeWarning, caller_stacklevel())


#: Pointwise samplings of at least this many targets (NumPy) are split into
#: contiguous target chunks evaluated in the library's row-thread pool
#: (``lumenairy._row_pool``, count ``propagators.carrier.ROW_THREADS``: up
#: to 8 threads).  Every target is
#: independent, so the result is bit-identical to one call whatever the
#: chunking; measured on 16.8M order-5 targets: 30.4 s in one call, 17.1 /
#: 9.5 / 5.45 s on 2 / 4 / 8 threads, peak memory 940 / 738 / 709 / 587 MB
#: (validation/probe_field_resampler/perf_threaded_read.py).  The threshold:
#: one million order-5 targets take about 1.8 s in one call, where a pool's
#: start-up (milliseconds) is negligible; far below it the single call is
#: already short.
SAMPLE_THREADS_MIN_TARGETS = 1 << 20

#: How the names of the library's row-thread pool threads begin
#: (``lumenairy._row_pool``; ``propagators.carrier._rows_eval``).  A read made from
#: inside one of their workers takes the single call: no nested pool.
_ROW_POOL_PREFIX = _rp.WORKER_PREFIX


def _sample_threads(n, xp):
    """Threads for a pointwise read of ``n`` targets: 1 for CuPy, a small
    read, or a caller already inside a row-thread worker; else the library's
    row-thread count (``ROW_THREADS = 1`` gives exactly the single call)."""
    import threading
    if xp is not np or n < SAMPLE_THREADS_MIN_TARGETS:
        return 1
    if threading.current_thread().name.startswith(_ROW_POOL_PREFIX):
        return 1
    return int(_rp._row_threads())


def _sample_chunk(fs: FieldSpline, rf, cf, ndi):
    xp = fs.xp
    crd = (xp.stack([rf + fs.offset, cf + fs.offset]) if fs.offset
           else xp.stack([rf, cf]))
    o = fs.order
    return (ndi.map_coordinates(fs.cr, crd, order=o, mode=fs.mode,
                                cval=0.0, prefilter=False)
            + 1j * ndi.map_coordinates(fs.ci, crd, order=o, mode=fs.mode,
                                       cval=0.0, prefilter=False))


def _sample_index_raw(fs: FieldSpline, rf, cf):
    xp = fs.xp
    ndi = _ndimage(xp)
    n = int(rf.shape[0])
    nt = _sample_threads(n, xp)
    if nt > 1:
        z = np.empty(n, dtype=np.complex128)
        step = -(-n // (4 * nt))

        def _one(a):
            b = min(n, a + step)
            z[a:b] = _sample_chunk(fs, rf[a:b], cf[a:b], ndi)
        _rp._rows_map(_one, range(0, n, step))
    else:
        z = _sample_chunk(fs, rf, cf, ndi)
    if fs.extend != 'zero':
        # a continued extension is read up to CONTINUED_REACH past the last
        # sample (that sample's own cell) and is exactly 0 beyond
        ny, nx = fs.shape
        c = CONTINUED_REACH
        far = ((rf < -c) | (rf > ny - 1 + c) | (cf < -c) | (cf > nx - 1 + c))
        z = xp.where(far, xp.zeros((), dtype=z.dtype), z)
    return z


def sample_field_spline_index(fs: FieldSpline, rows, cols, shape=None,
                              keep=None):
    """Sample at fractional PIXEL coordinates ``(rows, cols)`` (row from y,
    column from x); zero beyond the support's spline tail.  The reference
    phase, if any, is evaluated analytically at the targets and put back.
    Every sampling of ``fs`` is judged by the guard for its own targets.
    ``keep`` (boolean, the coordinates' shape): the targets the caller
    keeps -- the others (outside the caller's own stop, say) are returned as
    exactly 0, not evaluated, and not judged, since the result does not
    depend on them.  Returns complex128 of ``shape`` (default: the
    coordinates' shape)."""
    xp = fs.xp
    rr = xp.asarray(rows, dtype=xp.float64)
    cc = xp.asarray(cols, dtype=xp.float64)
    if keep is not None:
        rr, cc, kk = xp.broadcast_arrays(rr, cc, xp.asarray(keep, dtype=bool))
        out = xp.zeros(tuple(rr.shape), dtype=xp.complex128)
        out[kk] = sample_field_spline_index(fs, rr[kk], cc[kk])
        return out.reshape(tuple(rr.shape) if shape is None else shape)
    if shape is None:
        shape = tuple(rr.shape)
    rf = rr.reshape(-1)
    cf = cc.reshape(-1)
    z = _sample_index_raw(fs, rf, cf)
    if fs.base is not None and int(rf.shape[0]) > 0:
        # every read is judged on its own targets (an empty one has none),
        # or with the other reads of its logical read (one_logical_read)
        st = _group_stats(fs)
        grouped = st is not None
        if not grouped:
            st = _TargetStats(fs)
        st.add(fs, rf, cf, z)
        if not grouped:
            _judge_targets(fs, st)
    if fs.reference is not None:
        x = fs.x0 + fs.dx * cf
        y = fs.y0 + fs.dy * rf
        z = z * xp.exp(1j * xp.asarray(fs.reference(x, y)))
    return z.reshape(shape)


def sample_field_spline_grid(fs: FieldSpline, rows, cols, *,
                             band_elems: int = 1 << 20):
    """Sample on the RECTILINEAR target grid ``rows`` x ``cols`` (1-D
    fractional pixel coordinates; output ``(len(rows), len(cols))``) in row
    bands of about ``band_elems`` points, so no full-grid coordinate stack is
    ever built (two float64 grids, 17 GB at N = 32768, for a one-shot call).
    Pointwise in the target, so the bands reproduce one whole-grid call
    exactly.  The guard judges the whole target grid once, after the last
    band."""
    xp = fs.xp
    rr = xp.asarray(rows, dtype=xp.float64).reshape(-1)
    cc = xp.asarray(cols, dtype=xp.float64).reshape(-1)
    n_r, n_c = int(rr.shape[0]), int(cc.shape[0])
    out = xp.empty((n_r, n_c), dtype=xp.complex128)
    bd = max(1, int(band_elems) // max(1, n_c))
    st = None
    grouped = False
    if fs.base is not None and n_r * n_c > 0:
        st = _group_stats(fs)
        grouped = st is not None
        if not grouped:
            st = _TargetStats(fs)
        st.add_grid(fs, rr, cc)
    for r0 in range(0, n_r, bd):
        r1 = min(n_r, r0 + bd)
        R = xp.broadcast_to(rr[r0:r1, None], (r1 - r0, n_c)).reshape(-1)
        C = xp.broadcast_to(cc[None, :], (r1 - r0, n_c)).reshape(-1)
        z = _sample_index_raw(fs, R, C)
        if st is not None:
            st.add_grid_power(fs, z.reshape(r1 - r0, n_c), r0)
        if fs.reference is not None:
            z = z * xp.exp(1j * xp.asarray(fs.reference(
                fs.x0 + fs.dx * C, fs.y0 + fs.dy * R)))
        out[r0:r1] = z.reshape(r1 - r0, n_c)
    if st is not None and not grouped:
        _judge_targets(fs, st)
    return out


def sample_field_spline(fs: FieldSpline, x, y, shape=None, keep=None):
    """Sample at ABSOLUTE positions ``(x, y)`` (metres, any common shape);
    ``keep`` as in :func:`sample_field_spline_index`."""
    xp = fs.xp
    xa = xp.asarray(x, dtype=xp.float64)
    ya = xp.asarray(y, dtype=xp.float64)
    xa, ya = xp.broadcast_arrays(xa, ya)
    return sample_field_spline_index(fs, (ya - fs.y0) / fs.dy,
                                     (xa - fs.x0) / fs.dx,
                                     tuple(xa.shape) if shape is None
                                     else shape, keep=keep)


def resample_field_spline(F, x, y, *, dx: float, dy: Optional[float] = None,
                          x0: float = 0.0, y0: float = 0.0, **kw):
    """One-shot :func:`prepare_field_spline` + :func:`sample_field_spline`."""
    fs = prepare_field_spline(F, dx=dx, dy=dy, x0=x0, y0=y0, **kw)
    return sample_field_spline(fs, x, y)


# the gain and edge tables are caches: enrolled so the library-wide clear
# empties them
try:
    from .._cache_registry import (
        register_cache_clearer as _register_cache_clearer,
    )
    _register_cache_clearer('field_resample_kept_table',
                            _kept_table.cache_clear)
    _register_cache_clearer('field_resample_gain_tables',
                            _gain_tables.cache_clear)
    _register_cache_clearer('field_resample_gain_basis',
                            _gain_basis.cache_clear)
    _register_cache_clearer('field_resample_edge_response',
                            _edge_response.cache_clear)
except ImportError:                                      # pragma: no cover
    pass
