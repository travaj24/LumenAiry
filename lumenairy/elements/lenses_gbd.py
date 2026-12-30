"""GBD (Gaussian-beamlet-decomposition) real-lens propagator.

``apply_real_lens_gbd`` is the beamlet-based peer of :func:`apply_real_lens`
(analytic split-step), :func:`apply_real_lens_traced` (per-pixel ray-traced
OPL) and :func:`apply_real_lens_maslov` (phase-space integral).  It shares the
same contract -- ``(E_in, *, prescription, wavelength, dx, ...) -> field at the
lens EXIT plane on the input grid`` -- so it drops into the same
``LENS_MODEL`` dispatch as the other three.

Why a fourth model
------------------
The field is decomposed into a frame of overlapping Gaussian *beamlets*; each
beamlet is carried through the prescription by the **exact per-surface
differential ray transfer** (:func:`lumenairy.raytrace.ray_transfer_jacobian`),
promoting its complex curvature ``Q`` to a ``(2, 2)`` tensor that captures
astigmatism and higher-order aberration.  There is **no thin-screen collapse**
(the analytic model's ``sag * theta**2`` error) and **no single global
polynomial eikonal fit** (the Maslov model's high-order instability): aberration
is represented *piecewise*, one exact-Jacobian beamlet per patch of the pupil,
and refined by adding beamlets rather than raising an order.  This makes it the
natural high-NA / strongly-aberrated companion to the other three.

Auto behaviour (nothing to tune for the common case)
----------------------------------------------------
* ``sample_step=None`` -> the beamlet spacing is auto-sized to place
  ~``_GBD_BEAMLETS_PER_APERTURE`` beamlets across the entrance aperture.
* ``waist_factor=None`` -> tied to ``sample_step`` so the beamlets **overlap**
  (a proper frame).  Passing ``sample_step`` without ``waist_factor`` keeps
  them tied; the historical ``waist_factor=1`` sparse-frame footgun is avoided.
* ``window=5.0`` -> the fast windowed / FFT reconstruct is used by default
  (the dense ``O(beamlets * Ny * Nx)`` sum is only ever a fallback).
"""

import warnings
from typing import Any, Dict, Optional, Tuple

import numpy as np

from .. import _fingerprint as _fpr  # numerics fingerprint (census H1/H6)
from ..propagators.gbd import (
    BeamletBundle,
    apply_prescription_persurface_to_beamlets,
    decompose_field_to_beamlets,
    frame_completeness,
    reconstruct_field_from_beamlets,
)

# ``_lens_kernels`` is a leaf too: the warning attribution helper walks
# out to the caller's frame so a notice names the user's line, not this
# module's.
from ._lens_kernels import caller_stacklevel as _caller_stacklevel

# Configuration objects (audit 2026-09-11 TESTS-ARCH section 14 item 13).
# ``lens_config`` is a LEAF -- it imports nothing from lumenairy at module
# scope -- so this edge is one-way and adds no import cost.
from .lens_config import (
    LensConfig,
    LensGeometry,
    LensNumerics,
    LensResources,
    _wants_config,
    resolve_entry_point_kwargs as _resolve_lens_config,
)

__all__ = ['apply_real_lens_gbd']


def _prune_zero_beamlets(bundle: BeamletBundle, rel_thresh: float = 1e-6
                         ) -> Tuple[BeamletBundle, int]:
    """Drop beamlets whose on-axis amplitude is negligible (e.g. the grid cells
    outside the illuminated aperture -- ``decompose`` places a beamlet on EVERY
    ``sample_step`` cell of the full grid, so a clipped/finite field leaves most
    of them at zero amplitude).  They contribute nothing to the coherent sum but
    dominate the reconstruct cost.  Returns the pruned bundle and the kept count.
    """
    amp = np.asarray(bundle.amplitude)
    mag = np.abs(amp)
    peak = float(mag.max()) if mag.size else 0.0
    # ``not (peak > 0)`` also keeps a NaN peak: ``mag > rel_thresh * nan`` is
    # False everywhere, so a NaN amplitude used to prune EVERY beamlet and
    # the element returned zeros.  Unpruned, the NaN reaches the
    # output, where it is seen.
    if not (peak > 0.0):
        return bundle, int(mag.size)
    keep = mag > rel_thresh * peak
    if bool(np.all(keep)):
        return bundle, int(mag.size)
    Q = np.asarray(bundle.Q)
    return (BeamletBundle(
        positions=np.asarray(bundle.positions)[keep],
        directions=np.asarray(bundle.directions)[keep],
        Q=Q[keep],
        amplitude=amp[keep],
        waist0=np.asarray(bundle.waist0)[keep]),
        int(keep.sum()))

def _fft_upsample(Ec: np.ndarray, ky: int, kx: int) -> np.ndarray:
    """Band-limited (Fourier zero-pad) upsample of a coarse field ``Ec`` by
    integer factors ``(ky, kx)``.  Exact when ``Ec`` resolves the field's full
    bandwidth -- true at the lens EXIT plane, where the beam is broad and smooth
    (no spot structure forms until the later ASM to focus), so a coarse
    reconstruct + upsample matches the full-grid reconstruct to ~1e-5 at k^2 less
    reconstruct work AND peak memory.  Mirrors the Maslov ``output_subsample``.

    The coarse spectrum's zero frequency (index ``nyc // 2`` after
    ``fftshift``) is placed on the fine spectrum's (index ``Ny // 2``), which
    holds for every parity of the coarse size and the factor; the fine
    sample ``k * j`` is the coarse sample ``j``.
    """
    nyc, nxc = Ec.shape[-2], Ec.shape[-1]
    Ny, Nx = nyc * ky, nxc * kx
    F = np.fft.fftshift(np.fft.fft2(Ec))
    Fp = np.zeros((Ny, Nx), dtype=complex)
    oy, ox = Ny // 2 - nyc // 2, Nx // 2 - nxc // 2
    Fp[oy:oy + nyc, ox:ox + nxc] = F
    return np.fft.ifft2(np.fft.ifftshift(Fp)) * (ky * kx)


# Auto-density target: how many beamlets to place across the entrance aperture
# when ``sample_step`` is not given.  Calibrated so the GBD field matches the
# analytic model on a paraxial (aberration-free) lens to <1% and is converged
# (halving the spacing does not move the focus); see the module test.
_GBD_BEAMLETS_PER_APERTURE = 256

# H7 (2026-07-19): ``direction_sampling='auto'`` engages the Husimi (carrier-
# normal) launch when the input carries transverse angular content.  The
# threshold and the RMS-local-tilt detector now live in the beamlet layer
# (:mod:`lumenairy.propagators.gbd`) so ``apply_real_lens_gbd`` and
# ``propagate_gbd_through_prescription`` share ONE definition (N4, 2026-07-19);
# re-exported here for backward-compatible imports.
from ..propagators.gbd import (  # noqa: E402
    _GBD_AUTO_HUSIMI_THRESH,
    _input_angular_spread,
)


def _auto_sample_step(E_in: np.ndarray, dx: float,
                      prescription: Dict[str, Any],
                      beamlets_per_aperture: int = _GBD_BEAMLETS_PER_APERTURE) -> int:
    """Beamlet spacing (in pixels) that puts ~``beamlets_per_aperture``
    beamlets across the **illuminated beam** (not the full aperture stop).

    The stop can be much larger than the beam (the (0,0) DOE order underfills
    a 25 mm relay aperture): sizing the frame to the aperture would leave only
    a handful of beamlets across the actual beam and under-resolve it, so we
    size to the illuminated extent of ``E_in`` (capped by the aperture, since
    the beam cannot be wider than the stop).  Falls back to the grid extent for
    a uniform / full-grid field.
    """
    mag = np.abs(E_in)
    peak = float(mag.max()) if mag.size else 0.0
    if peak <= 0.0:
        return 1
    thr = 1e-3 * peak
    cols = np.where(mag.max(axis=0) > thr)[0]
    rows = np.where(mag.max(axis=1) > thr)[0]
    if len(cols) and len(rows):
        span = float(max(cols[-1] - cols[0] + 1, rows[-1] - rows[0] + 1))
    else:
        span = float(max(E_in.shape[-2:]))
    ap = prescription.get('aperture_diameter')
    if ap and ap > 0:
        span = min(span, float(ap) / dx)   # beam can't exceed the stop
    return max(1, int(round(span / max(1, beamlets_per_aperture))))


def _entrance_aperture_mask(E_in: np.ndarray, dx: float, dy: float,
                            prescription: Dict[str, Any]) -> Optional[np.ndarray]:
    """Circular entrance-aperture mask (matches where the analytic / traced /
    thin models clip), or ``None`` if the prescription carries no aperture."""
    ap = prescription.get('aperture_diameter')
    if not (ap and ap > 0):
        return None
    Ny, Nx = E_in.shape[-2], E_in.shape[-1]
    x = (np.arange(Nx) - Nx / 2) * dx
    y = (np.arange(Ny) - Ny / 2) * dy
    X, Y = np.meshgrid(x, y)
    return (X * X + Y * Y) <= (0.5 * float(ap)) ** 2


# P4 / N3 (2026-07-20): frame-completeness threshold below which the
# ``reexpand='auto'`` path re-decomposes the input with a carrier reference.  A
# well-conditioned frame (collimated / mildly-curved input) reconstructs its
# input to > 0.99; a strong reconvergence congruence (converging input through a
# negative element) drops to ~0.88-0.94 because the flat-waist beamlets cannot
# carry the input wavefront curvature.  0.98 sits above the best achievable naive
# frame for that class (so it triggers) and below the collimated baseline (so it
# does not fire there -- byte-identical output).
_GBD_REEXPAND_COMPLETENESS_THRESH = 0.98


def _carrier_referenced_bundle(
    E_dec: np.ndarray, dx: float, dy: float, wavelength: float,
    sample_step: int, waist_factor: float, carrier: Any = 'auto',
):
    """Carrier-referenced beamlet decomposition (P4 / N3 re-expansion).

    A flat-waist Gaussian beamlet frame cannot represent a strongly-curved input
    wavefront (a converging congruence reconverged by a negative element): the
    un-captured per-beamlet curvature makes the frame incomplete, so its coherent
    sum sheds ~6-12% of the power (measured at the DECOMPOSITION plane, before any
    propagation -- an unrecoverable loss baked into the frame).

    This re-decomposition removes the smooth carrier congruence ``W`` (the local
    wavefront the beamlets cannot otherwise carry), decomposes the resulting
    COMPACT, near-flat residual (which forms a near-complete frame), then seeds
    each beamlet's launch **direction** (``grad W`` -- the carrier normals, the
    H7 machinery), **curvature** (``Q += mean Hessian(W)``, so the beamlet rides
    the local congruence rather than a flat waist), and **piston**
    (``exp(i k0 W(centre))`` -- restoring the carrier phase the de-carriered
    amplitude dropped).  The frame then reproduces the curved input to a
    near-complete ``> 0.99`` and conserves power through the element evolution.

    ``carrier`` reuses the traced ``carrier`` vocabulary via
    :func:`lumenairy.elements._lens_traced._compute_carrier`: ``'auto'`` fits a
    low-order polynomial congruence from ``E_dec``; a ``float`` is a signed
    on-axis conjugate distance (m); an ndarray is an explicit wavefront ``W``.

    Returns ``(bundle, n_kept)`` or ``(None, 0)`` when the carrier cannot be
    built for this grid (anamorphic ``dy != dx`` -- ``_compute_carrier`` is
    isotropic-grid only; the caller then keeps the naive frame).  The seeded
    scalar (mean-curvature) ``Q`` matches an isotropic / mildly-astigmatic
    carrier exactly; a strongly astigmatic carrier is N7's separable-axis scope.
    """
    if abs(float(dy) - float(dx)) > 1e-12 * max(abs(float(dx)), 1.0):
        return None, 0                         # isotropic-grid carrier only
    from ._lens_traced import _compute_carrier
    N = E_dec.shape[-1]
    ax = (np.arange(N) - N / 2) * dx
    X, Y = np.meshgrid(ax, ax)
    try:
        W_full, grad_fn, w_fn = _compute_carrier(
            carrier, E_dec, wavelength, dx, X, Y)
    except (ValueError, TypeError, np.linalg.LinAlgError):
        return None, 0
    k0 = 2.0 * np.pi / wavelength
    E_flat = E_dec * np.exp(-1j * k0 * W_full)
    bundle = decompose_field_to_beamlets(
        E_flat, dx, wavelength=wavelength, dy=dy,
        waist_factor=float(waist_factor), sample_step=int(sample_step),
        direction_sampling=False)
    bundle, n_kept = _prune_zero_beamlets(bundle)
    pos = np.asarray(bundle.positions)
    xc, yc = pos[:, 0], pos[:, 1]
    # launch direction = carrier normal grad W (H7 carrier-normal launch)
    Lc, Mc = grad_fn(xc, yc)
    norm = np.sqrt(Lc * Lc + Mc * Mc + 1.0)
    directions = np.stack([Lc / norm, Mc / norm, 1.0 / norm], axis=-1)
    # seed beamlet curvature: Re(Q) += mean Hessian(W) (the local congruence the
    # flat waist otherwise omits).  Hessian from finite differences of W_full;
    # beamlet centres lie in the interior bright support so edge error is moot.
    gWy, gWx = np.gradient(W_full, dx, dx)
    Wxx = np.gradient(gWx, dx, axis=1)
    Wyy = np.gradient(gWy, dx, axis=0)
    fx = np.clip(xc / dx + N / 2.0, 0, N - 1).astype(np.int64)
    fy = np.clip(yc / dx + N / 2.0, 0, N - 1).astype(np.int64)
    curv = 0.5 * (Wxx[fy, fx] + Wyy[fy, fx])
    Q = np.asarray(bundle.Q).astype(np.complex128) + curv
    # restore the carrier piston the de-carriered amplitude dropped
    amp = np.asarray(bundle.amplitude) * np.exp(1j * k0 * w_fn(xc, yc))
    return (BeamletBundle(
        positions=bundle.positions, directions=directions, Q=Q,
        amplitude=amp.astype(Q.dtype), waist0=bundle.waist0), n_kept)


# ---------------------------------------------------------------------------
# Launch: how the input field is expanded into beamlets
# ---------------------------------------------------------------------------
#: ``launch`` values of :func:`apply_real_lens_gbd`.
#:
#: * ``'sampled'`` -- each beamlet's amplitude is the field SAMPLE at its
#:   centre (times the lattice cell over the beamlet area) and its direction
#:   follows ``direction_sampling``.  The frame then reproduces the input only
#:   as a Gaussian blur of the beamlet width about each launch direction.
#: * ``'deconvolved'`` -- every beamlet along the axis (the launch does not
#:   read the field, so the element is linear in it), with amplitudes SOLVED so
#:   that the frame reproduces the field samples on the beamlet lattice
#:   exactly (see :func:`_deconvolved_amplitudes`).
_GBD_LAUNCHES = ('sampled', 'deconvolved', 'auto')

#: Kernel samples smaller than this share of the kernel's peak are dropped
#: from the banded lattice system of the deconvolved launch: a Gaussian
#: beamlet of waist ``w0`` sampled at its own spacing falls to it at 7
#: lattice cells, where ``exp(-49)`` is far below double-precision round-off.
_DECONV_KERNEL_FLOOR = 1e-18


def _lattice_kernel(bundle, d_lat_x, d_lat_y, wavelength):
    """The frame's own beamlet profile sampled on its lattice:
    ``(g_x, g_y)``, ``g_x[j]`` the profile of a unit beamlet at ``j`` lattice
    cells along x (``j >= 0``), likewise y.

    Evaluated by the library's own reconstruction of ONE beamlet of the
    bundle (its ``Q`` and waist, launched along the axis), so the kernel the
    amplitudes are solved against is the profile the frame is summed with,
    not a second formula for it.  A waist beamlet's profile is separable
    (``exp(-x^2 / w_x^2) exp(-y^2 / w_y^2)``), so the row and the column
    through the beamlet's centre are its two factors."""
    w = float(np.max(np.asarray(bundle.waist0)))
    m = int(np.ceil(8.0 * w / min(float(d_lat_x), float(d_lat_y)))) + 2
    one = BeamletBundle(
        positions=np.zeros((1, 3)),
        directions=np.array([[0.0, 0.0, 1.0]]),
        Q=np.asarray(bundle.Q)[:1].copy(),
        amplitude=np.ones(1, dtype=complex),
        waist0=np.asarray(bundle.waist0)[:1].copy())
    g = np.asarray(reconstruct_field_from_beamlets(
        one, Ny=2 * m, Nx=2 * m, dx=float(d_lat_x), dy=float(d_lat_y),
        wavelength=wavelength, centre=(0.0, 0.0), window=None))
    # pixel i sits at (i - m) lattice cells: the centre is pixel m
    gx = g[m, m:]
    gy = g[m:, m]
    if (np.max(np.abs(gx.imag)) > 1e-12 * abs(gx[0])
            or np.max(np.abs(gy.imag)) > 1e-12 * abs(gy[0])):
        raise ValueError(
            "deconvolved launch: the beamlet profile is not real at the "
            "launch plane (the launch beamlets are not at their waist), so "
            "the lattice system is not the symmetric one it solves.")
    return gx.real, gy.real


def _banded_solve(g, n, rhs, axis):
    """Solve ``T a = rhs`` along ``axis`` for the symmetric Toeplitz matrix
    ``T[i, j] = g[|i - j|]`` of size ``n`` (banded: ``g`` is cut at
    ``_DECONV_KERNEL_FLOOR``), positive definite because ``g`` samples a
    Gaussian.  Exact on the finite lattice: no periodic wrap is assumed."""
    from scipy.linalg import solveh_banded
    keep = np.nonzero(np.abs(g) > _DECONV_KERNEL_FLOOR * abs(g[0]))[0]
    b = int(min(keep.max(), n - 1)) if keep.size else 0
    ab = np.zeros((b + 1, n))
    for k in range(b + 1):
        ab[b - k, k:] = g[k]
    r = np.moveaxis(np.asarray(rhs, dtype=complex), axis, 0)
    shp = r.shape
    a = solveh_banded(ab, r.reshape(n, -1), lower=False)
    return np.moveaxis(a.reshape(shp), 0, axis)


def _lattice_gain(g):
    """Worst amplification of the deconvolution along one axis: the
    lattice symbol ``S(theta) = g0 + 2 sum_j g_j cos(j theta)`` at zero
    frequency over its minimum, at the lattice Nyquist ``theta = pi`` (the
    symbol of an alternating-sign-free Gaussian kernel is smallest there).
    5.90 for the default waist equal to the spacing; the 2-D gain is the
    product of the two axes' (34.8 at the lattice corner)."""
    j = np.arange(len(g))
    s0 = g[0] + 2.0 * np.sum(g[1:])
    spi = g[0] + 2.0 * np.sum(g[1:] * np.where(j[1:] % 2, -1.0, 1.0))
    return float(s0 / spi)


def _deconvolved_amplitudes(E_dec, bundle, dx, dy, wavelength, sample_step):
    """Amplitudes of an axial beamlet frame that reproduces the field samples
    on its lattice exactly: ``sum_n a_n G(r_m - r_n) = E(r_m)`` at every
    lattice point ``r_m``, ``G`` the beamlet profile at its waist.  The
    lattice system is separable (``T_y A T_x = S``, ``T`` symmetric
    Toeplitz), solved axis by axis.  Returns ``(a, gain)`` with ``a`` in the
    bundle's order and ``gain`` the worst 2-D amplification
    (:func:`_lattice_gain` of each axis, multiplied)."""
    s = int(sample_step)
    S = np.asarray(E_dec)[::s, ::s]          # decompose's lattice: arange(0, N, s)
    ny, nx = S.shape
    gx, gy = _lattice_kernel(bundle, s * float(dx), s * float(dy), wavelength)
    gx = np.concatenate([gx, np.zeros(max(0, nx - len(gx)))])[:max(nx, 1)]
    gy = np.concatenate([gy, np.zeros(max(0, ny - len(gy)))])[:max(ny, 1)]
    A = _banded_solve(gy, ny, S, 0)
    A = _banded_solve(gx, nx, A, 1)
    gain = _lattice_gain(gx) * _lattice_gain(gy)
    return A.reshape(-1), gain


def _launch_bundle(E_dec, dx, dy, wavelength, sample_step, waist_factor,
                   use_direction_sampling, launch):
    """The launch bundle of :func:`apply_real_lens_gbd`, pruned:
    ``(bundle, n_kept, gain)``; ``gain`` is ``None`` for ``'sampled'``."""
    bundle = decompose_field_to_beamlets(
        E_dec, dx, wavelength=wavelength, dy=dy,
        waist_factor=float(waist_factor), sample_step=int(sample_step),
        direction_sampling=use_direction_sampling)
    gain = None
    if launch == 'deconvolved':
        amp, gain = _deconvolved_amplitudes(E_dec, bundle, dx, dy,
                                            wavelength, sample_step)
        bundle = BeamletBundle(
            positions=bundle.positions, directions=bundle.directions,
            Q=bundle.Q, amplitude=amp.astype(np.asarray(bundle.Q).dtype),
            waist0=bundle.waist0)
    bundle, n_kept = _prune_zero_beamlets(bundle)
    return bundle, n_kept, gain


def _resolve_launch(E_in, dx, dy, wavelength, prescription, clip_aperture,
                    sample_step, beamlets_per_aperture, waist_factor,
                    direction_sampling, launch, fn):
    """The launch settings :func:`apply_real_lens_gbd` resolves from its
    input before any beamlet is built (ONE place, shared by the element and
    by the router's readings): the field clipped at the entrance aperture,
    the beamlet spacing and waist, the input's angular spread and whether
    the launch directions are read from the field."""
    mask = (_entrance_aperture_mask(E_in, dx, dy, prescription)
            if clip_aperture else None)
    E_dec = E_in * mask if mask is not None else E_in
    if sample_step is None:
        sample_step = _auto_sample_step(E_dec, dx, prescription,
                                        beamlets_per_aperture=beamlets_per_aperture)
    if waist_factor is None:
        # Overlapping frame: waist ~ beamlet spacing.  (waist_factor=1 with
        # sample_step>1 would leave gaps -- the sparse-frame footgun.)
        waist_factor = float(sample_step)
    if launch not in _GBD_LAUNCHES:
        raise ValueError(
            f"{fn}: launch must be one of {_GBD_LAUNCHES!r}, got {launch!r}.")
    spread = _input_angular_spread(E_dec, dx, dy, wavelength)
    if direction_sampling == 'auto':
        use_ds = (spread > _GBD_AUTO_HUSIMI_THRESH) if launch == 'sampled' else False
    elif direction_sampling in (True, False):
        use_ds = bool(direction_sampling)
    else:
        raise ValueError(
            f"{fn}: direction_sampling must be 'auto', True or "
            f"False, got {direction_sampling!r}.")
    if launch == 'deconvolved' and use_ds:
        raise ValueError(
            f"{fn}: launch='deconvolved' launches every beamlet along the "
            f"axis; direction_sampling=True (directions read from the field) "
            f"cannot be combined with it.")
    return dict(E_dec=E_dec, sample_step=sample_step,
                waist_factor=waist_factor, spread=spread, use_ds=use_ds)


# ---------------------------------------------------------------------------
# Launch readings: judged from the input and the launch, before the transport
# ---------------------------------------------------------------------------
#: The readings :func:`_launch_readings` takes, and the default policy of
#: each under the sampled launch ('record' measures and records only;
#: 'warn' / 'error' judge the reading against its bar in
#: ``_GBD_LAUNCH_READING_BARS``; 'ignore' skips the measurement).  All
#: record by default: no reading separates the inputs this launch gets
#: right from those it gets wrong well enough to warn (see the bars).
#:
#: * ``launch_residual`` -- how far the launch frame, summed at the launch
#:   plane on a grid of half the pitch, is from the band-limited input:
#:   relative L2, free of a global phase.  The frame's own error before any
#:   transport (blur, direction, interpolation between lattice points).
#: * ``multi_direction`` -- the local spectral impurity of the clipped input
#:   (:func:`lumenairy.elements._congruence.spectral_impurity`, the reading
#:   the multi-congruence guard judges), recorded also when the launch does
#:   not read directions from the field.
#: * ``beam_cut`` -- the share of the beamlet weight whose footprint lies
#:   beyond a stop, at this element's beamlet width (the frozen-beamlet
#:   element's stop reading, :func:`lumenairy.propagators.fga._clip_readings`).
#: * ``grid_edge`` -- the field's largest amplitude on its outermost pixel
#:   ring over its peak (:func:`lumenairy.propagators.fga._grid_edge_amplitude`).
#: * ``phase_step`` -- the largest phase step between neighbouring bright
#:   pixels (both above 5 % of the peak amplitude), rad.
#: * ``smooth_phase_step`` -- the phase step per pixel below which 99 % of
#:   the neighbour-pair weight ``|E_i| |E_j|`` lies, rad: the wavefront's
#:   own step, blind to sign flips through amplitude nulls.
#: * ``exit_fresnel_phase`` -- the phase an axial beamlet's paraxial
#:   propagation past the exit vertex leaves out for the content it carries
#:   off its own base ray (:func:`_exit_fresnel_phase_reading`), rad.
GBD_LAUNCH_READING_POLICIES = {
    'launch_residual': 'record',
    'multi_direction': 'record',
    'beam_cut': 'record',
    'grid_edge': 'record',
    'phase_step': 'record',
    'smooth_phase_step': 'record',
    'exit_fresnel_phase': 'record',
}

#: Bars of the launch readings (``None``: no bar is set, so the reading is
#: recorded only, whatever its policy).
#:
#: ``launch_residual`` 3e-3, the 3e-3 accuracy target itself, recorded only.
#: MEASURED with the default launch on 127 inputs against the split-step
#: element plus the exact angular spectrum, zero-padded, at half the pitch or
#: finer (a wide-angle beam-propagation reference on the fast lenses): w 120
#: to 450 um beams, collimated, curved R +-4 to +-20 mm, tilted, decentred,
#: elliptical, Hermite-Gauss, flat-top, astigmatic, crossing pairs, hard
#: cuts; 96 x 10 to 256 x 5 um, odd and even sizes, dx != dy; eight lenses
#: (a fast R +-4 mm and a high-index singlet to a plano-convex f about
#: 100 mm, a meniscus and a negative lens) and a flat plate; 0.633, 1 and
#: 1.55 um; read 0 to 40 mm past the lens.  The reading is the element's own
#: error to a factor 0.19-2.27; every input under 1.5e-3 (24) reads at most
#: 1.4e-3, but one input over 6e-3 (of 39) reads under the bar: a w 200 um
#: beam at R +9 mm on 128 x 8 um, read 2 mm past the calibration singlet,
#: 1.28e-2 off with the reading 2.43e-3.  The other readings separate
#: nothing (no bar).
_GBD_LAUNCH_READING_BARS = {
    'launch_residual': 3e-3,
    'multi_direction': None,
    'beam_cut': None,
    'grid_edge': None,
    'phase_step': None,
    'smooth_phase_step': None,
    'exit_fresnel_phase': None,
}

#: The same readings under ``launch='deconvolved'``, judged on ITS frame;
#: three warn by default.  ``beam_cut`` at 1e-5: on every input a stop cut by
#: more than that (0.6 / 0.9 mm stops, T 3.5e-4 to 0.13) this launch was
#: worse than the sampled launch, and no input under 1.5e-3 read above it.
#: ``launch_residual`` and ``exit_fresnel_phase`` at 3e-3: the first reads
#: the lattice alias of content near the lattice Nyquist, the second the
#: paraxial phase the axial beamlets leave out off their base rays (a beam
#: converging to R -5 mm on 192 x 5 um: 1.3e-3 / 3.0e-3 / 7.2e-3 / 1.35e-2
#: at the exit vertex / 2 / 5 / 10 mm, reading 0 / 2.5e-3 / 6.3e-3 /
#: 1.26e-2; a collimated beam through a fast lens reads 0).  MEASURED on 99
#: inputs this launch was run on (93 of the 127 above and six more single
#: beams): with the three, no input under 1.5e-3 (59) warns and every input
#: over 6e-3 (16) does; without the launch residual six of the 16 would not
#: warn.  Each of the three is set here, not inherited.
GBD_DECONVOLVED_READING_POLICIES = dict(GBD_LAUNCH_READING_POLICIES,
                                        launch_residual='warn',
                                        beam_cut='warn',
                                        exit_fresnel_phase='warn')
_GBD_DECONVOLVED_READING_BARS = dict(_GBD_LAUNCH_READING_BARS, beam_cut=1e-5,
                                     exit_fresnel_phase=3e-3)

#: Refinement of the launch-plane grid the ``launch_residual`` reading sums
#: the frame on: 2 resolves the frame's first lattice alias (content at
#: ``k - 2 pi / d`` for input content at ``k``).
_LAUNCH_RESIDUAL_REFINE = 2


def _frame_residual(bundle, E_dec, dx, dy, wavelength, mem_budget_mb):
    """``(residual, piston, power)`` of the launch frame at the launch plane
    against the band-limited input on a grid ``_LAUNCH_RESIDUAL_REFINE``
    times finer: relative L2 free of a global phase, the global phase (rad)
    of the frame relative to the input, and the frame's power over the
    input's."""
    q = int(_LAUNCH_RESIDUAL_REFINE)
    Ny, Nx = E_dec.shape[-2], E_dec.shape[-1]
    ref = _fft_upsample(np.asarray(E_dec), q, q).ravel()
    rec = np.asarray(reconstruct_field_from_beamlets(
        bundle, Ny=q * Ny, Nx=q * Nx, dx=float(dx) / q, dy=float(dy) / q,
        wavelength=wavelength, centre=(0.0, 0.0), window=5.0,
        mem_budget_mb=mem_budget_mb)).ravel()
    nb = float(np.vdot(ref, ref).real)
    if not nb > 0.0:
        return None, None, None
    na = float(np.vdot(rec, rec).real)
    c = np.vdot(ref, rec)
    res = float(np.sqrt(max(na + nb - 2.0 * abs(c), 0.0) / nb))
    return res, float(np.angle(c)), na / nb


def _phase_step_reading(E, frac=0.05):
    """Largest phase step (rad) between neighbouring pixels that are both
    brighter than ``frac`` of the peak amplitude (0.0 for a dark field)."""
    from .._math.local_direction import phase_steps
    a = np.abs(np.asarray(E))
    pk = float(a.max()) if a.size else 0.0
    if not pk > 0.0:
        return 0.0
    b = a > frac * pk
    sx = np.abs(phase_steps(E, -1, xp=np))[b[:, 1:] & b[:, :-1]]
    sy = np.abs(phase_steps(E, -2, xp=np))[b[1:, :] & b[:-1, :]]
    v = np.concatenate([sx, sy])
    return float(v.max()) if v.size else 0.0


#: Share of the pair weight the smooth phase-step reading leaves above it.
_SMOOTH_STEP_QUANTILE = 0.99


def _smooth_phase_step_reading(E):
    """The phase step per pixel (rad) below which ``_SMOOTH_STEP_QUANTILE``
    of the neighbour-pair weight ``|E_i| |E_j|`` lies, both axes pooled.
    Amplitude-weighted, so the sign flip of a field through an amplitude
    null (a Hermite-Gauss mode, the fringes of a beam pair) -- a step of pi
    between two dim pixels -- carries almost no weight, while the step of a
    curved or tilted wavefront across the bright beam does.  0.0 for a dark
    field."""
    from .._math.local_direction import phase_steps
    E = np.asarray(E)
    a = np.abs(E)
    if not float(a.max() if a.size else 0.0) > 0.0:
        return 0.0
    sx = np.abs(phase_steps(E, -1, xp=np)).ravel()
    sy = np.abs(phase_steps(E, -2, xp=np)).ravel()
    wx = (a[:, 1:] * a[:, :-1]).ravel()
    wy = (a[1:, :] * a[:-1, :]).ravel()
    s = np.concatenate([sx, sy])
    w = np.concatenate([wx, wy])
    ok = np.isfinite(s) & (w > 0.0)
    s, w = s[ok], w[ok]
    if not s.size:
        return 0.0
    order = np.argsort(s)
    c = np.cumsum(w[order])
    i = int(np.searchsorted(c, _SMOOTH_STEP_QUANTILE * c[-1]))
    return float(s[order][min(i, s.size - 1)])


def _exit_fresnel_phase_reading(E, dx, dy, wavelength, prescription,
                                output_plane_distance):
    """The spread (power-weighted standard deviation, rad) of the phase an
    axial beamlet's paraxial propagation over the distance ``L`` past the
    exit vertex leaves out for the content it carries off its own base ray.
    At each pixel the content leaves the lens at ``theta = t + d``: ``t``
    the exit angle of the axial base ray launched there (``C h`` of the
    prescription's paraxial matrix), which the beamlet carries exactly, and
    ``d = D u`` the input's own local direction ``u`` (the library's one
    estimator) carried through.  The beamlet is exact to second order in
    ``d``; the exact free-space phase ``k L |theta|^4 / 8`` (quartic order)
    is short by ``k L (4 (t . d) |d|^2 + |d|^4) / 8``.  0.0 at the exit
    plane and for a collimated input (``d`` = 0), whatever the lens power.
    Free of a global phase."""
    L = float(output_plane_distance)
    E = np.asarray(E)
    I = np.abs(E) ** 2
    tot = float(I.sum())
    if not (tot > 0.0) or L == 0.0:
        return 0.0
    from .._math.local_direction import local_direction_cosines
    from ..raytrace.seidel import system_abcd_prescription
    M = np.asarray(system_abcd_prescription(prescription, wavelength)[0])
    px, py = local_direction_cosines(E, float(dx), float(dy), wavelength,
                                     at='node', xp=np)
    Ny, Nx = E.shape
    X, Y = np.meshgrid((np.arange(Nx) - Nx / 2) * float(dx),
                       (np.arange(Ny) - Ny / 2) * float(dy))
    tx, ty = M[1, 0] * X, M[1, 0] * Y                 # base ray exit angle
    ddx = M[1, 1] * np.nan_to_num(px)                 # carried content
    ddy = M[1, 1] * np.nan_to_num(py)
    d2 = ddx * ddx + ddy * ddy
    k = 2.0 * np.pi / float(wavelength)
    phi = k * abs(L) * (4.0 * (tx * ddx + ty * ddy) * d2 + d2 * d2) / 8.0
    m = float(np.sum(I * phi) / tot)
    return float(np.sqrt(max(float(np.sum(I * (phi - m) ** 2) / tot), 0.0)))


def _reading_policies(on_launch_readings, fn, launch='sampled'):
    """Per-reading policy: the module defaults of this launch, or one policy
    for all."""
    from .._guards import guard_policy
    defaults = (GBD_DECONVOLVED_READING_POLICIES if launch == 'deconvolved'
                else GBD_LAUNCH_READING_POLICIES)
    if on_launch_readings is None:
        return {k: guard_policy('on_launch_readings', v, fn, extra=('record',))
                for k, v in defaults.items()}
    p = guard_policy('on_launch_readings', on_launch_readings, fn,
                     extra=('record',))
    return {k: p for k in defaults}


def _reading_bars(launch):
    return (_GBD_DECONVOLVED_READING_BARS if launch == 'deconvolved'
            else _GBD_LAUNCH_READING_BARS)


#: What a warning says about each reading over its bar, per launch: the
#: cause, and only remedies measured better on the inputs behind the bar.
_READING_TEXT = {
    ('sampled', 'launch_residual'): (
        "the beamlet frame reproduces its own input only to {v:.2g} (launch "
        "residual, bar {b:g}; measured on 45 inputs through a low-NA singlet, "
        "read 5 mm past it: the element's error is this reading to a factor "
        "0.69-1.45).  The sampled launch blurs the input by the beamlet "
        "width and reads one direction per point, so crossing beams and a "
        "coarse pitch cost accuracy.  Measured remedies: a finer pitch (a "
        "collimated w 150 um beam: 3.1e-3 at 10 um, 2.0e-3 at 8 um, 7.9e-4 "
        "at 5 um); launch='deconvolved' inside its validity (phase step "
        "under about 1.2 rad per pixel, no stop cutting the beam): 2.5e-4 to "
        "1.5e-3 on the same beams and on crossing pairs to +-20 mrad"),
    ('deconvolved', 'launch_residual'): (
        "the deconvolved frame reproduces its input between lattice points "
        "only to {v:.2g} (launch residual, bar {b:g}): content near the "
        "lattice Nyquist is shared with its lattice alias, which the lens "
        "then sends elsewhere.  Measured remedy: the sampled launch (a beam "
        "tilted 40 mrad on 128 x 8 um: 2.0e-3 where this launch is 3.5e-2)"),
    ('deconvolved', 'beam_cut'): (
        "a stop cuts the beam ({v:.2g} of the beamlet weight beyond it, bar "
        "{b:g}): the deconvolution amplifies the hard edge, and this launch "
        "is worse on it than the sampled launch (beams cut by 0.6 / 0.9 mm "
        "stops: 9.4e-3 to 0.10 against 4.3e-3 to 4.1e-2; the references of "
        "those rows move by up to 1.7e-2 between half and a quarter of the "
        "pitch).  Measured remedy: the sampled launch"),
    ('deconvolved', 'exit_fresnel_phase'): (
        "each axial beamlet carries the field's own local direction d off its "
        "base ray (exit angle t) paraxially, so over the distance L past the "
        "exit it leaves out the phase k L (4 (t . d) |d|^2 + |d|^4) / 8, which "
        "spreads over the beam by {v:.2g} rad (bar {b:g}) (a w 150 um beam "
        "converging to R -5 mm, 192 x 5 um, "
        "read 5 mm past the singlet: 7.2e-3 off with this reading 6.3e-3).  "
        "Measured remedy: the sampled launch (1.3e-3 there)"),
}


def _launch_readings(E_in, E_dec, bundle, dx, dy, wavelength, prescription,
                     waist, policies, mem_budget_mb, impurity=None,
                     output_plane_distance=0.0):
    """Every launch reading the policies ask for: ``{name: value}`` (a
    reading under 'ignore' is absent).  ``impurity`` reuses the
    multi-congruence guard's reading when it already ran.  A reading that
    cannot be taken on this input is ``None`` with the reason under
    ``'<name>_not_measured'``: a reading never makes a call fail that ran
    before it existed."""
    E_in = np.asarray(E_in)
    E_dec = np.asarray(E_dec)

    def residual():
        if bundle is None:
            return None
        res, piston, power = _frame_residual(bundle, E_dec, dx, dy,
                                             wavelength, mem_budget_mb)
        out['launch_piston_rad'] = piston
        out['launch_power'] = power
        return res

    def multi_direction():
        if impurity is not None:
            return float(impurity)
        from ._congruence import spectral_impurity
        return float(spectral_impurity(E_dec, float(dx), float(dy),
                                       float(wavelength))[0])

    def beam_cut():
        from ..propagators.fga import _clip_readings
        rd, cannot = _clip_readings(E_in, float(waist), float(dx), float(dy),
                                    prescription, float(wavelength))
        p_in = float(np.sum(np.abs(E_in) ** 2))
        out['entrance_power_cut'] = (
            1.0 - float(np.sum(np.abs(E_dec) ** 2)) / p_in if p_in > 0.0
            else 0.0)
        if cannot:
            out['beam_cut_not_measured'] = '; '.join(cannot)
            return None
        return max((r['T'] for r in rd), default=0.0)

    def grid_edge():
        from ..propagators.fga import _grid_edge_amplitude
        return _grid_edge_amplitude(E_in)[0]

    def phase_step():
        return _phase_step_reading(E_dec)

    def smooth_phase_step():
        return _smooth_phase_step_reading(E_dec)

    def exit_fresnel_phase():
        return _exit_fresnel_phase_reading(E_dec, dx, dy, wavelength,
                                           prescription, output_plane_distance)

    out = {}
    with np.errstate(all='ignore'):
        for name, take in (('launch_residual', residual),
                           ('multi_direction', multi_direction),
                           ('beam_cut', beam_cut), ('grid_edge', grid_edge),
                           ('phase_step', phase_step),
                           ('smooth_phase_step', smooth_phase_step),
                           ('exit_fresnel_phase', exit_fresnel_phase)):
            if policies[name] == 'ignore':
                continue
            try:
                out[name] = take()
            except MemoryError:
                raise
            except Exception as exc:   # recorded, never raised (see above)
                out[name] = None
                out[name + '_not_measured'] = f'{type(exc).__name__}: {exc}'
    return out


def _judge_launch_readings(readings, policies, fn, prefix='gbd',
                           launch='sampled'):
    """Record every reading (guard ``<engine>:<name>``); for a policy of
    'warn' / 'error' with a bar set, warn / refuse when the reading is over
    it.  Returns the names over their bars (any policy)."""
    over = []
    msgs = []
    bars = _reading_bars(launch)
    for name, pol in policies.items():
        if pol == 'ignore':
            _fpr.note_guard(f'{prefix}:{name}', fired=None, disposition=pol,
                            where=fn, message='not measured (ignore)')
            continue
        v = readings.get(name)
        bar = bars.get(name)
        fired = (None if (bar is None or v is None)
                 else bool(v > bar))
        if fired:
            over.append(name)
        detail = {}
        if name == 'launch_residual':
            detail = dict(piston_rad=readings.get('launch_piston_rad'),
                          power=readings.get('launch_power'))
        elif name == 'beam_cut':
            detail = dict(entrance_power_cut=readings.get('entrance_power_cut'))
        if readings.get(name + '_not_measured'):
            detail['not_measured'] = readings[name + '_not_measured']
        _fpr.note_guard(f'{prefix}:{name}', fired=fired, disposition=pol,
                        value=v, threshold=bar, where=fn, **detail)
        if fired and pol in ('warn', 'error'):
            t = _READING_TEXT.get((launch, name))
            msgs.append((pol, t.format(v=v, b=bar) if t else
                         f"{name} {v:.3g} over its bar {bar:g}"))
    if msgs:
        text = (f"{fn}: launch='{launch}' reads outside its measured range: "
                + "; and ".join(m for _, m in msgs) + ".  "
                "on_launch_readings='record' records the readings without "
                "warning.")
        if any(p == 'error' for p, _ in msgs):
            from .._guards import GuardRefusal
            raise GuardRefusal(text)
        warnings.warn(text, RuntimeWarning, stacklevel=_caller_stacklevel())
    return over


def _readings_of(E_in, dx, dy, wavelength, prescription, clip_aperture,
                 sample_step, beamlets_per_aperture, waist_factor,
                 direction_sampling, launch, mem_budget_mb,
                 output_plane_distance, names, fn):
    """The readings ``names`` (all when ``None``) of one concrete launch."""
    r = _resolve_launch(E_in, dx, dy, wavelength, prescription, clip_aperture,
                        sample_step, beamlets_per_aperture, waist_factor,
                        direction_sampling, launch, fn)
    bundle, _, _ = _launch_bundle(r['E_dec'], dx, dy, wavelength,
                                  r['sample_step'], r['waist_factor'],
                                  r['use_ds'], launch)
    waist = float(r['waist_factor']) * float(np.sqrt(float(dx) * float(dy)))
    pols = {k: ('record' if (names is None or k in names) else 'ignore')
            for k in GBD_LAUNCH_READING_POLICIES}
    return _launch_readings(E_in, r['E_dec'], bundle, dx, dy, wavelength,
                            prescription, waist, pols, mem_budget_mb,
                            output_plane_distance=output_plane_distance)


def _select_launch(E_in, dx, dy, wavelength, prescription, clip_aperture,
                   sample_step, beamlets_per_aperture, waist_factor,
                   direction_sampling, reexpand, per_surface, mem_budget_mb,
                   output_plane_distance, fn):
    """``launch='auto'``: ``(launch, reason, detail)``.  The deconvolved
    launch, unless its launch residual is larger than the sampled launch's,
    a stop cuts the beam (the stop reading over its bar under the
    deconvolved launch) or its exit-angle phase reading is over its bar; the
    combinations the deconvolved launch refuses (``direction_sampling=True``,
    ``reexpand``, ``per_surface=False``) take the sampled launch."""
    if direction_sampling is True:
        return 'sampled', 'direction_sampling=True', {}
    if reexpand != 'off':
        return 'sampled', 'reexpand', {}
    if not per_surface:
        return 'sampled', 'per_surface=False', {}
    args = (E_in, dx, dy, wavelength, prescription, clip_aperture, sample_step,
            beamlets_per_aperture, waist_factor, direction_sampling)
    rs = _readings_of(*args, 'sampled', mem_budget_mb, output_plane_distance,
                      ('launch_residual',), fn)
    rd = _readings_of(*args, 'deconvolved', mem_budget_mb,
                      output_plane_distance,
                      ('launch_residual', 'beam_cut', 'exit_fresnel_phase'), fn)
    bars = _GBD_DECONVOLVED_READING_BARS
    det = dict(residual_sampled=rs.get('launch_residual'),
               residual_deconvolved=rd.get('launch_residual'),
               beam_cut=rd.get('beam_cut'),
               exit_fresnel_phase=rd.get('exit_fresnel_phase'))
    if any(v is None for v in det.values()):
        return 'sampled', 'a selection reading could not be taken', det
    if det['beam_cut'] > bars['beam_cut']:
        return 'sampled', 'a stop cuts the beam', det
    if det['exit_fresnel_phase'] > bars['exit_fresnel_phase']:
        return 'sampled', 'steep exit angles', det
    if det['residual_deconvolved'] > det['residual_sampled']:
        return 'sampled', 'smaller launch residual', det
    return 'deconvolved', 'smaller launch residual', det


def gbd_launch_readings(E_in, *, prescription, wavelength, dx, dy=None,
                        sample_step=None,
                        beamlets_per_aperture=_GBD_BEAMLETS_PER_APERTURE,
                        waist_factor=None, direction_sampling='auto',
                        launch='sampled', clip_aperture=True,
                        mem_budget_mb=512.0, output_plane_distance=0.0,
                        reexpand='off', per_surface=True,
                        fn='gbd_launch_readings'):
    """The launch readings of :func:`apply_real_lens_gbd` for this input and
    these launch settings, measured before any transport (every reading,
    whatever the policies): ``{name: value}``.  The launch is resolved by
    the element's own code, so a router reads what the element would
    launch (under ``launch='auto'``, the launch it selects, named under
    ``'launch'``)."""
    from .._validation import _check_2d_scalar_field
    _check_2d_scalar_field(E_in, 'gbd_launch_readings', input_kind='field')
    from .._guards import refuse_non_finite, refuse_non_finite_scalars
    refuse_non_finite_scalars(fn, wavelength=wavelength, dx=dx, dy=dy,
                              sample_step=sample_step,
                              beamlets_per_aperture=beamlets_per_aperture,
                              waist_factor=waist_factor,
                              mem_budget_mb=mem_budget_mb,
                              output_plane_distance=output_plane_distance)
    refuse_non_finite(E_in, fn)
    E_in = np.asarray(E_in)
    dy = dx if dy is None else dy
    chosen = launch
    if launch == 'auto':
        chosen, _why, _det = _select_launch(
            E_in, dx, dy, wavelength, prescription, clip_aperture, sample_step,
            beamlets_per_aperture, waist_factor, direction_sampling, reexpand,
            per_surface, mem_budget_mb, output_plane_distance, fn)
    out = _readings_of(E_in, dx, dy, wavelength, prescription, clip_aperture,
                       sample_step, beamlets_per_aperture, waist_factor,
                       direction_sampling, chosen, mem_budget_mb,
                       output_plane_distance, None, fn)
    if launch == 'auto':
        out['launch'] = chosen
    return out


@_fpr.records_numerics
def apply_real_lens_gbd(
    E_in: np.ndarray,
    *,
    prescription: Dict[str, Any],
    wavelength: float,
    dx: float,
    dy: Optional[float] = None,
    sample_step: Optional[int] = None,
    beamlets_per_aperture: int = _GBD_BEAMLETS_PER_APERTURE,
    waist_factor: Optional[float] = None,
    direction_sampling: Any = 'auto',
    launch: str = 'sampled',
    reexpand: str = 'off',
    reexpand_carrier: Any = 'auto',
    reexpand_threshold: float = _GBD_REEXPAND_COMPLETENESS_THRESH,
    per_surface: bool = True,
    jacobian: str = 'auto',
    window: Optional[float] = 5.0,
    chunk_beamlets: int = 2048,
    mem_budget_mb: float = 512.0,
    output_subsample: int = 1,
    output_plane_distance: float = 0.0,
    output_plane_n: float = 1.0,
    clip_aperture: bool = True,
    roi: Optional[Any] = None,
    normalize_output: str = 'none',
    on_multi_congruence: str = 'error',
    on_launch_readings: Optional[str] = None,
    diagnostics: Optional[Dict[str, Any]] = None,
    progress: Optional[Any] = None,
    verbose: bool = False,
    geometry: Optional['LensGeometry'] = None,
    numerics: Optional['LensNumerics'] = None,
    resources: Optional['LensResources'] = None,
    config: Optional['LensConfig'] = None,
) -> np.ndarray:
    """Propagate ``E_in`` through a thick-lens ``prescription`` via Gaussian
    beamlet decomposition and return the field at the lens exit plane
    (last surface vertex ``+ output_plane_distance``) on the input grid.

    Peer of :func:`apply_real_lens`, :func:`apply_real_lens_traced`,
    :func:`apply_real_lens_maslov`; see the module docstring for when to reach
    for it.  ``sample_step`` / ``waist_factor`` default to an auto overlapping
    frame; ``window=5.0`` selects the fast reconstruct.

    Parameters
    ----------
    output_plane_distance, output_plane_n :
        Extra propagation past the exit vertex.  Only ``output_plane_n == 1``
        (air) is supported for a non-zero distance; the sim continues its own
        downstream legs from the exit plane, so it passes ``0.0`` here.
    clip_aperture :
        Clip ``E_in`` at the circular entrance aperture before decomposition
        (matches where the analytic / traced / thin models clip).
    per_surface : bool, default True
        ``True`` -- evolve each beamlet's tensor ``Q`` surface-by-surface via
        the real per-ray differential ray transfer (carries off-axis
        astigmatism and higher-order aberration).  ``False`` -- a single
        whole-system paraxial ABCD (aberration-free reference), delegated to
        :func:`lumenairy.propagators.gbd.propagate_gbd_through_prescription`.
    jacobian : {'auto', 'fd', 'analytic'}, default 'auto'
        Differential-ray-transfer Jacobian backend for the
        ``per_surface=True`` path: ``'analytic'`` uses
        :func:`lumenairy.raytrace.ray_transfer_jacobian_analytic`, ``'fd'``
        the finite-difference :func:`lumenairy.raytrace.ray_transfer_jacobian`,
        and ``'auto'`` (default) tries analytic first and falls back to fd.
        An unknown value raises ``ValueError``.

        **Only honoured when ``per_surface=True``.**  The paraxial
        ``per_surface=False`` branch has no per-ray Jacobian to select, so a
        non-default value there is ignored and emits a ``RuntimeWarning``
        (v5.30, audit E-L21 -- previously the kwarg was forwarded only on the
        ``per_surface=True`` branch, so on the other branch even a typo like
        ``jacobian='BOGUS'`` was accepted in silence).
    direction_sampling :
        Beamlet LAUNCH-direction policy (H7).  ``'auto'`` (default) launches
        each beamlet along the input field's local wavevector (Husimi /
        carrier-normal launch) when the input carries transverse angular
        content -- a strongly diverging / converging or tilted wavefront --
        and along the axis otherwise.  A flat-wavefront (collimated) field
        takes the axial path, byte-identical to the historical default; a
        diverging / converging source then focuses at its true (finite-
        conjugate) image rather than collapsing to the collimated focal plane
        and shedding frame energy.  ``True`` / ``False`` force the Husimi /
        axial launch explicitly.

        CORRECTION (2026-12-04): the "frame-completeness edge" described
        below was produced by the launch-direction estimator, which read the
        local tilt as ``Im(grad E / E) = sin(k L dx)/dx`` and so under-read
        any tilt whose per-pixel phase step is not small (27 % at 1.3 rad).
        With the wrapping-safe estimator (``propagators.gbd._local_wavevector``)
        the plain Husimi frame conserves power on the M5 reconvergence (0.996)
        and on tilted collimated inputs to 46 mrad on an 8 um grid (0.9995,
        was 0.014); ``reexpand='auto'`` no longer fires there.  The historical
        text is kept for reference.

        Envelope (G1, 2026-07-19): power conservation > 0.99 for a diverging
        input (any lens), a converging input through a POSITIVE lens, and a
        multi-element diverging chain (doublet).  A converging input
        RECONVERGED by a NEGATIVE lens to a *near* real focus is a
        frame-completeness EDGE: the launch is still correct (focuses at the
        ABCD image) but the beamlet frame sheds a few percent of power that a
        finer frame does NOT recover (it saturates at the maximum density, ~0.94
        for the G1 M5 biconcave at R_in=-35mm).  **P4 (2026-07-20): that ~0.94
        limit is now closable with ``reexpand='auto'``** (carrier-referenced
        re-decomposition -- see below), reaching > 0.99 power and windowed r2m
        within 0.3% of ``traced``.  A negative element also needs a finer
        ``beamlets_per_aperture`` than a positive one to tile its diverging exit.
        For absolute power without re-expansion pass ``normalize_output='power'``
        (restores the total but not the shed spatial structure).
    launch : {'sampled', 'deconvolved', 'auto'}, default 'sampled'
        How the input is expanded into beamlets.  ``'sampled'`` (default,
        unchanged): each beamlet's amplitude is the field sample at its
        centre and its direction follows ``direction_sampling``; the frame
        then reproduces the input as a Gaussian blur of the beamlet width
        about each launch direction.  On a curved input (radius ``R``) its
        flat beamlets carry only the wavefront's tangent plane, so the
        output carries a global phase of ``-k w0^2 / (2 R)`` rad (``w0`` the
        beamlet waist, ``sample_step`` times the pitch; measured 0.99-1.00
        times that law, -2.0e-2 rad at R +10 mm on 128 x 8 um), which matters
        where GBD outputs are added coherently.  ``'deconvolved'``: every beamlet is
        launched along the axis and the amplitudes are solved so that the
        frame reproduces the field samples on the beamlet lattice exactly
        (a banded symmetric Toeplitz system per axis; its worst
        amplification is recorded as ``gbd_launch_worst_gain``).  The launch
        reads nothing from the field, so the element is linear in it.
        Requires ``direction_sampling`` 'auto' or False, ``reexpand='off'``
        and ``per_surface=True``.  ``'auto'``: per input, the deconvolved
        launch unless its launch residual is larger than the sampled
        launch's, a stop cuts the beam or its exit-angle phase reading is
        over 3e-3; the combinations the deconvolved launch refuses take the
        sampled launch.  The choice, its reason and the readings it used are
        recorded (``gbd_launch_selected``); the chosen launch's readings are
        then judged as for that launch.  Not the default: on one measured
        input (a beam converging to R -7 mm, 192 x 5 um, read 5 mm past a
        low-NA singlet) it is 2.3e-3 off where the sampled launch is 9.7e-4.
    reexpand :
        Frame re-expansion policy for the strong-reconvergence edge (P4 / N3).
        ``'off'`` (default) -- the single input-plane frame, **byte-identical**
        to prior releases.  ``'auto'`` -- when the input carries wavefront
        curvature AND the naive frame's input-plane completeness (see
        :func:`lumenairy.propagators.gbd.frame_completeness`) falls below
        ``reexpand_threshold``, re-decompose the input with a CARRIER REFERENCE:
        remove the smooth congruence ``W`` (which a flat-waist beamlet cannot
        carry), decompose the compact near-flat residual (a near-complete frame),
        and seed each beamlet's launch direction (``grad W``), curvature
        (``Q += Hessian W``) and piston from the carrier.  This closes the
        frame-completeness loss that is otherwise baked into the input frame
        (unrecoverable downstream).  A collimated / well-conditioned input
        measures completeness > ``reexpand_threshold`` and is NOT re-expanded, so
        ``'auto'`` there returns output byte-identical to ``'off'`` (it only adds
        one input-plane completeness reconstruction).  Overhead when it fires is
        ~2x (measured 1.5-1.9x on the M5 reconvergence case).
    reexpand_carrier :
        Carrier congruence for ``reexpand='auto'`` (reuses the ``traced``
        ``carrier`` vocabulary): ``'auto'`` (default) fits a low-order polynomial
        congruence from the input; a ``float`` is a signed on-axis conjugate
        distance (m); an ndarray is an explicit wavefront ``W`` (m).  The seeded
        scalar (mean-curvature) beamlet ``Q`` matches an isotropic / mildly
        astigmatic carrier exactly; strongly astigmatic carriers are N7 scope.
    reexpand_threshold :
        Completeness below which ``reexpand='auto'`` re-decomposes (default 0.98).
    normalize_output :
        ``'none'`` (default, raw energy-conserving field) or ``'power'``
        (rescale so the output power equals the aperture-transmitted input
        power -- for like-for-like profile comparison with the other models).
    on_multi_congruence : {'error', 'warn', 'ignore'}, default 'error'
        What to do when the input holds SEVERAL congruences (beams crossing
        at different angles) and the launch directions are read from the
        field (``direction_sampling`` ``'auto'`` or ``True``).  That launch
        puts each beamlet along the local wavevector, which where beams
        overlap is their MEAN direction, so the answer depends on the field
        and is not linear in it: measured 0.098 relative L2 from the
        wave-exact answer on two Gaussian beams at +-10 mrad through a
        low-NA singlet, against 0.0031 for one call per beam, summed
        (a launch carrying several directions per position
        is not implemented).  Read with the library's shipped detectors
        (:mod:`lumenairy.elements._congruence`, C and D; their measured
        floor and blind spots are listed there).  ``'error'`` refuses,
        naming what to call instead; ``'warn'`` runs and warns; ``'ignore'``
        skips the measurement.  Not measured with
        ``direction_sampling=False`` (the axial launch is linear).  A
        strongly aberrated SINGLE beam on a coarse grid can read as several
        (5 waves of spherical aberration: refused on 96- and 128-pixel
        grids, passed on 256 and 512): pass ``'warn'`` for such an input.
    on_launch_readings : {None, 'record', 'warn', 'error', 'ignore'}
        Policy of the launch readings, measured from the input and the
        launch before the transport (see ``GBD_LAUNCH_READING_POLICIES``:
        the launch frame's own residual at the launch plane, the local
        spectral impurity, the stop and grid-edge cut readings, the largest
        and the amplitude-weighted phase step per pixel, the exit-angle
        phase spread).  ``None`` (default) takes each reading's module
        default for the launch in use (``GBD_LAUNCH_READING_POLICIES``: all
        record; ``GBD_DECONVOLVED_READING_POLICIES``: the residual, the
        exit-angle phase and the stop reading warn); every reading lands in the
        numerics record and no reading changes the result.  A string applies
        to every reading ('record' never warns).  'warn' / 'error' judge a
        reading against its bar where one is set.
    diagnostics :
        Optional dict; if provided it is populated in place (output unchanged)
        with ``'frame_completeness'`` (reconstructed output power / aperture-
        transmitted input power -- the P4 metric), ``'reexpanded'`` (bool),
        ``'n_beamlets'``, and, on the ``reexpand='auto'`` path,
        ``'frame_completeness_input'`` (the naive frame's input-plane
        completeness that drove the re-expansion decision) and, when it fired,
        ``'frame_completeness_reexpanded'``.  ``None`` (default) computes no
        metric (zero overhead).
    geometry, numerics, resources, config : optional
        :class:`~lumenairy.LensGeometry` / :class:`~lumenairy.LensNumerics` /
        :class:`~lumenairy.LensResources`, or the
        :class:`~lumenairy.LensConfig` that holds all three, as an alternative
        to spelling the settings out as keywords.  Purely ADDITIVE: every
        keyword above still works with the same default, and a call that
        passes none of the four runs exactly the code it ran before.  A set
        field and a keyword for the SAME setting must agree or the call
        raises; a set field this function has no parameter for also raises
        (``config.narrowed_to('apply_real_lens_gbd')`` drops those
        deliberately).  The beamlet-frame constants (``sample_step``,
        ``waist_factor``, ``window``, ``reexpand*``, ...) are deliberately NOT
        config fields; see ``docs/lens_configuration.md``.
    """
    from .._validation import _check_2d_scalar_field
    _check_2d_scalar_field(E_in, 'apply_real_lens_gbd', input_kind='field')
    from .._guards import refuse_non_finite_scalars as _rnfs_entry
    _rnfs_entry('apply_real_lens_gbd', wavelength=wavelength, dx=dx, dy=dy, waist_factor=waist_factor, reexpand_threshold=reexpand_threshold, window=window, mem_budget_mb=mem_budget_mb, output_plane_distance=output_plane_distance, output_plane_n=output_plane_n, sample_step=sample_step, beamlets_per_aperture=beamlets_per_aperture, chunk_beamlets=chunk_beamlets, output_subsample=output_subsample)
    # Config objects, if any, are merged into the keywords and the call is
    # re-entered with them -- so the configured path is the SAME code as the
    # equivalent keyword call, by construction rather than by review.  Four
    # ``is not None`` tests when nothing is configured; nothing else changes.
    if _wants_config(geometry, numerics, resources, config):
        return apply_real_lens_gbd(E_in, **_resolve_lens_config(
            apply_real_lens_gbd, locals(), geometry=geometry,
            numerics=numerics, resources=resources, config=config))
    # One NaN / inf sample anywhere (even in the dark tail, outside the
    # entrance aperture) made every reduction below read "no power": the
    # beamlet pruning kept nothing and the call RETURNED AN ALL-ZERO FIELD,
    # silently.  Refuse it, naming the first index.
    from .._guards import refuse_non_finite, refuse_non_finite_scalars
    refuse_non_finite(E_in, 'apply_real_lens_gbd')
    refuse_non_finite_scalars('apply_real_lens_gbd', dx=dx, dy=dy,
                              wavelength=wavelength,
                              output_plane_distance=output_plane_distance)
    if roi is not None:
        raise NotImplementedError(
            "apply_real_lens_gbd: roi windowing is not yet supported; "
            "reconstruct the full grid and crop, or use apply_real_lens.")
    if output_plane_distance != 0.0 and output_plane_n != 1.0:
        raise NotImplementedError(
            "apply_real_lens_gbd: output_plane_distance in a medium "
            "(output_plane_n != 1) is not supported; do the medium leg "
            "separately (the exit medium is air in the sim's usage).")

    E_in = np.asarray(E_in)
    if dy is None:
        dy = dx
    Ny, Nx = E_in.shape[-2], E_in.shape[-1]

    if progress is not None:
        try:
            progress("gbd: decompose", 0.0)
        except TypeError:
            pass

    # H7: resolve the beamlet launch-direction policy.  A strongly-diverging /
    # converging input's wavefront curvature must ride the beamlet LAUNCH
    # DIRECTIONS (Husimi / carrier normals), not just their amplitude --
    # otherwise the axial base rays focus at the COLLIMATED plane and the frame
    # sheds energy (power collapses to ~0.2-0.5 on the dual-oracle singlet, EE
    # at the true image ~0.09).  'auto' engages Husimi only when the input
    # carries measurable transverse angular content; a flat-wavefront
    # (collimated) field measures ~0 and takes the byte-identical axial path.
    if reexpand not in ('off', 'auto'):
        raise ValueError(
            "apply_real_lens_gbd: reexpand must be 'off' or 'auto', "
            f"got {reexpand!r}.")
    # Validate ``jacobian`` HERE, at the entry point, and flag it when it
    # cannot act.  Forwarded only on the ``per_surface=True`` branch
    # (where ``apply_prescription_persurface_to_beamlets`` validates it),
    # a typo sails straight through the ``per_surface=False``
    # whole-system-ABCD branch: measured, ``apply_real_lens_gbd(...,
    # per_surface=False,
    # jacobian='BOGUS')`` returned a field bit-identical to ``jacobian='auto'``
    # with no diagnostic, while the same call at ``per_surface=True`` raised
    # "jacobian must be 'auto', 'fd' or 'analytic'".  Forwarding it on both
    # branches would NOT fix that: the paraxial branch has no per-ray
    # differential ray transfer to select, so ``jacobian`` is structurally
    # inert there and the callee ignores it too.  So: raise on junk in BOTH
    # branches (house rule -- unknown enum values raise), and warn when a
    # non-default value is silently unused, exactly as the sibling
    # ``z_image``-on-the-paraxial-path guard does in
    # ``propagators.gbd.propagate_gbd_through_prescription``.
    if jacobian not in ('auto', 'fd', 'analytic'):
        raise ValueError(
            "apply_real_lens_gbd: jacobian must be 'auto', 'fd' or "
            f"'analytic', got {jacobian!r}.")
    if jacobian != 'auto' and not per_surface:
        warnings.warn(
            f"apply_real_lens_gbd: jacobian={jacobian!r} is only honored on "
            "the per_surface=True path (the per-ray differential ray "
            "transfer); with per_surface=False the beamlets are evolved by a "
            "single whole-system paraxial ABCD, which has no ray Jacobian to "
            "select, so the value is ignored.  Pass per_surface=True to make "
            "it act.", RuntimeWarning, _caller_stacklevel())
    # Input angular spread (RMS local tilt) -- gates both the Husimi launch and
    # the P4 re-expansion (a flat / collimated frame is already complete, so
    # re-expansion is skipped there -- byte-identical to 'off' + ~1x cost).
    # launch='auto': select the launch from its readings, before anything
    # else is built (recorded with the reason and the readings it used).
    if launch == 'auto':
        launch, _why, _det = _select_launch(
            E_in, dx, dy, wavelength, prescription, clip_aperture, sample_step,
            beamlets_per_aperture, waist_factor, direction_sampling, reexpand,
            per_surface, mem_budget_mb, output_plane_distance,
            'apply_real_lens_gbd')
        _fpr.note_resolved(gbd_launch_requested='auto',
                           gbd_launch_selected=launch,
                           gbd_launch_selected_because=_why,
                           gbd_launch_selection_readings=_det)
    # The entrance-aperture clip, the beamlet spacing and waist, and the
    # launch-direction policy, resolved in one place (shared with the
    # router's readings).
    _launch = _resolve_launch(
        E_in, dx, dy, wavelength, prescription, clip_aperture, sample_step,
        beamlets_per_aperture, waist_factor, direction_sampling, launch,
        'apply_real_lens_gbd')
    E_dec = _launch['E_dec']
    sample_step = _launch['sample_step']
    waist_factor = _launch['waist_factor']
    _spread = _launch['spread']
    use_direction_sampling = _launch['use_ds']
    if launch == 'deconvolved' and reexpand != 'off':
        raise ValueError(
            "apply_real_lens_gbd: reexpand re-decomposes the input with a "
            "sampled launch; it cannot be combined with launch='deconvolved'.")
    if launch == 'deconvolved' and not per_surface:
        raise ValueError(
            "apply_real_lens_gbd: launch='deconvolved' is implemented on the "
            "per_surface=True transport only.")
    _policies = _reading_policies(on_launch_readings, 'apply_real_lens_gbd',
                                  launch)
    # Guard: a field-read launch is wrong for several crossing
    # beams.  Measured on the clipped field the frame decomposes, for every
    # launch read from the field -- including 'auto' resolving to the axial
    # launch, which is what an equal beam pair (a real fringe) gets.  The
    # deconvolved launch reads no direction from the field (it is linear in
    # the field), so it is not judged here.
    from .._guards import guard_policy as _gp_mc
    on_multi_congruence = _gp_mc('on_multi_congruence', on_multi_congruence,
                                 'apply_real_lens_gbd')
    _impurity = None
    if launch == 'sampled' and (direction_sampling == 'auto'
                                or use_direction_sampling):
        from ..propagators.gbd import _check_one_congruence
        _impurity = _check_one_congruence(E_dec, dx, dy, wavelength,
                                          on_multi_congruence,
                                          'apply_real_lens_gbd')

    if verbose:
        nb = ((Ny + sample_step - 1) // sample_step) * \
             ((Nx + sample_step - 1) // sample_step)
        print(f"  [gbd] sample_step={sample_step} waist_factor={waist_factor} "
              f"(~{nb} beamlets), window={window}, "
              f"per_surface={per_surface}, "
              f"direction_sampling={use_direction_sampling}"
              f"{' (auto)' if direction_sampling == 'auto' else ''}", flush=True)

    # decompose places a beamlet on EVERY sample_step cell of the full grid;
    # for a clipped/finite field most carry ~zero amplitude and only inflate the
    # reconstruct cost.  Drop them (contribute nothing to the coherent sum).
    bundle, n_kept, _gain = _launch_bundle(
        E_dec, dx, dy, wavelength, sample_step, waist_factor,
        use_direction_sampling, launch)
    _fpr.note_resolved(gbd_launch=launch, gbd_launch_beamlets=int(n_kept))
    if _gain is not None:
        _fpr.note_resolved(gbd_launch_worst_gain=float(f'{_gain:.6g}'))
    if verbose:
        print(f"  [gbd] {n_kept} illuminated beamlets after pruning", flush=True)
    # Launch readings, judged before the transport (recorded by default).
    _readings = _launch_readings(
        E_in, E_dec, bundle, dx, dy, wavelength, prescription,
        float(waist_factor) * float(np.sqrt(float(dx) * float(dy))),
        _policies, mem_budget_mb, impurity=_impurity,
        output_plane_distance=output_plane_distance)
    _judge_launch_readings(_readings, _policies, 'apply_real_lens_gbd',
                           launch=launch)

    # P4 / N3 (2026-07-20): frame re-expansion for the strong-reconvergence edge.
    # A converging input reconverged by a negative element sheds ~6-12% of its
    # power at the INPUT decomposition (the flat-waist beamlets cannot carry the
    # input wavefront curvature; the loss is baked into the frame and is NOT
    # recoverable downstream).  When the naive frame's input-plane completeness
    # falls below the threshold, re-decompose with a carrier reference (remove
    # the smooth congruence, decompose the compact residual, seed direction /
    # curvature / piston from the carrier).  Only fires for a CURVED input
    # (a flat frame is already complete), so a collimated input is untouched and
    # byte-identical to reexpand='off'.
    reexpanded = False
    comp_input = None
    comp_reexp = None
    if (reexpand == 'auto' and per_surface
            and _spread > _GBD_AUTO_HUSIMI_THRESH):
        comp_input = frame_completeness(
            bundle, E_dec, dx, wavelength=wavelength, dy=dy, window=window,
            mem_budget_mb=mem_budget_mb)
        if comp_input < reexpand_threshold:
            rb, rk = _carrier_referenced_bundle(
                E_dec, dx, dy, wavelength, int(sample_step),
                float(waist_factor), carrier=reexpand_carrier)
            if rb is not None:
                comp_reexp = frame_completeness(
                    rb, E_dec, dx, wavelength=wavelength, dy=dy, window=window,
                    mem_budget_mb=mem_budget_mb)
                # accept only if the carrier reference genuinely improves the
                # frame (guards against a mis-fit carrier degrading it).
                if comp_reexp > comp_input:
                    bundle, n_kept = rb, rk
                    reexpanded = True
                    if verbose:
                        print(f"  [gbd] reexpand: carrier-referenced frame "
                              f"({comp_input:.4f} -> {comp_reexp:.4f} "
                              f"completeness, {n_kept} beamlets)", flush=True)

    if progress is not None:
        try:
            progress("gbd: per-surface evolve", 0.4)
        except TypeError:
            pass

    if per_surface:
        evolved = apply_prescription_persurface_to_beamlets(
            bundle, prescription, wavelength,
            z_image=float(output_plane_distance), jacobian=jacobian)
    else:
        # Paraxial whole-system ABCD (aberration-free reference); imported
        # lazily so the common per-surface path has no extra import cost.
        from ..propagators.gbd import propagate_gbd_through_prescription
        # Pass ``None`` -- not ``0.0`` -- when
        # no extra output leg was requested.  The callee's S2-4 guard is
        # ``if z_image is not None and not per_surface`` and ``0.0`` is
        # ``not None``, so the DEFAULT ``output_plane_distance=0.0`` tripped a
        # RuntimeWarning ("z_image is only honored on the per_surface=True
        # path") on EVERY ``per_surface=False`` call -- an un-actionable warning
        # about a value the caller never passed.  ``0.0`` and ``None`` mean the
        # same thing to this branch (the paraxial path reconstructs at the exit
        # vertex and ignores ``z_image`` either way -- measured byte-identical),
        # so the mapping is behaviour-free; a genuinely-requested non-zero
        # distance still warns, because there it really IS dropped.
        return propagate_gbd_through_prescription(
            E_dec, dx, prescription, wavelength=wavelength,
            output_shape=(Ny, Nx), output_dx=dx,
            direction_sampling=use_direction_sampling,
            per_surface=False,
            on_multi_congruence='ignore',   # judged above
            z_image=(float(output_plane_distance)
                     if float(output_plane_distance) != 0.0 else None))

    if progress is not None:
        try:
            progress("gbd: reconstruct", 0.6)
        except TypeError:
            pass

    # output_subsample: reconstruct on a coarser N/k grid then band-limited
    # FFT-upsample.  The reconstruct cost and its peak buffer both scale with
    # the output pixel count, so this is a ~k^2 speed AND memory win; it is exact
    # here because the lens-exit field is smooth (see _fft_upsample).  Only
    # engages when k>1 and evenly divides the grid.
    ss = max(1, int(output_subsample))
    while ss > 1 and (Ny % ss or Nx % ss):
        ss -= 1
    if ss > 1:
        E_c = reconstruct_field_from_beamlets(
            evolved, Ny=Ny // ss, Nx=Nx // ss, dx=dx * ss, dy=dy * ss,
            wavelength=wavelength, centre=(0.0, 0.0), window=window,
            chunk_beamlets=chunk_beamlets, mem_budget_mb=mem_budget_mb)
        E_out = _fft_upsample(np.asarray(E_c), ss, ss)
    else:
        E_out = np.asarray(reconstruct_field_from_beamlets(
            evolved, Ny=Ny, Nx=Nx, dx=dx, dy=dy, wavelength=wavelength,
            centre=(0.0, 0.0), window=window,
            chunk_beamlets=chunk_beamlets, mem_budget_mb=mem_budget_mb))

    # P4 frame-completeness metric (opt-in via ``diagnostics``): the raw
    # reconstructed output power over the aperture-transmitted input power --
    # "power captured by the beamlet frame".  Computed from the RAW field before
    # normalize_output='power' rescales it (which would force it to 1.0).
    if diagnostics is not None:
        p_in_ap = float(np.sum(np.abs(E_dec) ** 2))
        p_out_raw = float(np.sum(np.abs(E_out) ** 2))
        diagnostics['frame_completeness'] = (
            p_out_raw / p_in_ap if p_in_ap > 0 else 0.0)
        diagnostics['reexpanded'] = reexpanded
        diagnostics['n_beamlets'] = int(n_kept)
        if comp_input is not None:
            diagnostics['frame_completeness_input'] = comp_input
        if comp_reexp is not None:
            diagnostics['frame_completeness_reexpanded'] = comp_reexp

    if normalize_output == 'power':
        p_in = float(np.sum(np.abs(E_dec) ** 2))
        p_out = float(np.sum(np.abs(E_out) ** 2))
        if p_out > 0:
            E_out = E_out * np.sqrt(p_in / p_out)
    elif normalize_output not in ('none', None):
        raise ValueError(
            f"normalize_output={normalize_output!r}; expected 'none' or 'power'.")

    if progress is not None:
        try:
            progress("gbd: done", 1.0)
        except TypeError:
            pass
    return E_out
