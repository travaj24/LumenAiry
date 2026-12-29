"""
Single-FFT Fresnel and Fraunhofer propagators
=============================================

v5.1.0 Agent C split: extracted from ``propagation.py``.  Contains the
paraxial Fresnel kernel and the far-field Fraunhofer limit.  Both use
the natural FFT output grid (``dx_out = wavelength * z / (N * dx)``);
their MFT counterparts (arbitrary output grid via Bluestein chirp-Z)
live in ``mft.py``.

Public symbols are re-exported by ``propagation.py``.

Author:  Andrew Traverso
"""

# Version history for this module: ``docs/history/lumenairy.propagators.fresnel.md``.

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .. import _fingerprint as _fpr  # numerics fingerprint (review F11)
from . import fft_infra as _state
from .fft_infra import (
    _fft2,
    _ifft2,
    _validate_propagator_inputs,
)

__all__ = [
    'fresnel_propagate',
    'fresnel_tf_propagate',
    'fraunhofer_propagate',
]


def _warn_fresnel_chirp_sampling(Ny, Nx, dy, dx, wavelength, z, fn_name):
    """Warn when the single-FFT Fresnel chirp is under-sampled (audit K1).

    The single-FFT Fresnel sum multiplies the input by the quadratic
    chirp ``exp(i*k*r1^2 / (2z))`` SAMPLED at the grid pitch.  That
    chirp's local spatial frequency at the grid edge ``r = N*dx/2`` is
    ``r / (lambda*z)``, and the grid resolves at most ``1/(2*dx)``, so
    the discrete sum is a valid quadrature only for

        N*dx^2 / lambda  <=  z          (per axis)

    -- i.e. exactly the complement of the ``Q = lambda*|z|/(N*dx^2) >= 1``
    band the dispatcher already computes when it trips ASM over to SAS.
    Below it the sum aliases silently.

    Measured (N = 128, dx = 2 um, lambda = 633 nm so z_crit = 0.809 mm;
    smooth Gaussian w0 = 40 um so the FIELD is fully sampled and the
    chirp is the only error source; oracle = the same continuous Fresnel
    integral at 8x oversampling in each axis, read at three output
    points):

    ==========  ===========================  ========
    z / z_crit  relative error               warnings
    ==========  ===========================  ========
    0.25        3.34e-1, 3.43e-1, 3.92e-2    0
    0.50        1.29e-4, 1.91e-4, 2.90e-4    0
    1.00        3.99e-6, 3.12e-6, 2.01e-6    0
    2.00        1.24e-6, 5.45e-7, 2.02e-6    0
    ==========  ===========================  ========

    Note the MFT sibling is not an oracle for this: it evaluates the same
    aliased discrete sum and agrees with the single-FFT form to 3e-14 at
    every ``z``.

    Emits a ``RuntimeWarning`` naming ASM, in the same style as the SAS
    ``z_limit`` guard and ``_warn_mft_output_window``.  Values are
    unchanged -- this is a diagnostic only.
    """
    z_crit = max(float(Nx) * float(dx) ** 2,
                 float(Ny) * float(dy) ** 2) / float(wavelength)
    if not (abs(float(z)) < z_crit) or z_crit <= 0.0:
        return
    import warnings
    q = abs(float(z)) / z_crit
    warnings.warn(
        f"{fn_name}: the quadratic Fresnel chirp is UNDER-SAMPLED at this "
        f"geometry -- z = {float(z):.6g} m is {q:.3f}x the validity bound "
        f"max(Nx*dx^2, Ny*dy^2)/wavelength = {z_crit:.6g} m "
        f"(Ny={int(Ny)}, Nx={int(Nx)}, dy={float(dy):.4e} m, "
        f"dx={float(dx):.4e} m, wavelength={float(wavelength):.4e} m).  "
        f"The single-FFT sum is then an aliased quadrature and the result "
        f"is silently wrong (measured 33% relative error at z = 0.25x the "
        f"bound on a fully-sampled Gaussian).  Use "
        f"angular_spectrum_propagate, which is exact in this regime, or "
        f"propagate a longer z / a finer dx so that z >= {z_crit:.6g} m.",
        RuntimeWarning, stacklevel=3)


def _centred_dft_halfpixel_args(Ny, Nx, xp=np):
    """Index-offset phase corrections for the ``(n - N/2)`` coordinate
    convention under an ``fftshift(fft2(ifftshift(.)))`` DFT (audit P1).

    The single-FFT Fresnel / Fraunhofer kernels need the shifted DFT

        W[k] = sum_m E[m] * exp(-2j*pi * (m - c)(k - c) / N),   c = N / 2

    because ``c = N / 2`` is the coordinate origin this family documents
    and evaluates (the same one ``fresnel_propagate_mft`` /
    ``fraunhofer_propagate_mft`` use, with no shifts, and which the
    quadratic phase screens here are built on).  What
    ``fftshift(fft2(ifftshift(.)))`` actually computes is that sum with
    the INTEGER anchor ``q = N // 2`` -- ``fftshift``/``ifftshift`` can
    only roll by whole samples.  For even N, ``q == c`` and the two are
    the same transform.  For ODD N they differ by a half-sample in BOTH
    planes, which is not a mere relabelling: without the correction
    derived below the returned field lands half an output pixel off its
    own grid (measured intensity centroid -0.5000 px) with a residual
    phase ramp, rel err 1.7e-1 against ``fresnel_propagate_mft`` on the
    same output grid at N=257 (even N: 3.2e-14).

    Writing ``a = m - q``, ``b = k - q``, ``delta = c - q`` (0 or 1/2),

        (m - c)(k - c) = a*b - delta*(a + b) + delta**2,

    so the exact correction is a pre-chirp on the input index, a
    post-chirp on the output index, and a constant -- all separable per
    axis, and the constant folds into the post-chirp:

        pre[m]  = exp(+2j*pi * delta * (m - N // 2) / N)
        post[k] = exp(+2j*pi * delta * (k - N / 2)  / N)

    Returns ``(pre_y, pre_x, post_y, post_x)`` as float64 PHASE ARGUMENTS
    (radians) to be added into the existing exponents, or
    ``(None, None, None, None)`` when both axes are even -- so the even-N
    arithmetic is untouched and bit-identical, not merely
    multiplied by 1.
    """
    if Ny % 2 == 0 and Nx % 2 == 0:
        return None, None, None, None

    def _axis(N):
        delta = N / 2.0 - (N // 2)          # exactly 0.0 or 0.5
        n = xp.arange(N, dtype=np.float64)
        pre = (2.0 * np.pi * delta / N) * (n - (N // 2))
        post = (2.0 * np.pi * delta / N) * (n - N / 2.0)
        return pre, post

    pre_x, post_x = _axis(Nx)
    pre_y, post_y = _axis(Ny)
    return pre_y, pre_x, post_y, post_x


def fresnel_tf_propagate(
    E_in: np.ndarray,
    z: float,
    wavelength: float,
    dx: float,
    dy: Optional[float] = None,
) -> np.ndarray:
    """Same-grid Fresnel TRANSFER-FUNCTION step (matched-paraxial ASM).

    Applies the paraxial (Fresnel) transfer function
    ``H = exp(+i k z) * exp(-i pi lambda z (fx**2 + fy**2))`` -- i.e. the
    exact-ASM kernel ``exp(i z sqrt(k**2 - kr**2))`` truncated at the SAME
    quadratic order at which the ``'paraxial'`` thin-lens phase truncates
    the spherical wavefront.  The pair (paraxial lens x this propagator)
    is therefore self-consistent -- aberration-free BY CONSTRUCTION for
    ideal-lens chains, exactly like Zemax POP's pilot-beam re-referencing
    (thin-lens audit 2026-07-18, change 3).  Use it as the matched "ideal
    reference" mode for paraxial-thin-lens relay studies; use exact ASM +
    ``lens_model='stigmatic'`` when you want the exact propagator instead.

    Unlike :func:`fresnel_propagate` (single-FFT, grid-CHANGING, forward
    only), this is a two-FFT SAME-GRID step that composes into chains and
    accepts ``z < 0`` (back-propagation) -- the two properties chains
    need.  Unlike ASM it applies no band-limit and keeps every frequency
    bin (the paraxial kernel has no evanescent cone).

    Parameters
    ----------
    E_in : ndarray (complex, Ny x Nx)
        Input field.
    z : float or (2, 2) array_like
        Propagation distance [m]; may be negative.  ``z == 0`` returns
        the input unchanged (exact identity).  A symmetric 2x2 matrix
        ``[[z_xx, z_xy], [z_xy, z_yy]]`` (a reduced-distance quadratic
        form: an astigmatic or rotated envelope step) applies
        ``H = exp(+i k (z_xx + z_yy) / 2) *
        exp(-i pi lambda (z_xx fx^2 + 2 z_xy fx fy + z_yy fy^2))``; a
        scalar keeps its own arithmetic.
    wavelength : float
        Wavelength [m].
    dx : float
        Grid spacing in x [m].
    dy : float, optional
        Grid spacing in y [m].  Defaults to ``dx``.

    Returns
    -------
    E_out : ndarray (complex, Ny x Nx)
        Output field on the SAME grid.
    """
    from .._validation import _check_2d_scalar_field
    _check_2d_scalar_field(E_in, 'fresnel_tf_propagate', input_kind='field')
    if np.ndim(z) == 2:
        return _fresnel_tf_quadratic_form(E_in, z, wavelength, dx, dy)
    _validate_propagator_inputs(E_in, z, wavelength, dx, dy,
                                fn_name='fresnel_tf_propagate')
    if dy is None:
        dy = dx
    if z == 0:
        # Exact identity (mirrors ASM's S2-11 z == 0 contract).
        return E_in.copy()

    Ny, Nx = E_in.shape
    k = 2.0 * np.pi / wavelength
    # Cached centred (2*pi*f)^2 vectors; ifftshift the 1-D vectors so H
    # is built directly in natural FFT layout (the S5-8g ASM pattern).
    kx_sq, ky_sq = _state._get_or_make_freq_grids(Ny, Nx, dy, dx, True)
    kx_sq = np.fft.ifftshift(kx_sq)
    ky_sq = np.fft.ifftshift(ky_sq)
    # Paraxial kernel: exp(i k z) * exp(-i z kr^2 / 2k); note
    # pi*lambda*z*f^2 == z * (2 pi f)^2 / (2 k).
    phase = (k * z) - (z / (2.0 * k)) * (ky_sq[:, None] + kx_sq[None, :])
    H = np.exp(1j * phase)
    out = _ifft2(_fft2(np.ascontiguousarray(E_in, dtype=np.complex128)) * H)
    if np.iscomplexobj(E_in) and E_in.dtype != np.complex128:
        # astype() already allocates a fresh, owned array -- no second copy.
        return out.astype(E_in.dtype)
    # v5.29.x (audit P2): ``.copy()`` is REQUIRED -- same class as the
    # ``rs.py`` F-3 fix.  ``_ifft2`` hands back the cache-owned pyFFTW
    # inverse ping-pong buffer, whose contents the double-buffer contract
    # guarantees only until the NEXT same-key ``_ifft2`` call; unlike ASM
    # and RS (which fftshift / slice-copy on the way out) this kernel
    # returned the live buffer itself.  The 2nd subsequent same-shape call
    # then silently overwrote an already-returned field -- measured
    # max|delta| = 0.497 on a peak-1 field, the array becoming
    # byte-identical to a LATER leg's result, and live in-library via
    # ``carrier.propagate_carrier_referenced``, which stores this array
    # into the returned ``CarrierReferencedField.env``.
    return out.copy()


def _fresnel_tf_quadratic_form(E_in, z, wavelength, dx, dy):
    """The matrix arm of :func:`fresnel_tf_propagate`: the same transfer
    function with the reduced distance a symmetric 2x2 quadratic form."""
    Z = np.asarray(z, dtype=np.float64)
    if Z.shape != (2, 2) or not np.all(np.isfinite(Z)):
        raise ValueError(
            f"fresnel_tf_propagate: a matrix z must be a finite 2x2 "
            f"[[z_xx, z_xy], [z_xy, z_yy]] in metres, got {np.asarray(z)!r}.")
    if abs(Z[0, 1] - Z[1, 0]) > 1e-12 * max(float(np.abs(Z).max()), 1e-300):
        raise ValueError(
            f"fresnel_tf_propagate: a matrix z must be symmetric (it is a "
            f"quadratic form), got z_xy = {Z[0, 1]!r}, z_yx = {Z[1, 0]!r}.")
    z_bar = 0.5 * float(Z[0, 0] + Z[1, 1])
    # the inputs are validated with the principal distance of largest
    # magnitude (the axis that needs the finest sampling; the step's own
    # window reading uses the same one); the piston ``k z_bar`` is the
    # form's mean
    ev = np.linalg.eigvalsh(0.5 * (Z + Z.T))
    z_chk = float(ev[int(np.argmax(np.abs(ev)))])
    _validate_propagator_inputs(E_in, z_chk, wavelength, dx, dy,
                                fn_name='fresnel_tf_propagate')
    if dy is None:
        dy = dx
    if not np.any(Z):
        return E_in.copy()
    Ny, Nx = E_in.shape
    k = 2.0 * np.pi / wavelength
    kx = 2.0 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2.0 * np.pi * np.fft.fftfreq(Ny, d=dy)
    zxy = 0.5 * float(Z[0, 1] + Z[1, 0])
    phase = (k * z_bar) - (1.0 / (2.0 * k)) * (
        float(Z[0, 0]) * (kx * kx)[None, :]
        + 2.0 * zxy * ky[:, None] * kx[None, :]
        + float(Z[1, 1]) * (ky * ky)[:, None])
    H = np.exp(1j * phase)
    del phase
    out = _ifft2(_fft2(np.ascontiguousarray(E_in, dtype=np.complex128)) * H)
    if np.iscomplexobj(E_in) and E_in.dtype != np.complex128:
        return out.astype(E_in.dtype)
    # the cache-owned inverse buffer: see the scalar arm
    return out.copy()


@_fpr.records_numerics
def fresnel_propagate(
    E_in: np.ndarray,
    z: float,
    wavelength: float,
    dx: float,
    dy: Optional[float] = None,
) -> Tuple[np.ndarray, float, float]:
    """
    Propagate a field using the single-FFT Fresnel method.

    This is the Fresnel (paraxial) approximation to diffraction.  It uses a
    single FFT and is faster than ASM for long propagation distances, but
    **changes the grid spacing** in the output plane.

    Parameters
    ----------
    E_in : ndarray (complex, Ny x Nx)
        Input field.

    z : float
        Propagation distance [m].

    wavelength : float
        Wavelength [m].

    dx : float
        Input grid spacing in x [m].

    dy : float, optional
        Input grid spacing in y [m].  Defaults to dx.

    Returns
    -------
    E_out : ndarray (complex, Ny x Nx)
        Output field.

    dx_out : float
        Output grid spacing in x [m].

    dy_out : float
        Output grid spacing in y [m].

    Notes
    -----
    The output grid spacing is::

        dx_out = wavelength * |z| / (Nx * dx)

    This method is valid when the Fresnel number is moderate::

        N_F = a^2 / (lambda * z) ~ 1

    where *a* is the beam / aperture radius.

    For very short distances (large Fresnel number), use ASM instead.
    For very long distances (small Fresnel number), this becomes equivalent
    to the Fraunhofer approximation.

    Sampling guard (K1)
    -------------------
    "Very short" is not a matter of taste: the quadratic chirp this
    kernel samples at ``dx`` is under-sampled -- and the sum silently
    aliases -- for

        z  <  max(Nx*dx**2, Ny*dy**2) / wavelength ,

    measured at 33 % relative error at a quarter of that bound (see
    :func:`_warn_fresnel_chirp_sampling` for the derivation and the
    measured table).  A ``RuntimeWarning`` naming
    :func:`angular_spectrum_propagate` is emitted there; the returned
    values are unchanged, so a caller who knows what they are doing can
    filter it.
    """
    # v4.15.3 (P0-NEW-F2-1): defensive guard via the shared
    # ``_check_2d_scalar_field`` helper (replaces the v4.15.2 inline
    # guard).  Runs FIRST so the user gets a clear, actionable error
    # rather than a downstream AttributeError or silent wrong-axis FFT.
    from .._validation import _check_2d_scalar_field
    _check_2d_scalar_field(E_in, 'fresnel_propagate', input_kind='field')

    _validate_propagator_inputs(E_in, z, wavelength, dx, dy,
                                fn_name='fresnel_propagate')
    from ..backend import array_namespace, is_jax_array
    xp = array_namespace(E_in)
    is_jax = is_jax_array(E_in)

    if dy is None:
        dy = dx

    # 4.9 fix (audit #3.3): Fresnel is a forward-propagating paraxial
    # kernel; z <= 0 is unphysical here (the FFT direction isn't
    # flipped for back-prop, and the abs(z) in dx_out below mixes
    # signs with the raw-z phase prefactor giving mathematically
    # nonsense output rather than a back-propagated field).  Refuse
    # with a clear error pointing at ASM or RS, both of which do
    # handle back-propagation correctly for the propagating spectrum.
    if z <= 0:
        raise ValueError(
            f"fresnel_propagate: z must be > 0 (got z={z}).  Fresnel "
            f"is a forward-propagating paraxial kernel and does not "
            f"support back-propagation.  Use angular_spectrum_propagate "
            f"or rayleigh_sommerfeld_propagate (both handle negative z) "
            f"if you need to back-propagate a field.")

    Ny, Nx = E_in.shape
    k = 2 * np.pi / wavelength

    # K1 (audit 2026-09-11): the chirp-sampling validity bound.  Emitted
    # before any work so the diagnostic is not buried under a long call.
    _warn_fresnel_chirp_sampling(Ny, Nx, dy, dx, wavelength, z,
                                 'fresnel_propagate')

    # 4.10: honour caller dtype so a complex64 E_in stays complex64
    # through the Fresnel pipeline (pre-4.10 it was silently promoted
    # to complex128 via the python-float `2 * np.pi` and `1j` constants).
    if xp.iscomplexobj(E_in):
        target_cdtype = E_in.dtype
    else:
        target_cdtype = np.dtype(_state.DEFAULT_COMPLEX_DTYPE)
    # Review F11: dy None -> dx and the complex dtype inferred from E_in.
    _fpr.note_resolved(dy=dy,
                       complex_dtype=_fpr.dtype_name(np.dtype(target_cdtype)),
                       backend='jax' if is_jax else getattr(
                           xp, '__name__', type(xp).__name__))

    # -- input / output coordinates -----------------------------------------
    # v5.17.x (P2-29): coordinate grids are ALWAYS float64 so the
    # quadratic-phase carrier argument ``k/(2z) * r^2`` (up to ~1e3-1e5
    # rad on large grids) is accumulated at f64 and only the finished
    # carrier is cast to the target dtype (the mft.py f64-carrier-then-
    # cast pattern; same contract as the ASM kernel's mod-2pi fold --
    # see ``set_default_complex_dtype``).  Pre-fix the complex64 path
    # built the grids at float32, accumulating the carrier argument
    # wholly in f32: measured max carrier error 7.7e-4 rad-equivalent
    # vs 4.1e-8 with the f64 carrier (N=2048, dx=2 um, z=5 mm).
    # complex128 inputs are byte-identical to pre-fix.
    #
    # v5.24.4 (audit S2-3): on the JAX backend the ``dtype=float64``
    # request is silently truncated to float32 whenever ``jax_enable_x64``
    # is off (the JAX default), so the carrier argument was again built
    # wholly in f32.  Build the FIELD-INDEPENDENT grids + phase screens
    # on the HOST (``np``) in float64 and only then move the finished
    # (bounded) carriers onto the JAX device -- trace-safe (the screens
    # do not depend on the field, so the field gradient survives).
    _bld = np if is_jax else xp
    x1 = (_bld.arange(Nx, dtype=np.float64) - Nx / 2) * dx
    y1 = (_bld.arange(Ny, dtype=np.float64) - Ny / 2) * dy
    X1, Y1 = _bld.meshgrid(x1, y1, indexing='xy')
    dx_out = wavelength * z / (Nx * dx)
    dy_out = wavelength * z / (Ny * dy)
    x2 = (_bld.arange(Nx, dtype=np.float64) - Nx / 2) * dx_out
    y2 = (_bld.arange(Ny, dtype=np.float64) - Ny / 2) * dy_out
    X2, Y2 = _bld.meshgrid(x2, y2, indexing='xy')

    # v5.29.x (audit P1): odd-N half-sample correction.  The grids above
    # keep the family's documented ``(n - N/2)`` origin (unchanged, and
    # bit-identical for even N); the ``fftshift(fft2(ifftshift(.)))`` below
    # can only anchor on the integer pixel ``N // 2``, so for ODD N the
    # exact shifted-DFT correction is folded into the two phase screens.
    # See ``_centred_dft_halfpixel_args`` for the derivation.
    _pre_y, _pre_x, _post_y, _post_x = _centred_dft_halfpixel_args(
        Ny, Nx, _bld)

    # -- quadratic phase in input plane --------------------------------------
    # v5.17.x (audit P3-56): astype(copy=False) throughout -- the phase
    # screen is freshly allocated by xp.exp (never aliased) and E_in is
    # only *read* by the multiply below, so neither needs the defensive
    # copy.  Pre-fix the bare astype paid two avoidable full-grid copy
    # passes (~4 GB transient each at 16384^2 complex128), partially
    # undoing the v5.17.0 lifetime hygiene in this function.
    # Byte-identical output.
    _arg_in = k / (2 * z) * (X1**2 + Y1**2)
    if _pre_x is not None:
        _arg_in = _arg_in + (_pre_y[:, None] + _pre_x[None, :])
    phase_in = _bld.exp(1j * _arg_in).astype(
        target_cdtype, copy=False)
    del _arg_in
    if is_jax:
        phase_in = xp.asarray(phase_in)
    E_mod = E_in.astype(target_cdtype, copy=False) * phase_in
    # v5.17.0 lifetime hygiene (byte-identical): the input-plane grids and
    # phase screen are consumed -- free before the FFT so they don't ride
    # through it.  (JAX arrays are immutable/functional; del is a no-op
    # name-drop there, which is fine.)
    del X1, Y1, phase_in

    # -- FFT -- use _fft for NumPy/CuPy fast path; jnp.fft for JAX -----------
    if is_jax:
        E_fft = xp.fft.fftshift(xp.fft.fft2(xp.fft.ifftshift(E_mod)))
    else:
        E_fft = np.fft.fftshift(_fft2(np.fft.ifftshift(E_mod)))
    del E_mod

    # -- quadratic phase in output plane + prefactor -------------------------
    _arg_out = k / (2 * z) * (X2**2 + Y2**2)
    if _post_x is not None:
        _arg_out = _arg_out + (_post_y[:, None] + _post_x[None, :])
    prefactor = (_bld.exp(1j * k * z) / (1j * wavelength * z)
                 * _bld.exp(1j * _arg_out)
                 * dx * dy)
    del _arg_out
    # v5.17.x (audit P3-56): copy=False -- prefactor is freshly built above.
    prefactor = prefactor.astype(target_cdtype, copy=False)
    if is_jax:
        prefactor = xp.asarray(prefactor)
    del X2, Y2

    E_out = prefactor * E_fft

    return E_out, dx_out, dy_out


def fraunhofer_propagate(
    E_in: np.ndarray,
    z: float,
    wavelength: float,
    dx: float,
    dy: Optional[float] = None,
) -> Tuple[np.ndarray, float, float]:
    """
    Propagate a field to the Fraunhofer (far-field) diffraction pattern.

    This is the far-field limit of the Fresnel propagator, valid when the
    Fresnel number is small:

        N_F = a^2 / (lambda * z) << 1

    where ``a`` is the characteristic aperture/beam radius. In practice this
    means ``z`` must be large compared to ``a^2 / lambda``. For smaller
    distances, use :func:`fresnel_propagate` or :func:`angular_spectrum_propagate`.

    Mathematically, the Fraunhofer integral reduces to a single Fourier
    transform of the input field with a quadratic phase and scaling prefactor::

        E(x2, y2) = [exp(i*k*z) / (i*lambda*z)]
                    * exp(i*k/(2z) * (x2^2 + y2^2))
                    * FFT{E(x1, y1)} * dx*dy

    Parameters
    ----------
    E_in : ndarray (complex, NxN)
        Input field.
    z : float
        Propagation distance [m].
    wavelength : float
        Free-space wavelength [m].
    dx : float
        Input grid spacing in x [m].
    dy : float, optional
        Input grid spacing in y [m]. Defaults to dx.

    Returns
    -------
    E_out : ndarray (complex, NxN)
        Field in the far-field plane.
    dx_out : float
        Output grid spacing in x [m] = wavelength * |z| / (N * dx).
    dy_out : float
        Output grid spacing in y [m] = wavelength * |z| / (N * dy).

    Notes
    -----
    The output grid spacing is the same as :func:`fresnel_propagate`:

        dx_out = wavelength * |z| / (N * dx)

    The difference from Fresnel is that Fraunhofer drops the input-plane
    quadratic phase (assumed to be negligible at large z), so there is only
    one FFT and one scalar multiplication. It is slightly faster and more
    numerically stable than Fresnel at large distances.

    For focal-plane computation of a converging beam (e.g. after a lens),
    Fraunhofer is the standard approach: place the input field at the lens,
    set z = focal length, and the output is the focal-plane field.
    """
    # v4.15.3 (P0-NEW-F2-1): defensive guard via the shared
    # ``_check_2d_scalar_field`` helper (replaces the v4.15.2 inline
    # guard).
    from .._validation import _check_2d_scalar_field
    _check_2d_scalar_field(E_in, 'fraunhofer_propagate', input_kind='field')

    _validate_propagator_inputs(E_in, z, wavelength, dx, dy,
                                fn_name='fraunhofer_propagate')
    from ..backend import array_namespace, is_jax_array
    xp = array_namespace(E_in)
    is_jax = is_jax_array(E_in)

    if dy is None:
        dy = dx

    # 4.9 fix (audit #3.3): Fraunhofer is the far-field limit of
    # Fresnel and inherits the same forward-only restriction.  See
    # the matching check in ``fresnel_propagate``.
    if z <= 0:
        raise ValueError(
            f"fraunhofer_propagate: z must be > 0 (got z={z}).  "
            f"Fraunhofer is the far-field limit of Fresnel and is "
            f"forward-only.  Use angular_spectrum_propagate or "
            f"rayleigh_sommerfeld_propagate for back-propagation.")

    Ny, Nx = E_in.shape
    k = 2 * np.pi / wavelength

    # 4.10: honour caller dtype (see fresnel_propagate for rationale).
    if xp.iscomplexobj(E_in):
        target_cdtype = E_in.dtype
    else:
        target_cdtype = np.dtype(_state.DEFAULT_COMPLEX_DTYPE)

    # Output grid spacing
    dx_out = wavelength * z / (Nx * dx)
    dy_out = wavelength * z / (Ny * dy)

    # Output coordinates
    # v5.17.x (P2-29): always float64 -- the quadratic-phase carrier
    # argument is accumulated at f64 and cast to the target dtype only
    # after ``exp`` (see the matching comment in ``fresnel_propagate``).
    # v5.24.4 (audit S2-3): on JAX with ``jax_enable_x64`` off the
    # ``dtype=float64`` request truncates to float32, so build the
    # FIELD-INDEPENDENT output grid + carrier on the HOST in f64 and
    # then move the finished (bounded) prefactor onto the device.
    _bld = np if is_jax else xp
    x2 = (_bld.arange(Nx, dtype=np.float64) - Nx / 2) * dx_out
    y2 = (_bld.arange(Ny, dtype=np.float64) - Ny / 2) * dy_out
    X2, Y2 = _bld.meshgrid(x2, y2, indexing='xy')

    # v5.29.x (audit P1): odd-N half-sample correction -- Fraunhofer is the
    # far-field limit of Fresnel and shares its ``fftshift(fft2(
    # ifftshift(.)))`` + ``(n - N/2)`` grid mismatch verbatim (measured rel err
    # 1.5e-1 vs ``fraunhofer_propagate_mft`` at N=257, 2.8e-14 at N=256).
    # See ``_centred_dft_halfpixel_args``; both correction vectors are
    # ``None`` for even N, keeping that path bit-identical.
    _pre_y, _pre_x, _post_y, _post_x = _centred_dft_halfpixel_args(
        Ny, Nx, _bld)

    # Single FFT of the input field
    E_cast = E_in.astype(target_cdtype) if E_in.dtype != target_cdtype else E_in
    if _pre_x is not None:
        # Pre-chirp lives on the INPUT index; build it at float64 and cast
        # the finished factor (the P2-29 f64-carrier-then-cast recipe).
        _pre = _bld.exp(1j * (_pre_y[:, None] + _pre_x[None, :])).astype(
            target_cdtype, copy=False)
        if is_jax:
            _pre = xp.asarray(_pre)
        E_cast = E_cast * _pre
        del _pre
    if is_jax:
        E_fft = xp.fft.fftshift(xp.fft.fft2(xp.fft.ifftshift(E_cast)))
    else:
        E_fft = np.fft.fftshift(_fft2(np.fft.ifftshift(E_cast)))

    # Output quadratic phase + prefactor
    _arg_out = k / (2 * z) * (X2**2 + Y2**2)
    if _post_x is not None:
        _arg_out = _arg_out + (_post_y[:, None] + _post_x[None, :])
    prefactor = (_bld.exp(1j * k * z) / (1j * wavelength * z)
                 * _bld.exp(1j * _arg_out)
                 * dx * dy)
    del _arg_out
    # v5.17.x (audit P3-56): copy=False -- prefactor is freshly built above.
    prefactor = prefactor.astype(target_cdtype, copy=False)
    if is_jax:
        prefactor = xp.asarray(prefactor)

    E_out = prefactor * E_fft

    return E_out, dx_out, dy_out
