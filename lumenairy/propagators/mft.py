"""
Matrix-Fourier-transform (MFT / Bluestein) propagators
======================================================

v5.1.0 Agent C split: extracted from ``propagation.py``.  Contains the
three propagators that evaluate the diffraction integral on an
arbitrary user-specified output grid via the Bluestein chirp-Z
transform (instead of the natural FFT grid):

* :func:`fresnel_propagate_mft`    -- single-FFT paraxial Fresnel.
* :func:`fraunhofer_propagate_mft` -- far-field Fraunhofer limit.
* :func:`angular_spectrum_propagate_mft` -- exact band-limited ASM.

Also re-houses :func:`resample_field`, the bridge utility for switching
between propagation methods that use different grid spacings.

Public symbols are re-exported by ``propagation.py``.

Author:  Andrew Traverso
"""

# Version history for this module: ``docs/history/lumenairy.propagators.mft.md``.

from __future__ import annotations

import warnings
from typing import Any, Optional, Tuple

import numpy as np

from . import fft_infra as _state
from .asm import _asm_H_from_kz
from .fft_infra import (
    CUPY_AVAILABLE,
    _ensure_cupy_loaded,
    _fft2,
    _h_cache_lookup,
    _h_cache_store,
    _ifft2,
    _is_cupy_array,
    _validate_propagator_inputs,
)

__all__ = [
    'angular_spectrum_propagate_mft',
    'fresnel_propagate_mft',
    'fraunhofer_propagate_mft',
    'resample_field',
]


def _validate_mft_output_grid(dx_out, dy_out, N_out, *, fn_name):
    """Validate the caller-specified MFT output grid (audit P11).

    Pre-v5.30 none of the three MFT propagators checked ``dx_out`` /
    ``dy_out`` / ``N_out`` at all, so the Bluestein sampler happily
    consumed garbage:

    * ``dx_out = -1e-6`` was ACCEPTED and returned a finite field on a
      silently x-mirrored grid (measured);
    * ``dx_out = nan`` was ACCEPTED and returned an all-NaN field
      (measured);
    * ``dx_out = 0`` died with a bare ``ZeroDivisionError`` from inside
      the chirp construction;
    * ``N_out <= 0`` died with ``ValueError: N_out must be positive, got
      (0, 0)`` from ``_bluestein_centred_2d`` -- correct, but naming an
      internal tuple instead of the propagator the user called.

    Raising here, up front, names the offending parameter and the
    function the caller actually invoked.
    """
    for name, val in (('dx_out', dx_out), ('dy_out', dy_out)):
        if val is None:
            continue
        v = float(val)
        if not np.isfinite(v):
            raise ValueError(
                f'{fn_name}: {name} must be a finite positive output pitch '
                f'in metres; got {val!r}.')
        if v <= 0.0:
            raise ValueError(
                f'{fn_name}: {name} must be > 0 (got {val!r}).  The output '
                f'grid is built as ``(arange(N_out) - N_out/2) * {name} + '
                f'centre``, so a zero pitch collapses it to a point and a '
                f'negative pitch silently mirrors the axis.  Pass '
                f'centre_out=... to move the window instead.')
    n = int(N_out)
    if n < 1:
        raise ValueError(
            f'{fn_name}: N_out must be >= 1 (got {N_out!r}).')


def _mft_output_window_excess(period_x, period_y, dx_out, dy_out, N_out, *,
                              centre_x=0.0, centre_y=0.0, N_out_y=None):
    """The axes on which the output window leaves the transform's faithful
    zone (``2|c| + N_out d_out > period``), as
    ``[(axis, window, period, d_out, |c|, n), ...]`` -- empty when it fits.
    The predicate of :func:`_warn_mft_output_window`, exposed so a CALLER
    (``carrier_field.re_reference``) can dispose of it under its own guard
    policy instead of relying on a warning raised inside the kernel."""
    n = int(N_out)
    n_y = n if N_out_y is None else int(N_out_y)
    tol = 1.0 + 1e-9
    bad = []
    for ax, d_out, period, c, n_ax in (('x', float(dx_out), float(period_x),
                                        abs(float(centre_x)), n),
                                       ('y', float(dy_out), float(period_y),
                                        abs(float(centre_y)), n_y)):
        win = n_ax * d_out
        if 2.0 * c + win > period * tol:
            bad.append((ax, win, period, d_out, c, n_ax))
    return bad


def _warn_mft_output_window(period_x, period_y, dx_out, dy_out, N_out, *,
                            fn_name, period_expr,
                            centre_x=0.0, centre_y=0.0, N_out_y=None):
    """Warn when the requested output window leaves the faithful zone of
    the discrete transform, i.e. when some samples are periodic REPLICAS
    rather than new information (audit P11; centre-blindness fixed with
    verifier finding V3, 2026-08-06).

    A discrete transform of ``N`` samples reconstructs a field that is
    periodic in the ABSOLUTE output coordinate, so the faithful zone is
    centred on the transform's origin -- NOT on ``centre_out``.  A window
    of width ``W`` centred at offset ``c`` therefore fits iff
    ``2*|c| + W <= period`` per axis: the offset spends the period budget
    at weight two, because the window is symmetric about ``c``.
    The period differs per kernel and this helper takes it as an argument:

    * ASM-MFT Bluestein-inverts the SPECTRUM (``N_in`` bins at
      ``df = 1/(N_in*dx_in)``), so the period is ``1/df = N_in*dx_in``;
    * Fresnel- / Fraunhofer-MFT transform the FIELD (``N_in`` samples at
      ``dx_in``), so the period is ``lambda*|z|/dx_in``.

    Both were verified by measurement (N_in=64, dx_in=2 um,
    lambda=633 nm, z=0.5 mm, a narrow Gaussian): at a 4x-period window
    the centre-row profile shows three equal lobes separated by exactly
    the predicted period, at 1x and 2x it shows one.  The natural /
    same-grid calls land exactly ON one period at zero offset, so the
    strict ``>`` comparison leaves them silent.

    ``N_out_y`` lets a caller whose output grid is NOT square give the y
    axis its own sample count (:func:`resample_field`'s extent-preserving
    default does, on a non-square input); it defaults to ``N_out``, which
    is the square case every other caller has.
    """
    bad = _mft_output_window_excess(period_x, period_y, dx_out, dy_out,
                                    N_out, centre_x=centre_x,
                                    centre_y=centre_y, N_out_y=N_out_y)
    if not bad:
        return
    detail = '; '.join(
        f'{ax}: 2*|centre_out_{ax}| + N_out*d{ax}_out = '
        f'2 * {c:.6e} + {na} * {d:.6e} = {2.0 * c + w:.6e} m '
        f'vs period {p:.6e} m ({(2.0 * c + w) / p:.4g}x)'
        for ax, w, p, d, c, na in bad)
    axes = ' and '.join(ax for ax, _w, _p, _d, _c, _n in bad)
    raw = ', '.join(f'{p:.6e}' for _ax, _w, p, _d, _c, _n in bad)
    warnings.warn(
        f"{fn_name}: the requested output window leaves the faithful zone "
        f"of the discrete transform on {axes} -- {detail}.  The period is "
        f"{period_expr} (= {raw} m here) and the reconstruction is "
        f"periodic in the ABSOLUTE output coordinate, so the faithful "
        f"zone is centred on the transform origin, not on centre_out; an "
        f"off-origin window spends the period budget at weight two.  "
        f"Samples outside it are PERIODIC REPLICAS of the field, not new "
        f"information, so a broad or structured field will alias into the "
        f"outer part of the window.  Reduce N_out*d_out or |centre_out| "
        f"until 2*|centre_out| + N_out*d_out <= period, or use a "
        f"propagator whose natural grid already spans the region you "
        f"need.",
        UserWarning, stacklevel=3)


def _asm_mft_spatial_period(nx_in, dx_in, ny_in, dy_in):
    """Spatial period ``(period_x, period_y)`` in metres of
    :func:`angular_spectrum_propagate_mft`'s Bluestein reconstruction.

    The step inverse-transforms the INPUT SPECTRUM (``n_in`` bins at
    ``df = 1/(n_in*d_in)``), so the reconstructed field is periodic with
    period ``1/df = n_in*d_in`` on each axis; samples requested beyond one
    period are periodic REPLICAS of the field, not new information (audit
    P11).

    Single source of truth: :func:`angular_spectrum_propagate_mft` warns
    from it, and the carrier chain reports it as ``readout_period`` in its
    stage bookkeeping so
    :func:`~lumenairy.propagate_traced_carrier_chain_multi` can REFUSE a
    per-congruence readout window that would accumulate replicas on top of
    its neighbouring frames (niche D2)."""
    return float(nx_in) * float(dx_in), float(ny_in) * float(dy_in)


def angular_spectrum_propagate_mft(
    E_in: np.ndarray,
    z: float,
    wavelength: float,
    dx_in: float,
    dx_out: float,
    N_out: int,
    *,
    dy_in: Optional[float] = None,
    dy_out: Optional[float] = None,
    centre_out: Tuple[float, float] = (0.0, 0.0),
    bandlimit: bool = True,
    use_gpu: bool = False,
    method: str = 'auto',
    _bluestein_separable: bool = False,
) -> np.ndarray:
    """Exact Angular Spectrum Method propagation onto an arbitrary
    user-specified output grid.

    Identical math to :func:`angular_spectrum_propagate` for the
    forward (FFT + transfer-function) step, but the inverse Fourier
    step samples the output field on a user-specified grid via a
    Bluestein chirp-Z transform rather than reusing the input's FFT
    grid.  This enables **focal-plane zoom for high-NA / non-paraxial
    systems** without zero-padding the input.

    Use cases where this beats :func:`fresnel_propagate_mft`:
        - High NA (NA > ~0.1) where the paraxial Fresnel assumption breaks.
        - Fields with significant evanescent content (sub-wavelength
          structures, near-field).
        - Anywhere :func:`angular_spectrum_propagate` is preferred over
          :func:`fresnel_propagate`, but you also want non-natural output
          grid sampling.

    Parameters
    ----------
    E_in : ndarray (complex, Ny x Nx)
    z : float
        Propagation distance [m].
    wavelength : float
    dx_in : float
        Input grid spacing in x [m].
    dx_out : float
        Output grid spacing in x [m] (independent of ``dx_in`` and ``z``).
    N_out : int
        Output grid size (square).
    dy_in, dy_out : float, optional
    centre_out : (float, float), optional
        Physical ``(x, y)`` centre of the output grid [m].  Defaults to
        ``(0, 0)`` (on-axis).
    bandlimit : bool, default True
        Apply Matsushima-Shimobaba band-limiting
        (``|f| < L / (2*lambda*|z|)``) to the ASM transfer function on the
        input frequency grid.  Same default and effect as
        :func:`angular_spectrum_propagate`.  v5.30 (audit P12): that
        cutoff is the **z -> infinity asymptote** of the paper's exact
        local-frequency limit ``1/(lambda*sqrt((2z/L)^2 + 1))``, not the
        exact limit; being the larger of the two it never over-filters.
        See :func:`~lumenairy.propagators.fft_infra._get_or_make_bandlimit`.
    use_gpu : bool, default False
    method : {'auto', 'bluestein', 'separable', 'direct'}, default 'auto'
        Which route through the transform's own sum to take.

        ``'auto'`` is the shipped default and IT NOW DECIDES FROM THE SHAPES
        (WP-C4).  It takes ``'direct'`` -- the dense
        matrix-Fourier transform
        (:func:`~lumenairy.propagators._bluestein._direct_matrix_2d`): two
        matrix products, ``O(M N^2 + M^2 N)`` multiply-adds, no zero-padding
        and no chirp signal to spend float64 mantissa on -- when BOTH
        output-over-input grid ratios sit at or under
        :data:`~lumenairy.propagators._bluestein._MFT_DIRECT_MAX_RATIO`
        (1/32), and the chirp-Z reduction this propagator has always taken
        everywhere else, byte for byte.  The decision is
        :func:`~lumenairy.propagators._bluestein._auto_selects_direct`, a
        pure function of the four grid sizes and that one constant: no clock,
        no environment, no backend, no array contents, so the same call takes
        the same route on every build and every backend.

        WHAT THAT MOVES, AND THE WAY BACK.  The routes agree to round-off,
        NOT bit for bit -- they are different association orders over the same
        sum -- so a call whose output grid is 32x coarser than its input
        moves in its last bits.  Nothing else does: at ``M > N/32``, which is
        every focal-zoom grid this propagator is written for, ``'auto'`` is
        byte-identical to the previous release, proved archive-to-archive on
        two builds.
        Pass ``method='separable'`` or ``method='bluestein'`` to get the
        previous route back for one call (byte-identical), or set
        ``_MFT_DIRECT_MAX_RATIO = _MFT_DIRECT_NEVER`` to get it back for a
        whole process.  ``_MFT_DIRECT_ALWAYS`` is the other end: every shape
        on the dense route.

        ``'bluestein'`` and ``'separable'`` name the two chirp-Z arms
        explicitly (the 2-D convolution, and the two-pass form that holds
        ``N x L`` instead of ``L^2``; ``'separable'`` falls back to the 2-D
        arm off NumPy).  They were accepted here by pass-through from the
        first release of this keyword and were not documented, so this entry
        used to advertise a NARROWER vocabulary than the code takes -- a
        caller reading it would have thought a working value was refused
        (V-D18, 2026-09-19).  The four values are
        :data:`~lumenairy.propagators._bluestein._SUM_METHODS` plus
        ``'auto'``, the vocabulary is CLOSED, and an unrecognised value
        raises rather than falling through to a default.

        WHY THE BOUNDARY SITS AT 1/32.  For MEMORY the dense route wins
        everywhere and the ordering is build-free: the chirp-Z route pads each
        axis to ``L = next_fast_len(N + M - 1)`` and holds several ``L^2``
        working arrays, while the dense route holds two ``M x N`` kernels, one
        intermediate and the output.  MEASURED peak, ``N = 1024``,
        ``M = 32``: **1.8 MB against 159.6 MB**; at ``M = 512``,
        29.4 MB against 319.0 MB.  For TIME it does not: the crossover is
        PER-BUILD, because scipy's pocketfft drives the separable route's 1-D
        passes through its own worker pool on Linux.  MEASURED 2026-09-20 over
        a 42-shape ladder on both builds, three independent rounds at the
        boundary, worst dense-over-fallback ratio: 1/32 reads 0.477 (Windows
        py3.14) and 0.954 (WSL py3.12) -- never slower on either -- while 1/16
        reads 1.450 on WSL and 1/8 reads 1.427 on Windows.  1/32 is the
        INTERSECTION of the two builds' safe regions, which is why the
        constant is a shape ratio and never a clock.  For ACCURACY the dense
        route is the better one wherever the chirp phase budget
        ``alpha * N_max^2`` is large -- but by a BOUNDED factor and not by
        decades (corrected 2026-09-20, VERIFY-WAVE5-HYGIENE2 round 2 D-1).
        BOTH routes follow ``rel ~ eps * budget``; the dense route reduces its
        phase argument modulo one turn and so carries the smaller constant,
        while the float64 product it reduces has already lost the low bits the
        budget is made of.  MEASURED against a reference whose phase is
        reduced EXACTLY, at ``N = 24 -> M = 12`` and identical on both builds:
        ``1.9e-04`` relative error on the chirp route at a budget of 1e12
        against ``8.6e-05`` on the dense one, a factor of 2.2 (4.4 on the
        centred index convention).  The earlier reading here, ``3.7e-16``
        "exact where the chirp signals are not", was measured against a
        reference that formed its own phase the way the dense route does and
        therefore could not see this.  A smaller BUDGET -- fewer samples, or a
        smaller ``alpha = dx*dx_out/(lambda z)`` -- is the only thing that
        buys accuracy back by decades.

        One thing ``'auto'`` does that ``'direct'`` does not: at a phase
        budget past
        :data:`~lumenairy.propagators._bluestein._PHASE_BUDGET_MAX` it WARNS
        even when it has chosen the dense route, so the default flip cannot
        take a diagnostic away from a caller who was getting one.  A caller
        who NAMES ``'direct'`` stays silent, which is the unchanged decision
        the route shipped with.

        The crossover tables are in
        ``docs/audits/AUDIT_ADVERSARIAL_EXHAUSTIVE_2026_09_11/fixes/WP-C4_MFT_DIRECT_DEFAULT_REPORT.md``
        and the route's own measurements in the ``WAVE5_HYGIENE2_REPORT.md``
        beside it.

    Returns
    -------
    E_out : ndarray (complex, N_out x N_out)
        Output field on the user's centred grid.  Carries the absolute
        physical phase including the natural Fresnel curvature -- this
        is the same convention as :func:`angular_spectrum_propagate`,
        :func:`fresnel_propagate`, and every other Lumenairy propagator.

    Notes
    -----
    Algorithm: regular FFT of the input, transfer function multiplication,
    then Bluestein chirp-Z inverse FT onto the chosen output grid.
    Cost: 2 * O(N^2 log N)  + O((N + M) log (N + M))  per axis.

    For the same-grid case (``dx_out == dx_in`` and ``N_out == Nx_in``,
    ``centre_out == (0, 0)``) the result agrees with
    :func:`angular_spectrum_propagate` to roughly float64 round-off
    (~1e-12 relative error).

    Raises
    ------
    ValueError
        If ``dx_out`` / ``dy_out`` is non-finite or ``<= 0``, or
        ``N_out < 1`` (audit P11).

    Warns
    -----
    UserWarning
        When ``N_out * dx_out`` exceeds ``Nx_in * dx_in`` (or the y
        equivalent).  The Bluestein step inverse-transforms the input
        SPECTRUM, whose reconstruction is periodic with period
        ``N_in * d_in``; beyond that the extra samples are periodic
        REPLICAS, not new information (v5.30, audit P11).  The same-grid
        call sits exactly on one period and is silent.

    Other Parameters
    ----------------
    _bluestein_separable : bool, default False
        PRIVATE (v5.33.2, audit ``AUDIT_TRACED_MEMORY_2026_08_09`` row 6).
        Evaluate the Bluestein step as two 1-D chirp-Z passes instead of one
        2-D convolution: the same sum, ``(N_in x L)`` working arrays instead
        of ``L^2``, MEASURED 61-70 % lower transform peak and 2.4-6.7x faster,
        at a cost of round-off-class difference (rel L2 <= 9.1e-16, power
        ratio 1.000000000000) because the association order changes.  NOT
        byte-identical, hence private and default-off here; the exact-readout
        consumer
        (:func:`~lumenairy.propagators.carrier.carrier_referenced_exact_focus_readout`)
        turns it on through its own default-ON module flag.  Ignored on
        non-NumPy backends.  Not part of the public contract.

    See also
    --------
    angular_spectrum_propagate : exact ASM with the natural FFT grid.
    fresnel_propagate_mft : paraxial Fresnel with arbitrary output grid.
    fraunhofer_propagate_mft : far-field with arbitrary output grid.
    """
    # v4.15.3 (P0-NEW-F2-1): defensive guard via the shared
    # ``_check_2d_scalar_field`` helper -- siblings missed by the
    # v4.15.2 closure now share the same first-line guard.
    from .._validation import _check_2d_scalar_field
    _check_2d_scalar_field(E_in, 'angular_spectrum_propagate_mft',
                           input_kind='field')

    _validate_propagator_inputs(E_in, z, wavelength, dx_in, dy_in,
                                fn_name='angular_spectrum_propagate_mft')
    # v5.30 (audit P11): validate the caller-specified OUTPUT grid too --
    # ``_validate_propagator_inputs`` only covers the input side.
    _validate_mft_output_grid(dx_out, dy_out, N_out,
                              fn_name='angular_spectrum_propagate_mft')
    from ..backend import is_jax_array

    is_jax = is_jax_array(E_in)
    if is_jax:
        import jax.numpy as _jnp
        xp = _jnp
        fft2 = _jnp.fft.fft2
        ifft2 = _jnp.fft.ifft2
    elif CUPY_AVAILABLE and (use_gpu or _is_cupy_array(E_in)):
        if not _ensure_cupy_loaded():
            raise RuntimeError("CuPy requested but failed to load.")
        xp = _state.cp
        fft2 = _state.cp.fft.fft2
        ifft2 = _state.cp.fft.ifft2
        if not _is_cupy_array(E_in):
            E_in = _state.cp.asarray(E_in)
    else:
        xp = np
        fft2 = _fft2
        ifft2 = _ifft2
        if _is_cupy_array(E_in):
            E_in = E_in.get()

    if dy_in is None:
        dy_in = dx_in
    if dy_out is None:
        dy_out = dx_out

    Ny_in, Nx_in = E_in.shape
    Ny_out = Nx_out = int(N_out)

    if xp.iscomplexobj(E_in):
        target_cdtype = E_in.dtype
    else:
        target_cdtype = np.dtype(_state.DEFAULT_COMPLEX_DTYPE)

    xc, yc = float(centre_out[0]), float(centre_out[1])

    # v5.30 (audit P11): the Bluestein step below inverse-transforms the
    # INPUT SPECTRUM (Nx_in bins at df = 1/(Nx_in*dx_in)), so the field it
    # reconstructs is periodic in x with period 1/df = Nx_in*dx_in (and
    # likewise in y).  Asking for a window wider than that returns
    # periodic replicas, silently -- warn with the numbers.
    _warn_mft_output_window(
        *_asm_mft_spatial_period(Nx_in, dx_in, Ny_in, dy_in),
        dx_out, dy_out, Ny_out,
        fn_name='angular_spectrum_propagate_mft',
        period_expr='N_in*d_in (the input cell, since the Bluestein step '
                    'inverts the input spectrum)',
        centre_x=xc, centre_y=yc)

    A_propagated = _asm_mft_spectrum(E_in, z, wavelength, dx_in, dy_in,
                                     bandlimit, target_cdtype, xp, fft2,
                                     is_jax)
    return _asm_mft_zoom(A_propagated, Ny_in, Nx_in, dx_in, dy_in, dx_out,
                         dy_out, Ny_out, Nx_out, xc, yc, xp, fft2, ifft2,
                         target_cdtype, _bluestein_separable, method)


def _asm_mft_spectrum(E_in, z, wavelength, dx_in, dy_in, bandlimit,
                      target_cdtype, xp, fft2, is_jax):
    """Steps 1-2 of :func:`angular_spectrum_propagate_mft`: the propagated
    angular spectrum ``fftshift(fft2(ifftshift(E_in))) * H``.

    Split out (perf/traced-pipeline) so a caller reading SEVERAL output windows
    off ONE input plane -- the staged pipeline's per-frame readout -- pays for
    the forward transform once.  Pure code motion: the public function calls
    this and :func:`_asm_mft_zoom` in sequence, so its arithmetic is unchanged
    operation for operation.  The output grid does not enter here at all.
    """
    Ny_in, Nx_in = E_in.shape
    k = 2.0 * np.pi / wavelength
    # ----- 1) Build ASM transfer function H(fx, fy) on the input freq grid --
    # Same construction as angular_spectrum_propagate (centred convention,
    # exact `kz = sqrt(k^2 - kx^2 - ky^2)`, optional Matsushima band-limit).
    #
    # H depends only on the input geometry (Ny_in, Nx_in, dy_in, dx_in,
    # wavelength, z, bandlimit, dtype) -- the user-specified output grid
    # (dx_out, N_out, centre_out) only enters in the Bluestein step
    # below.  Cache H on the input-geometry signature so repeat calls
    # at the same input plane onto different output grids share one
    # H build.  ``'ASM_MFT'`` tag keeps these entries disjoint from
    # plain ASM.  Both backends use ``fx < fx_max``, the open interval of
    # the Matsushima-Shimobaba paper.
    #
    # H is FIELD-INDEPENDENT (input geometry, wavelength and z only), so it
    # is built on the HOST in float64 and cached, then moved onto the
    # active backend (audit S2-3).  Building it under the JAX tracer
    # instead silently evaluates the kernel argument ``kz * z`` (up to
    # ~1e6 rad) in float32 whenever ``jax_enable_x64`` is off (the JAX
    # default) -- ``jnp.arange(dtype=float64)`` truncates to float32 there
    # -- losing ~26 dB of phase accuracy against the NumPy contract.
    # Host-building keeps the field gradient intact (H does not depend on
    # the field); only concrete-float geometry gradients are foregone.
    #
    # The cutoff below is the z -> infinity ASYMPTOTE
    # ``L / (2*lambda*|z|)`` of the paper's exact local-frequency limit,
    # not that limit -- strictly larger, so it never over-filters (audit
    # P12).  See ``fft_infra._get_or_make_bandlimit``.
    h_key = (int(Ny_in), int(Nx_in), float(dy_in), float(dx_in),
             float(wavelength), float(z),
             bool(bandlimit),
             np.dtype(target_cdtype).str, 'ASM_MFT')
    H_np = _h_cache_lookup(h_key)
    if H_np is None:
        # audit P1 (2026-07-25): INTEGER DC anchor ``N // 2``.  H multiplies
        # ``fftshift(fft2(ifftshift(E_in)))`` below, and fftshift anchors DC
        # at the integer centred index for every N, so the centred bin
        # labels must use ``N // 2``.  Bit-identical for even N; for ODD N
        # the float ``N / 2`` mislabelled every bin by -df/2 and the kernel
        # was evaluated at ``f_true - df/2`` -- a lateral walk of
        # ``-lambda*z/(2*N*dx)`` (measured -3.89 px, rel err 1.5e-1 vs the
        # Gaussian-ABCD oracle at N=257).  ``n_centre_in_*`` in the
        # Bluestein call below carries the SAME anchor (it is the
        # frequency-bin centre, not a spatial one).
        fx = (np.arange(Nx_in, dtype=np.float64) - Nx_in // 2) / (Nx_in * dx_in)
        fy = (np.arange(Ny_in, dtype=np.float64) - Ny_in // 2) / (Ny_in * dy_in)
        kx_sq = (2.0 * np.pi * fx) ** 2
        ky_sq = (2.0 * np.pi * fy) ** 2
        kz_sq = k * k - kx_sq[None, :] - ky_sq[:, None]
        prop_mask = kz_sq > 0
        kz = np.where(prop_mask,
                      np.sqrt(np.where(prop_mask, kz_sq, 0.0)), 0.0)
        # S2-10: shared kernel.  complex128 is byte-identical to the former
        # ``np.where(prop, np.exp(1j*kz*z), 0).astype(...)``; complex64 now
        # folds the phase mod 2*pi in float64 before the float32 cast
        # (S2-3 mitigation), matching every other ASM H builder.
        H_np = _asm_H_from_kz(kz, prop_mask, z, target_cdtype, np)
        if bandlimit and z != 0:
            Lx_phys = Nx_in * dx_in
            Ly_phys = Ny_in * dy_in
            fx_max = Lx_phys / (2.0 * wavelength * abs(z))
            fy_max = Ly_phys / (2.0 * wavelength * abs(z))
            bl_mask = ((np.abs(fx)[None, :] < fx_max)
                       & (np.abs(fy)[:, None] < fy_max))
            H_np = np.where(bl_mask, H_np, 0.0).astype(target_cdtype)
        _h_cache_store(h_key, H_np)
    H = H_np if xp is np else xp.asarray(H_np)

    # ----- 2) FFT input to angular spectrum (centred convention) ------------
    # Match the existing angular_spectrum_propagate's fftshift/ifftshift
    # idiom so the centred-frequency grid lines up.
    if is_jax:
        E_fft = xp.fft.fftshift(xp.fft.fft2(xp.fft.ifftshift(E_in)))
    else:
        E_fft = xp.fft.fftshift(fft2(xp.fft.ifftshift(E_in)))
    A_propagated = E_fft * H
    return A_propagated


def _asm_mft_zoom(A_propagated, Ny_in, Nx_in, dx_in, dy_in, dx_out, dy_out,
                  Ny_out, Nx_out, xc, yc, xp, fft2, ifft2, target_cdtype,
                  _bluestein_separable, method):
    """Step 3 of :func:`angular_spectrum_propagate_mft`: the Bluestein
    inverse transform of a propagated spectrum onto ONE output window.

    Pure code motion (see :func:`_asm_mft_spectrum`).  ``A_propagated`` is
    only read, never modified, so one spectrum serves any number of windows.
    """
    from ._bluestein import _bluestein_centred_2d
    # ----- 3) Inverse FT onto user-specified output grid via Bluestein ------
    # The inverse FT of the propagated angular spectrum is
    #   E_out(x_out, y_out) = integral A(fx, fy) * exp(+2*pi*j*(fx*x_out + fy*y_out)) dfx dfy
    # Discretised on the centred input frequency grid:
    #   fx[nx] = (nx - Nx_in//2) / (Nx_in * dx_in)  (with dfx = 1/(Nx_in * dx_in))
    #   x_out[kx] = (kx - Nx_out/2) * dx_out + xc
    # The product fx[nx] * x_out[kx] expands to a centred Bluestein form
    # with alpha = dfx * dx_out = dx_out / (Nx_in * dx_in) and sign = +1.
    # The 1/(Nx_in*Ny_in) prefactor matches numpy/scipy's IFFT normalisation
    # so that round-tripping through ASM-MFT recovers the input on the
    # natural grid.
    #
    # audit P1 (2026-07-25), odd N: the ``ifftshift`` in step 2 makes the
    # spectrum's implicit spatial origin the INTEGER pixel ``N_in // 2``,
    # while this family's documented input/output coordinate convention is
    # ``x = (n - N/2)*dx`` (the convention ``fresnel_propagate_mft`` and
    # ``fraunhofer_propagate_mft`` evaluate directly, with no shifts).  For
    # odd N_in the two origins differ by half an input pixel, so the
    # reconstruction coordinate is ``x_out + off_in`` with
    # ``off_in = (N_in/2 - N_in//2)*d_in``.  Folding that offset into the
    # output centre is exact and keeps the declared grid: ASM-MFT
    # reproduces angular_spectrum_propagate on the same grid to 4.4e-14 at
    # N=257.  ``off_in`` is exactly 0.0 for even N_in, so those calls are
    # bit-identical either way.
    alpha_x = dx_out / (Nx_in * dx_in)
    alpha_y = dy_out / (Ny_in * dy_in)
    off_in_x = (Nx_in / 2.0 - Nx_in // 2) * dx_in
    off_in_y = (Ny_in / 2.0 - Ny_in // 2) * dy_in
    kc_x = Nx_out / 2.0 - (xc + off_in_x) / dx_out
    kc_y = Ny_out / 2.0 - (yc + off_in_y) / dy_out

    F = _bluestein_centred_2d(
        A_propagated, alpha_x, alpha_y, Ny_out, Nx_out,
        # Frequency-bin centre: must match the ``fx`` / ``fy`` anchor above.
        n_centre_in_x=float(Nx_in // 2),
        n_centre_in_y=float(Ny_in // 2),
        k_centre_out_x=kc_x,
        k_centre_out_y=kc_y,
        sign=+1, xp=xp, fft2=fft2, ifft2=ifft2,
        target_cdtype=target_cdtype,
        separable=bool(_bluestein_separable),
        method=method,
    )

    norm = target_cdtype.type(1.0 / (Nx_in * Ny_in))
    E_out = F * norm
    if E_out.dtype != target_cdtype:
        E_out = E_out.astype(target_cdtype)
    return E_out


def _resample_field_chirpz(E_in, dx_in, dx_out, Ny_out, Nx_out, *,
                           mft_method=None, dy_in=None, dy_out=None,
                           spectrum=None, zero_outside=False):
    """Band-limited (chirp-Z) pitch change -- the ``method='chirpz'`` leg
    of :func:`resample_field` (audit K6).

    Transform the input to its centred spectrum and inverse-transform that
    spectrum onto the requested output grid with
    :func:`~lumenairy.propagators._bluestein._bluestein_centred_2d`, which
    evaluates

        E_out[k] = (1/N_in) sum_n A[n] exp(+2 pi i f[n] x_out[k])

    for an arbitrary output pitch in one chirp-Z pass.  That sum IS the
    trigonometric (Dirichlet-kernel) interpolant of the samples, so every
    frequency the input grid represents is passed with gain exactly 1 --
    the whole point, against the spline leg's sloped MTF.

    The ``ifftshift`` puts the spectrum's implicit spatial origin at the
    INTEGER pixel ``N_in // 2`` while this family's declared coordinate
    convention is ``x = (n - N/2) * d``.  For odd ``N_in`` the two differ
    by half an input pixel, so the reconstruction coordinate is
    ``x_out + off_in``; folding that offset into the output centre is
    exact and keeps the declared grid.  ``off_in`` is exactly 0 for even
    ``N_in``.

    Returns the field in ``complex128``, matching the spline leg (whose
    ``map_coordinates`` works in float64 and promotes).

    ``mft_method`` names the route through that primitive's own transform
    (WP-C4 round 2, V-C4-D2): ``None`` stamps nothing, ``'bluestein'``
    reproduces the pre-shape-rule dispatch for ONE call.

    PER-AXIS PITCHES.  ``dy_in`` / ``dy_out`` (``None``: ``dx_in`` /
    ``dx_out``) give the y axis its own input and output pitch; the transform
    is separable, so each axis takes its own chirp-Z ratio, and an axis whose
    two pitches are equal is the inverse DFT of its forward one (its own
    samples, to round-off).  ``spectrum``: the caller's centred spectrum
    ``fftshift(fft2(ifftshift(E_in)))`` in complex128, when it has taken it
    already (one forward transform for both).  ``zero_outside``: output
    samples beyond the input window (``|x| > N_in d_in / 2`` per axis) are
    set to zero instead of the interpolant's periodic continuation -- for a
    field that is dark outside its grid.  The defaults reproduce the
    historical single-pitch call bit for bit.
    """
    from ._bluestein import _bluestein_centred_2d, _mft_route_kwargs

    cdt = np.dtype(np.complex128)
    if spectrum is None:
        E = np.asarray(E_in).astype(np.complex128, copy=False)
        Ny_in, Nx_in = E.shape
        A = np.fft.fftshift(_fft2(np.fft.ifftshift(E)))
        del E
    else:
        A = np.asarray(spectrum)
        Ny_in, Nx_in = A.shape
    dyi = float(dx_in) if dy_in is None else float(dy_in)
    dyo = float(dx_out) if dy_out is None else float(dy_out)

    alpha_x = float(dx_out) / (Nx_in * float(dx_in))
    alpha_y = dyo / (Ny_in * dyi)
    off_in_x = (Nx_in / 2.0 - Nx_in // 2) * float(dx_in)
    off_in_y = (Ny_in / 2.0 - Ny_in // 2) * dyi

    F = _bluestein_centred_2d(
        A, alpha_x, alpha_y, int(Ny_out), int(Nx_out),
        # Frequency-bin centre: the ``fftshift`` above anchors DC at the
        # integer centred index for every N.
        n_centre_in_x=float(Nx_in // 2),
        n_centre_in_y=float(Ny_in // 2),
        k_centre_out_x=Nx_out / 2.0 - off_in_x / float(dx_out),
        k_centre_out_y=Ny_out / 2.0 - off_in_y / dyo,
        sign=+1, xp=np, fft2=_fft2, ifft2=_ifft2,
        target_cdtype=cdt,
        **_mft_route_kwargs(mft_method),
    )
    out = (F * cdt.type(1.0 / (Nx_in * Ny_in))).astype(cdt, copy=False)
    if zero_outside:
        xo = (np.arange(int(Nx_out), dtype=np.float64) - Nx_out / 2.0) \
            * float(dx_out)
        yo = (np.arange(int(Ny_out), dtype=np.float64) - Ny_out / 2.0) * dyo
        out[:, np.abs(xo) > 0.5 * Nx_in * float(dx_in)] = 0.0
        out[np.abs(yo) > 0.5 * Ny_in * dyi, :] = 0.0
    return out


def resample_field(
    E_in: np.ndarray,
    dx_in: float,
    dx_out: float,
    N_out: Optional[int] = None,
    order: int = 3,
    *,
    method: str = 'spline',
    mft_method: Optional[str] = None,
    reference: Optional[Any] = None,
    wavelength: Optional[float] = None,
    on_resample: Optional[str] = None,
) -> Tuple[np.ndarray, float]:
    """
    Resample a complex optical field from one grid spacing to another.

    This is the bridge function for switching between propagation methods
    that use different grid spacings (e.g. Fresnel output -> ASM input,
    or vice versa).  ``method='spline'`` (the default) interpolates
    amplitude and phase with scipy's map_coordinates; ``method='chirpz'``
    is the band-limited alternative.

    Parameters
    ----------
    E_in : ndarray (complex, Ny x Nx)
        Input field on a grid with spacing ``dx_in``.
    dx_in : float
        Input grid spacing [m].
    dx_out : float
        Desired output grid spacing [m].
    N_out : int or None
        Output grid size.  If ``None``, chosen so the output covers the
        same physical extent as the input: ``N_out = round(N_in * dx_in / dx_out)``.
        S11-6a: must resolve to ``>= 1`` -- a ``dx_out`` so coarse that
        the default rounds to 0 raises ``ValueError`` instead of silently
        returning a ``(0, 0)`` array.
    order : int, default 3
        Interpolation order (0=nearest, 1=linear, 3=cubic, 5=quintic).
        S11-6a: validated to an integer in ``[0, 5]`` -- out-of-range
        values used to surface as a scipy-internal
        ``RuntimeError: spline order not supported`` naming neither this
        function nor the argument.  Ignored by ``method='chirpz'``, which
        has no order to choose.
    method : {'spline', 'chirpz'}, keyword-only, default 'spline'
        Which resampler.  The default is the historical cubic-spline
        ``map_coordinates`` path and is BIT-IDENTICAL to it (this keyword
        selects, it does not modify).

        ``'chirpz'`` evaluates the band-limited (trigonometric)
        interpolant of the samples directly on the output grid with one
        chirp-Z pass (audit K6; see :func:`_resample_field_chirpz`).  Its
        MTF is exactly 1 at every frequency the input grid represents,
        against the spline leg's roll-off tabulated below -- measured on
        the same Gaussian-times-carrier fixture (power ratio after
        resampling; 2026-09-13):

        ================  ============  ==========  ==========
        carrier (cyc/px)  px per cycle  'spline'    'chirpz'
        ================  ============  ==========  ==========
        0.00              inf           0.999998    1.000000
        0.10              10            0.999549    1.000000
        0.20              5             0.990621    1.000000
        0.30              3.3           0.931504    1.000000
        0.40              2.5           0.718458    1.000000
        ================  ============  ==========  ==========

        The chirp-Z column reads exactly 1 because that fixture's output
        window is exactly ONE reconstruction period.  Unit gain is a
        property of the interpolant, but the power ratio you measure is
        also a property of the window: ``N_out*dx_out == N_in*dx_in``
        returns the input's power to the last digit, a shorter window
        drops the sliver it does not cover and a longer one reaches into
        the first replica.  The extent-preserving default
        ``N_out = round(N_in*dx_in/dx_out)`` lands on the period exactly
        only when ``N_in*dx_in/dx_out = N_in/scale`` comes out whole --
        x0.5 and x1 at any ``N_in``; x2 needs an EVEN ``N_in`` and x4 an
        ``N_in`` divisible by 4; x1.5 needs an ``N_in`` divisible by 3,
        x1.25 by 5, x1.7 by 17.  The condition is on ``N_in``, not on the
        scale factor alone: at ``N_in = 65`` the x2 default rounds to
        ``N_out = 32``, a 64-``dx_in`` window against a 65-``dx_in``
        period, and the ratio reads 0.999995 on a contained envelope
        against 0.995181 on a rim-filling one (2026-09-13), where the same
        x2 default at ``N_in = 64`` or 128 lands on the period exactly.
        Where it rounds, the window is off by up to half an output pixel
        and the ratio moves by whatever field sits in that sliver:
        measured at ``N_in = 128``, carrier
        0.30 cyc/px (2026-09-13), **0.993922** (x1.25), 0.998015 (x1.5),
        0.998489 (x1.7) and 1.004048 (x3) for a rim-filling Gaussian
        envelope (``w0 = 0.45*N*dx``, 4.4 % of its power outside
        ``0.49*N*dx``), against 0.999993 -- 1.000000 for a contained one
        (``w0 = 0.18*N*dx``).  Pass an explicit ``N_out`` satisfying
        ``N_out*dx_out == N_in*dx_in`` when the exact reading matters.

        Two properties to know before switching a call site:

        * The chirp-Z reconstruction is PERIODIC with period
          ``N_in * dx_in``, so an output window wider than the input
          extent returns periodic replicas rather than zeros.  The spline
          leg treats the field as zero outside (see the comment at the
          spline leg for what that means just past the last sample).  A window
          that leaves the faithful zone warns, with the numbers.
        * Neither leg anti-aliases on DOWN-sampling (``dx_out >
          dx_in``): content above the new Nyquist folds back.  The
          spline leg attenuates it on the way in, the chirp-Z leg does
          not, so a down-sample of a field with real near-Nyquist
          content folds MORE power with ``'chirpz'``.  Low-pass first if
          that matters.

    reference : callable or carrier, keyword-only, default ``None``
        ``method='spline'`` only.  The phase the field is written against, so
        that the spline interpolates the slow residual and the phase is put
        back exactly at the output samples (lumenairy._math.field_resample).
        A callable ``(x, y) -> phase in radians`` at ABSOLUTE coordinates
        (the centred input axes ``(i - N/2) dx_in``), or a carrier object
        (``CarrierSpec``, ``TiltedCarrier``, or a float sphere radius R in
        metres, which needs ``wavelength=``).  ``None`` (default): the field
        itself is interpolated, as before.  Recorded with the resampler's
        guard.
    wavelength : float, keyword-only, default ``None``
        Wavelength [m] for a carrier ``reference=``; unused otherwise.
    on_resample : {None, 'error', 'warn', 'ignore'}, keyword-only
        ``method='spline'`` only.  What to do when the resampler predicts,
        from the spectrum of what it interpolates and its targets, a change
        of power (a loss or a gain) larger than its bar
        (``lumenairy._math.field_resample.DEFICIT_BAR``; the relative L2
        error is recorded with it): ``'error'``
        (the module default, ``None``) refuses, ``'warn'`` warns, ``'ignore'``
        records only.  Always recorded when a numerics record is active.
    mft_method : {None, 'auto', 'bluestein', 'separable', 'direct'}, \
keyword-only, default ``None``
        Which route through the chirp-Z leg's own transform, forwarded to
        :func:`~lumenairy.propagators._bluestein._bluestein_centred_2d` as its
        ``method=``.  ``method=`` above names the RESAMPLER and is therefore
        not available for this; ``mft_method`` is the one-call way back to the
        dispatch this leg had before the MFT shape rule, which is
        ``mft_method='bluestein'`` here (this leg does not pass ``separable``,
        so the previous route was the 2-D chirp-Z arm).  ``None`` (the
        default) names nothing and leaves the primitive's own default in
        force.  A ``ValueError`` on ``method='spline'``, which reaches no
        transform (the same refusal ``compute_psf``, ``propagate`` and
        ``propagate_carrier_referenced`` carry; VERIFY-WP-C4 round 2 found
        the spline leg accepting and dropping it).
        See the MFT shape-rule section of ``Migration-Guide.md``.

    Returns
    -------
    E_out : ndarray (complex, N_out x N_out)
        Resampled field on the new grid.  ``complex128`` on both legs.
    dx_out : float
        The output grid spacing (same as the input parameter, returned
        for convenience so callers can chain: ``E, dx = resample_field(...)``).

    Raises
    ------
    ValueError
        If ``method`` is not ``'spline'`` or ``'chirpz'``.

    Warns
    -----
    UserWarning
        ``method='chirpz'`` only, when ``N_out * dx_out`` exceeds the
        reconstruction period ``N_in * dx_in`` on either axis.

    Notes
    -----
    - The real and imaginary parts are interpolated SEPARATELY with
      ``scipy.ndimage.map_coordinates``, so a near-Nyquist complex
      carrier is attenuated.  K6 (audit 2026-09-11) measured the true
      MTF on a Gaussian envelope times a pure carrier (power ratio after
      resampling, scale 0.5 / 1.5 -- the two agree to 6 digits):

      ================  =============  ==========  ==========
      carrier (cyc/px)  px per cycle   P_out/P_in  (scale 1.5)
      ================  =============  ==========  ==========
      0.00              inf            0.999998    0.999997
      0.05              20             0.999972    0.999970
      0.10              10             0.999549    0.999547
      0.20              5              0.990621    0.990619
      0.30              3.3            0.931504    0.931502
      0.40              2.5            0.718458    0.718456
      ================  =============  ==========  ==========

      Features sampled at 4 pixels (0.25 cycles/pixel) sit between the
      0.20 and 0.30 rows, so the loss there is between 0.9 % and 6.8 %.
      ``dx_out == dx_in`` is the exact identity (rel L2 2.5e-16), so all
      of it is resampling MTF.

      This bites hardest on the single-FFT Fresnel output, whose
      residual output-plane chirp sits at EXACTLY Nyquist at the grid
      edge by construction (``dx_out = lambda z/(N dx)`` makes the local
      frequency at ``r = N dx_out/2`` equal ``1/(2 dx_out)``), so any
      field with amplitude out at the rim is attenuated.  For a pitch
      change of a sampled band-limited field pass ``method='chirpz'``,
      which has no such roll-off.
    - For downsampling (dx_out > dx_in) there is NO anti-alias low-pass
      here, so high frequencies fold back in.  Filter first if that
      matters.
    - The field is assumed to be on a centered grid: x = (arange(N) - N/2) * dx.
    """
    # v4.15.5 (P1-NEW-2WAY-1): defensive guard via the shared
    # ``_check_2d_scalar_field`` helper.  Pre-v4.15.5 an MCF / 3-D
    # ensemble input failed at ``E_in.shape`` unpacking
    # (``ValueError: too many values to unpack`` for 3-D) or
    # attribute access (MCF) -- routes both to the canonical v4.16
    # message via the V6 walker.  ``resample_field`` was missed by
    # the v4.15.4 walker (name doesn't start with ``apply_`` or
    # contain ``_propagate``); the V6 first-positional-name filter
    # catches it via ``E_in``.  Input kind: 'field'.
    from lumenairy._validation import _check_2d_scalar_field
    _check_2d_scalar_field(E_in, 'resample_field', input_kind='field')

    # Validate the resampler selector before anything expensive, so a typo
    # cannot fall through to the default leg and silently pay its MTF.
    if method not in ('spline', 'chirpz'):
        raise ValueError(
            f"resample_field: method must be 'spline' (default: the cubic "
            f"map_coordinates interpolation, which attenuates near-Nyquist "
            f"content -- see the measured MTF in this function's Notes) or "
            f"'chirpz' (the band-limited chirp-Z interpolant, unit gain at "
            f"every representable frequency, periodic with period "
            f"N_in*dx_in); got {method!r}.")

    # WP-C4 round 2 (V-C4-D2), completed VERIFY-WP-C4 round 2 (V-R2-3): the
    # same refusal ``compute_psf``, ``propagate`` and
    # ``propagate_carrier_referenced`` carry.  The spline leg reaches no
    # matrix Fourier transform, so accepting the keyword there would silently
    # drop a caller asking for the pre-shape-rule bytes.
    if method != 'spline' and (reference is not None
                               or on_resample is not None):
        raise ValueError(
            f"resample_field: reference= / on_resample= belong to the spline "
            f"leg (method='spline'); the chirp-Z leg is the band-limited "
            f"interpolant and has neither (got method={method!r}).")
    if mft_method is not None and method != 'chirpz':
        raise ValueError(
            f"resample_field: mft_method= is only meaningful with "
            f"method='chirpz' (got method={method!r}).  It names the route "
            f"through the matrix Fourier transform ('auto' / 'bluestein' / "
            f"'separable' / 'direct'); the spline resampler interpolates with "
            f"map_coordinates and reaches no such transform.")

    # S11-6a (AUDIT_SIBLING_PATTERN_SWEEP_2026_07_25 §1, "harness knobs
    # must ERROR on unrecognised values"): ``order`` is passed straight
    # to ``map_coordinates``, which accepts 0..5 -- but the docstring
    # advertises 1 / 3 / 5, and an out-of-range value used to surface as
    # a scipy-internal ``RuntimeError: spline order not supported``
    # naming neither this function nor the argument.
    if int(order) != order or not (0 <= int(order) <= 5):
        raise ValueError(
            f"resample_field: order must be an integer in [0, 5] "
            f"(0=nearest, 1=linear, 3=cubic, 5=quintic); got {order!r}.")
    if not np.isfinite(dx_in) or dx_in <= 0:
        raise ValueError(
            f"resample_field: dx_in must be positive and finite; "
            f"got {dx_in!r}.")
    if not np.isfinite(dx_out) or dx_out <= 0:
        raise ValueError(
            f"resample_field: dx_out must be positive and finite; "
            f"got {dx_out!r}.")

    Ny_in, Nx_in = E_in.shape
    if N_out is None:
        Nx_out = int(round(Nx_in * dx_in / dx_out))
        Ny_out = int(round(Ny_in * dx_in / dx_out))
        # S11-6a: the extent-preserving default silently rounds to 0 once
        # ``dx_out`` exceeds the whole input extent (``dx_out >
        # 2 * N_in * dx_in``), and the function then returned a (0, 0)
        # array -- a shape-valid, physics-free result that only failed
        # much later downstream.  Measured: ``N_in = 64``,
        # ``dx_in = 1e-6``, ``dx_out = 1e-3`` -> ``round(0.064) = 0`` ->
        # ``E_out.shape == (0, 0)``.
        if Nx_out < 1 or Ny_out < 1:
            raise ValueError(
                f"resample_field: the extent-preserving default "
                f"N_out = round(N_in * dx_in / dx_out) rounded to "
                f"({Ny_out}, {Nx_out}) -- dx_out={dx_out!r} is too coarse "
                f"to place even one sample across the input extent "
                f"({Ny_in}x{Nx_in} @ dx_in={dx_in!r}, i.e. "
                f"{Nx_in * dx_in!r} m).  Pass an explicit N_out >= 1 if "
                f"you really want a coarser-than-the-field grid.")
    else:
        Nx_out = Ny_out = int(N_out)
        if Nx_out < 1:
            raise ValueError(
                f"resample_field: N_out must be >= 1; got {N_out!r}.")

    if method == 'chirpz':
        # The chirp-Z reconstruction inverts the input SPECTRUM, so it is
        # periodic with period N_in*d_in on each axis; a wider window
        # returns replicas of the field rather than the zeros the spline
        # leg's ``mode='constant'`` pads with.  Same diagnostic the
        # MFT propagators carry, with this leg's period.
        _warn_mft_output_window(
            float(Nx_in) * float(dx_in), float(Ny_in) * float(dx_in),
            dx_out, dx_out, Nx_out,
            fn_name='resample_field',
            period_expr='N_in*dx_in (the input extent, since the chirp-Z '
                        'step inverts the input spectrum)',
            N_out_y=Ny_out)
        return _resample_field_chirpz(E_in, dx_in, dx_out,
                                      Ny_out, Nx_out,
                                      mft_method=mft_method), dx_out

    # Output coordinates in input-pixel units.
    # Input grid:  x_in[i]  = (i - Nx_in/2)  * dx_in
    # Output grid: x_out[j] = (j - Nx_out/2) * dx_out
    # Map: i = x_out / dx_in + Nx_in/2 = (j - Nx_out/2) * dx_out/dx_in + Nx_in/2
    scale = dx_out / dx_in
    jx = np.arange(Nx_out)
    jy = np.arange(Ny_out)
    ix = (jx - Nx_out / 2) * scale + Nx_in / 2
    iy = (jy - Ny_out / 2) * scale + Ny_in / 2

    # Stage 2: the library's ONE complex-field resampler
    # (lumenairy._math.field_resample) at the requested ``order``, sampled in
    # row bands (no full-grid coordinate stack), its predicted error judged
    # and recorded (guard resample:residual_step).  Beyond the input extent:
    # orders 0 / 1 are scipy's 'constant' mode, bit for bit as before; at
    # order >= 2 the value is the spline of the zero-EXTENDED field, which is
    # NOT zero just outside the last sample -- its tail falls from the edge
    # sample towards zero over a few samples (factor 0.27 per sample cubic,
    # 0.43 quintic).
    from .._math.field_resample import (
        prepare_field_spline,
        reference_from_carrier,
        sample_field_spline_grid,
    )
    ref = reference
    if ref is not None and not callable(ref):
        if wavelength is None:
            raise ValueError(
                "resample_field: a carrier reference= needs wavelength= (the "
                "carrier is an optical path; its phase is k0 times it).")
        ref = reference_from_carrier(ref, wavelength)
    E_arr = np.asarray(E_in)
    E_out = sample_field_spline_grid(
        prepare_field_spline(E_arr, dx=dx_in, dy=dx_in,
                             x0=-(Nx_in / 2) * dx_in, y0=-(Ny_in / 2) * dx_in,
                             reference=ref, order=int(order),
                             on_undersampled=on_resample,
                             where='resample_field'),
        iy, ix)
    # the input's complex precision, as the former map_coordinates leg kept
    # it (complex64 in, complex64 out)
    if np.iscomplexobj(E_arr) and E_out.dtype != E_arr.dtype:
        E_out = E_out.astype(E_arr.dtype)

    return E_out, dx_out


def fresnel_propagate_mft(
    E_in: np.ndarray,
    z: float,
    wavelength: float,
    dx_in: float,
    dx_out: float,
    N_out: int,
    *,
    dy_in: Optional[float] = None,
    dy_out: Optional[float] = None,
    centre_out: Tuple[float, float] = (0.0, 0.0),
    use_gpu: bool = False,
    method: str = 'auto',
) -> np.ndarray:
    """Fresnel propagation onto an arbitrary user-specified output grid.

    Unlike :func:`fresnel_propagate`, which forces ``dx_out = lambda*z/(N*dx_in)``
    and ``N_out = N_in``, this routine evaluates the Fresnel diffraction
    integral at exactly the output grid you ask for.  It is the standard
    tool for **focal-plane zoom** -- sampling a tightly-focused region of
    the output plane at sub-FFT-pitch resolution without padding the input
    grid by the corresponding factor.

    The math is the same as :func:`fresnel_propagate` (single-FFT paraxial
    Fresnel: input quadratic phase + Fourier transform + output quadratic
    phase + ``exp(i*k*z) / (i*lambda*z)`` carrier prefactor).  Only the
    Fourier-transform step is replaced with a Bluestein chirp-Z transform
    that samples directly onto the chosen output grid.

    Parameters
    ----------
    E_in : ndarray (complex, Ny x Nx)
        Input field on a centred grid (pixel ``[Ny//2, Nx//2]`` at
        coordinate ``(0, 0)``, matching the convention of
        :func:`fresnel_propagate`).
    z : float
        Propagation distance [m].
    wavelength : float
        Wavelength [m].
    dx_in : float
        Input grid spacing in x [m].
    dx_out : float
        Desired output grid spacing in x [m].  This is independent of
        ``dx_in`` and ``z`` -- pick whatever sampling you want at the
        output plane.
    N_out : int
        Output grid size (square output: ``N_out`` by ``N_out``).
    dy_in, dy_out : float, optional
        Input / output grid spacings in y.  Default to ``dx_in`` / ``dx_out``.
    centre_out : (float, float), optional
        Physical ``(x, y)`` centre of the output grid [m].  Defaults to
        ``(0, 0)`` (on-axis).  Use a non-zero value to zoom into an
        off-axis region of the output plane (e.g. the chief image of a
        field point off the optical axis).
    use_gpu : bool, default False
        Route through CuPy if available.  Auto-detected from ``E_in``
        (CuPy / JAX arrays use their native backend regardless of this
        flag).
    method : {'auto', 'bluestein', 'separable', 'direct'}, default 'auto'
        Which route through the transform's own sum to take.

        ``'auto'`` is the shipped default and IT NOW DECIDES FROM THE SHAPES
        (WP-C4).  It takes ``'direct'`` -- the dense
        matrix-Fourier transform
        (:func:`~lumenairy.propagators._bluestein._direct_matrix_2d`): two
        matrix products, ``O(M N^2 + M^2 N)`` multiply-adds, no zero-padding
        and no chirp signal to spend float64 mantissa on -- when BOTH
        output-over-input grid ratios sit at or under
        :data:`~lumenairy.propagators._bluestein._MFT_DIRECT_MAX_RATIO`
        (1/32), and the chirp-Z reduction this propagator has always taken
        everywhere else, byte for byte.  The decision is
        :func:`~lumenairy.propagators._bluestein._auto_selects_direct`, a
        pure function of the four grid sizes and that one constant: no clock,
        no environment, no backend, no array contents, so the same call takes
        the same route on every build and every backend.

        WHAT THAT MOVES, AND THE WAY BACK.  The routes agree to round-off,
        NOT bit for bit -- they are different association orders over the same
        sum -- so a call whose output grid is 32x coarser than its input
        moves in its last bits.  Nothing else does: at ``M > N/32``, which is
        every focal-zoom grid this propagator is written for, ``'auto'`` is
        byte-identical to the previous release, proved archive-to-archive on
        two builds.
        Pass ``method='separable'`` or ``method='bluestein'`` to get the
        previous route back for one call (byte-identical), or set
        ``_MFT_DIRECT_MAX_RATIO = _MFT_DIRECT_NEVER`` to get it back for a
        whole process.  ``_MFT_DIRECT_ALWAYS`` is the other end: every shape
        on the dense route.

        ``'bluestein'`` and ``'separable'`` name the two chirp-Z arms
        explicitly (the 2-D convolution, and the two-pass form that holds
        ``N x L`` instead of ``L^2``; ``'separable'`` falls back to the 2-D
        arm off NumPy).  They were accepted here by pass-through from the
        first release of this keyword and were not documented, so this entry
        used to advertise a NARROWER vocabulary than the code takes -- a
        caller reading it would have thought a working value was refused
        (V-D18, 2026-09-19).  The four values are
        :data:`~lumenairy.propagators._bluestein._SUM_METHODS` plus
        ``'auto'``, the vocabulary is CLOSED, and an unrecognised value
        raises rather than falling through to a default.

        WHY THE BOUNDARY SITS AT 1/32.  For MEMORY the dense route wins
        everywhere and the ordering is build-free: the chirp-Z route pads each
        axis to ``L = next_fast_len(N + M - 1)`` and holds several ``L^2``
        working arrays, while the dense route holds two ``M x N`` kernels, one
        intermediate and the output.  MEASURED peak, ``N = 1024``,
        ``M = 32``: **1.8 MB against 159.6 MB**; at ``M = 512``,
        29.4 MB against 319.0 MB.  For TIME it does not: the crossover is
        PER-BUILD, because scipy's pocketfft drives the separable route's 1-D
        passes through its own worker pool on Linux.  MEASURED 2026-09-20 over
        a 42-shape ladder on both builds, three independent rounds at the
        boundary, worst dense-over-fallback ratio: 1/32 reads 0.477 (Windows
        py3.14) and 0.954 (WSL py3.12) -- never slower on either -- while 1/16
        reads 1.450 on WSL and 1/8 reads 1.427 on Windows.  1/32 is the
        INTERSECTION of the two builds' safe regions, which is why the
        constant is a shape ratio and never a clock.  For ACCURACY the dense
        route is the better one wherever the chirp phase budget
        ``alpha * N_max^2`` is large -- but by a BOUNDED factor and not by
        decades (corrected 2026-09-20, VERIFY-WAVE5-HYGIENE2 round 2 D-1).
        BOTH routes follow ``rel ~ eps * budget``; the dense route reduces its
        phase argument modulo one turn and so carries the smaller constant,
        while the float64 product it reduces has already lost the low bits the
        budget is made of.  MEASURED against a reference whose phase is
        reduced EXACTLY, at ``N = 24 -> M = 12`` and identical on both builds:
        ``1.9e-04`` relative error on the chirp route at a budget of 1e12
        against ``8.6e-05`` on the dense one, a factor of 2.2 (4.4 on the
        centred index convention).  The earlier reading here, ``3.7e-16``
        "exact where the chirp signals are not", was measured against a
        reference that formed its own phase the way the dense route does and
        therefore could not see this.  A smaller BUDGET -- fewer samples, or a
        smaller ``alpha = dx*dx_out/(lambda z)`` -- is the only thing that
        buys accuracy back by decades.

        One thing ``'auto'`` does that ``'direct'`` does not: at a phase
        budget past
        :data:`~lumenairy.propagators._bluestein._PHASE_BUDGET_MAX` it WARNS
        even when it has chosen the dense route, so the default flip cannot
        take a diagnostic away from a caller who was getting one.  A caller
        who NAMES ``'direct'`` stays silent, which is the unchanged decision
        the route shipped with.

        The crossover tables are in
        ``docs/audits/AUDIT_ADVERSARIAL_EXHAUSTIVE_2026_09_11/fixes/WP-C4_MFT_DIRECT_DEFAULT_REPORT.md``
        and the route's own measurements in the ``WAVE5_HYGIENE2_REPORT.md``
        beside it.

    Returns
    -------
    E_out : ndarray (complex, N_out x N_out)
        Output field on the user's centred grid.

    Notes
    -----
    Algorithm: O((N + M) log (N + M)) per axis via Bluestein's chirp-Z
    transform with two zero-padded 2-D FFTs.  ``O(N^2 M^2)`` is the cost of
    the UNFACTORED four-index sum a direct matrix-Fourier transform is
    sometimes quoted at; the transform is separable, so the dense route
    ``method='direct'`` pays ``O(M N^2 + M^2 N)`` instead and is
    the faster of the two below the measured crossover as well as always
    the smaller in memory.  See the ``method`` parameter.

    Sampling: the same Fresnel-number heuristic as :func:`fresnel_propagate`
    applies to ``dx_in`` and ``z`` (no new validity restriction comes
    from the user-specified output grid).  In particular the input must
    Nyquist-resolve the input quadratic phase
    ``exp(i*k/(2z) * (X_in^2 + Y_in^2))`` -- if ``dx_in`` is too coarse
    for the chosen ``z``, the output is aliased regardless of ``dx_out``.

    Raises
    ------
    ValueError
        If ``dx_out`` / ``dy_out`` is non-finite or ``<= 0``, or
        ``N_out < 1`` (v5.30, audit P11).

    Warns
    -----
    UserWarning
        When ``N_out * dx_out`` exceeds ``lambda*|z|/dx_in`` (or the y
        equivalent) -- the spatial period of a Bluestein transform of the
        input FIELD.  Beyond one period the extra samples are periodic
        REPLICAS (v5.30, audit P11).  The natural Fresnel grid
        (``dx_out = lambda*z/(N*dx_in)``, ``N_out = N_in``) sits exactly on
        one period and is silent.

    See also
    --------
    fresnel_propagate : single-FFT Fresnel with the natural FFT output grid.
    fraunhofer_propagate_mft : far-field counterpart.
    angular_spectrum_propagate_mft : exact ASM with arbitrary output grid.
    """
    # v4.15.3 (P0-NEW-F2-1): defensive guard via the shared
    # ``_check_2d_scalar_field`` helper -- siblings missed by the
    # v4.15.2 closure now share the same first-line guard.
    from .._validation import _check_2d_scalar_field
    _check_2d_scalar_field(E_in, 'fresnel_propagate_mft', input_kind='field')

    _validate_propagator_inputs(E_in, z, wavelength, dx_in, dy_in,
                                fn_name='fresnel_propagate_mft')
    # v5.30 (audit P11): validate the caller-specified OUTPUT grid too.
    _validate_mft_output_grid(dx_out, dy_out, N_out,
                              fn_name='fresnel_propagate_mft')
    # 4.9 fix (audit #3.3): forward-only -- see ``fresnel_propagate``.
    if z <= 0:
        raise ValueError(
            f"fresnel_propagate_mft: z must be > 0 (got z={z}).  "
            f"Fresnel-MFT is the focal-plane-zoomed variant of "
            f"fresnel_propagate and inherits its forward-only "
            f"restriction.  Use angular_spectrum_propagate_mft for "
            f"back-propagation with arbitrary output grid.")
    # ----- backend dispatch -------------------------------------------------
    from ..backend import is_jax_array
    from ._bluestein import _bluestein_centred_2d

    is_jax = is_jax_array(E_in)
    if is_jax:
        import jax.numpy as _jnp
        xp = _jnp
        fft2 = _jnp.fft.fft2
        ifft2 = _jnp.fft.ifft2
    elif CUPY_AVAILABLE and (use_gpu or _is_cupy_array(E_in)):
        if not _ensure_cupy_loaded():
            raise RuntimeError("CuPy requested but failed to load.")
        xp = _state.cp
        fft2 = _state.cp.fft.fft2
        ifft2 = _state.cp.fft.ifft2
        if not _is_cupy_array(E_in):
            E_in = _state.cp.asarray(E_in)
    else:
        xp = np
        fft2 = _fft2
        ifft2 = _ifft2
        if _is_cupy_array(E_in):
            E_in = E_in.get()

    if dy_in is None:
        dy_in = dx_in
    if dy_out is None:
        dy_out = dx_out

    Ny_in, Nx_in = E_in.shape
    Ny_out = Nx_out = int(N_out)

    if xp.iscomplexobj(E_in):
        target_cdtype = E_in.dtype
    else:
        target_cdtype = np.dtype(_state.DEFAULT_COMPLEX_DTYPE)

    k = 2.0 * np.pi / wavelength
    xc, yc = float(centre_out[0]), float(centre_out[1])

    # v5.30 (audit P11): the Bluestein step transforms the INPUT FIELD
    # (Nx_in samples at dx_in) with kernel ``exp(-i k u x / z)``, so the
    # output is periodic in x with period ``lambda*|z|/dx_in`` (NOT the
    # input cell -- that is the ASM-MFT case).  A wider window returns
    # periodic replicas; warn with the numbers.  ``dx_out = lambda*z /
    # (N*dx_in)`` with ``N_out = N_in`` (the natural Fresnel grid) sits
    # exactly on one period and stays silent.
    _warn_mft_output_window(
        wavelength * abs(z) / dx_in, wavelength * abs(z) / dy_in,
        dx_out, dy_out, Ny_out,
        fn_name='fresnel_propagate_mft',
        period_expr='lambda*|z|/d_in (the transform is of the input '
                    'field, not its spectrum)',
        centre_x=xc, centre_y=yc)

    # K1 (audit 2026-09-11): the INPUT chirp is the same
    # ``exp(i*k*r1^2/(2z))`` the single-FFT kernel samples, so this
    # routine aliases in exactly the same regime -- the auditor measured
    # the two agreeing to 3e-14 at every z, which is why the MFT sibling
    # is not a valid oracle for the single-FFT one.  Same guard.
    from .fresnel import _warn_fresnel_chirp_sampling
    _warn_fresnel_chirp_sampling(Ny_in, Nx_in, dy_in, dx_in, wavelength, z,
                                 'fresnel_propagate_mft')

    # ----- coordinate grids (numpy for chirp construction) ------------------
    n_x = np.arange(Nx_in, dtype=np.float64)
    n_y = np.arange(Ny_in, dtype=np.float64)
    k_x = np.arange(Nx_out, dtype=np.float64)
    k_y = np.arange(Ny_out, dtype=np.float64)
    x_in = (n_x - Nx_in / 2.0) * dx_in
    y_in = (n_y - Ny_in / 2.0) * dy_in
    x_out = (k_x - Nx_out / 2.0) * dx_out + xc
    y_out = (k_y - Ny_out / 2.0) * dy_out + yc
    X_in_np, Y_in_np = np.meshgrid(x_in, y_in, indexing='xy')
    X_out_np, Y_out_np = np.meshgrid(x_out, y_out, indexing='xy')

    def _to_xp(arr_np_complex):
        a = arr_np_complex.astype(target_cdtype, copy=False)
        if xp is np:
            return a
        return xp.asarray(a)

    # ----- 1) input-plane quadratic phase -----------------------------------
    quad_in = _to_xp(np.exp(1j * k / (2.0 * z) * (X_in_np**2 + Y_in_np**2)))
    E_mod = E_in * quad_in

    # ----- 2) Fresnel Fourier integral via Bluestein on centred grid --------
    # Sum_{ny, nx} E_mod[ny, nx] * exp(-i*k/z * (x_in[nx]*x_out[kx] + y_in[ny]*y_out[ky]))
    # = Sum_{ny, nx} E_mod[ny, nx]
    #              * exp(-2*pi*j*alpha_x*(nx - Nx_in/2)*(kx - kc_x))
    #              * exp(-2*pi*j*alpha_y*(ny - Ny_in/2)*(ky - kc_y))
    # with
    #     alpha = dx_in*dx_out/(lambda*z)   ("natural" Bluestein coefficient)
    #     kc_x  = Nx_out/2 - xc/dx_out      (output centre shifted by centre_out)
    alpha_x = dx_in * dx_out / (wavelength * z)
    alpha_y = dy_in * dy_out / (wavelength * z)
    kc_x = Nx_out / 2.0 - xc / dx_out
    kc_y = Ny_out / 2.0 - yc / dy_out

    F = _bluestein_centred_2d(
        E_mod, alpha_x, alpha_y, Ny_out, Nx_out,
        n_centre_in_x=Nx_in / 2.0,
        n_centre_in_y=Ny_in / 2.0,
        k_centre_out_x=kc_x,
        k_centre_out_y=kc_y,
        sign=-1, xp=xp, fft2=fft2, ifft2=ifft2,
        target_cdtype=target_cdtype,
        method=method,
    )

    # ----- 3) output-plane quadratic phase + carrier prefactor + area -------
    quad_out = _to_xp(np.exp(1j * k / (2.0 * z) * (X_out_np**2 + Y_out_np**2)))
    prefactor = (np.exp(1j * k * z) / (1j * wavelength * z)) * dx_in * dy_in
    prefactor_c = target_cdtype.type(prefactor)

    E_out = prefactor_c * quad_out * F
    if E_out.dtype != target_cdtype:
        E_out = E_out.astype(target_cdtype)
    return E_out


def fraunhofer_propagate_mft(
    E_in: np.ndarray,
    z: float,
    wavelength: float,
    dx_in: float,
    dx_out: float,
    N_out: int,
    *,
    dy_in: Optional[float] = None,
    dy_out: Optional[float] = None,
    centre_out: Tuple[float, float] = (0.0, 0.0),
    use_gpu: bool = False,
    method: str = 'auto',
) -> np.ndarray:
    """Fraunhofer (far-field) propagation onto an arbitrary user-specified
    output grid.

    Identical math to :func:`fraunhofer_propagate` (single Fourier transform
    with output quadratic phase + carrier prefactor) except the FT step
    uses a Bluestein chirp-Z transform that samples directly onto the
    chosen output grid.  This is the standard tool for **coronagraph and
    high-contrast imaging codes** -- you can sample the far-field at
    sub-lambda/D resolution around an off-axis stellar PSF without zero-
    padding the input pupil to enormous sizes.

    Differs from :func:`fresnel_propagate_mft` by skipping the input-plane
    quadratic phase ``exp(i*k/(2z)*(X_in^2 + Y_in^2))`` -- it is assumed
    negligible at large z (small Fresnel number).

    Parameters
    ----------
    E_in : ndarray (complex, Ny x Nx)
    z : float
        Propagation distance [m].
    wavelength : float
    dx_in : float
        Input grid spacing [m].
    dx_out : float
        Output grid spacing [m] (independent of ``dx_in`` and ``z``).
    N_out : int
        Output grid size (square).
    dy_in, dy_out : float, optional
    centre_out : (float, float), optional
        Physical ``(x, y)`` centre of the output grid [m].  Defaults to
        ``(0, 0)``.  Use a non-zero value to evaluate the far-field at
        an off-axis point (e.g. an exoplanet location relative to a
        stellar chief image).
    use_gpu : bool, default False
    method : {'auto', 'bluestein', 'separable', 'direct'}, default 'auto'
        Which route through the transform's own sum to take.

        ``'auto'`` is the shipped default and IT NOW DECIDES FROM THE SHAPES
        (WP-C4).  It takes ``'direct'`` -- the dense
        matrix-Fourier transform
        (:func:`~lumenairy.propagators._bluestein._direct_matrix_2d`): two
        matrix products, ``O(M N^2 + M^2 N)`` multiply-adds, no zero-padding
        and no chirp signal to spend float64 mantissa on -- when BOTH
        output-over-input grid ratios sit at or under
        :data:`~lumenairy.propagators._bluestein._MFT_DIRECT_MAX_RATIO`
        (1/32), and the chirp-Z reduction this propagator has always taken
        everywhere else, byte for byte.  The decision is
        :func:`~lumenairy.propagators._bluestein._auto_selects_direct`, a
        pure function of the four grid sizes and that one constant: no clock,
        no environment, no backend, no array contents, so the same call takes
        the same route on every build and every backend.

        WHAT THAT MOVES, AND THE WAY BACK.  The routes agree to round-off,
        NOT bit for bit -- they are different association orders over the same
        sum -- so a call whose output grid is 32x coarser than its input
        moves in its last bits.  Nothing else does: at ``M > N/32``, which is
        every focal-zoom grid this propagator is written for, ``'auto'`` is
        byte-identical to the previous release, proved archive-to-archive on
        two builds.
        Pass ``method='separable'`` or ``method='bluestein'`` to get the
        previous route back for one call (byte-identical), or set
        ``_MFT_DIRECT_MAX_RATIO = _MFT_DIRECT_NEVER`` to get it back for a
        whole process.  ``_MFT_DIRECT_ALWAYS`` is the other end: every shape
        on the dense route.

        ``'bluestein'`` and ``'separable'`` name the two chirp-Z arms
        explicitly (the 2-D convolution, and the two-pass form that holds
        ``N x L`` instead of ``L^2``; ``'separable'`` falls back to the 2-D
        arm off NumPy).  They were accepted here by pass-through from the
        first release of this keyword and were not documented, so this entry
        used to advertise a NARROWER vocabulary than the code takes -- a
        caller reading it would have thought a working value was refused
        (V-D18, 2026-09-19).  The four values are
        :data:`~lumenairy.propagators._bluestein._SUM_METHODS` plus
        ``'auto'``, the vocabulary is CLOSED, and an unrecognised value
        raises rather than falling through to a default.

        WHY THE BOUNDARY SITS AT 1/32.  For MEMORY the dense route wins
        everywhere and the ordering is build-free: the chirp-Z route pads each
        axis to ``L = next_fast_len(N + M - 1)`` and holds several ``L^2``
        working arrays, while the dense route holds two ``M x N`` kernels, one
        intermediate and the output.  MEASURED peak, ``N = 1024``,
        ``M = 32``: **1.8 MB against 159.6 MB**; at ``M = 512``,
        29.4 MB against 319.0 MB.  For TIME it does not: the crossover is
        PER-BUILD, because scipy's pocketfft drives the separable route's 1-D
        passes through its own worker pool on Linux.  MEASURED 2026-09-20 over
        a 42-shape ladder on both builds, three independent rounds at the
        boundary, worst dense-over-fallback ratio: 1/32 reads 0.477 (Windows
        py3.14) and 0.954 (WSL py3.12) -- never slower on either -- while 1/16
        reads 1.450 on WSL and 1/8 reads 1.427 on Windows.  1/32 is the
        INTERSECTION of the two builds' safe regions, which is why the
        constant is a shape ratio and never a clock.  For ACCURACY the dense
        route is the better one wherever the chirp phase budget
        ``alpha * N_max^2`` is large -- but by a BOUNDED factor and not by
        decades (corrected 2026-09-20, VERIFY-WAVE5-HYGIENE2 round 2 D-1).
        BOTH routes follow ``rel ~ eps * budget``; the dense route reduces its
        phase argument modulo one turn and so carries the smaller constant,
        while the float64 product it reduces has already lost the low bits the
        budget is made of.  MEASURED against a reference whose phase is
        reduced EXACTLY, at ``N = 24 -> M = 12`` and identical on both builds:
        ``1.9e-04`` relative error on the chirp route at a budget of 1e12
        against ``8.6e-05`` on the dense one, a factor of 2.2 (4.4 on the
        centred index convention).  The earlier reading here, ``3.7e-16``
        "exact where the chirp signals are not", was measured against a
        reference that formed its own phase the way the dense route does and
        therefore could not see this.  A smaller BUDGET -- fewer samples, or a
        smaller ``alpha = dx*dx_out/(lambda z)`` -- is the only thing that
        buys accuracy back by decades.

        One thing ``'auto'`` does that ``'direct'`` does not: at a phase
        budget past
        :data:`~lumenairy.propagators._bluestein._PHASE_BUDGET_MAX` it WARNS
        even when it has chosen the dense route, so the default flip cannot
        take a diagnostic away from a caller who was getting one.  A caller
        who NAMES ``'direct'`` stays silent, which is the unchanged decision
        the route shipped with.

        The crossover tables are in
        ``docs/audits/AUDIT_ADVERSARIAL_EXHAUSTIVE_2026_09_11/fixes/WP-C4_MFT_DIRECT_DEFAULT_REPORT.md``
        and the route's own measurements in the ``WAVE5_HYGIENE2_REPORT.md``
        beside it.

    Returns
    -------
    E_out : ndarray (complex, N_out x N_out)

    Raises
    ------
    ValueError
        If ``dx_out`` / ``dy_out`` is non-finite or ``<= 0``, or
        ``N_out < 1`` (v5.30, audit P11).

    Warns
    -----
    UserWarning
        When ``N_out * dx_out`` exceeds ``lambda*z/dx_in`` (or the y
        equivalent) -- the spatial period of a Bluestein transform of the
        input FIELD.  Beyond one period the extra samples are periodic
        REPLICAS (v5.30, audit P11).  The natural Fraunhofer grid sits
        exactly on one period and is silent.

    See also
    --------
    fraunhofer_propagate : single-FFT Fraunhofer with the natural FFT grid.
    fresnel_propagate_mft : near-field counterpart, includes input-plane
        quadratic phase.
    """
    # v4.15.3 (P0-NEW-F2-1): defensive guard via the shared
    # ``_check_2d_scalar_field`` helper -- siblings missed by the
    # v4.15.2 closure now share the same first-line guard.
    from .._validation import _check_2d_scalar_field
    _check_2d_scalar_field(E_in, 'fraunhofer_propagate_mft',
                           input_kind='field')

    _validate_propagator_inputs(E_in, z, wavelength, dx_in, dy_in,
                                fn_name='fraunhofer_propagate_mft')
    # v5.30 (audit P11): validate the caller-specified OUTPUT grid too.
    _validate_mft_output_grid(dx_out, dy_out, N_out,
                              fn_name='fraunhofer_propagate_mft')
    # 4.9 fix (audit #3.3): forward-only -- see ``fraunhofer_propagate``.
    if z <= 0:
        raise ValueError(
            f"fraunhofer_propagate_mft: z must be > 0 (got z={z}).  "
            f"Fraunhofer-MFT is forward-only (it's the far-field "
            f"limit of fresnel_propagate_mft).  Use "
            f"angular_spectrum_propagate_mft for back-propagation.")
    from ..backend import is_jax_array
    from ._bluestein import _bluestein_centred_2d

    is_jax = is_jax_array(E_in)
    if is_jax:
        import jax.numpy as _jnp
        xp = _jnp
        fft2 = _jnp.fft.fft2
        ifft2 = _jnp.fft.ifft2
    elif CUPY_AVAILABLE and (use_gpu or _is_cupy_array(E_in)):
        if not _ensure_cupy_loaded():
            raise RuntimeError("CuPy requested but failed to load.")
        xp = _state.cp
        fft2 = _state.cp.fft.fft2
        ifft2 = _state.cp.fft.ifft2
        if not _is_cupy_array(E_in):
            E_in = _state.cp.asarray(E_in)
    else:
        xp = np
        fft2 = _fft2
        ifft2 = _ifft2
        if _is_cupy_array(E_in):
            E_in = E_in.get()

    if dy_in is None:
        dy_in = dx_in
    if dy_out is None:
        dy_out = dx_out

    Ny_in, Nx_in = E_in.shape
    Ny_out = Nx_out = int(N_out)

    if xp.iscomplexobj(E_in):
        target_cdtype = E_in.dtype
    else:
        target_cdtype = np.dtype(_state.DEFAULT_COMPLEX_DTYPE)

    k = 2.0 * np.pi / wavelength
    xc, yc = float(centre_out[0]), float(centre_out[1])

    # v5.30 (audit P11): same period as Fresnel-MFT -- the transform is of
    # the input FIELD, so the output is periodic with period
    # ``lambda*|z|/d_in``.  Warn when the requested window exceeds it.
    _warn_mft_output_window(
        wavelength * abs(z) / dx_in, wavelength * abs(z) / dy_in,
        dx_out, dy_out, Ny_out,
        fn_name='fraunhofer_propagate_mft',
        period_expr='lambda*|z|/d_in (the transform is of the input '
                    'field, not its spectrum)',
        centre_x=xc, centre_y=yc)

    # PK-3: the input-plane index grids were removed with the Fraunhofer
    # (no input quadratic phase) simplification; only the OUTPUT index grids
    # below are used.  The two bare ``np.arange(N*_in)`` statements that
    # remained were computed-and-discarded refactor residue.
    k_x = np.arange(Nx_out, dtype=np.float64)
    k_y = np.arange(Ny_out, dtype=np.float64)
    x_out = (k_x - Nx_out / 2.0) * dx_out + xc
    y_out = (k_y - Ny_out / 2.0) * dy_out + yc
    X_out_np, Y_out_np = np.meshgrid(x_out, y_out, indexing='xy')

    def _to_xp(arr_np_complex):
        a = arr_np_complex.astype(target_cdtype, copy=False)
        if xp is np:
            return a
        return xp.asarray(a)

    # No input quadratic phase (Fraunhofer assumption).
    # Bluestein FT directly on E_in.
    alpha_x = dx_in * dx_out / (wavelength * z)
    alpha_y = dy_in * dy_out / (wavelength * z)
    kc_x = Nx_out / 2.0 - xc / dx_out
    kc_y = Ny_out / 2.0 - yc / dy_out

    F = _bluestein_centred_2d(
        E_in, alpha_x, alpha_y, Ny_out, Nx_out,
        n_centre_in_x=Nx_in / 2.0,
        n_centre_in_y=Ny_in / 2.0,
        k_centre_out_x=kc_x,
        k_centre_out_y=kc_y,
        sign=-1, xp=xp, fft2=fft2, ifft2=ifft2,
        target_cdtype=target_cdtype,
        method=method,
    )

    quad_out = _to_xp(np.exp(1j * k / (2.0 * z) * (X_out_np**2 + Y_out_np**2)))
    prefactor = (np.exp(1j * k * z) / (1j * wavelength * z)) * dx_in * dy_in
    prefactor_c = target_cdtype.type(prefactor)

    E_out = prefactor_c * quad_out * F
    if E_out.dtype != target_cdtype:
        E_out = E_out.astype(target_cdtype)
    return E_out
