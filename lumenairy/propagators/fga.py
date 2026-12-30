"""Frozen Gaussian Approximation (FGA) lens propagator -- caustic-accurate
Gaussian-beam summation.

FGA (Lu & Yang, *Commun. Math. Sci.* 9(3):663, 2011, arXiv:1010.1968 -- the
wave-equation transplant of the Herman-Kluk semiclassical propagator, Herman &
Kluk, *Chem. Phys.* 91:27, 1984) is a Gaussian-beam-summation propagator that
is **caustic-accurate**.  Unlike ordinary Gaussian Beamlet Decomposition
(:mod:`lumenairy.propagators.gbd`), which carries an evolving (thawed) complex
curvature and whose paraxial per-beamlet phase mis-renders the interference
structure at foci and fold/cusp caustics, FGA:

* **freezes** each beamlet's width and instead reconstructs the caustic by the
  interference of a dense phase-space ``(q, p)`` swarm (position + momentum);
* weights each beamlet by the **Herman-Kluk prefactor** ``a = sqrt(det Z)`` with
  ``Z = (A + D) + i (k w0^2 C - B / (k w0^2))`` built from the ray-transfer /
  monodromy blocks ``A, B, C, D``.  Because ``C`` (the position->momentum block
  that vanishes at a focus) enters *additively*, ``a`` never blows up -- the
  method is regular at caustics by construction (Baranger et al., *J. Phys. A*
  34:7227, 2001).

Validation (vs the exact angular-spectrum field): reproduces free-space
diffraction to fidelity 0.9998, matches :func:`apply_real_lens_gbd` and the
angular-spectrum oracle through a real lens to 0.997-0.999, and **beats GBD at a
spherical-aberration caustic** on both field fidelity and peak-intensity error
(GBD peak error 0.03-0.34 vs FGA 0.01-0.07).  These comparisons state their own
beamlet widths, some under the width bar and some on beams an aperture cuts:
the default call refuses them, and they were measured with those readings on
'warn'.

Accuracy knobs.  The reconstruction is normalized so the ``t=0`` resolution of
identity conserves energy (ratio ~1.0) PROVIDED the momentum swarm covers each
beamlet's own momentum width ~``2/(k*w0)`` -- the auto sampler enforces this
completeness floor (an explicit ``p_max`` below it under-normalizes: a narrow
``p_max`` reproduces the field SHAPE, fidelity ~1, but at reduced power, so use
``normalize_output='power'`` if you must under-sample).  The leading FGA is exact
for the paraxial quadratic Hamiltonian, so free-space propagation conserves
energy to ~1.0.
The frozen width ``w0`` is the FGA convergence parameter: a wider beamlet is more
paraxial and gives a cleaner frame, while caustic *resolution* wants a smaller
``w0`` -- a standard FGA tradeoff.  The momentum half-range ``p_max`` must cover
the field's angular content (auto-set from the prescription NA); ``n_p`` sets the
momentum samples per axis and ``dq_step`` the position-lattice stride.

Energy caveat (near-axial inputs through strong focusing).  When the input is
near-collimated (its FBI/local spectrum concentrates near ``p=0``) AND the system
focuses it strongly, flooring ``p_max`` at the beamlet completeness width
``~3/(k*w0)`` -- far above the field's real angular content -- launches
excess-momentum beamlets that the strong lens sprays into a halo of radius
``~efl*p_max``, corrupting the SHAPE (not just the scale).  The auto sampler now
DETECTS this (angular content far below the completeness floor) and instead sizes
``p_max`` to the field content (a ``RuntimeWarning`` reports the choice; H5).  The
content-sized swarm is under-complete, so the unscaled output's absolute power
is not the transmitted power (0.065-0.29 of it, pitch dependent): an explicit or
default ``normalize_output='none'`` is REFUSED there (``on_uncalibrated_scale``,
default ``'error'``); pass ``normalize_output='power'`` or an explicit
``p_max``.  It used to be rescaled automatically, even under an explicit
``'none'``.  This is a
representation-regime effect, not the O(eps) FGA transport error (which is
negligible for lens-like Hamiltonians).  Note ``gbd``/``traced`` remain faster
and equally accurate for a smooth single-valued focusing caustic; reach for FGA
where the interference structure (fold/cusp) actually needs it.

Diverging / expanding inputs.  Leading-order FGA/Herman-Kluk is EXACT for the
(quadratic) free-space Hamiltonian, so a diverging beam's only error is the
phase-space QUADRATURE -- and the historical ~0.93 fidelity cap was a
too-coarse MOMENTUM spacing ``dp`` (the diverging beam's broad phase-space
footprint needs ``dp <~ lambda / beam-extent``), NOT a frozen-approximation
wall (Lasser & Lubich, *Acta Numerica* 29, 2020; Kroninger, Lasser & Vanicek,
*Front. Phys.* 11, 2023).  ``p_max=None`` / ``n_p=None`` (the defaults) now
AUTO-SIZE the swarm to the field -- ``p_max`` to the field's angular content and
``n_p`` to make ``dp`` fine enough -- so a diverging beam reconstructs to
fidelity ~1 (e.g. 0.9995 for a beam diverging at ~0.1 rad, up from ~0.93) at a
modest ``n_p``.  Pass explicit ``p_max``/``n_p`` to override.
``momentum_sampling='adaptive'`` (opt-in; default ``'uniform'`` is byte-identical)
concentrates the ``n_p`` nodes where the field's angular spectrum lives (importance
sampling from the marginal Wigner / local-frequency estimate, with the matching
per-node quadrature weights; its absolute scale is uncalibrated, so
``normalize_output='none'`` is refused on it -- pass ``'power'``).  NOTE
(measured, N6b): it
is a NON-improvement in practice -- the reconstruction integrand is the spectrum
convolved with the beamlet momentum width ``~1/(k w0)``, so it is too broad for
importance sampling to beat uniform (which already converges: e.g. fidelity 1.000
at ``n_p=21`` on a smooth 0.23-NA diverging transport).  It is provided per the
accuracy-niche plan with a documented fidelity-vs-cost curve; reach for it only for
a genuinely SPARSE / multi-peak spectrum.

Requires the optional ``numba`` accelerator (the pure-NumPy swarm sum is
impractically slow); install with ``pip install lumenairy[numba]``.
"""
from __future__ import annotations

import copy as _copy
import math
import threading
import warnings
from typing import Any, Dict, Optional

import numpy as np

from .. import _fingerprint as _fpr  # numerics fingerprint (census H1/H6)
from .._guards import GuardRefusal as _GuardRefusal
from .._numba_cache import kernel_cache as _kernel_cache
from .._passivity import (
    PASSIVITY_MARGIN as _PASSIVITY_MARGIN,
    UncalibratedScaleError as _UncalibratedScaleError,
    check_passive as _check_passive,
    guard_policy as _guard_policy,
    power_gain_policy as _power_gain_policy,
)
from ..backend import array_namespace
from ..backend._optional import load_numba as _optional_load_numba

# Configuration objects (audit 2026-09-11 TESTS-ARCH section 14 item 13).
# ``elements.lens_config`` is a LEAF -- it imports nothing from lumenairy at
# module scope -- so this edge is one-way and adds no import cost.
from ..elements.lens_config import (
    LensConfig,
    LensGeometry,
    LensNumerics,
    LensResources,
    _wants_config,
    resolve_entry_point_kwargs as _resolve_lens_config,
)

_NUMBA = None


def _load_numba():
    """Lazy numba probe; True iff numba is importable.

    Delegates the probe and the first-use import to
    :func:`lumenairy.backend._optional.load_numba` (audit 2026-09-11
    TESTS-ARCH P2-9 -- five hand-copied loaders became one), keeping the
    module-level ``_NUMBA`` memo so a second call here is one global read.

    Unlike every other consumer of that helper, THIS module has no pure-NumPy
    fallback: the phase-space swarm sum is impractically slow without the JIT,
    so :func:`_kernels` turns a ``False`` here into an ``ImportError`` with the
    ``pip install lumenairy[numba]`` hint.  That raise is this entry point's
    contract, not the shared helper's (CONVENTIONS.md section 10).
    """
    global _NUMBA
    if _NUMBA is not None:
        return _NUMBA
    _NUMBA = _optional_load_numba()
    return _NUMBA


def _build_kernels():
    """Compile the windowed Gabor-coefficient and frozen-Gaussian-scatter numba
    kernels on first use.  Returns ``(coeff, scatter, coeff_sep, scatter_sep)`` --
    the ``*_sep`` variants are the faster separable/recurrence forms, numerically
    identical (ULP) to their direct counterparts."""
    from numba import njit, prange

    @njit(cache=_kernel_cache(), parallel=True, fastmath=True)
    def _coeff(u0r, u0i, qx, qy, px, py, x0, y0, dx, dyg, w0, k, Ag, nsig,
               cr, ci):
        Ny, Nx = u0r.shape
        Nq = qx.shape[0]
        Np = px.shape[0]
        R = nsig * w0
        inv2w2 = 1.0 / (2.0 * w0 * w0)
        for iq in prange(Nq):
            cxq = qx[iq]
            cyq = qy[iq]
            # Pad the box by one pixel each side so the circular gate
            # (``r2 > R*R``) is the SOLE selector -- a guaranteed superset
            # matching ``_coeff_sep``'s ``jx +- int(R/dx) +- 1`` box.  The clamps
            # and gate discard the padding, so the output is byte-identical for
            # non-integer R/dx and picks up the legitimately-in-window boundary
            # pixel at integer R/dx (the default nsig*w0_factor=15), where int()
            # rounding of the tight bound would otherwise drop it (seam S2-7).
            j0 = int((cxq - R - x0) / dx) - 1
            j1 = int((cxq + R - x0) / dx) + 2
            i0 = int((cyq - R - y0) / dyg) - 1
            i1 = int((cyq + R - y0) / dyg) + 2
            if j0 < 0:
                j0 = 0
            if i0 < 0:
                i0 = 0
            if j1 > Nx:
                j1 = Nx
            if i1 > Ny:
                i1 = Ny
            for ip in range(Np):
                ppx = px[ip]
                ppy = py[ip]
                sr = 0.0
                si = 0.0
                for i in range(i0, i1):
                    dy = (y0 + i * dyg) - cyq
                    for j in range(j0, j1):
                        dxr = (x0 + j * dx) - cxq
                        r2 = dxr * dxr + dy * dy
                        if r2 > R * R:
                            continue
                        mag = Ag * math.exp(-r2 * inv2w2)
                        ph = k * (ppx * dxr + ppy * dy)
                        cph = math.cos(ph)
                        sph = math.sin(ph)
                        ur = u0r[i, j]
                        ui = u0i[i, j]
                        sr += mag * (cph * ur + sph * ui)
                        si += mag * (cph * ui - sph * ur)
                cr[iq, ip] = sr * dx * dyg
                ci[iq, ip] = si * dx * dyg

    @njit(cache=_kernel_cache(), parallel=True, fastmath=True)
    def _coeff_sep(u0r, u0i, qx, qy, qix, qiy, x0, y0, dx, dyg, w0, k, Ag, nsig,
                   n_p, moff, loff, gx, gy, Exr, Exi, Eyr, Eyi, cr, ci):
        """Separable (tensor-momentum) Gabor analysis -- numerically identical to
        ``_coeff`` (ULP-level, `fastmath`) at ~``n_p`` x less work.  The momentum
        grid is the tensor product ``pv (x) pv`` (``ip = a*n_p + b``,
        ``px=pv[b]``, ``py=pv[a]``), and both the Gaussian window and the phase
        factor over ``exp(-i k (px dxr + py dy))`` are separable, so the 2-D
        windowed sum factors into an x-transform reused across every ``py``:

            inner_x[l, b] = sum_m gx[m] u0(i,j) exp(-i k pv[b] dxr)      (per row l)
            c[iq, a, b]   = Ag dx dyg sum_l gy[l] exp(-i k pv[a] dy) inner_x[l, b]

        The window box (``i0..i1``, ``j0..j1``) and the CIRCULAR truncation
        (``r2 > R^2``) are computed exactly as in ``_coeff`` (same ``int()``
        bounds, same ``dxr=m*dx`` / ``dy=l*dyg`` offsets that hold because the
        launch lattice is on-grid), so the two kernels select the identical sample
        set.  ``gx/gy`` and the phase tables ``Ex/Ey`` are precomputed once and
        SHARED across every lattice point (``dxr`` depends only on ``m=j-qix``)."""
        Nq = qix.shape[0]
        R = nsig * w0
        R2 = R * R
        Ny, Nx = u0r.shape
        Adxy = Ag * dx * dyg
        for iq in prange(Nq):
            jx = qix[iq]
            jy = qiy[iq]
            cxq = qx[iq]
            cyq = qy[iq]
            iR = int(R / dyg)
            jR = int(R / dx)
            i0 = jy - iR - 1
            i1 = jy + iR + 2
            j0 = jx - jR - 1
            j1 = jx + jR + 2
            if i0 < 0:
                i0 = 0
            if j0 < 0:
                j0 = 0
            if i1 > Ny:
                i1 = Ny
            if j1 > Nx:
                j1 = Nx
            # x-transform per row -> inner_x[row-local, b]
            nrow = i1 - i0
            ixr = np.zeros((nrow, n_p))
            ixi = np.zeros((nrow, n_p))
            for i in range(i0, i1):
                lrow = i - i0
                # circular-window GATE computed exactly as in _coeff (dxr via the
                # grid position minus cxq, not m*dx) so the two kernels select the
                # bit-identical sample set even at r2 == R^2 boundary ties; the
                # m*dx / l*dyg table lookups differ only by ULP in the weights.
                dyg_gate = (y0 + i * dyg) - cyq
                dy2 = dyg_gate * dyg_gate
                for j in range(j0, j1):
                    m = j - jx
                    dxr_gate = (x0 + j * dx) - cxq
                    if dxr_gate * dxr_gate + dy2 > R2:
                        continue
                    g = gx[m + moff]
                    ur = g * u0r[i, j]
                    ui = g * u0i[i, j]
                    mi = m + moff
                    for b in range(n_p):
                        exr = Exr[mi, b]
                        exi = Exi[mi, b]
                        ixr[lrow, b] += ur * exr - ui * exi
                        ixi[lrow, b] += ur * exi + ui * exr
            # y-transform: combine rows over exp(-i k pv[a] dy) gy
            for a in range(n_p):
                for b in range(n_p):
                    sr = 0.0
                    si = 0.0
                    for i in range(i0, i1):
                        lrow = i - i0
                        li = (i - jy) + loff
                        gyl = gy[li]
                        eyr = Eyr[li, a]
                        eyi = Eyi[li, a]
                        xr = ixr[lrow, b]
                        xi = ixi[lrow, b]
                        sr += gyl * (eyr * xr - eyi * xi)
                        si += gyl * (eyr * xi + eyi * xr)
                    ip = a * n_p + b
                    cr[iq, ip] = Adxy * sr
                    ci[iq, ip] = Adxy * si

    @njit(cache=_kernel_cache(), parallel=True, fastmath=True)
    def _scatter(Qx, Qy, Px, Py, Wr, Wi, x0, y0, dx, dyg, Ny, Nx,
                 w0, k, Ag, nsig, outr, outi):
        Nb = Qx.shape[0]
        R = nsig * w0
        inv2w2 = 1.0 / (2.0 * w0 * w0)
        for i in prange(Ny):        # rows: each written once -> no scatter race
            yy = y0 + i * dyg
            for b in range(Nb):
                wr = Wr[b]
                wi = Wi[b]
                if wr == 0.0 and wi == 0.0:
                    continue
                dy = yy - Qy[b]
                if dy > R or dy < -R:
                    continue
                ppx = Px[b]
                ppy = Py[b]
                j0 = int((Qx[b] - R - x0) / dx)
                j1 = int((Qx[b] + R - x0) / dx) + 1
                if j0 < 0:
                    j0 = 0
                if j1 > Nx:
                    j1 = Nx
                for j in range(j0, j1):
                    dxr = (x0 + j * dx) - Qx[b]
                    r2 = dxr * dxr + dy * dy
                    if r2 > R * R:
                        continue
                    mag = Ag * math.exp(-r2 * inv2w2)
                    ph = k * (ppx * dxr + ppy * dy)
                    cph = math.cos(ph)
                    sph = math.sin(ph)
                    outr[i, j] += mag * (wr * cph - wi * sph)
                    outi[i, j] += mag * (wr * sph + wi * cph)

    @njit(cache=_kernel_cache(), parallel=True, fastmath=True)
    def _scatter_sep(Qx, Qy, Px, Py, Wr, Wi, x0, y0, dx, dyg, Ny, Nx,
                     w0, k, Ag, nsig, outr, outi):
        """Frozen-Gaussian scatter -- numerically identical to ``_scatter``
        (ULP-level, `fastmath`) with the transcendentals HOISTED out of the inner
        ``j`` loop.  Post-transport each beamlet has its own ``(Q, P)`` (no shared
        grid), so the tensor-separable trick can't apply; instead, along a row the
        phase ``exp(+i k (px dxr + py dy))`` advances by a CONSTANT rotation
        ``exp(+i k px dx)`` per step and the Gaussian ``exp(-dxr^2/2w0^2)`` by a
        two-term recurrence (ratio *= ``exp(-dx^2/w0^2)``), so each ``j`` costs a
        few mults instead of a cos+sin+exp.  Same row-parallel structure (each row
        written by one thread -> race-free), same box / circular-``r2`` gate / ``j``
        order / beamlet order as ``_scatter``, so the accumulation matches to ULP.
        The recurrences are seeded once per (row, beamlet) with exact transcendental
        calls, so drift over the ``<~2 nsig w0/dx`` window steps is ~machine-eps."""
        Nb = Qx.shape[0]
        R = nsig * w0
        R2 = R * R
        inv2w2 = 1.0 / (2.0 * w0 * w0)
        cc = math.exp(-2.0 * dx * dx * inv2w2)     # Gaussian ratio-of-ratios (const)
        for i in prange(Ny):        # rows: each written once -> no scatter race
            yy = y0 + i * dyg
            for b in range(Nb):
                wr = Wr[b]
                wi = Wi[b]
                if wr == 0.0 and wi == 0.0:
                    continue
                dy = yy - Qy[b]
                if dy > R or dy < -R:
                    continue
                ppx = Px[b]
                ppy = Py[b]
                qxb = Qx[b]
                j0 = int((qxb - R - x0) / dx)
                j1 = int((qxb + R - x0) / dx) + 1
                if j0 < 0:
                    j0 = 0
                if j1 > Nx:
                    j1 = Nx
                if j1 <= j0:
                    continue
                dy2 = dy * dy
                agy = Ag * math.exp(-dy2 * inv2w2)          # Ag * gy(dy)
                dxr = (x0 + j0 * dx) - qxb                   # dxr at j0
                # phase exp(+i*(k*ppx*dxr + k*ppy*dy)); step rotation exp(+i*k*ppx*dx)
                ph0 = k * (ppx * dxr + ppy * dy)
                cph = math.cos(ph0)
                sph = math.sin(ph0)
                dphx = k * ppx * dx
                cstep = math.cos(dphx)
                sstep = math.sin(dphx)
                gxj = math.exp(-dxr * dxr * inv2w2)          # Gaussian at j0
                ratio = math.exp(-(2.0 * dxr * dx + dx * dx) * inv2w2)
                for j in range(j0, j1):
                    # Gate on a FRESH dxr (bit-identical to _scatter's gate) so
                    # the two kernels select the SAME pixel set even at the
                    # integer-R/dx boundary tie (the default nsig*w0_factor=15);
                    # the recurrence dxr drifts by ~ULP and must not decide the
                    # discrete window membership (seam S2-7, scatter half).
                    dxrf = (x0 + j * dx) - qxb
                    if dxrf * dxrf + dy2 <= R2:
                        mag = agy * gxj
                        outr[i, j] += mag * (wr * cph - wi * sph)
                        outi[i, j] += mag * (wr * sph + wi * cph)
                    # advance the Gaussian + phase recurrences (every step, to
                    # stay phase-locked)
                    gxj *= ratio
                    ratio *= cc
                    ncph = cph * cstep - sph * sstep
                    sph = sph * cstep + cph * sstep
                    cph = ncph

    return _coeff, _scatter, _coeff_sep, _scatter_sep


_KERNELS = None


def _kernels():
    global _KERNELS
    if _KERNELS is None:
        if not _load_numba():
            raise ImportError(
                "apply_real_lens_fga requires the optional 'numba' accelerator "
                "(the pure-NumPy phase-space swarm sum is impractically slow). "
                "Install with `pip install lumenairy[numba]`.")
        _KERNELS = _build_kernels()
    return _KERNELS


def _det2(M: np.ndarray) -> np.ndarray:
    return M[..., 0, 0] * M[..., 1, 1] - M[..., 0, 1] * M[..., 1, 0]


def _hk_matrix(M, go, gi, kw2):
    """The complex Herman-Kluk matrix ``Z = (A + D) + i (kw2 C - B / kw2)`` of
    the (Nq, 4, 4) slope-state monodromy ``M`` with the output / input
    slope -> direction-cosine factors ``go`` (Nq,) and ``gi`` (a scalar for
    one momentum column, or (Nq,) for rays of different input slopes)."""
    if np.ndim(gi):
        gi = np.asarray(gi)[:, None, None]
    A = M[:, 0:2, 0:2]
    B = M[:, 0:2, 2:4] * gi
    Cc = M[:, 2:4, 0:2] * go[:, None, None]
    D = M[:, 2:4, 2:4] * (go[:, None, None] * gi)
    return (A + D) + 1j * (kw2 * Cc - B / kw2)


def _hk_prefactor(M, go, gi, kw2, M_exit=None, z_leg=0.0):
    """Herman-Kluk prefactor ``a = sqrt(det Z)`` (continuous branch) for one
    momentum column -- shared by the scalar, vector, and coarse FGA paths.

    ``M`` is the (Nq, 4, 4) ray-transfer monodromy in SLOPE state
    ``[x, y, u, v]``; ``go`` (Nq,) and ``gi`` (scalar) are the output / input
    slope -> direction-cosine Jacobian factors the CALLER computes.  The
    scalar-vs-2x2 Jacobian choice (audit S2-16) stays in the caller: this helper
    only assembles the complex Herman-Kluk matrix
    ``Z = (A + D) + i (kw2 * C - B / kw2)`` from the go/gi-scaled monodromy blocks
    (``kw2 = k * w0**2``) and returns ``a = sqrt(det Z)``.

    The principal root (``Re a >= 0``) is the continuous branch only while
    ``arg det Z`` stays inside (-pi, pi).  Past a thin lens each principal-axis
    phase of a beamlet passes pi/2 at about twice the focal length, ``arg det
    Z`` crosses pi there, and the principal root flips sign -- the sum of
    beamlets read beyond that plane came back with the wrong sign.  With
    ``M_exit`` (the exit-vertex monodromy, ``M`` being it followed by a
    free-space leg of length ``z_leg``) the root is put on the branch that is
    continuous along that leg (:func:`_hk_arg_change`); where no beamlet
    crosses, the sign is +1 and the value is unchanged bit for bit.  A crossing
    inside the prescription is not tracked here: it is read before the
    transport (:func:`_judge_frame_focus`)."""
    Z = _hk_matrix(M, go, gi, kw2)
    a = np.sqrt(_det2(Z))
    a = np.where(a.real < 0, -a, a)
    if M_exit is not None and z_leg != 0.0:
        Z0 = _hk_matrix(M_exit, go, gi, kw2)
        a0 = np.sqrt(_det2(Z0))
        a0 = np.where(a0.real < 0, -a0, a0)
        track = np.angle(a0) + 0.5 * _hk_arg_change(Z0, Z)
        a = a * np.where(np.cos(np.angle(a) - track) < 0, -1.0, 1.0)
    return a


def _hk_arg_change(Za, Zb):
    """Continuous change of ``arg det Z`` along the straight path
    ``Z(s) = Za + s (Zb - Za)``, ``s`` from 0 to 1, per beamlet (stacks of
    2 x 2 complex matrices).  ``det Z(s)`` is a quadratic ``c0 + c1 s + c2
    s^2``; written as ``c0 (1 - s c2 / q)(1 - s q / c0)`` (``q`` the
    numerically stable root product) each factor runs from 1 along a straight
    line, which meets the negative real axis only where ``det Z`` vanishes on
    the path -- so the sum of the two factors' principal arguments at ``s = 1``
    is the continuous change, exactly.  A free-space leg moves ``Z`` along such
    a straight line (``A -> A + s C``, ``B -> B + s D``)."""
    Dz = Zb - Za
    c0 = _det2(Za)
    c2 = _det2(Dz)
    c1 = (Za[:, 0, 0] * Dz[:, 1, 1] + Za[:, 1, 1] * Dz[:, 0, 0]
          - Za[:, 0, 1] * Dz[:, 1, 0] - Za[:, 1, 0] * Dz[:, 0, 1])
    sd = np.sqrt(c1 * c1 - 4.0 * c2 * c0)
    sd = np.where((np.conj(c1) * sd).real < 0, -sd, sd)
    q = -0.5 * (c1 + sd)
    safe = np.abs(q) > 0
    qs = np.where(safe, q, 1.0)
    f1 = np.where(safe, 1.0 - c2 / qs, 1.0)
    f2 = np.where(safe, 1.0 - qs / c0, 1.0)
    return np.angle(f1) + np.angle(f2)


def _coeff_keep_mask(qbounds, Np, coeff_frac, chunk_peak):
    """Global per-momentum-peak coeff-prune PRE-PASS (multi-lattice-chunk).

    Under Nq (position-lattice) chunking the coefficient-prune decision needs the
    GLOBAL per-momentum peak over ALL q -- a per-chunk peak under-counts and would
    drop real momenta -- so a light analysis-only pre-pass accumulates it.
    Returns the boolean keep-mask over the ``Np`` momenta, or ``None`` when
    pruning is off (``coeff_frac <= 0``) or the lattice is a single chunk (the
    caller then uses the cheaper running-max path).  ``chunk_peak(qs, qe)``
    returns the (Np,) max coefficient magnitude over the q-chunk ``[qs, qe)``;
    the scalar and vector paths differ only in that magnitude (single-channel
    ``|c|`` vs combined ``sqrt(|cx|**2 + |cy|**2)``), which stays in the caller."""
    if not (coeff_frac > 0.0 and len(qbounds) > 1):
        return None
    gpeak = np.zeros(Np)
    for qs, qe in qbounds:
        gpeak = np.maximum(gpeak, chunk_peak(qs, qe))
    return gpeak >= coeff_frac * float(gpeak.max() + 1e-300)


def _swarm_lattice(Ny, Nx, dx, dyg, x0, y0, dq_step, p_max, n_p, nodes=None):
    """Build the phase-space launch swarm.  ``nodes=None`` (default) is the
    UNIFORM momentum grid ``pv = linspace(-p_max, p_max, n_p)`` with the constant
    cell spacing ``dp`` and ``wp=None`` (the caller uses the scalar ``dp**2``
    quadrature measure -- byte-identical to prior releases).  ``nodes=(pv, wv)``
    is a NON-uniform (content-adaptive) 1-D momentum node set with per-node
    trapezoidal quadrature weights ``wv``; the returned ``wp = outer(wv, wv)`` is
    the per-momentum 2-D quadrature cell area the caller MUST fold into the
    beamlet weight in place of the uniform ``dp**2`` (adversarial: a non-uniform
    p-measure requires the matching per-momentum weights or the reconstruction
    mis-normalizes)."""
    qi = np.arange(0, Nx, dq_step)
    qj = np.arange(0, Ny, dq_step)
    qxg, qyg = np.meshgrid(x0 + qi * dx, y0 + qj * dyg)
    qx = qxg.ravel().astype(np.float64)
    qy = qyg.ravel().astype(np.float64)
    # momentum (direction-cosine) grid is ISOTROPIC: p is the physical transverse
    # direction cosine, bounded by the system NA, not by the (possibly
    # anamorphic) pixel pitch.  The separable analysis / recurrence-scatter
    # kernels are spacing-AGNOSTIC (they read pv via precomputed phase tables), so
    # a non-uniform pv drops in with no kernel change.
    if nodes is None:
        pv = np.linspace(-p_max, p_max, n_p)
        wp = None
    else:
        pv, wv = nodes
        pv = np.asarray(pv, dtype=np.float64)
        wp = np.outer(wv, wv).ravel().astype(np.float64)   # per-momentum cell area
    pxg, pyg = np.meshgrid(pv, pv)
    px = pxg.ravel().astype(np.float64)
    py = pyg.ravel().astype(np.float64)
    dp = (pv[1] - pv[0]) if (nodes is None and n_p > 1) else 2.0 * p_max
    return qx, qy, px, py, dp, wp


def _adaptive_momentum_nodes(E_in, dx, dyg, wavelength, w0, p_max, n_p,
                             beta=0.7):
    """Content-adaptive (importance-sampled) 1-D momentum nodes on
    ``[-p_max, p_max]`` for a SEPARABLE ``pv (x) pv`` swarm, concentrated where the
    input field's angular spectrum lives, with midpoint-cell quadrature weights.

    The reconstruction integrates the Gabor coefficient ``c(q, p)`` -- the field's
    LOCAL spectrum BROADENED by each frozen beamlet's own momentum resolution
    ``sigma_p ~ 1/(k w0)`` -- against the beamlet kernel over momentum.  The
    importance density is therefore the (symmetrized) marginal angular power
    CONVOLVED with that beamlet momentum Gaussian (so the beamlet-completeness
    skirt is not starved), and nodes are placed by its inverse-CDF -- putting
    samples where the integrand has mass, improving the phase-space quadrature at
    fixed ``n_p`` (the ``n_p``-capped fidelity lever, S2-15).  ``beta`` blends the
    importance CDF with the uniform CDF (``beta=1`` pure importance, ``0``
    uniform) so the node map is STRICTLY monotone (no duplicate nodes) and always
    spans the full ``[-p_max, p_max]`` (the completeness-floor coverage is
    preserved; only the density is redistributed).  Isotropic: x / y marginals are
    averaged so a single ``pv`` serves both tensor axes (the separable kernel
    needs one pv)."""
    from scipy.ndimage import gaussian_filter1d
    E = np.asarray(E_in)
    ny, nx = E.shape
    P = np.abs(np.fft.fft2(E)) ** 2
    fxp = np.fft.fftfreq(nx, dx) * wavelength          # p_x direction cosine
    fyp = np.fft.fftfreq(ny, dyg) * wavelength
    pg = np.linspace(-p_max, p_max, 4096)
    ox = np.argsort(fxp)
    oy = np.argsort(fyp)
    Sx = np.interp(pg, fxp[ox], P.sum(axis=0)[ox], left=0.0, right=0.0)
    Sy = np.interp(pg, fyp[oy], P.sum(axis=1)[oy], left=0.0, right=0.0)
    dens = 0.5 * (Sx + Sy)                             # isotropic marginal density
    # broaden by the beamlet momentum resolution sigma_p ~ 1/(k w0) so the
    # importance density matches the actual reconstruction integrand |c(q, p)|
    # (field content convolved with the frozen beamlet), keeping the completeness
    # skirt sampled rather than starved.
    k = 2.0 * np.pi / wavelength
    sig_samp = (1.0 / (k * w0)) / ((pg[-1] - pg[0]) / (pg.size - 1))
    if sig_samp >= 0.5:
        dens = gaussian_filter1d(dens, sig_samp, mode="constant")
    tot = float(dens.sum())
    if not np.isfinite(tot) or tot <= 0.0:
        pv = np.linspace(-p_max, p_max, n_p)           # no content -> uniform
    else:
        cdf_imp = np.cumsum(dens)
        cdf_imp /= cdf_imp[-1]
        cdf_uni = (pg - pg[0]) / (pg[-1] - pg[0])
        cdf = beta * cdf_imp + (1.0 - beta) * cdf_uni  # strictly monotone
        cdf = (cdf - cdf[0]) / (cdf[-1] - cdf[0])
        pv = np.interp(np.linspace(0.0, 1.0, n_p), cdf, pg)
        pv[0], pv[-1] = -p_max, p_max                  # pin endpoints (coverage)
    return pv, _midpoint_cell_weights(pv)


def _midpoint_cell_weights(pv):
    """MIDPOINT-cell quadrature weights for 1-D nodes ``pv``: each node owns the
    interval to its neighbours' midpoints, the two endpoint cells extending half
    a spacing beyond.  For a UNIFORM grid this returns the constant spacing ``dp``
    for EVERY node (endpoints included) -- exactly the rectangle-rule ``dp`` the
    scalar-``C`` uniform path uses -- so ``outer(wv, wv) == dp**2`` and the
    adaptive plumbing reduces to the byte-identical uniform normalization; for a
    non-uniform grid it is the consistent generalization."""
    pv = np.asarray(pv, dtype=np.float64)
    n = pv.size
    if n == 1:
        return np.array([1.0])
    mids = 0.5 * (pv[:-1] + pv[1:])                    # n-1 interior boundaries
    left = pv[0] - 0.5 * (pv[1] - pv[0])
    right = pv[-1] + 0.5 * (pv[-1] - pv[-2])
    bounds = np.concatenate(([left], mids, [right]))
    return np.diff(bounds)


def _lattice_support_mask(u0, dx, dyg, dq_step, w0, nsig, frac):
    """Boolean keep-mask over the position lattice (in the raveled ``qx``/``qy``
    order): drop lattice points whose windowed ``|u0|`` is below ``frac`` of the
    peak.  Provably ~no-loss: by Cauchy-Schwarz the Gabor coefficient obeys
    ``|c(q, p)| <= ||g|| * ||u0 restricted to the window||`` for ALL ``p``, so a
    dropped beamlet contributes below ``frac`` to the reconstruction -- set
    ``frac`` under the FGA error floor.  Biggest win for concentrated fields."""
    from scipy.ndimage import uniform_filter
    Ny, Nx = u0.shape
    a2 = np.abs(u0) ** 2
    wx = max(1, int(round(2.0 * nsig * w0 / dx)))
    wy = max(1, int(round(2.0 * nsig * w0 / dyg)))
    amp = np.sqrt(np.maximum(uniform_filter(a2, size=(wy, wx),
                                            mode='constant'), 0.0))
    sub = amp[np.ix_(np.arange(0, Ny, dq_step), np.arange(0, Nx, dq_step))]
    return (sub > frac * float(amp.max() + 1e-300)).ravel()


def _gabor_coeff(u0, qx, qy, px, py, x0, y0, dx, dyg, w0, k, Ag, nsig):
    coeff = _kernels()[0]
    cr = np.zeros((qx.shape[0], px.shape[0]))
    ci = np.zeros((qx.shape[0], px.shape[0]))
    coeff(np.ascontiguousarray(u0.real), np.ascontiguousarray(u0.imag),
          qx, qy, px, py, x0, y0, dx, dyg, w0, k, Ag, nsig, cr, ci)
    return cr + 1j * ci


def _gabor_coeff_sep(u0, qx, qy, pv, x0, y0, dx, dyg, w0, k, Ag, nsig):
    """Separable Gabor analysis over the FULL tensor momentum grid ``pv (x) pv``
    (``ip = a*n_p + b``).  Numerically identical to :func:`_gabor_coeff` on that
    grid (ULP-level) at ~``n_p`` x less work.  Precomputes the shared Gaussian /
    phase tables (``dxr`` depends only on ``m = j - qix``, so they are the same
    for every launch lattice point) and dispatches the separable kernel."""
    coeff_sep = _kernels()[2]
    n_p = pv.shape[0]
    Np = n_p * n_p
    Nq = qx.shape[0]
    R = nsig * w0
    inv2w2 = 1.0 / (2.0 * w0 * w0)
    moff = int(R / dx) + 1
    loff = int(R / dyg) + 1
    marr = np.arange(-moff, moff + 1) * dx           # dxr for each m
    larr = np.arange(-loff, loff + 1) * dyg          # dy for each l
    gx = np.exp(-(marr ** 2) * inv2w2)
    gy = np.exp(-(larr ** 2) * inv2w2)
    phx = k * np.outer(marr, pv)                     # (2moff+1, n_p): k*dxr*pv[b]
    phy = k * np.outer(larr, pv)
    Exr = np.cos(phx)            # exp(-i k pv dxr): real / imag
    Exi = -np.sin(phx)
    Eyr = np.cos(phy)
    Eyi = -np.sin(phy)
    # integer lattice indices: the launch lattice is on-grid (cxq = x0 + qix*dx)
    qix = np.rint((qx - x0) / dx).astype(np.int64)
    qiy = np.rint((qy - y0) / dyg).astype(np.int64)
    cr = np.zeros((Nq, Np))
    ci = np.zeros((Nq, Np))
    coeff_sep(np.ascontiguousarray(u0.real), np.ascontiguousarray(u0.imag),
              qx, qy, qix, qiy, x0, y0, dx, dyg, w0, k, Ag, nsig, n_p, moff,
              loff, gx, gy, Exr, Exi, Eyr, Eyi, cr, ci)
    return cr + 1j * ci


def _reconstruct_into(outr, outi, Qx, Qy, Px, Py, W, x0, y0, dx, dyg, Ny, Nx,
                      w0, k, Ag, nsig, sep=False):
    """Scatter this batch of beamlets into the EXISTING ``outr``/``outi``
    accumulators (the scatter kernel does ``+=``).  Lets the transport chunk the
    momentum swarm and add each chunk's contribution in place -- the memory
    lever.  ``sep=True`` uses the faster recurrence scatter kernel (ULP-identical
    to the direct one)."""
    scatter = _kernels()[3] if sep else _kernels()[1]
    scatter(Qx.ravel(), Qy.ravel(), Px.ravel(), Py.ravel(),
            np.ascontiguousarray(W.real).ravel(),
            np.ascontiguousarray(W.imag).ravel(),
            x0, y0, dx, dyg, Ny, Nx, w0, k, Ag, nsig, outr, outi)


def _default_p_max(prescription, wavelength, powerless_uncapped=False):
    """Momentum half-range from the system NA (falls back to a moderate cone).

    ``powerless_uncapped=True`` (the momentum-sizing caller) returns ``np.inf``
    for a power-less prescription so no NA cap is imposed; the NA-*estimate*
    callers leave it False and keep the small-NA floor (see below)."""
    try:
        from ..raytrace import system_abcd_prescription  # noqa: F401
    except ImportError:
        return 0.15
    # aperture radius / effective focal length ~ marginal-ray NA; pad x1.6.
    # Narrow catch (not bare Exception): a malformed prescription surfaces as a
    # LookupError (missing key/index), a TypeError/ValueError (bad numeric), an
    # AttributeError (wrong object), or an ArithmeticError (degenerate efl) -- any
    # of which falls back to the moderate cone; anything else is a real bug and
    # propagates.
    try:
        semis = [float(s.get('semi_diameter', 0.0))
                 for s in prescription.get('surfaces', [])]
        ap = prescription.get('aperture_diameter', 0.0)
        r = max([ap / 2.0] + semis) if (semis or ap) else 0.0
        efl = abs(float(system_abcd_prescription(prescription, wavelength)[3]))
        if not np.isfinite(efl):
            # Power-less prescription (flat plate / free space): the marginal-ray
            # NA is 0, so a physical NA cap is meaningless and truncates a
            # wide-angle free-space beam (audit S2-6).  The momentum-sizing caller
            # asks for NO cap (np.inf) so p_max follows the field's own angular
            # content; the NA-estimate callers keep the small-NA floor (0.05).
            return np.inf if powerless_uncapped else 0.05
        na = (r / efl) if (r > 0 and efl > 0) else 0.1
        return float(min(0.6, max(0.05, 1.6 * na)))
    except (LookupError, TypeError, ValueError, AttributeError,
            ArithmeticError):
        return 0.15


_DP_TARGET = 0.008          # auto momentum spacing (direction cosine); see below

#: The auto momentum spacing is also bounded by the beamlet width:
#: ``dp <= wavelength / (_DP_REPLICA_FACTOR * w0)``.  WHY: a uniform momentum
#: sum of spacing ``dp`` makes the reconstruction periodic in position with
#: period ``wavelength / dp`` (Poisson summation); each beamlet then carries
#: replicas that far away, weighted by its own Gaussian profile
#: ``exp(-x^2 / (2 w0^2))`` in both the analysis and the synthesis (their
#: overlap at a separation ``L`` is ``exp(-L^2 / (4 w0^2))``), i.e. by
#: ``exp(-(wavelength / (dp w0))^2 / 4)``.  A replica level ``eps`` needs
#: ``wavelength / (dp w0) >= 2 sqrt(ln(1 / eps))``: 6.8 for ``eps = 1e-5``.
#: The fixed 0.008 alone left that ratio at 2.9-3.8 on coarse grids
#: (``w0 = 5 dx`` of 40-50 um at 1 um): ONE Gaussian beam tilted by 10 mrad
#: through a low-NA singlet came back 0.054-0.139 relative L2 off, silently,
#: and 15-20 mrad was refused by the gain guard.  MEASURED (w 150 um, 96 x 10
#: and 128 x 8 um, read 5 mm past the lens, against the split-step element
#: plus the exact angular spectrum): ratio 2.9-3.8 -> 0.054-0.139; 4.8-6.4
#: -> 1.1e-3..8.6e-3; >= 6.9 -> <= 7e-4 at every tilt 0-15 mrad.  Fine grids
#: (``w0 < 18 wavelengths``) keep the 0.008 spacing, unchanged.
_DP_REPLICA_FACTOR = 2.0 * math.sqrt(math.log(1e5))
_PMAX_BEAMLET_C = 3.0       # p_max completeness floor = C/(k*w0) (beamlet momentum
#                             width); C~2-3 keeps the t=0 identity power >0.99

# H5 (near-collimated input through strong focusing): when the beamlet
# completeness floor is far ABOVE the field's real angular content, flooring
# p_max at it launches excess-momentum beamlets that a strong lens sprays into a
# halo of radius ~efl*p_max, corrupting the SHAPE (not just the scale).  Above
# this floor/content ratio, size p_max to the field content (x the tail factor)
# instead, and recover the beamlet-completeness energy by output power
# normalization (auto-enabled on that path).
_PMAX_CONTENT_OVERRIDE_RATIO = 10.0   # floor/content above this -> content-size p_max
_PMAX_CONTENT_TAIL = 3.0              # spectral tail factor on the content-sized p_max

# Default FGA memory budget (H4a): when the caller leaves ``mem_budget_mb``
# unset, default it to this fraction of the available RAM budget (floored) so
# the byte-identical position-lattice chunk loop engages for a large aperture
# instead of a single huge (Nq, Np) allocation that OOMs.
_DEFAULT_MEM_BUDGET_FRAC = 0.25
_DEFAULT_MEM_BUDGET_FLOOR_MB = 1000.0

# Per-lattice-point transient ray-trace memory (H4b).  The finite-difference
# ``ray_transfer_jacobian`` threads a bundle of ``_FD_BUNDLE_RAYS`` rays (base +
# +/-h in x, y, ux, uy) through the whole system and assembles the 4x4 Jacobian,
# peaking at ~3.2 kB per base lattice point (measured, few-surface conic lens) --
# the old flat 500 B trace term under-counted this ~6x, so a ``mem_budget_mb``
# did NOT bound the FD peak (measured 6000 MB budget -> ~60 GB).  The analytic
# (single forward-AD dual ray) Jacobian threads ``_ADRT_DUAL_SLOTS`` value/deriv
# slots, ~1.8 kB/point.  Sizing the chunk with the ACTUAL per-point trace cost
# makes the budget honored on both paths.
_FD_BUNDLE_RAYS = 9         # base + +/-h in x, y, ux, uy (finite-difference bundle)
_ADRT_DUAL_SLOTS = 5        # analytic forward-AD ray: value + d/d(x, y, ux, uy)
_TRACE_STATE_BYTES = 360.0  # per-point ray state threaded through the system (measured)

# Fixed full-grid array floor for the memory estimate (C2): the per-pixel
# bytes of the persistent + peak-transient grid arrays that do NOT shrink with
# the swarm chunking -- input field (complex128, 16 B) + outr/outi accumulators
# (2x float64, 16 B) + the returned complex output (16 B).  ~48 B/px reproduces
# the H8 empirical "~40 GB raw grid arrays at N=28672" (822 Mpx x 48 B ~ 39 GB);
# the vector path carries two input fields, hence x2.
_FGA_GRID_BYTES_PER_PX_SCALAR = 48.0

# Gabor-window pool for the memory estimate (audit P9).  ``nsig`` sets the
# truncation radius ``R = nsig * w0`` of the Gabor analysis/synthesis window,
# which fixes the half-width of the window in samples,
# ``m = int(R / dx) + 1``.  Two allocations scale with that half-width and
# with NOTHING else in the model, so ``nsig`` is exactly the knob that moves
# them:
#
#   * the SHARED separable tables built once per call by
#     :func:`_gabor_coeff_sep` -- ``gx`` / ``gy`` (length ``2m+1``) plus the
#     phase tables ``Exr``/``Exi``/``Eyr``/``Eyi`` of shape ``(2m+1, n_p)``.
#     The build also holds ``phx`` / ``phy`` and the ``np.sin`` / unary-negate
#     temporaries at peak, so the count is calibrated rather than derived:
#     ``_GABOR_TABLES_PER_AXIS`` arrays of ``(2m+1) * n_p`` float64 per axis.
#     MEASURED by tracemalloc on the peak DELTA between nsig=3 and nsig=12
#     (the nsig-independent ``ascontiguousarray(u0.real/.imag)`` copies and
#     the njit compilation cancel in the delta): 54.72 kB at both N=128 and
#     N=256 (dx=3 um, w0=5*dx, n_p=9), i.e. 8.44 table-equivalents across the
#     two axes -> 4.22 per axis, so 4.25 is the calibrated, slightly
#     conservative value (model 55.08 kB, 0.7% high);
#   * the per-thread inner-x workspace ``ixr`` / ``ixi`` of shape
#     ``(nrow, n_p)`` float64 inside the ``prange`` body of ``_coeff_sep``,
#     with ``nrow <= 2*int(R/dy) + 3``.  numba's ``parallel=True`` gives each
#     worker its own, so it multiplies by the thread count.
#
# The direct (non-separable, ``n_p < 5``) kernel accumulates into scalars and
# allocates nothing window-sized, so this pool is zero there.
_GABOR_TABLES_PER_AXIS = 4.25     # measured (see above), per axis
_GABOR_WORKSPACE_ARRAYS = 2.0     # ixr + ixi, per numba worker


def _fga_numba_threads():
    """Worker count numba's ``prange`` will use (for the P9 window-pool term).

    Reads numba's own configured thread count when numba is importable so the
    estimate matches the run; falls back to ``os.cpu_count()`` (numba's own
    default) when it is not, so the estimate stays available on a
    numba-less box.
    """
    try:
        import numba
        return max(1, int(numba.get_num_threads()))
    except (ImportError, AttributeError, RuntimeError, ValueError):
        # ImportError: numba absent.  AttributeError: an old / stub numba
        # without the threading-layer API.  RuntimeError / ValueError:
        # numba present but its threading layer failed to initialise.
        import os
        return max(1, int(os.cpu_count() or 1))


def _fga_gabor_window_bytes(nsig, w0, dx, dyg, n_p, use_sep, cfull_mult=1.0,
                            n_threads=None):
    """Peak bytes of the ``nsig``-sized Gabor-window pool (audit P9).

    ``nsig`` was documented on :func:`fga_memory_estimate` as "as on
    :func:`apply_real_lens_fga`" but was never read, while the real path reads
    it six times -- so the estimate was invariant to a 12x change in the
    window radius.  This is the term that makes it live.  Returns 0.0 on the
    direct (non-separable) kernel, which allocates nothing window-sized.
    """
    if not use_sep:
        return 0.0
    R = float(nsig) * float(w0)
    mx = int(R / float(dx)) + 1
    my = int(R / float(dyg)) + 1
    npf = float(n_p)
    tables = _GABOR_TABLES_PER_AXIS * 8.0 * npf * ((2 * mx + 1) + (2 * my + 1))
    threads = _fga_numba_threads() if n_threads is None else int(n_threads)
    workspace = (_GABOR_WORKSPACE_ARRAYS * 8.0 * npf
                 * (2 * my + 3) * threads)
    return float(cfull_mult) * (tables + workspace)


# Lever #3 (coarse-lattice trace + interpolation) tunables.
_COARSE_INTERP_ORDER = 3    # cubic map_coordinates upsample (opd ~2e-5 waves, well
#                             under the ~1e-3 FGA floor; ~2x faster than quintic)
_RIM_CELLS = 3              # dilation (coarse cells) of the vignetting boundary
_COARSE_SUPP_FRAC = 1e-3    # rim direct-trace only where windowed |u0| is >= this


def _analytic_jacobian_applies(surfaces):
    """True when EVERY surface is inside
    :func:`~lumenairy.raytrace.differential.ray_transfer_jacobian_analytic`'s
    own domain -- a rotationally-symmetric conic, with or without an even-power
    aspheric departure, and with no field-frame coordinate break.

    It mirrors that primitive's guard term for term, so the two agree on every
    prescription: the analytic ``_adrt_step`` reads ``radius`` / ``conic`` /
    ``aspheric_coeffs``, all rotationally symmetric, and a biconic
    (``radius_y`` / ``conic_y`` / ``aspheric_coeffs_y``), a freeform, or a
    field-frame ``field_decenter`` / ``field_tilt`` / ``field_sag_callable``
    breaks that symmetry.  Keeping the two predicates identical is what lets
    this module DISPATCH on a predicate where
    :mod:`lumenairy.propagators.gbd`'s ``jacobian='auto'`` dispatches on the
    primitive's own ``NotImplementedError``: a surface the primitive rejects
    never reaches it from here, so there is no call-time raise to catch.

    ``_is_all_conic`` is a back-compat alias for this predicate."""
    for s in surfaces:
        _ff = (getattr(s, 'field_sag_callable', None) is not None
               or (getattr(s, 'field_decenter', None) is not None
                   and tuple(float(v) for v in s.field_decenter) != (0.0, 0.0))
               or (getattr(s, 'field_tilt', None) is not None
                   and tuple(float(v) for v in s.field_tilt) != (0.0, 0.0)))
        if (getattr(s, 'freeform', None)
                or getattr(s, 'radius_y', None) is not None
                or getattr(s, 'conic_y', None) is not None
                or getattr(s, 'aspheric_coeffs_y', None) is not None
                or _ff):
            return False
    return True


_is_all_conic = _analytic_jacobian_applies   # back-compat alias


def _pick_ray_transfer(surfaces, exact):
    """Differential ray-transfer Jacobian primitive (lever #1).  ``exact=True``
    uses the truncation-free analytic (forward-mode-AD) Jacobian when every
    surface is inside that primitive's domain -- exact vs the finite-difference
    ~1e-8, pure NumPy, ~1.2x faster on a large aperture AND ~5x lighter (one
    traced ray vs the FD 9-ray bundle, so a large-N full trace fits a memory
    budget the FD path OOMs -- H4c).  Falls back to the FD primitive whenever
    :func:`_analytic_jacobian_applies` is False -- a freeform, a biconic or a
    field-frame coordinate break -- and when ``exact=False``.  ``exact=None``
    (the default) AUTO-selects: analytic where it applies, FD otherwise.

    A rotationally-symmetric EVEN-ASPHERIC prescription is inside the analytic
    domain (the conic root seeds a differentiated Newton refinement onto
    ``conic + polynomial``), so it takes the analytic primitive here.  The
    ``1.2x`` above is the CONIC class, which runs the numba kernel; an aspheric
    surface takes the primitive's ``_AdrtDual`` path instead (the kernel's
    inlined conic primitives carry no polynomial departure), measured ~2x
    SLOWER per call than the FD bundle on a 4001-ray A4 trace.  What the
    aspheric class buys is accuracy and memory, not time: the two primitives'
    base rays agree to 3.5e-16 relative while their Jacobians differ by 2.4e-09,
    which is the FD central-difference truncation at the shipped steps and which
    the analytic side does not have, at N traced rays rather than 9N."""
    from ..raytrace.differential import (
        ray_transfer_jacobian,
        ray_transfer_jacobian_analytic,
    )
    applies = _analytic_jacobian_applies(surfaces)
    if exact is None:
        exact = applies         # H4c: default to the analytic Jacobian when it applies
    if not exact or not applies:
        return ray_transfer_jacobian
    return ray_transfer_jacobian_analytic


# Lever #2: cross-call cache of the FIELD-INDEPENDENT coarse pre-trace (the
# per-momentum coarse ray-data grids + coarse alive masks depend only on the
# geometry, not on the input field), so a repeated propagation through the SAME
# optics -- e.g. a design / optimization loop that varies only the field -- reuses
# it.  Opt-in (``cache_trace``); bounded, FIFO-evicted; each entry is the coarse
# swarm (~ full swarm / coarse_stride^2), so keep the bound small.  MEASURED
# footprint (G1 cache audit, 2026-07-19; per-momentum grids (7, N//stride,
# N//stride) float64 + bool alive, Np momenta): at coarse_stride=3, Np=49 the
# entry is ~311 MB at N=2048 and ~1.25 GB at N=4096, so the FIFO bound of 2 caps
# the retained coarse cache at ~0.6 GB / ~2.5 GB respectively.  Drain any time
# with clear_coarse_trace_cache() / clear_asm_caches() (registered below).
_COARSE_CACHE: Dict[Any, Any] = {}
_COARSE_CACHE_MAX = 2
# Thread-safety lock for ``_COARSE_CACHE``.  The
# read (``get``) -> ``_coarse_cache_put`` (len-check -> pop -> __setitem__)
# sequence is a read-modify-write two threads propagating through the SAME
# optics could tear.  Follows the ``_THROUGH_FOCUS_SCAN_JAX_CACHE_LOCK``
# precedent in :mod:`analysis.through_focus`.  Lock-scope discipline: the
# expensive per-momentum coarse trace runs OUTSIDE the lock so a concurrent
# cache hit on a different key isn't blocked on it (mirrors the jit-compile
# discipline of the through-focus lock).
_COARSE_CACHE_LOCK = threading.Lock()


def clear_coarse_trace_cache() -> None:
    """Drop every cached FGA coarse pre-trace (lever #2).

    Forces the next ``cache_trace=True`` propagation to recompute the
    field-independent coarse ray-data grids from scratch.  Use in unit
    tests that pin cache mechanics or in long-running pipelines that want
    to release the retained coarse swarms.
    """
    with _COARSE_CACHE_LOCK:
        _COARSE_CACHE.clear()


# Enroll the coarse-trace clearer with the central
# registry at import time so ``clear_all_registered_caches`` drains it (the
# v4.16.1 enrollment meta-pin requires every module-level ``_*_CACHE`` to be
# registered).  Late-binding closure preserves ``mock.patch.object`` test
# semantics (mirrors the through_focus / propagation enrollment pattern).
try:
    import sys as _sys

    from .._cache_registry import register_cache_clearer as _register_cache_clearer
    _this_mod = _sys.modules[__name__]
    _register_cache_clearer(
        'fga_coarse_trace',
        lambda: getattr(_this_mod, 'clear_coarse_trace_cache')(),
    )
except ImportError:
    pass


def _coarse_geom_key(surfs, wavelength, Nx, Ny, dx, dyg, dq_step, coarse_stride,
                     px, w0, z_image):
    """Hashable identity of the FIELD-INDEPENDENT coarse pre-trace (surfaces +
    grid + momentum lattice + frozen width + image leg).  Two calls with equal
    keys produce identical coarse grids/alive, so the trace is reusable."""
    surf_key = tuple((float(getattr(s, 'radius', np.inf)),
                      float(getattr(s, 'conic', 0.0)),
                      float(getattr(s, 'thickness', 0.0)),
                      str(getattr(s, 'glass', getattr(s, 'material', ''))),
                      str(getattr(s, 'aspheric_coeffs', None)),
                      float(getattr(s, 'semi_diameter', 0.0) or 0.0))
                     for s in surfs)
    return (surf_key, float(wavelength), int(Nx), int(Ny), float(dx), float(dyg),
            int(dq_step), int(coarse_stride), int(px.size), float(px[0]),
            float(px[-1]), float(w0), float(z_image))


def _coarse_cache_put(key, val):
    with _COARSE_CACHE_LOCK:
        if len(_COARSE_CACHE) >= _COARSE_CACHE_MAX:
            _COARSE_CACHE.pop(next(iter(_COARSE_CACHE)))    # FIFO evict oldest
        _COARSE_CACHE[key] = val


def _field_angular_content(E_in, dx, dyg, wavelength, frac=0.999):
    """Half-range (direction cosine) of the field's angular spectrum holding
    ``frac`` of the energy.  ``p_max`` must COVER the field's real angular
    content -- a diverging / structured field carries content well beyond
    ``p=0`` (~ its divergence half-angle), a collimated beam ~0.  Momenta the
    field does NOT contain get a ~zero Gabor coefficient, so sizing ``p_max`` to
    the field (not to an over-wide fixed cone) keeps the momentum quadrature
    matched to the field."""
    E = np.asarray(E_in)
    ny, nx = E.shape
    P = np.abs(np.fft.fft2(E)) ** 2
    px = np.fft.fftfreq(nx, dx) * wavelength                # p_x direction cosine
    py = np.fft.fftfreq(ny, dyg) * wavelength
    PX, PY = np.meshgrid(px, py)
    pr = np.sqrt(PX ** 2 + PY ** 2).ravel()
    Pf = P.ravel()
    tot = float(Pf.sum())
    if not np.isfinite(tot) or tot <= 0.0:
        return 0.0
    order = np.argsort(pr)
    cum = np.cumsum(Pf[order]) / tot
    return float(pr[order][min(int(np.searchsorted(cum, frac)), pr.size - 1)])


#: Beamlet width rule (one helper, :func:`_beamlet_width`, for every FGA
#: entry).  WHY NOT THE PIXEL: the released width was ``5 dx``, so refining the
#: grid shrank the beamlets, and once a beamlet's Rayleigh range
#: ``pi w0^2 / wavelength`` fell well below the optical path it travels the
#: frozen frame lost power -- a centred w 150 um beam through a low-NA singlet,
#: 5 mm downstream, came back 1.2e-3 / 1.0e-2 / 0.131 (P 0.78) relative L2
#: off on 128 x 8 / 192 x 5.3 / 256 x 4 um, silently; a fixed 40 um width
#: gave 1.2e-3 on all three.  The width is now MATCHED to the optics: its
#: Rayleigh range equals ``_FGA_W0_MATCH_RATIO`` times the optical path ``L``
#: (each gap's thickness over its index, air gaps included, plus the output
#: distance) -- measured error plateau at 0.7-2 x L on the lens at 5 and
#: 15 mm, the exit plane and a stronger lens -- floored at the released
#: ``5 dx``.  The floor is a COMPATIBILITY floor (where it binds the output
#: is bitwise the released one); 2-2.5 dx measured as accurate.
_FGA_W0_FLOOR_FACTOR = 5.0
_FGA_W0_MATCH_RATIO = 2.0
#: A PRIORI guard: the beamlet Rayleigh range over the optical path below
#: which the frame is refused (``on_beamlet_width``) -- set from the measured
#: error against that ratio (see :func:`_beamlet_width`).
_FGA_ZR_RATIO_MIN = 0.5


def _fga_optical_path(prescription, wavelength, z_image):
    """``L``: each gap's thickness over the index after its surface, plus the
    output distance (the path a beamlet travels)."""
    from ..glass import get_glass_index
    L = float(z_image)
    surfs = prescription.get('surfaces') or []
    for i, t in enumerate(prescription.get('thicknesses') or []):
        n = 1.0
        if i < len(surfs) and isinstance(surfs[i], dict):
            try:
                n = float(np.real(get_glass_index(surfs[i].get('glass_after'),
                                                  wavelength)))
            except (KeyError, ValueError, TypeError):
                n = 1.0
        L += float(t) / max(n, 1.0)
    return L


def _stated_grid_spacing(p_max, n_p):
    """The momentum spacing ``2 p_max / (n_p - 1)`` of a grid the caller
    stated in full (both ``p_max`` and ``n_p``), else ``None``."""
    if p_max is None or n_p is None or int(n_p) < 2:
        return None
    return 2.0 * float(p_max) / (int(n_p) - 1)


def _beamlet_width(prescription, wavelength, dx, dyg, z_image, *,
                   w0_factor=None, w0=None, on_beamlet_width='error',
                   fn='apply_real_lens_fga', p_max=None, n_p=None):
    """The beamlet width ``w0`` of every FGA entry (see
    ``_FGA_W0_MATCH_RATIO``): a caller's ``w0`` or ``w0_factor`` (times
    ``sqrt(dx dy)``) is honoured; otherwise the width whose Rayleigh range is
    ``_FGA_W0_MATCH_RATIO`` times the optical path, floored at
    ``_FGA_W0_FLOOR_FACTOR sqrt(dx dy)``.  When the caller states the momentum
    grid (``p_max`` and ``n_p``) but not the width, the automatic width also
    meets that grid's replica condition: it is capped at
    ``wavelength / (_DP_REPLICA_FACTOR dp)`` (still floored at
    ``_FGA_W0_FLOOR_FACTOR sqrt(dx dy)``; a grid too coarse even there is
    refused by :func:`_judge_stated_momentum_grid`).  Every width -- matched,
    capped, floor or the caller's -- is judged by the same a-priori guard on
    the Rayleigh-range ratio and recorded (width, source, ratio)."""
    from .._guards import guard_policy
    pitch = math.sqrt(float(dx) * dyg)
    L = _fga_optical_path(prescription, float(wavelength), z_image)
    if w0 is not None:
        width, source = float(w0), 'caller (w0)'
    elif w0_factor is not None:
        width, source = float(w0_factor) * pitch, 'caller (w0_factor)'
    else:
        floor = float(_FGA_W0_FLOOR_FACTOR) * pitch
        matched = (math.sqrt(_FGA_W0_MATCH_RATIO * float(wavelength) * L
                             / math.pi) if L > 0.0 else 0.0)
        if matched > floor:
            width, source = matched, 'matched'
        else:
            width, source = floor, 'floor'
        dp = _stated_grid_spacing(p_max, n_p)
        if dp is not None and dp > 0.0 and source == 'matched':
            cap = float(wavelength) / (_DP_REPLICA_FACTOR * dp)
            if cap < width:
                if cap > floor:
                    width, source = cap, 'capped by the stated momentum grid'
                else:
                    width, source = floor, 'floor'
    zr = math.pi * width * width / float(wavelength)
    ratio = zr / L if L > 0.0 else float('inf')
    _fpr.note_resolved(fga_w0=width, fga_w0_source=source,
                       fga_optical_path=L, fga_rayleigh_ratio=ratio)
    pol = guard_policy('on_beamlet_width', on_beamlet_width or 'error', fn)
    fired = ratio < _FGA_ZR_RATIO_MIN
    msg = None
    if fired:
        msg = (f"{fn}: beamlet width {width * 1e6:.3g} um ({source}) has a "
               f"Rayleigh range {zr * 1e3:.3g} mm, only {ratio:.3g} of the "
               f"optical path it travels ({L * 1e3:.3g} mm; limit "
               f"{_FGA_ZR_RATIO_MIN:g}).  Frozen beamlets that narrow spread "
               f"out of the frame and the answer loses power and shape "
               f"(measured: ratio 0.2 -> 0.13 relative L2 with 22 % of the "
               f"power lost, 0.35 -> 1 %).  Leave w0 / w0_factor unset (the "
               f"width is then matched to the optics) or pass a wider one.  "
               f"on_beamlet_width='warn' / 'ignore' runs anyway.")
    _fpr.note_guard('fga:beamlet_width', fired=bool(fired), disposition=pol,
                    value=ratio, threshold=_FGA_ZR_RATIO_MIN, where=fn,
                    message=msg)
    if fired and pol == 'error':
        raise _GuardRefusal(msg)
    if fired and pol == 'warn':
        warnings.warn(msg, RuntimeWarning, stacklevel=3)
    return width


#: The position-lattice stride (beamlet-centre spacing) when the caller does
#: not state ``dq_step``: ``_FGA_SPACING_FRACTION`` of the beamlet width, in
#: whole pixels along the coarser axis, at least 2.  Where the width floor
#: ``5 dx`` binds (any width under 10 px) the stride is the published 2 px
#: and the output bitwise the published one.  ORIGIN: the largest of 0.40 /
#: 0.35 / 0.30 / 0.25 / 0.20 at which every measured row is within
#: max(2e-3, 1.25 x its error at 0.20).  Rows: a w 150 um Gaussian at 1 um
#: through an R +-20 mm N-BK7 singlet read the given distance past it,
#: relative L2 against the split-step element plus the exact angular
#: spectrum on a grid zero-padded 4x (the last row: a w 61 um beam at the
#: exit plane of an R +-50 mm singlet against its complex-q law).  The
#: matched width grows with the distance (141 um at 30 mm, 184 um at 52 mm),
#: and the stride with it:
#:
#:   row (128 x 8 um, 2.5 mm stop)         0.40     0.35     0.30     0.20
#:   10 mm                                 2.38e-3  2.39e-3  2.39e-3  2.36e-3
#:   30 mm                                 3.83e-3  9.53e-4  1.03e-3  7.90e-4
#:   40 mm                                 1.86e-2  2.56e-3  1.22e-3  5.30e-4
#:   48 mm                                 1.60e-2  2.50e-3  1.91e-3  1.44e-3
#:   52 mm                                 5.79e-2  1.52e-2  2.17e-3  2.18e-3
#:   astigmatic singlet (R_y 30 mm), 52 mm 4.22e-2  1.08e-2  8.88e-4  7.85e-4
#:   0.9 mm stop, 5 mm, 256 x 4 um         7.67e-4  7.21e-4  7.47e-4  7.17e-4
#:   the same, 0.5 wave SA + 10 mrad       1.18e-3  1.12e-3  1.14e-3  1.14e-3
#:   thick-singlet q law, 256 x 2 um       4.15e-4  4.15e-4  2.45e-4  2.12e-4
#:
#: 0.40 fails from 30 mm on, 0.35 from 40 mm on; 0.30 passes every row (its
#: worst, 2.39e-3 at 10 mm, does not depend on the spacing: 2.36e-3 at 0.20).
#: The cost: the beamlet count is 1.96x that of 0.40 at the median row,
#: 2.25x at most.  The momentum replica bound ``exp(-(pi w0 / dq)^2)`` would
#: allow 0.93 w0 at 1e-5, so it is not what limits the stride.
_FGA_SPACING_FRACTION = 0.30


def _lattice_stride(w0, dx, dyg, dq_step=None):
    """The position-lattice stride in pixels (see ``_FGA_SPACING_FRACTION``):
    a stated ``dq_step`` is honoured unchanged; otherwise the fraction of the
    beamlet width in whole pixels of the coarser axis, at least 2.  Recorded
    as ``fga_dq_step`` with its source ('default' or 'stated')."""
    if dq_step is not None:
        stride, source = int(dq_step), 'stated'
    else:
        pix = max(float(dx), float(dyg))
        # the small offset keeps a whole product (0.3 x 10 px = 3) whole
        # against float rounding
        stride = max(2, int(math.floor(_FGA_SPACING_FRACTION * float(w0) / pix
                                       + 1e-9)))
        source = 'default'
    _fpr.note_resolved(fga_dq_step=stride, fga_dq_step_source=source)
    return stride


def _beamlet_frame(prescription, wavelength, dx, dyg, z_image, *,
                   w0_factor=None, w0=None, dq_step=None,
                   on_beamlet_width='error', fn='apply_real_lens_fga',
                   p_max=None, n_p=None):
    """``(w0, dq_step)`` of every FGA entry: the beamlet width
    (:func:`_beamlet_width`, judged and recorded; ``p_max`` / ``n_p`` are
    the caller's, for the stated-grid cap) and the lattice stride tied to it
    (:func:`_lattice_stride`)."""
    width = _beamlet_width(prescription, wavelength, dx, dyg, z_image,
                           w0_factor=w0_factor, w0=w0,
                           on_beamlet_width=on_beamlet_width, fn=fn,
                           p_max=p_max, n_p=n_p)
    return width, _lattice_stride(width, dx, dyg, dq_step)


def _judge_stated_momentum_grid(wavelength, w0, p_max, n_p, on_beamlet_width,
                                fn):
    """Refuse (policy ``on_beamlet_width``) a momentum grid with a STATED
    ``n_p`` whose spacing ``dp = 2 p_max / (n_p - 1)`` breaks the replica
    condition ``wavelength / (dp w0) >= _DP_REPLICA_FACTOR`` at the width in
    use (see ``_DP_REPLICA_FACTOR``).  The automatic grid meets it by
    construction (:func:`_dp_target`) and an automatic width is capped to a
    fully stated grid (:func:`_beamlet_width`), so this fires only where the
    cap could not reach (the width floor binds) or the caller stated the width
    too.  MEASURED (guards on 'warn'; against the exact angular spectrum on a
    grid zero-padded 4x, or the split-step element): ratio 3.53 -> 8.5e-2
    relative L2 (P 1.006) on a wide diverging cone 200 um past a flat plate;
    3.15 -> 0.19 and 2.63 -> 0.49 on a w 150 um beam 5 mm past a low-NA
    singlet; 5.25 -> 2.0e-3, 5.51 -> 1.0e-3; >= 6.8 -> <= 7e-4 (the
    published floor-width runs of the same grids: 6.6e-3, 1.0e-2, 5.8e-2)."""
    from .._guards import guard_policy
    dp = _stated_grid_spacing(p_max, n_p)
    if dp is None or dp <= 0.0:
        return
    r = float(wavelength) / (dp * float(w0))
    _fpr.note_resolved(fga_momentum_replica_ratio=float(f'{r:.4g}'))
    fired = r < _DP_REPLICA_FACTOR * (1.0 - 1e-9)
    pol = guard_policy('on_beamlet_width', on_beamlet_width or 'error', fn)
    msg = None
    if fired:
        n_need = int(math.ceil(2.0 * float(p_max) * _DP_REPLICA_FACTOR
                               * float(w0) / float(wavelength))) + 1
        w_need = float(wavelength) / (_DP_REPLICA_FACTOR * dp)
        msg = (f"{fn}: the stated momentum grid (p_max {float(p_max):.3g}, "
               f"n_p {int(n_p)}: spacing {dp:.3g}) is too coarse for beamlet "
               f"width {float(w0) * 1e6:.3g} um: wavelength / (spacing x width) "
               f"= {r:.3g}, under {_DP_REPLICA_FACTOR:.3g}, so every beamlet "
               f"carries periodic replicas {float(wavelength) / dp * 1e6:.3g} um "
               f"away at {math.exp(-r * r / 4.0):.2g} of its weight (measured: "
               f"ratio 3.15 -> 0.19 relative L2, 3.53 -> 8.5e-2, 5.25 -> "
               f"2.0e-3).  Pass n_p >= {n_need} at this width, or a beamlet "
               f"width w0 <= {w_need * 1e6:.3g} um for this grid (subject to "
               f"the Rayleigh-range guard), or leave n_p unset.  "
               f"on_beamlet_width='warn' / 'ignore' runs anyway.")
    _fpr.note_guard('fga:momentum_replica', fired=bool(fired), disposition=pol,
                    value=r, threshold=_DP_REPLICA_FACTOR, where=fn,
                    message=msg)
    if fired and pol == 'error':
        raise _GuardRefusal(msg)
    if fired and pol == 'warn':
        warnings.warn(msg, RuntimeWarning, stacklevel=3)


def _dp_target(wavelength, w0):
    """The auto momentum spacing: ``_DP_TARGET`` bounded by the replica
    condition ``wavelength / (_DP_REPLICA_FACTOR w0)`` (one expression for
    every site)."""
    return min(_DP_TARGET, float(wavelength) / (_DP_REPLICA_FACTOR * float(w0)))


def _resolve_sampling(E_in, dx, dyg, wavelength, w0, prescription, p_max, n_p,
                      info=None):
    """Resolve ``(p_max, n_p)``, auto-sizing either when ``None`` so the
    phase-space swarm is MATCHED to the field: ``p_max`` covers the field's
    angular content AND each beamlet's own momentum width (for completeness),
    capped by the system NA, and ``n_p`` makes the momentum spacing
    ``dp = 2*p_max/(n_p-1)`` fine enough (``~<= _DP_TARGET``) to resolve the
    phase-space quadrature -- which is what makes FGA accurate on diverging beams
    (whose broad phase-space footprint the fixed old default under-sampled;
    leading FGA is EXACT for free space, so with dp matched a diverging beam
    reconstructs to ~round-off).  An explicit ``p_max`` / ``n_p`` is honoured.

    When a mutable ``info`` dict is passed, ``info['content_override']`` reports
    whether the H5 near-collimated content-sizing path was taken (the caller
    records it; it no longer rescales the output unless asked)."""
    content_override = False
    if p_max is None:
        na_cap = _default_p_max(prescription, wavelength, powerless_uncapped=True)
        content = _field_angular_content(E_in, dx, dyg, wavelength)
        # COMPLETENESS FLOOR (audit S2-2): the swarm must cover each beamlet's OWN
        # momentum width ~2/(k*w0), else the t=0 resolution of identity loses
        # power -- a collimated Gaussian has narrow angular CONTENT but the frozen
        # beamlet still spans +-~2/(k*w0), so the old 0.03 floor gave up to 34%
        # power deficit (while fidelity stayed ~1, a pure under-normalization).
        # Floor at _PMAX_BEAMLET_C/(k*w0) (power >0.99).  Cover the field's content
        # generously (x1.5 spectral tail; over-wide p_max is harmless at fine dp),
        # never wider than the system NA cone (x1.5; content beyond it is clipped)
        # -- but a power-less prescription (flat plate / free space) has na_cap=inf
        # so p_max follows the field's own content uncapped (audit S2-6: the NA cap
        # is physically meaningless for free space and truncated wide-angle beams).
        k = 2.0 * np.pi / wavelength
        beamlet_floor = _PMAX_BEAMLET_C / (k * w0)
        # H5: for a NEAR-COLLIMATED input the field's angular CONTENT is far below
        # the completeness floor; flooring p_max there launches excess-momentum
        # beamlets that a strong-focusing system sprays into a halo of radius
        # ~efl*p_max, corrupting the SHAPE (measured: f/5 r2m 187/304 um vs oracle
        # 65).  When floor/content exceeds _PMAX_CONTENT_OVERRIDE_RATIO, size
        # p_max to the field's own content (x tail) instead of the floor, and
        # signal the caller to power-normalize (recovering the beamlet-
        # completeness energy the floor would have supplied).  The identity /
        # diverging cases (ratio ~1-7) keep the floor path unchanged.
        if content > 0.0 and beamlet_floor > _PMAX_CONTENT_OVERRIDE_RATIO * content:
            content_override = True
            p_max = float(min(1.5 * na_cap, _PMAX_CONTENT_TAIL * content))
            warnings.warn(
                "FGA auto momentum sampling: the input is near-collimated (its "
                f"angular content {content:.3g} is <{1.0 / _PMAX_CONTENT_OVERRIDE_RATIO:.2g} "
                f"of the beamlet completeness floor {beamlet_floor:.3g}). Sizing "
                f"p_max to the field content ({p_max:.3g}) instead of the floor "
                "to avoid a spurious focused-halo artifact.  The content-sized "
                "swarm is under-complete, so neither the unscaled output's "
                "absolute power nor its shape is right (shape 0.51 relative L2 "
                "after the best complex scale on an f ~ 6 mm singlet, 5.8e-3 on "
                "f ~ 50 mm): the call is refused under every normalize_output "
                "(on_uncalibrated_scale); pass an explicit p_max at the "
                "beamlet completeness floor to choose a complete swarm.",
                RuntimeWarning, stacklevel=2)
        else:
            p_max = float(min(1.5 * na_cap, max(beamlet_floor, 1.5 * content)))
    if info is not None:
        info['content_override'] = content_override
    if n_p is None:
        # momentum SPACING (direction cosine) fine enough to converge the
        # phase-space quadrature.  Empirically ~0.008 works across beam sizes
        # (the historical diverging-beam cap was dp ~0.02-0.03, too coarse); it
        # is roughly field-independent for smooth beams -- a wide collimated beam
        # has a narrow p_max (few samples) and a small diverging beam a wider
        # p_max (more), both converging at this spacing -- so n_p scales with
        # p_max, not with the beam size.  The frame stays hugely over-complete
        # (Nyquist allows dp up to ~lambda/dq >> this).
        dp_target = _dp_target(wavelength, w0)
        n_p_want = int(np.ceil(2.0 * p_max / dp_target)) | 1
        n_p = int(min(61, max(7, n_p_want)))  # clamp: >=7 samples, <=61 (cost)
        # audit S2-15: the <=61 cap silently re-enters the under-sampled dp
        # regime for a wide p_max (p_max > ~0.24 at _DP_TARGET=0.008): after the
        # cap the ACHIEVED spacing dp = 2*p_max/(n_p-1) can exceed the target,
        # degrading the phase-space quadrature that makes FGA accurate on
        # diverging / high-NA fields (probe: fid 0.917 clamped vs 1.0000
        # unclamped).  Warn so the caller can restore dp <= target by passing an
        # explicit larger n_p (cost) or a smaller p_max, rather than trust a
        # quietly down-sampled result.
        if n_p < n_p_want:
            dp_ach = 2.0 * p_max / (n_p - 1)
            if info is not None:
                # expose the target-meeting n_p so callers / fga_memory_estimate
                # can size the exact run the clamp declined.
                info['n_p_target'] = int(n_p_want)
                info['n_p_clamped'] = int(n_p)
            if dp_ach > dp_target * (1.0 + 1e-9):
                # the momentum-swarm memory scales with Np = n_p**2, so meeting
                # the target costs (n_p_want / n_p)**2 x the swarm arrays.  Give
                # the caller the explicit n_p AND that factor so they can weigh
                # the fidelity vs cost; fga_memory_estimate turns it into an
                # absolute MB figure for their grid.
                mem_factor = (float(n_p_want) / float(n_p)) ** 2
                warnings.warn(
                    "FGA auto momentum sampling: n_p clamped to the cost cap "
                    f"({n_p}) yields dp={dp_ach:.4g} > target {dp_target:.4g} "
                    f"for p_max={p_max:.4g}; the phase-space quadrature is "
                    "under-sampled and a diverging / high-NA field may lose "
                    f"fidelity. To restore dp <= target pass n_p={n_p_want} "
                    f"(grows the momentum swarm ~{mem_factor:.1f}x in memory -- "
                    "call fga_memory_estimate(...) for the absolute MB on your "
                    "grid), or lower p_max.",
                    RuntimeWarning, stacklevel=2)
    return float(p_max), int(n_p)


def _env_mem_budget_mb():
    """Read the ``LUMENAIRY_MEM_BUDGET_MB`` environment override (C2), or
    ``None`` when unset / invalid.  A positive number pins the FGA default
    memory budget (MB) directly -- the escape hatch for a SHARED box where the
    25%-of-RAM auto-default (which sees the whole machine, not this process's
    share) is too generous.  A non-positive / unparseable value is ignored with
    a one-line warning so a typo does not silently disable the guard."""
    import os
    raw = os.environ.get('LUMENAIRY_MEM_BUDGET_MB')
    if raw is None or str(raw).strip() == '':
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        warnings.warn(
            f"LUMENAIRY_MEM_BUDGET_MB={raw!r} is not a number; ignoring it and "
            "falling back to the 25%-of-RAM FGA default.",
            RuntimeWarning, stacklevel=2)
        return None
    if not (val > 0.0):
        warnings.warn(
            f"LUMENAIRY_MEM_BUDGET_MB={raw!r} is not positive; ignoring it.",
            RuntimeWarning, stacklevel=2)
        return None
    return val


def _default_mem_budget_mb():
    """Default FGA memory budget (MB) when the caller leaves ``mem_budget_mb``
    unset (H4a): the ``LUMENAIRY_MEM_BUDGET_MB`` environment override when set
    (C2), else a fraction (``_DEFAULT_MEM_BUDGET_FRAC``) of the available RAM
    budget, floored at ``_DEFAULT_MEM_BUDGET_FLOOR_MB``.  A concrete budget lets
    the (byte-identical, max|diff|=0.0) position-lattice chunk loop engage for a
    large aperture instead of a single huge (Nq, Np) allocation that OOMs."""
    env = _env_mem_budget_mb()
    if env is not None:
        return env
    from ..memory import get_ram_budget
    mb = _DEFAULT_MEM_BUDGET_FRAC * float(get_ram_budget()) / 1e6
    return max(_DEFAULT_MEM_BUDGET_FLOOR_MB, mb)


def _fga_lattice_point_bytes(Np, cw, use_sep, cfull_mult, fd_bundle):
    """Peak transient bytes per POSITION-lattice point of the FGA swarm (H4
    memory model) -- the single source of truth shared by the chunk sizer
    (:func:`_resolve_nq_chunk`) and the public sizing helper
    (:func:`fga_memory_estimate`) so they can never drift.

    * separable coefficient array ``c_full`` -- ``cfull_mult*Np*16`` B (whole
      momentum grid for this lattice point; ``cfull_mult`` = 1 scalar, 2 for the
      vector ``Ex``/``Ey`` path);
    * beamlet transport arrays ``QX/QY/PX/PY + AW + coeff (+ Jones)`` --
      ``cw*~100`` B over the ``cw`` momenta in flight;
    * the differential ray-trace bundle: the FD Jacobian threads a
      ``_FD_BUNDLE_RAYS``-ray bundle (~3.2 kB/pt), the analytic single-ray
      Jacobian ``_ADRT_DUAL_SLOTS`` slots (~1.8 kB/pt)."""
    trace_bytes = ((_FD_BUNDLE_RAYS if fd_bundle else _ADRT_DUAL_SLOTS)
                   * _TRACE_STATE_BYTES)
    return (cfull_mult * Np * 16.0 if use_sep else 0.0) + cw * 100.0 + trace_bytes


def _chunk_from_budget(shape, dq_step, chunk, mem_budget_mb):
    """Resolve the momentum-chunk size.  An explicit ``chunk`` wins; otherwise a
    ``mem_budget_mb`` caps peak beamlet memory by sizing the chunk from the
    position-lattice count ``Nq`` (~100 B per ``(q, p)`` beamlet across the
    QX/QY/PX/PY + Gabor-coefficient + weight + scatter arrays).  Both unset ->
    the whole swarm at once."""
    if chunk is not None:
        return int(chunk)
    if mem_budget_mb is None or float(mem_budget_mb) == float('inf'):
        return None                                  # inf: no budget
    ny, nx = shape
    nq = len(range(0, nx, dq_step)) * len(range(0, ny, dq_step))
    return max(1, int(float(mem_budget_mb) * 1e6 / (nq * 100.0)))


def _refuse_negative_infinite_budget(mem_budget_mb, fn):
    """``mem_budget_mb=-inf`` has no meaning (a finite non-positive budget
    is refused by the chunk sizer as too small for one lattice point; ``inf``
    means no budget): refused by name."""
    if mem_budget_mb is not None and float(mem_budget_mb) == float('-inf'):
        raise ValueError(f"{fn}: mem_budget_mb=-inf has no meaning; pass a "
                         f"positive budget in MB, inf for no budget, or None "
                         f"for the default.")


def _resolve_nq_chunk(Nq, Np, use_sep, cw, mem_budget_mb, fn, cfull_mult=1.0,
                      fd_bundle=True):
    """POSITION-lattice (``Nq``) chunk size from ``mem_budget_mb``, or ``None`` if
    the whole lattice fits / no budget.  ``mem_budget_mb`` now bounds BOTH
    dimensions: momenta via ``cw`` and the position lattice via this chunk, so a
    large aperture runs within the budget (additive over lattice chunks) instead
    of OOMing.  Peak per lattice-chunk of size ``nqc``:

    * separable coeff array ``c_full`` -- ``cfull_mult*nqc*Np*16`` B (whole
      momentum grid; ``cfull_mult`` = 1 scalar, 2 for the vector ``Ex``/``Ey``);
    * beamlet transport arrays ``QX/QY/PX/PY + AW + coeff (+ Jones)`` --
      ``nqc*cw*~100`` B;
    * the per-momentum differential ray-trace temporaries.  ``fd_bundle=True``
      (the finite-difference Jacobian) threads a ``_FD_BUNDLE_RAYS``-ray bundle
      through the system (~``_FD_BUNDLE_RAYS*_TRACE_STATE_BYTES`` ~3.2 kB/point);
      ``fd_bundle=False`` (the analytic single-ray Jacobian) is
      ``_ADRT_DUAL_SLOTS*_TRACE_STATE_BYTES`` ~1.8 kB/point.  Counting the ACTUAL
      trace cost (not the old flat 500 B, which under-counted the FD bundle ~6x)
      is what makes ``mem_budget_mb`` HONORED on the FD path (H4b).

    Only raises if even a SINGLE lattice point exceeds the budget (absurdly tiny
    budget / huge ``n_p``) -- otherwise it always finds a workable chunk."""
    if mem_budget_mb is None or float(mem_budget_mb) == float('inf'):
        return None                                  # inf: no budget
    budget = float(mem_budget_mb) * 1e6
    per = _fga_lattice_point_bytes(Np, cw, use_sep, cfull_mult, fd_bundle)
    nqc = int(budget / per)
    if nqc < 1:
        raise MemoryError(
            f"{fn}: a single position-lattice point needs ~{per / 1e6:.2f} MB "
            f"(Np={Np}, chunk={cw}), exceeding mem_budget_mb={mem_budget_mb} MB.  "
            f"Raise the budget, lower n_p, or use a smaller momentum chunk.")
    return None if nqc >= Nq else nqc


#: Wavefront budget the FGA image leg's missing exit index is allowed to spend
#: before the prescription is refused (audit 2026-09-11 WAVE5-E, from
#: VERIFY-WP-B12 open item O-3).  One milliwave: the FGA family's own validated
#: fidelity sits at 0.997-0.999, so a systematic, pupil-varying OPL error of a
#: milliwave is the smallest thing this propagator's own oracles could see.
_FGA_IMAGE_LEG_WAVE_BUDGET = 1.0e-3

#: Floor on the resolved-index tolerance -- the noise in ``resolve_exit_index``
#: itself.  ``get_glass_index('air', lambda)`` returns EXACTLY 1.0 on this
#: registry at every wavelength measured, so any departure above a few ULP is a
#: real medium and not a resolution artefact.
_FGA_EXIT_INDEX_NOISE_FLOOR = 1.0e-12


def _immersed_exit_tolerance(wavelength, z_image,
                             waves=_FGA_IMAGE_LEG_WAVE_BUDGET):
    """The largest ``|n_exit - 1|`` the index-free image leg may carry.

    THE ONE DEFINITION of the O-3 tolerance.  All four guard sites --
    :func:`_fga_through_lens`, :func:`_fga_coarse`,
    :func:`_fga_vector_through_lens` and :func:`_caustic_zone` -- reach it
    through :func:`_require_non_immersed_exit`, and the pins read it from
    here rather than restating the arithmetic, so the derivation cannot
    change underneath a test that merely resembles it (VERIFY-WAVE5-E D3:
    rewriting this formula to drop ``z_image`` entirely left all 29 ids of
    ``tests/unit/test_wave5_e_exit_vertex_dead_rays.py`` green, because the
    pin asserted properties of its own local copy).

    DERIVATION.  Omitting the exit index from ``opd += z_image * sec`` costs
    ``|n - 1| * z_image * sec`` of optical path and therefore at least
    ``|n - 1| * |z_image| / wavelength`` waves of wavefront (``sec >= 1``).
    Setting that lower bound equal to ``waves`` and solving for ``|n - 1|``
    gives the expression below; the ``max(..., wavelength)`` clamp keeps a
    zero-length leg (``_caustic_zone``) at the budget itself rather than at
    infinity, and :data:`_FGA_EXIT_INDEX_NOISE_FLOOR` keeps an arbitrarily
    long leg above the noise of ``resolve_exit_index``.

    The returned value is TIGHT at a real image leg, not a near-unity
    courtesy: see :func:`_require_non_immersed_exit` for what it refuses.
    """
    lam = abs(float(wavelength))
    return max(_FGA_EXIT_INDEX_NOISE_FLOOR,
               float(waves) * lam
               / max(abs(float(z_image)), lam))


def _require_non_immersed_exit(surfs, wavelength, z_image, fn_name):
    """Refuse a prescription whose exit medium is not air, and return ``n_exit``.

    WHY.  Every FGA transport re-references its trace to the last surface's
    VERTEX plane (``reference='exit_vertex'``) and then adds the image-side
    free-space leg by hand::

        opd_tot = dt.opd + z_image * sqrt(1 + ux^2 + uy^2)

    ``dt.opd`` is correct in any medium -- the projection resolves ``n_exit``
    and weights the sag term with it
    (:func:`lumenairy.raytrace.differential._project_to_exit_vertex_plane`) --
    but the leg above does not, so it silently assumes the exit medium has
    index 1.  Every FGA fixture in the suite ends in air, so the asymmetry is
    unreachable today; VERIFY-WP-B12 open item O-3 asks that it be REFUSED
    rather than served silently, which is what this does.

    THE TOLERANCE IS DERIVED, not chosen.  In a medium of index ``n`` the leg's
    optical path is ``n * z_image * sec``, so omitting ``n`` costs
    ``|n - 1| * z_image * sec`` of OPL and, with ``sec >= 1``, at least
    ``|n - 1| * |z_image| / wavelength`` waves of wavefront.  The prescription
    is refused when that lower bound reaches
    :data:`_FGA_IMAGE_LEG_WAVE_BUDGET`, i.e. when

        ``|n - 1| > waves_budget * wavelength / max(|z_image|, wavelength)``

    which is computed in exactly one place,
    :func:`_immersed_exit_tolerance`.  All four guard sites reach it through
    this function, and the pins ASK that helper for the number instead of
    restating the arithmetic beside it.

    The ``max(..., wavelength)`` clamp is what makes a zero-length leg
    (``_caustic_zone``, or ``output_plane_distance=0``) still refuse a real
    immersion medium: the tolerance then floors at the budget itself, 1e-3,
    which is ~500x below any immersion medium (water 1.33, oil 1.52).

    THE FLOOR IS NOT THE TOLERANCE.  At a real image leg the tolerance is
    ``waves_budget * wavelength / |z_image|``, and it is TIGHT: at
    ``z_image = 0.35 mm``, ``lambda = 1.55 um`` it is 4.4e-06, so an exit
    medium registered as REAL AIR (n - 1 = 2.77e-4 at STP) is refused by 63x
    -- and at ``z_image = 10 mm`` by 1800x (measured 2026-09-19 by bisecting
    this guard on both builds, VERIFY-WAVE5-E sec. 6.3 / D1).  The zero-leg
    floor's 3.6x margin over STP air therefore exists ONLY at a zero-length
    leg: at every image distance the FGA actually runs, a real air index IS
    refused.  That is the wave budget working as derived -- real air over a
    0.35 mm leg costs 63 milliwaves, not one -- but it means this guard
    refuses any near-unity exit medium and not only immersion.
    ``get_glass_index('air', lambda)`` returns EXACTLY 1.0 on this registry at
    every wavelength measured, so no prescription served today is affected.
    The way out for a caller who really does want a purge gas, a registered
    air index or an index-matching fluid at n = 1.0001 is not a looser
    tolerance but the open follow-up "carry ``n_exit`` in the FGA image leg"
    (the leg becomes ``opd += n_exit * z_image * sec``), after which this
    guard is needed only for the cases the projection itself cannot resolve.

    An exit medium the glass registry cannot resolve is NOT this guard's
    diagnostic: with a FLAT last surface the projection short-circuits and
    never resolves the index at all, so raising here would refuse a
    prescription the propagator serves correctly today.  That case returns
    ``None`` and leaves the pre-existing behaviour exactly as it was.
    """
    from ..raytrace.exit_vertex import resolve_exit_index
    try:
        n_exit = float(resolve_exit_index(surfs, wavelength, fn_name=fn_name))
    except ValueError:
        return None
    lam = abs(float(wavelength))
    tol = _immersed_exit_tolerance(wavelength, z_image)
    if abs(n_exit - 1.0) > tol:
        waves = abs(n_exit - 1.0) * max(abs(float(z_image)), lam) / lam
        raise NotImplementedError(
            f"{fn_name}: the prescription's exit medium has refractive index "
            f"{n_exit!r} (surfaces[-1].glass_after), i.e. the optic is "
            f"IMMERSED (or, at a long image leg, merely has an exit index "
            f"far enough from 1 to spend the wavefront budget over that "
            f"leg).  This propagator adds its image-side leg as "
            f"opd += z_image*sqrt(1+ux^2+uy^2), which carries no exit index, "
            f"so the returned phase would be wrong by at least {waves:.3g} "
            f"waves at z_image={z_image!r} m (tolerance "
            f"{tol:.3g}, {_FGA_IMAGE_LEG_WAVE_BUDGET:g} waves).  Refusing "
            f"rather than serving it silently.  Terminate the prescription in "
            f"air -- add the immersion medium as an explicit last element -- "
            f"or use a propagator that carries the exit index through the "
            f"image leg.")
    return n_exit


def _fga_coarse(u0, dx, dyg, x0, y0, Ny, Nx, k, w0, nsig, Ag, C, kw2, surfs,
                wavelength, z_image, dq_step, px, py, n_p, Np,
                use_sep, cw, nq_chunk, coarse_stride, cache_trace=False, Cp=None):
    """Lever #3: coarse-lattice trace + spline ``map_coordinates`` interpolation.

    The ray trace is ~80% of FGA cost, and the exit-vertex map
    ``(q, p) -> (xv, yv, ux, uy, opd, a)`` is smooth and single-valued at the
    launch plane (the caustic fold is DOWNSTREAM), so trace only a
    stride-``coarse_stride`` position sub-lattice per momentum and interpolate the
    smooth ray quantities to the full lattice with an order-``_COARSE_INTERP_ORDER``
    (currently 3 = cubic; the public ``coarse_stride`` docstring and the constant
    agree -- this docstring said "order-5 (quintic)" pre-S9)
    ``scipy.ndimage.map_coordinates`` -- C-backed and grid-regular, ~3.6-5.5x
    faster than the full trace (scaling up with N).  ``AW = C*a*exp(i k opd)`` is
    reconstructed at full resolution; the oscillating ``AW`` is NEVER
    interpolated.  Validated no-loss (fid 1.0; opd ~1e-8 waves, position ~1e-9 m,
    prefactor ~1e-12 rel).  RIM: where the aperture vignettes the beam,
    interpolation across the alive/dead edge is invalid, so beamlets within a
    ``_RIM_CELLS``-cell band of a dead coarse node that ALSO carry beam support
    are traced DIRECTLY (dark exterior points interp-marked alive are harmless --
    their Gabor coefficient is ~0, so weight ~0).  Keeps the separable analysis
    and the batched numba scatter; position pruning is not applied (the coarse
    trace already visits only ``O(Nq / coarse_stride^2)`` points).

    .. versionchanged:: 5.30
        Dropped the ``coeff_frac`` parameter (audit P13): it appeared only in
        the signature and was never read in the body, so a caller's
        momentum-coefficient pruning request was silently discarded on the
        coarse path.  Momentum pruning is simply not implemented here -- the
        signature now says so.  Module-private, one call site."""
    from scipy.ndimage import (
        binary_dilation,
        distance_transform_edt,
        map_coordinates,
        uniform_filter,
    )

    from ..raytrace.differential import ray_transfer_jacobian
    M = int(coarse_stride)
    ii = np.arange(0, Nx, dq_step)
    jj = np.arange(0, Ny, dq_step)
    xs_f = x0 + ii * dx
    ys_f = y0 + jj * dyg
    nxf, nyf = xs_f.size, ys_f.size
    # coarse sub-lattice indices into the full axes (include the last so the
    # interpolation never extrapolates past the traced support)
    cix = np.unique(np.r_[np.arange(0, nxf, M), nxf - 1])
    ciy = np.unique(np.r_[np.arange(0, nyf, M), nyf - 1])
    xs_c, ys_c = xs_f[cix], ys_f[ciy]
    nxc, nyc = xs_c.size, ys_c.size
    QXc, QYc = np.meshgrid(xs_c, ys_c)
    qxc = QXc.ravel().astype(np.float64)
    qyc = QYc.ravel().astype(np.float64)
    QXf, QYf = np.meshgrid(xs_f, ys_f)         # full lattice (C-order: y outer)
    qxf = QXf.ravel().astype(np.float64)
    qyf = QYf.ravel().astype(np.float64)
    Nq = qxf.size
    # fractional coarse-index coordinate of every full grid LINE (map_coordinates)
    fx = np.interp(xs_f, xs_c, np.arange(nxc, dtype=np.float64))
    fy = np.interp(ys_f, ys_c, np.arange(nyc, dtype=np.float64))
    cxi = np.clip(np.round(fx).astype(int), 0, nxc - 1)   # nearest coarse cell
    cyi = np.clip(np.round(fy).astype(int), 0, nyc - 1)
    # beam-support mask over the full lattice (rim direct-trace only where the
    # beam lives, so the dark exterior aperture edge is never traced)
    a2 = np.abs(u0) ** 2
    wwx = max(1, int(round(2.0 * nsig * w0 / dx)))
    wwy = max(1, int(round(2.0 * nsig * w0 / dyg)))
    amp = np.sqrt(np.maximum(uniform_filter(a2, size=(wwy, wwx),
                                            mode='constant'), 0.0))
    supp2d = amp[np.ix_(jj, ii)] > _COARSE_SUPP_FRAC * float(amp.max() + 1e-300)
    pv = px[:n_p]

    # WAVE5-E / VERIFY-WP-B12 O-3: the image leg below carries no exit index.
    _require_non_immersed_exit(surfs, wavelength, z_image, '_fga_coarse')

    def _trace(qxp, qyp, pxi, pyi, pz):
        uxin = np.full(qxp.shape, pxi / pz)
        uyin = np.full(qxp.shape, pyi / pz)
        # reference='exit_vertex': the image leg below starts on the last
        # surface's VERTEX plane, which is where ``z_image`` is measured from.
        dt = ray_transfer_jacobian(qxp.copy(), qyp.copy(), uxin, uyin, surfs,
                                   wavelength, per_surface=False,
                                   reference='exit_vertex')
        uxo, uyo = dt.ux, dt.uy
        xv = dt.x + z_image * uxo
        yv = dt.y + z_image * uyo
        opd = dt.opd + z_image * np.sqrt(1.0 + uxo ** 2 + uyo ** 2)
        Ml = np.tile(np.eye(4), (qxp.shape[0], 1, 1))
        Ml[:, 0, 2] = z_image
        Ml[:, 1, 3] = z_image
        Mm = Ml @ dt.jacobian
        # ------------------------------------------------------------------
        # slope -> direction-cosine monodromy conversion (audit S2-16).
        # ------------------------------------------------------------------
        # The Herman-Kluk prefactor a = sqrt(det Z) needs the ray-transfer
        # Jacobian Mm (in SLOPE state [x, y, u, v]) expressed in DIRECTION-
        # COSINE momentum p = u / sqrt(1 + u^2 + v^2).  The exact output
        # conversion is the FULL 2x2 Jacobian
        #     d(p_x, p_y)/d(u_x, u_y)
        #       = (1 + u^2 + v^2)^-1.5 * [[1 + v^2, -u v], [-u v, 1 + u^2]],
        # and the input the analogous 2x2 d(u)/d(p).  Here we apply only its
        # ISOTROPIC (trace/2-like) part as a SCALAR -- ``go`` on the output
        # block, ``gi`` on the input block -- dropping the off-diagonal
        # ``-u v`` skew term and the diagonal ``u^2`` vs ``v^2`` anisotropy.
        # That approximation is exact on-axis and O(u^2) in the prefactor
        # otherwise, growing with NA and skew.  It is BELOW the noise of the
        # moderate-NA regime the library validates (measured FGA fidelity
        # 0.997-0.999 there); the full 2x2 upgrade would change the validated
        # high-NA prefactor and is deferred (see audit AUDIT_V5_24_2 S2-16 and
        # tests/unit/test_audit_g06_perf.py::test_s2_16_*).
        go = 1.0 / (1.0 + uxo ** 2 + uyo ** 2) ** 1.5
        gi = (1.0 + (pxi / pz) ** 2 + (pyi / pz) ** 2) ** 1.5
        a = _hk_prefactor(Mm, go, gi, kw2, dt.jacobian, z_image)
        return xv, yv, uxo, uyo, opd, a, np.asarray(dt.alive, bool)

    # ---- FIELD-INDEPENDENT coarse pre-trace (per-momentum coarse ray-data grids
    # + coarse alive masks): a pure function of the geometry, so cacheable across
    # calls (lever #2).  Grids are dead-node-filled (nearest-alive) so the interp
    # stays stable; the rim (which depends on the FIELD's support) overrides them.
    ckey = (_coarse_geom_key(surfs, wavelength, Nx, Ny, dx, dyg, dq_step,
                             coarse_stride, px, w0, z_image)
            if cache_trace else None)
    if ckey is not None:
        with _COARSE_CACHE_LOCK:
            cached = _COARSE_CACHE.get(ckey)
    else:
        cached = None
    if cached is not None:
        grids, alv_list = cached
    else:
        grids = [None] * Np                # (7, nyc, nxc) per momentum
        alv_list = [None] * Np             # coarse alive (nyc, nxc) per momentum
        for jm in range(Np):
            pxi, pyi = float(px[jm]), float(py[jm])
            pz = math.sqrt(max(1.0 - pxi * pxi - pyi * pyi, 1e-12))
            xvc, yvc, uxc, uyc, opdc, ac, alvc = _trace(qxc, qyc, pxi, pyi, pz)
            alv2 = alvc.reshape(nyc, nxc)
            stack = np.stack([xvc, yvc, uxc, uyc, opdc, ac.real, ac.imag]
                             ).reshape(7, nyc, nxc)
            if not alv2.all():
                idx = distance_transform_edt(~alv2, return_distances=False,
                                             return_indices=True)
                stack = stack[:, idx[0], idx[1]]
            grids[jm] = stack
            alv_list[jm] = alv2
        if ckey is not None:
            _coarse_cache_put(ckey, (grids, alv_list))

    # ---- FIELD-DEPENDENT rim: support-selected direct traces at the vignetting
    # boundary (cheap, O(boundary); recomputed per call from the coarse alive) ----
    rim = [None] * Np                      # (ridx, deadns, traced-values) or None
    for jm in range(Np):
        alv2 = alv_list[jm]
        if alv2.all():
            continue
        pxi, pyi = float(px[jm]), float(py[jm])
        pz = math.sqrt(max(1.0 - pxi * pxi - pyi * pyi, 1e-12))
        dfull = binary_dilation(~alv2, iterations=_RIM_CELLS)[np.ix_(cyi, cxi)]
        ridx = np.flatnonzero(dfull.ravel() & supp2d.ravel())
        deadns = np.flatnonzero(dfull.ravel() & ~supp2d.ravel())
        if ridx.size:
            rv = _trace(qxf[ridx], qyf[ridx], pxi, pyi, pz)
            rim[jm] = (ridx, deadns, rv)
        elif deadns.size:
            rim[jm] = (np.empty(0, int), deadns, None)

    # ---- reconstruct: lattice-chunk (memory) x momentum-batch (batched scatter)
    outr = np.zeros((Ny, Nx))
    outi = np.zeros((Ny, Nx))
    qbounds = ([(0, Nq)] if nq_chunk is None
               else [(s, min(s + nq_chunk, Nq)) for s in range(0, Nq, nq_chunk)])
    for qs, qe in qbounds:
        nqc = qe - qs
        # fractional coarse coords of this chunk's full-lattice points
        pidx = np.arange(qs, qe)
        iy = pidx // nxf
        ix = pidx - iy * nxf
        coords = np.vstack([fy[iy], fx[ix]])            # (2, nqc)
        c_full = (_gabor_coeff_sep(u0, qxf[qs:qe], qyf[qs:qe], pv, x0, y0, dx,
                                   dyg, w0, k, Ag, nsig) if use_sep else None)
        for cs in range(0, Np, cw):
            ce = min(cs + cw, Np)
            mm = ce - cs
            if use_sep:
                cco = c_full[:, cs:ce]
            else:
                cco = _gabor_coeff(u0, qxf[qs:qe], qyf[qs:qe], px[cs:ce],
                                   py[cs:ce], x0, y0, dx, dyg, w0, k, Ag, nsig)
            QX = np.empty((nqc, mm))
            QY = np.empty((nqc, mm))
            PX = np.empty((nqc, mm))
            PY = np.empty((nqc, mm))
            AW = np.zeros((nqc, mm), dtype=np.complex128)
            ALV = np.ones((nqc, mm), dtype=bool)
            for j in range(mm):
                jm = cs + j
                g = grids[jm]
                vals = [map_coordinates(g[t], coords, order=_COARSE_INTERP_ORDER,
                                        mode='nearest') for t in range(7)]
                xv, yv, uxo, uyo, opd = vals[0], vals[1], vals[2], vals[3], vals[4]
                a = vals[5] + 1j * vals[6]
                if rim[jm] is not None:                 # rim direct-trace overwrite
                    ridx, deadns, rv = rim[jm]
                    sel = (ridx >= qs) & (ridx < qe)
                    if sel.any():
                        loc = ridx[sel] - qs
                        rvs = tuple(v[sel] for v in rv[:6])
                        xv[loc], yv[loc] = rvs[0], rvs[1]
                        uxo[loc], uyo[loc] = rvs[2], rvs[3]
                        opd[loc] = rvs[4]
                        a[loc] = rvs[5]
                        ALV[loc, j] = rv[6][sel]
                    dsel = (deadns >= qs) & (deadns < qe)
                    if dsel.any():
                        ALV[deadns[dsel] - qs, j] = False
                invo = 1.0 / np.sqrt(1.0 + uxo ** 2 + uyo ** 2)
                QX[:, j] = xv
                QY[:, j] = yv
                PX[:, j] = uxo * invo
                PY[:, j] = uyo * invo
                cj = C if Cp is None else Cp[jm]        # per-momentum quad weight
                AW[:, j] = cj * a * np.exp(1j * k * opd)
            W = cco * AW
            W[~ALV] = 0.0
            _reconstruct_into(outr, outi, QX, QY, PX, PY, W, x0, y0, dx, dyg,
                              Ny, Nx, w0, k, Ag, nsig, sep=use_sep)
    return outr + 1j * outi


def _fga_through_lens(u0, dx, dyg, prescription, wavelength, w0, z_image,
                      dq_step, p_max, n_p, nsig, chunk=None, prune_frac=0.0,
                      coeff_frac=0.0, separable="auto", mem_budget_mb=None,
                      coarse_stride=1, exact_jacobian=None, cache_trace=False,
                      momentum_nodes=None, footprint=None, crop=0):
    """Core FGA transport through a prescription to (last vertex + z_image).

    ``crop`` (pixels): ``u0`` carries the lattice extension on each side (the
    caller crops the output back), so the footprint budget is counted against
    the inner, caller's, grid.

    ``footprint`` (a dict, optional) receives the beamlet power budget the
    loss side of the power balance needs: ``total``, ``vignetted`` (rays the
    prescription stops) and ``off_grid`` (the part of each live beamlet's
    Gaussian footprint that lands outside the output grid), each a sum of
    ``|c|^2`` over the analysed beamlets.

    ``dx`` / ``dyg`` are the (possibly anamorphic) x / y pixel pitches.  ``chunk``
    (momenta per batch, ``None`` = all at once) bounds the MOMENTUM dimension;
    ``mem_budget_mb`` additionally chunks the POSITION lattice (``nq_chunk``) so
    peak memory is ``O(nq_chunk * (Np + chunk))`` -- a large aperture runs within
    the budget as an additive sum over lattice chunks instead of OOMing.  The
    reconstruction is an additive sum over independent beamlets, so both chunked
    results match the full swarm to float round-off (coeff pruning stays matched
    via a global-per-momentum-peak pre-pass when the lattice is chunked).
    ``prune_frac`` drops lattice points with negligible windowed ``|u0|``.
    ``separable`` (True / False / 'auto') uses the tensor-momentum analysis kernel
    + recurrence scatter kernel -- both ULP-identical to the direct kernels but
    faster; 'auto' enables them when ``n_p >= 5`` (below that the ~``n_p`` x
    analysis win is negligible)."""
    if footprint is not None:
        footprint.update(total=0.0, vignetted=0.0, off_grid=0.0)
    from ..raytrace import surfaces_from_prescription

    k = 2.0 * np.pi / wavelength
    Ny, Nx = u0.shape
    x0 = -(Nx / 2) * dx
    y0 = -(Ny / 2) * dyg
    Ag = (1.0 / (np.pi * w0 ** 2)) ** 0.5

    qx, qy, px, py, dp, wp = _swarm_lattice(Ny, Nx, dx, dyg, x0, y0, dq_step,
                                            p_max, n_p, nodes=momentum_nodes)
    if prune_frac > 0.0:
        keep = _lattice_support_mask(u0, dx, dyg, dq_step, w0, nsig, prune_frac)
        qx = qx[keep]
        qy = qy[keep]
    Nq = qx.shape[0]
    Np = px.shape[0]
    # phase-space measure * the FGA normalization.  The position measure is the
    # anamorphic lattice cell (dq_step*dx)(dq_step*dyg).  The /2^{d/2} (d=2
    # transverse) removes the double-counted Herman-Kluk identity factor
    # a(0)=2^{d/2}: without it the t=0 resolution of identity over-counts by
    # 2^d=4 in power (verified: the flat-prescription output=0 power ratio -> 4.0
    # in the well-sampled limit, -> 1.0 with this factor).  UNIFORM swarm: the
    # scalar ``dp**2`` momentum cell (byte-identical to prior releases).  ADAPTIVE
    # swarm: ``Cp`` carries the PER-MOMENTUM cell area ``wp`` (outer(wv, wv)) so a
    # non-uniform p-measure is quadrature-correct (else the power mis-normalizes).
    C = ((k / (2.0 * np.pi)) ** 2 * (dq_step ** 2 * dx * dyg) * (dp ** 2)) / 2.0
    Cp = (None if wp is None else
          ((k / (2.0 * np.pi)) ** 2 * (dq_step ** 2 * dx * dyg)) / 2.0 * wp)

    # Trace to the LAST SURFACE VERTEX PLANE (zero its transfer and ask the
    # differential primitive for reference='exit_vertex'); the image-side leg
    # is added manually below, and ``z_image`` is measured from that plane.
    surfs = [_copy.copy(s) for s in surfaces_from_prescription(prescription)]
    surfs[-1].thickness = 0.0
    # WAVE5-E / VERIFY-WP-B12 O-3: the image leg below carries no exit index.
    _require_non_immersed_exit(surfs, wavelength, z_image,
                               'apply_real_lens_fga')
    kw2 = k * w0 * w0
    ray_transfer_jacobian = _pick_ray_transfer(surfs, exact_jacobian)  # lever #1
    from ..raytrace.differential import (
        ray_transfer_jacobian_analytic as _rtja,
    )
    # the FULL-trace path uses the resolved Jacobian (FD 9-ray bundle vs analytic
    # single ray); the coarse path always traces a thinned coarse lattice via FD,
    # bounded separately -- so its per-chunk reconstruction carries no live trace.
    uses_fd = (ray_transfer_jacobian is not _rtja) and int(coarse_stride) == 1

    cw = Np if (chunk is None or int(chunk) <= 0) else min(int(chunk), Np)
    use_sep = bool(separable) if separable != "auto" else (n_p >= 5)
    # mem_budget_mb now bounds BOTH dimensions: momenta via cw AND the POSITION
    # lattice via nq_chunk, so a large aperture runs within the budget as an
    # additive sum over lattice chunks instead of OOMing (audit F3).  The
    # separable c_full is then per-lattice-chunk (nqc*Np), not the whole Nq*Np.
    # fd_bundle sizes the trace term to the ACTUAL Jacobian bundle so the FD path
    # is bounded, not ~10x over budget (H4b).
    nq_chunk = _resolve_nq_chunk(Nq, Np, use_sep, cw, mem_budget_mb,
                                 "apply_real_lens_fga", fd_bundle=uses_fd)
    if coarse_stride and int(coarse_stride) > 1:
        return _fga_coarse(u0, dx, dyg, x0, y0, Ny, Nx, k, w0, nsig, Ag, C, kw2,
                           surfs, wavelength, z_image, dq_step, px, py, n_p, Np,
                           use_sep, cw, nq_chunk, int(coarse_stride),
                           cache_trace=bool(cache_trace), Cp=Cp)
    qbounds = ([(0, Nq)] if nq_chunk is None
               else [(s, min(s + nq_chunk, Nq)) for s in range(0, Nq, nq_chunk)])

    # Coefficient pruning under Nq-chunking needs the GLOBAL per-momentum peak
    # (over ALL q): a per-lattice-chunk peak under-counts and would prune real
    # momenta.  With >1 lattice chunk, a light analysis-only PRE-PASS accumulates
    # that global peak so the prune decision (and the field) matches the
    # un-chunked result to round-off.  Single chunk keeps the running-max path.
    def _chunk_peak(qs, qe):
        cc = (_gabor_coeff_sep(u0, qx[qs:qe], qy[qs:qe], px[:n_p], x0, y0,
                               dx, dyg, w0, k, Ag, nsig) if use_sep else
              _gabor_coeff(u0, qx[qs:qe], qy[qs:qe], px, py, x0, y0, dx, dyg,
                           w0, k, Ag, nsig))
        return np.max(np.abs(cc), axis=0)
    keep_mom = _coeff_keep_mask(qbounds, Np, coeff_frac, _chunk_peak)

    outr = np.zeros((Ny, Nx))
    outi = np.zeros((Ny, Nx))
    for qs, qe in qbounds:                              # POSITION-lattice chunk
        qxc = qx[qs:qe]
        qyc = qy[qs:qe]
        nqc = qe - qs
        c_full_c = (_gabor_coeff_sep(u0, qxc, qyc, px[:n_p], x0, y0, dx, dyg, w0,
                                     k, Ag, nsig) if use_sep else None)
        gmax_c = 0.0                                    # running max (single-chunk)
        for cs in range(0, Np, cw):                     # momentum chunk
            ce = min(cs + cw, Np)
            m = ce - cs
            pxc = px[cs:ce]
            pyc = py[cs:ce]
            if use_sep:
                c = c_full_c[:, cs:ce]
            else:
                c = _gabor_coeff(u0, qxc, qyc, pxc, pyc, x0, y0, dx, dyg, w0, k,
                                 Ag, nsig)
            cmax_p = None
            if coeff_frac > 0.0 and keep_mom is None:
                cmax_p = np.max(np.abs(c), axis=0)
                gmax_c = max(gmax_c, float(cmax_p.max()))
            QX = np.empty((nqc, m))
            QY = np.empty((nqc, m))
            PX = np.empty((nqc, m))
            PY = np.empty((nqc, m))
            AW = np.zeros((nqc, m), dtype=np.complex128)
            ALV = np.zeros((nqc, m), dtype=bool)
            for j in range(m):
                if coeff_frac > 0.0:
                    if keep_mom is not None:
                        if not keep_mom[cs + j]:
                            continue
                    elif cmax_p[j] < coeff_frac * gmax_c:
                        continue                        # negligible momentum
                pxi = float(pxc[j])
                pyi = float(pyc[j])
                pz_in = math.sqrt(max(1.0 - pxi * pxi - pyi * pyi, 1e-12))
                uxin = np.full(nqc, pxi / pz_in)
                uyin = np.full(nqc, pyi / pz_in)
                dt = ray_transfer_jacobian(qxc.copy(), qyc.copy(), uxin, uyin,
                                           surfs, wavelength,
                                           per_surface=False,
                                           reference='exit_vertex')
                uxo = dt.ux
                uyo = dt.uy
                # manual image-side free-space leg z_image (slope coordinates),
                # from the exit-VERTEX plane the transfer above is referenced to
                xv = dt.x + z_image * uxo
                yv = dt.y + z_image * uyo
                opd_tot = dt.opd + z_image * np.sqrt(1.0 + uxo ** 2 + uyo ** 2)
                Mleg = np.tile(np.eye(4), (nqc, 1, 1))
                Mleg[:, 0, 2] = z_image
                Mleg[:, 1, 3] = z_image
                M = Mleg @ dt.jacobian
                # slope -> direction-cosine monodromy: SCALAR isotropic part of
                # the true 2x2 d(p)/d(u) Jacobian (O(u^2), NA/skew-limited --
                # see the full note at the ``_fga_coarse._trace`` site, audit
                # S2-16).
                go = 1.0 / (1.0 + uxo ** 2 + uyo ** 2) ** 1.5     # dp/du at output
                gi = (1.0 + (pxi / pz_in) ** 2 + (pyi / pz_in) ** 2) ** 1.5  # du/dp
                a = _hk_prefactor(M, go, gi, kw2, dt.jacobian,  # continuous branch
                                  z_image)
                invo = 1.0 / np.sqrt(1.0 + uxo ** 2 + uyo ** 2)
                QX[:, j] = xv
                QY[:, j] = yv
                PX[:, j] = uxo * invo
                PY[:, j] = uyo * invo
                cj = C if Cp is None else Cp[cs + j]   # per-momentum quad weight
                AW[:, j] = cj * a * np.exp(1j * k * opd_tot)
                ALV[:, j] = np.asarray(dt.alive, bool)
            W = c * AW
            W[~ALV] = 0.0
            if footprint is not None:
                _footprint_accumulate(footprint, c, ALV, QX, QY,
                                      x0 + crop * dx, y0 + crop * dyg, dx,
                                      dyg, Nx - 2 * crop, Ny - 2 * crop, w0)
            _reconstruct_into(outr, outi, QX, QY, PX, PY, W, x0, y0, dx, dyg,
                              Ny, Nx, w0, k, Ag, nsig, sep=use_sep)
    return outr + 1j * outi


def _footprint_accumulate(fp, c, alive, QX, QY, x0, y0, dx, dyg, Nx, Ny, w0):
    """Add one chunk of beamlets to the power budget (see
    :func:`_fga_through_lens`): ``|c|^2`` of every analysed beamlet, of those
    the prescription stops, and of the fraction of each live beamlet's
    intensity profile ``exp(-r^2 / w0^2)`` (sigma ``w0 / sqrt 2`` per axis)
    that lands outside the output grid."""
    from scipy.special import erf
    c2 = np.abs(c) ** 2
    analysed = np.broadcast_to(np.any(c != 0.0, axis=0)[None, :], alive.shape)
    s = float(w0) / math.sqrt(2.0)
    xl, xh = x0 - 0.5 * dx, x0 + (Nx - 0.5) * dx
    yl, yh = y0 - 0.5 * dyg, y0 + (Ny - 0.5) * dyg

    def _inside(q, lo, hi):
        return 0.5 * (erf((hi - q) / (math.sqrt(2.0) * s))
                      - erf((lo - q) / (math.sqrt(2.0) * s)))
    live = alive & analysed
    fin = np.where(live, _inside(np.where(live, QX, 0.0), xl, xh)
                   * _inside(np.where(live, QY, 0.0), yl, yh), 1.0)
    fp['total'] += float(c2[analysed].sum())
    fp['vignetted'] += float(c2[analysed & ~alive].sum())
    fp['off_grid'] += float((c2 * (1.0 - fin))[live].sum())


#: A field is NEGLIGIBLE at its grid edge when no sample on the outermost
#: pixel ring reaches this fraction of the field's peak amplitude (the same
#: level the lattice support pruning uses, ``prune_frac``'s default).  Only a
#: field above it gets the lattice extension below; under it the call is the
#: unextended one, bitwise.
_FGA_EDGE_NEGLIGIBLE = 1e-4
#: The lattice of beamlet centres is extended this many beamlet widths beyond
#: the input grid (where the field is dark by the library's convention), so
#: the frame is complete up to the grid edge.  MEASURED (the input
#: zero-padded by 3 w0, output cropped back): the 200 um identity on a
#: 1.024 mm grid 2.6e-3 -> 1.8e-4, a w 60 um beam 0.12 mm from the grid edge
#: 3.6e-2 -> 3.8e-3 (5 mm past a low-NA singlet, 256 x 4 um).  The identity's
#: field is dark at its edge, so the element itself does not extend it.
_FGA_LATTICE_MARGIN_WIDTHS = 3.0


def _grid_edge_amplitude(E):
    """``(max, rms)`` of the field's amplitude on its outermost pixel ring,
    each as a share of the field's peak amplitude (0 for a dark field)."""
    a = np.abs(np.asarray(E))
    if a.ndim == 3:
        a = np.sqrt(np.sum(a * a, axis=0))
    peak = float(a.max()) if a.size else 0.0
    if peak <= 0.0:
        return 0.0, 0.0
    ring = np.concatenate([a[0, :], a[-1, :], a[1:-1, 0], a[1:-1, -1]])
    return (float(ring.max()) / peak,
            float(np.sqrt(np.mean(ring * ring))) / peak)


def _lattice_margin(E, w0, dx, dyg):
    """Pixels to extend the lattice by on each side (0 when the field is
    negligible at its grid edge, see ``_FGA_EDGE_NEGLIGIBLE``); recorded."""
    ring_max, _ring_rms = _grid_edge_amplitude(E)
    m = (int(math.ceil(_FGA_LATTICE_MARGIN_WIDTHS * float(w0)
                       / min(float(dx), float(dyg))))
         if ring_max > _FGA_EDGE_NEGLIGIBLE else 0)
    _fpr.note_resolved(fga_lattice_margin_px=m,
                       fga_lattice_margin_widths=(m * min(float(dx), float(dyg))
                                                  / float(w0)))
    return m


#: The aperture-clip guard's bar (``on_aperture_clip``) on T, the share of the
#: beamlet weight whose frozen footprint lies beyond a stop (each declared stop
#: at its own surface; paraxial beamlet heights).  At a stop the model keeps or
#: drops each beamlet whole, so beamlets straddling it are wrong: a W 400 um
#: beam through a 0.9 mm stop came back 6.9e-2 to 0.13 off whatever the width.
#: ORIGIN, measured on the stop alone (a CENTRED W 150 um beam on a low-NA
#: singlet, stop radius 260-450 um, exit plane and 5 mm, and a symmetric beam
#: pair at +-10 mrad, 5 mm; matched width, 256 x 4 um, against the split-step
#: element plus the exact angular spectrum; 32 rows): ordered by T, the first
#: row over the 3e-3 target is the centred beam at the exit plane at T 7.06e-5
#: (3.54e-3); every row below it is within the target (exit 3.99e-5: 2.70e-3;
#: pair 6.24e-5: 2.40e-3).  Bar = 7.06e-5 / 1.5.  CHECKED on two more lenses
#: (R 40 mm and R 12 mm singlets, centred beam, 5 mm): T 2e-5 -> 1.19e-3 /
#: 2.27e-3, T 5e-5 -> 2.03e-3 / 2.78e-3, T 1.5e-4 -> 3.86e-3 / 4.23e-3.
#: Between the bar and about 1.2e-4 the 5 mm and pair rows (2.1e-3 to
#: 2.5e-3) are refused: conservative there.  The setting rows re-measured
#: against 2x / 4x zero-padded references agree with the grid's own
#: reference to 1 % (the beam is dark at the grid edge).  (Decentred beams are judged
#: by this reading AND the deflection reading below; the two mechanisms were
#: calibrated apart.)
_FGA_CLIP_BAR = 4.7e-5
#: The grid-edge reading's bar (``on_aperture_clip``): the field's largest
#: amplitude on its outermost pixel ring, as a share of its peak.  At the grid
#: edge the lattice is extended beyond the grid, so a beamlet reaching past it
#: loses nothing; what costs accuracy is a field the grid itself cuts, a hard
#: edge in the input.  ORIGIN, measured (a CENTRED W 150 um beam on 4 um grids
#: stepped smaller, low-NA singlet, exit plane and 5 mm, lattice extended;
#: against the split-step element plus the exact angular spectrum on a grid
#: ZERO-PADDED 4x -- the grid's own reference wraps the field that reaches its
#: edge and read up to 1.3x high here; 2x and 4x padding agree to 1e-3 of the
#: error): edge amplitude 1.1e-4 / 1.2e-3 / 5.5e-3 / 8.9e-3 / 1.25e-2 ->
#: 7.0e-4 / 7.5e-4 / 1.4e-3 / 2.1e-3 / 2.9e-3 (the 5 mm plane, the worse
#: one); the first row over 3e-3 is at 1.56e-2 (3.5e-3).  Bar = 1.56e-2 / 1.5.
#: (The lattice extension engages above ``_FGA_EDGE_NEGLIGIBLE``, far below
#: this bar.)
_FGA_GRID_EDGE_BAR = 1.04e-2
#: The deflection reading's bar (``on_ray_bending``) on D, the power-weighted
#: mean squared change of slope the prescription gives the input field's own
#: rays (:func:`_input_deflection`).  The transport carries the bending through
#: a scalar part of the beamlets' direction Jacobian, and its error grows with
#: the bending: a flat plate shows none (3.3e-4 at every decentre), a thin
#: lens reproduces a thick one of the same power.  But D does not order the
#: error across lenses: measured (W 40-600 um beams, centred, decentred or
#: tilted, through singlets of 1.5-80 mm focal length, exit plane to 24 mm;
#: relative L2 against the split-step element plus the exact angular
#: spectrum on grids zero-padded 4x; 88 rows), the rows over twice the 3e-3
#: target start at D 2.72e-4 (an R +-80 mm singlet, a beam 1.3 mm off axis:
#: 6.2e-3) while a beam pair on an R +-4 mm singlet reads D 3.36e-4 at
#: 1.4e-3, and a weak lens far off axis is worse than a strong one near it at
#: the same D (R 40 mm, 850 um: 4.65e-4 -> 9.5e-3; R 20 mm, 400 um: 4.26e-4
#: -> 4.7e-3).  No bar on D separates the rows under half the target from
#: the rows over twice it, so the reading WARNS by default.  Bar: the
#: geometric mean of the lowest D of a row over 6e-3 (2.72e-4) and the
#: highest D of a row under 1.5e-3 other than that pair (1.815e-4, a pair of
#: w 80 um beams at +-15 mrad on the R +-4 mm singlet, 7.0e-4).  Every
#: measured row over 6e-3 is warned; the one row warned under 1.5e-3 is the
#: pair above; rows over 3e-3 left silent: a tilted beam on an f/32 singlet
#: (D 1.20e-4: 3.2e-3 at 15 mrad, 4.0e-3 at 20 mrad), a w 380 um beam
#: through an R +-20 mm singlet (D 1.80e-4: 3.4e-3).
_FGA_BEND_BAR = 2.2e-4


def _fga_stops(prescription):
    """``[(surface index, radius, (cx, cy), kind)]``: every stop the
    split-step element applies (the library's one enumerator,
    :func:`~lumenairy.elements._lens_traced._declared_stops`) and, because
    this element applies none itself, every surface's ``semi_diameter``
    too."""
    from ..elements._lens_traced import _declared_stops
    return _declared_stops(prescription, semi_diameters=True)


def _paraxial_heights(prescription, wavelength):
    """``[((A_x, B_x), (A_y, B_y)) or None]`` per surface: the paraxial height
    at surface ``i`` of a ray launched at the first vertex with height ``h``
    and slope ``u`` is ``A h + B u`` on each axis (``y`` from ``radius_y``
    where a surface sets it), from the paraxial module's pre-stop matrix
    (:func:`~lumenairy.raytrace.seidel._pre_stop_abcd`).  ``None`` from the
    first mirror on (not judged; see the guard)."""
    import copy as _cp

    from ..glass import get_glass_index
    from ..raytrace import surfaces_from_prescription
    from ..raytrace.seidel import _pre_stop_abcd
    surfs = surfaces_from_prescription(prescription)
    if len(surfs) != len(prescription.get('surfaces') or []):
        return [None] * len(prescription.get('surfaces') or [])
    sx, sy = [], []
    for q in surfs:
        a, b = _cp.copy(q), _cp.copy(q)
        if getattr(q, 'radius_y', None) is not None:
            b.radius = q.radius_y
        a.radius_y = b.radius_y = None
        sx.append(a)
        sy.append(b)
    n0 = abs(float(np.real(get_glass_index(surfs[0].glass_before, wavelength))))
    out, mirror = [], False
    for i, q in enumerate(surfs):
        mirror = mirror or bool(getattr(q, 'is_mirror', False))
        if mirror:
            out.append(None)
            continue
        Mx = _pre_stop_abcd(sx, wavelength, i)
        My = _pre_stop_abcd(sy, wavelength, i)
        out.append(((float(Mx[0, 0]), float(Mx[0, 1]) * n0),
                    (float(My[0, 0]), float(My[0, 1]) * n0)))
    return out


def _smooth_window(A, w0, dx, dyg):
    """``A`` convolved with the beamlet intensity window
    ``exp(-2 r^2 / w0^2)`` (unit sum), by FFT."""
    ny, nx = A.shape
    kx = np.fft.fftfreq(nx, d=dx)
    ky = np.fft.fftfreq(ny, d=dyg)
    G = np.exp(-(np.pi * float(w0)) ** 2
               * (kx[None, :] ** 2 + ky[:, None] ** 2) / 2.0)
    return np.real(np.fft.ifft2(np.fft.fft2(A) * G))


def _clip_readings(E, w0, dx, dyg, prescription, wavelength):
    """T per declared stop (paraxial beamlet heights at the stop's own
    surface, the input's local slope from its momentum-form phase gradient,
    the frozen intensity footprint of sigma ``w0 / 2`` per axis), with the
    beam's 1e-4 edge, in beamlet widths, inside each.  (The input grid edge is
    judged separately, by :func:`_grid_edge_amplitude`.)  Returns ``(readings, cannot_judge)``: ``readings`` a list of dicts,
    ``cannot_judge`` the reasons a stop could not be judged."""
    from scipy.stats import ncx2
    a = np.asarray(E)
    F0 = a if a.ndim == 2 else a[int(np.argmax(np.sum(np.abs(a) ** 2, axis=(1, 2))))]
    ny, nx = F0.shape
    # Everything below is smooth on the beamlet scale: the field's intensity
    # and the numerator of its momentum-form phase gradient are summed over
    # blocks of ``s`` pixels (exact aggregation, a quarter of a beamlet width
    # or less), so only three full-resolution arrays ever exist.
    s = max(1, int(math.floor(float(w0) / (4.0 * max(float(dx), float(dyg))))))
    py_, px_ = (-ny) % s, (-nx) % s

    def _blocks(A):
        A = np.pad(A, ((0, py_), (0, px_)))
        return A.reshape(A.shape[0] // s, s, A.shape[1] // s, s).sum(axis=(1, 3))
    I0 = (np.abs(a) ** 2 if a.ndim == 2 else np.sum(np.abs(a) ** 2, axis=0))
    Ic = _blocks(I0)
    Fp = np.pad(F0, 1)
    gxc = _blocks(np.imag(np.conj(F0) * (Fp[1:-1, 2:] - Fp[1:-1, :-2])) / (2 * dx))
    gyc = _blocks(np.imag(np.conj(F0) * (Fp[2:, 1:-1] - Fp[:-2, 1:-1])) / (2 * dyg))
    Imax = float(I0.max()) if I0.size else 0.0
    edge_c = _blocks((I0 > 1e-4 * Imax).astype(float)) > 0 if Imax > 0 else None
    del Fp, I0
    cdx, cdy = s * float(dx), s * float(dyg)
    m = int(math.ceil(_FGA_LATTICE_MARGIN_WIDTHS * float(w0) / min(cdx, cdy)))
    I = np.pad(Ic, m)
    gx = np.pad(gxc, m)
    gy = np.pad(gyc, m)
    edge = np.pad(edge_c, m) if edge_c is not None else None
    Ny, Nx = I.shape
    # block centres in the grid's frame (pixel j at (j - n/2) d)
    x = (np.arange(Nx) - m) * cdx - (nx / 2) * dx + 0.5 * (s - 1) * dx
    y = (np.arange(Ny) - m) * cdy - (ny / 2) * dyg + 0.5 * (s - 1) * dyg
    X, Y = np.meshgrid(x, y)
    w = np.clip(_smooth_window(I, w0, cdx, cdy), 0.0, None)
    wsum = float(w.sum())
    k = 2.0 * np.pi / float(wavelength)
    den = k * np.maximum(w, 1e-300)
    ux = _smooth_window(gx, w0, cdx, cdy) / den
    uy = _smooth_window(gy, w0, cdx, cdy) / den
    live = w > 1e-12 * float(w.max()) if wsum > 0 else np.zeros_like(w, bool)
    if edge is None:
        edge = live
    sig = 0.5 * float(w0)
    out, cannot = [], []
    hts = _paraxial_heights(prescription, wavelength)
    for idx, r, c, kind in _fga_stops(prescription):
        ab = hts[idx] if idx < len(hts) else None
        if ab is None:
            cannot.append(f'the {kind}: after a mirror (paraxial heights not '
                          f'carried through a reflection)')
            continue
        (Ax, Bx), (Ay, By) = ab
        hx = Ax * X[live] + Bx * ux[live] - c[0]
        hy = Ay * Y[live] + By * uy[live] - c[1]
        d2 = (hx * hx + hy * hy) / (sig * sig)
        Fo = ncx2.sf((r / sig) ** 2, 2, d2)
        T = float(np.sum(w[live] * Fo) / wsum) if wsum > 0 else 0.0
        ex = Ax * X[edge] + Bx * ux[edge] - c[0]
        ey = Ay * Y[edge] + By * uy[edge] - c[1]
        reach = float((r - np.sqrt(ex * ex + ey * ey).max()) / float(w0)) if ex.size else float('inf')
        out.append(dict(where='the ' + kind, surface=idx, T=T, edge_widths=reach))
    return out, cannot


def _aperture_clip_findings(E, w0, dx, dyg, prescription, wavelength, policy,
                            fn):
    """The stop reading T (see ``_FGA_CLIP_BAR``) at every declared stop and
    the grid-edge reading (``_FGA_GRID_EDGE_BAR``), recorded on every call;
    returned as findings for :func:`_judge_findings` (nothing is raised
    here).  A stop that cannot be judged counts as above its bar."""
    from .._guards import guard_policy
    pol = guard_policy('on_aperture_clip', policy or 'error', fn)
    if pol == 'ignore':
        _fpr.note_guard('fga:aperture_clip', fired=None, disposition=pol,
                        where=fn)
        return []
    rd, cannot = _clip_readings(E, w0, float(dx), float(dyg), prescription,
                                float(wavelength))
    edge_max, edge_rms = _grid_edge_amplitude(E)
    _fpr.note_resolved(fga_grid_edge_amplitude=float(f'{edge_max:.4g}'),
                       fga_grid_edge_amplitude_rms=float(f'{edge_rms:.4g}'))
    worst = (max(rd, key=lambda r: r['T']) if rd else
             dict(where='no declared stop', surface=None, T=0.0,
                  edge_widths=float('inf')))
    _fpr.note_resolved(fga_clip_readings=[
        {k: (float(f'{v:.4g}') if isinstance(v, float) else v)
         for k, v in r.items()} for r in rd],
        fga_clip_cannot_judge=list(cannot))
    out = []
    if cannot:
        out.append(dict(guard='fga:aperture_clip', policy=pol,
                        over=float('inf'), value=float('nan'), bar=_FGA_CLIP_BAR,
                        msg=(f"{fn}: cannot judge whether the beam is cut by "
                             f"{'; '.join(cannot)}, so the call is refused "
                             f"rather than run unverified.  "
                             f"on_aperture_clip='warn' / 'ignore' runs "
                             f"anyway.")))
    out.append(dict(
        guard='fga:aperture_clip', policy=pol, value=float(worst['T']),
        bar=_FGA_CLIP_BAR, over=float(worst['T']) / _FGA_CLIP_BAR,
        msg=(f"{fn}: {worst['where']} cuts the beam: {worst['T']:.2g} of the "
             f"beamlet weight has its frozen footprint beyond it (bar "
             f"{_FGA_CLIP_BAR:g}, measured: where the error reaches 3e-3; "
             f"paraxial beamlet heights at that surface) -- the beam's 1e-4 "
             f"edge is {worst['edge_widths']:.2f} beamlet widths (w0 "
             f"{float(w0) * 1e6:.3g} um) inside it.  A frozen Gaussian beamlet "
             f"cannot carry a hard edge: measured on beams a 0.9 mm stop cuts, "
             f"this element was 3.5e-3 to 0.13 off, and a narrower stated w0 "
             f"lowered that by 15-30 % without reaching 3e-3.  An automatic "
             f"width is already narrowed as far as the Rayleigh-range bar "
             f"allows to clear the stop ('stop-limited').  A narrower stated "
             f"w0 is judged by the same readings and may clear it (the "
             f"5-pixel width reproduced 1.73e-3 on a w 150 um beam a stop "
             f"of radius 2.5 w cuts, read 5 mm on).  {_CLIP_REMEDY}"
             f"on_aperture_clip='warn' / 'ignore' runs anyway.")))
    out.append(dict(
        guard='fga:grid_edge', policy=pol, value=float(edge_max),
        bar=_FGA_GRID_EDGE_BAR, over=float(edge_max) / _FGA_GRID_EDGE_BAR,
        msg=(f"{fn}: the field is cut by its own grid edge: its amplitude on "
             f"the outermost pixel ring reaches {edge_max:.2g} of its peak "
             f"(bar {_FGA_GRID_EDGE_BAR:g}, measured: where the error reaches "
             f"3e-3), a hard edge the frozen Gaussian beamlets cannot carry "
             f"through the lens.  Pass a grid on which the field is dark at "
             f"its edge (measured on a centred w 150 um beam: edge amplitude "
             f"2.3e-2 -> 4.3e-3 off, 5.5e-3 -> 1.1e-3).  "
             f"on_aperture_clip='warn' / 'ignore' runs anyway.")))
    return out


def _input_deflection(E, dx, dyg, prescription, wavelength):
    """The deflection reading D of an INPUT field: the power-weighted mean
    squared change of slope that the prescription gives the field's own rays
    -- blocks of at most 1/64 of the grid each launched at the block centre
    along the block's power-weighted local phase slope (the momentum-form
    gradient), traced through the prescription to the exit vertex.  Fixed by
    the input and the lens: no beamlet width, centre lattice or output
    distance enters it.  Returns ``(D, blocked)``, ``blocked`` the share of
    the power on rays that do not reach the exit vertex (``(None, 1.0)``
    when none does)."""
    from ..raytrace import surfaces_from_prescription
    from ..raytrace.differential import ray_transfer_jacobian
    a = np.asarray(E)
    I0 = np.abs(a) ** 2 if a.ndim == 2 else np.sum(np.abs(a) ** 2, axis=0)
    F0 = a if a.ndim == 2 else a[int(np.argmax(np.sum(np.abs(a) ** 2, axis=(1, 2))))]
    ny, nx = F0.shape
    s = max(1, int(math.ceil(max(nx, ny) / 64.0)))
    py_, px_ = (-ny) % s, (-nx) % s

    def _blocks(A):
        A = np.pad(A, ((0, py_), (0, px_)))
        return A.reshape(A.shape[0] // s, s, A.shape[1] // s, s).sum(axis=(1, 3))
    Fp = np.pad(F0, 1)
    gx = _blocks(np.imag(np.conj(F0) * (Fp[1:-1, 2:] - Fp[1:-1, :-2])) / (2 * dx))
    gy = _blocks(np.imag(np.conj(F0) * (Fp[2:, 1:-1] - Fp[:-2, 1:-1])) / (2 * dyg))
    i0 = _blocks(np.abs(F0) ** 2)
    W = _blocks(I0)
    del Fp
    live = (W > 1e-9 * float(W.max())) & (i0 > 0.0) if W.size and W.max() > 0 else None
    if live is None or not live.any():
        return None, 1.0
    k = 2.0 * np.pi / float(wavelength)
    xs = (np.arange(W.shape[1]) * s - nx / 2 + 0.5 * (s - 1)) * float(dx)
    ys = (np.arange(W.shape[0]) * s - ny / 2 + 0.5 * (s - 1)) * float(dyg)
    X, Y = np.meshgrid(xs, ys)
    ux = gx[live] / (k * i0[live])
    uy = gy[live] / (k * i0[live])
    w = W[live]
    surfs = [_copy.copy(q) for q in surfaces_from_prescription(prescription)]
    surfs[-1].thickness = 0.0
    ex = ray_transfer_jacobian(X[live].copy(), Y[live].copy(), ux.copy(), uy.copy(),
                               surfs, wavelength, per_surface=False,
                               reference='exit_vertex')
    ok = np.asarray(ex.alive, bool)
    if not ok.any():
        return None, 1.0
    d2 = (np.asarray(ex.ux) - ux) ** 2 + (np.asarray(ex.uy) - uy) ** 2
    D = float(np.sum(w[ok] * d2[ok]) / np.sum(w[ok]))
    return D, float(np.sum(w[~ok]) / np.sum(w))


def _ray_bending_finding(E, dx, dyg, prescription, wavelength, policy, fn):
    """The deflection reading D of the input field (see ``_FGA_BEND_BAR``
    and :func:`_input_deflection`), read before the transport and recorded
    on every call; returned as a finding."""
    from .._guards import guard_policy
    pol = guard_policy('on_ray_bending', policy or 'warn', fn)
    if pol == 'ignore':
        _fpr.note_guard('fga:ray_bending', fired=None, disposition=pol,
                        where=fn)
        return []
    D, blocked = _input_deflection(E, float(dx), float(dyg), prescription,
                                   float(wavelength))
    if D is None:
        _fpr.note_resolved(fga_bend_D=None, fga_bend_blocked=blocked)
        return []
    _fpr.note_resolved(fga_bend_D=float(f'{D:.4g}'),
                       fga_bend_rms=float(f'{math.sqrt(D):.4g}'),
                       fga_bend_blocked=float(f'{blocked:.4g}'))
    return [dict(
        guard='fga:ray_bending', policy=pol, value=D, bar=_FGA_BEND_BAR,
        over=D / _FGA_BEND_BAR,
        msg=(f"{fn}: the lens changes the direction of the input field's rays "
             f"by {math.sqrt(D):.3g} rad rms (D {D:.2g}, the power-weighted "
             f"mean squared change of slope of the field's rays traced through "
             f"the prescription; bar {_FGA_BEND_BAR:g}, an rms change of "
             f"{math.sqrt(_FGA_BEND_BAR):.3g} rad).  This element carries the "
             f"bending through a scalar part of the beamlets' direction "
             f"Jacobian.  Measured on singlets of 1.5-80 mm focal length: no "
             f"row under the bar was more than 6e-3 off, rows over it were "
             f"1.4e-3 to 3.3e-2 off, and D does not order the error across "
             f"lenses (a weak lens far off axis is worse than a strong one "
             f"near it at the same D).  {_CLIP_REMEDY}"
             + ("on_ray_bending='warn' (the default) runs such a call with "
                "this warning, 'ignore' skips the reading." if pol == 'error'
                else "on_ray_bending='error' refuses such a call, 'ignore' "
                     "skips the reading.")))]


#: The output-grid reading's bar (under ``on_aperture_clip``, WARN only, never a
#: refusal): the share of the launched beamlet power whose frozen footprint
#: lands off the output grid, recorded by the transport.  Read far past a
#: focus the output beam outgrows a grid sized for the input; the beamlets
#: landing off it are lost and the centre spacing, fixed at 0.30 of a width
#: that grows with the distance, adds its own error there (85 mm past an
#: R +-25 mm singlet, w 140 um, 128 x 10 um: 1.14e-2 at 0.30 of the width,
#: 5.2e-3 at 0.25, same width, 33 % off the grid).  ORIGIN, measured on three
#: distance ladders past singlets of 25 and 59 mm focal length (17 rows,
#: relative L2 against the split-step element plus the exact angular
#: spectrum, zero-padded 4x and 8x): every row inside the 3e-3 target reads
#: at most 0.078; the rows over twice the target read 0.33 and 0.40 (1.14e-2,
#: 1.10e-2); between them 0.19 (4.0e-3) and 0.23 (5.9e-3).  Bar = 0.33 / 1.5.
#: It does not order the error across geometries: a tilted beam walking off
#: the grid behind a flat window reads 0.31 / 0.42 at 8.8e-4 / 1.2e-3
#: (warned).
_FGA_OFF_GRID_BAR = 0.22


def _off_grid_warning(footprint, policy, fn):
    """Warn (never refuse) when the share of the launched beamlet power that
    lands off the output grid is over ``_FGA_OFF_GRID_BAR`` (policy
    ``on_aperture_clip``; 'ignore' skips it)."""
    from .._guards import guard_policy
    pol = guard_policy('on_aperture_clip', policy or 'error', fn)
    tot = (footprint or {}).get('total') or 0.0
    if pol == 'ignore' or not tot > 0.0:
        return
    share = float(footprint['off_grid']) / tot
    fired = share > _FGA_OFF_GRID_BAR
    msg = None
    if fired:
        msg = (f"{fn}: {share:.2g} of the launched beamlet power lands off the "
               f"output grid (bar {_FGA_OFF_GRID_BAR:g}).  Measured on three "
               f"distance ladders past singlets: rows inside the 3e-3 target "
               f"read at most 0.078, the rows over 6e-3 read 0.33 and 0.40 "
               f"(1.1e-2); but a tilted beam walking off the grid behind a "
               f"flat window read 0.31 / 0.42 at 8.8e-4 / 1.2e-3, so the share "
               f"does not order the error across geometries.  The output beam "
               f"outgrows the grid, and "
               f"the centre spacing, fixed at 0.30 of a width that grows with "
               f"the distance, adds its own error there.  Pass a grid that "
               f"contains the output beam, or state a smaller dq_step.  "
               f"(A warning only; on_aperture_clip='ignore' skips it.)")
        warnings.warn(msg, RuntimeWarning, stacklevel=3)
    _fpr.note_guard('fga:off_grid', fired=bool(fired), disposition='warn',
                    value=share, threshold=_FGA_OFF_GRID_BAR, where=fn,
                    message=msg)


#: Where the stop-limited width aims: this share of the stop bar (the reading
#: triggers the narrowing at the bar itself).  MEASURED against aiming at half
#: the bar, on a w 150 um beam with a stop radius of 2.5 w (5 mm) and a 0.9 mm
#: stop read at 15 mm: at the bar 2.40e-3 / 2.05e-3, at half 1.71e-3 /
#: 2.57e-3 -- not better on both, so the bar itself.
_FGA_STOP_LIMIT_TARGET = 1.0


def _frame_focus_rays(E, dx, dyg, p_max):
    """Base rays of a coarse beamlet subset for :func:`_judge_frame_focus`:
    a 3 x 3 grid of positions (the field's intensity centroid and +-2 rms
    radii in x and y) times five momenta (on axis, +-p_max in x and in y)."""
    I = np.abs(np.asarray(E)) ** 2
    tot = float(I.sum())
    Ny, Nx = I.shape
    x = -(Nx / 2) * dx + np.arange(Nx) * dx
    y = -(Ny / 2) * dyg + np.arange(Ny) * dyg
    if not tot > 0.0:
        return None
    Ix, Iy = I.sum(axis=0), I.sum(axis=1)
    cx, cy = float(Ix @ x) / tot, float(Iy @ y) / tot
    sx = math.sqrt(max(float(Ix @ (x - cx) ** 2) / tot, 0.0))
    sy = math.sqrt(max(float(Iy @ (y - cy) ** 2) / tot, 0.0))
    qs = [(cx + i * 2 * sx, cy + j * 2 * sy) for i in (-1, 0, 1) for j in (-1, 0, 1)]
    ps = [(0.0, 0.0), (p_max, 0.0), (-p_max, 0.0), (0.0, p_max), (0.0, -p_max)]
    qx = np.array([q[0] for q in qs for _ in ps])
    qy = np.array([q[1] for q in qs for _ in ps])
    px = np.array([p[0] for _ in qs for p in ps])
    py = np.array([p[1] for _ in qs for p in ps])
    return qx, qy, px, py


def _judge_frame_focus(E, w0, dx, dyg, prescription, wavelength, p_max,
                       on_beamlet_width, fn):
    """Refuse, before the transport, a prescription inside which the beamlet
    frame passes a focus: the Herman-Kluk prefactor's phase ``arg det Z`` has
    crossed pi between the input and the exit vertex, so the principal root
    the transport takes there has the wrong sign (the image-side leg is
    tracked exactly by :func:`_hk_prefactor`; the inside is not).  Read on
    the base rays of a coarse beamlet subset (:func:`_frame_focus_rays`): the
    phase is tracked surface by surface -- each free-space leg and each
    refraction moves ``Z`` along a straight line in the monodromy, whose
    ``arg det`` change :func:`_hk_arg_change` gives exactly -- and compared
    with the principal root at the exit vertex.  Recorded as
    ``fga_frame_focus_phase`` (the largest tracked ``|arg det Z| / pi`` at the
    exit vertex) and ``fga_frame_focus_rays`` (how many of the subset's rays
    disagree with the principal root); judged under ``on_beamlet_width``."""
    from .._guards import guard_policy
    from ..raytrace import surfaces_from_prescription
    from ..raytrace.differential import ray_transfer_jacobian
    rays = _frame_focus_rays(E, dx, dyg, p_max)
    if rays is None:
        return
    qx, qy, px, py = rays
    pz = np.sqrt(np.maximum(1.0 - px * px - py * py, 1e-12))
    ux, uy = px / pz, py / pz
    surfs = [_copy.copy(s) for s in surfaces_from_prescription(prescription)]
    surfs[-1].thickness = 0.0
    loc = ray_transfer_jacobian(qx.copy(), qy.copy(), ux.copy(), uy.copy(), surfs,
                                wavelength, per_surface=True, reference='surface')
    ex = ray_transfer_jacobian(qx.copy(), qy.copy(), ux.copy(), uy.copy(), surfs,
                               wavelength, per_surface=False, reference='exit_vertex')
    ok = np.asarray(ex.alive, bool) & np.asarray(loc.alive, bool)
    k = 2.0 * np.pi / float(wavelength)
    kw2 = k * w0 * w0
    gi = (1.0 + ux ** 2 + uy ** 2) ** 1.5
    one = np.ones_like(gi)
    go = 1.0 / (1.0 + ex.ux ** 2 + ex.uy ** 2) ** 1.5

    def Zof(J, g):
        return _hk_matrix(J, g, gi, kw2)

    n = qx.size
    J = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
    Zp = Zof(J, one)
    phase = np.zeros(n)
    for kk in range(loc.jacobian.shape[0]):
        t = float(surfs[kk - 1].thickness) if kk > 0 else 0.0
        Leg = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
        Leg[:, 0, 2] = t
        Leg[:, 1, 3] = t
        Jl = Leg @ J
        Zl = Zof(Jl, one)
        phase += _hk_arg_change(Zp, Zl)
        J = loc.jacobian[kk] @ J
        Zn = Zof(J, one)
        phase += _hk_arg_change(Zl, Zn)
        Zp = Zn
    Ze = Zof(ex.jacobian, one)
    phase += _hk_arg_change(Zp, Ze)
    Zg = Zof(ex.jacobian, go)
    phase += _hk_arg_change(Ze, Zg)
    a = np.sqrt(_det2(Zg))
    a = np.where(a.real < 0, -a, a)
    wrong = ok & (np.cos(np.angle(a) - 0.5 * phase) < 0)
    reading = float(np.max(np.abs(phase[ok])) / np.pi) if ok.any() else 0.0
    n_wrong = int(np.count_nonzero(wrong))
    _fpr.note_resolved(fga_frame_focus_phase=round(reading, 4),
                       fga_frame_focus_rays=n_wrong)
    pol = guard_policy('on_beamlet_width', on_beamlet_width or 'error', fn)
    fired = n_wrong > 0
    msg = None
    if fired:
        msg = (f"{fn}: the beamlet frame passes a focus inside the element: "
               f"for {n_wrong} of {int(ok.sum())} sampled beamlets the phase "
               f"of the frozen-Gaussian amplitude factor turns past pi between "
               f"the input and the last surface (tracked {reading:.3g} pi), "
               f"so the amplitude this element uses there has the wrong sign "
               f"and the beamlet sum comes back wrong (a sign flip of the "
               f"whole field on a two-lens relay).  This element tracks that "
               f"phase only on the image-side leg; split the prescription at "
               f"the internal focus and chain the parts, or use the "
               f"split-step element (apply_real_lens) or the traced element.  "
               f"on_beamlet_width='warn' / 'ignore' runs anyway.")
    _fpr.note_guard('fga:frame_focus', fired=bool(fired), disposition=pol,
                    value=n_wrong, threshold=0, where=fn, message=msg)
    if fired and pol == 'error':
        raise _GuardRefusal(msg)
    if fired and pol == 'warn':
        warnings.warn(msg, RuntimeWarning, stacklevel=3)


def _stop_limited_width(E, w0, automatic, dx, dyg, prescription, wavelength,
                        z_image, dq_step):
    """The automatic width narrowed, where a stop's reading at it is over its
    bar, to the largest width whose stop reading is under the bar -- provided
    that width keeps the Rayleigh-range ratio at or above its own bar; else
    the width is left as it is (the readings then refuse, naming both).  A
    stated width or ``w0_factor`` is never narrowed.  Recorded as
    'stop-limited'.  Returns ``(w0, dq_step)``."""
    if not automatic:
        return w0, None
    def T_of(w):
        rd, cannot = _clip_readings(E, w, float(dx), float(dyg), prescription,
                                    wavelength)
        if cannot:
            return float('inf')
        return max((r['T'] for r in rd), default=0.0)
    if T_of(w0) < _FGA_CLIP_BAR:
        return w0, None
    target = _FGA_STOP_LIMIT_TARGET * _FGA_CLIP_BAR
    pitch = math.sqrt(float(dx) * float(dyg))
    floor = float(_FGA_W0_FLOOR_FACTOR) * pitch
    L = _fga_optical_path(prescription, float(wavelength), z_image)
    w_min = max(floor, math.sqrt(_FGA_ZR_RATIO_MIN * float(wavelength) * L / math.pi)
                if L > 0.0 else floor)
    if w_min >= w0 or T_of(w_min) >= target:
        _fpr.note_resolved(fga_w0_stop_limited='no width between the Rayleigh '
                                               'bar and the automatic one clears the stop')
        return w0, None
    lo, hi = w_min, float(w0)
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        if T_of(mid) < target:
            lo = mid
        else:
            hi = mid
    w_new = lo
    ratio = math.pi * w_new * w_new / float(wavelength) / L if L > 0.0 else float('inf')
    _fpr.note_resolved(fga_w0=w_new, fga_w0_source='stop-limited',
                       fga_rayleigh_ratio=ratio, fga_w0_unlimited=float(w0))
    return w_new, _lattice_stride(w_new, dx, dyg, dq_step)


def _refuse_before_transport(findings, fn):
    """Refuse at once when a reading known before the transport (the cut
    readings and the deflection reading; the width ratio refuses in its own
    helper) is over its bar at a refusing policy: a refusal does not pay for
    the transport.  The record says the power balance was not evaluated."""
    if any(f['over'] >= 1.0 and f['policy'] == 'error' for f in findings):
        _fpr.note_resolved(fga_transport_readings='not evaluated: refused '
                                                  'before the transport')
        _judge_findings(findings, fn)


def _judge_findings(findings, fn):
    """Record every finding; refuse (``ValueError``) when any finding whose
    policy is 'error' is at or above its bar, the message led by the one
    furthest over its bar; warn for 'warn' ones."""
    fired = [f for f in findings if f['over'] >= 1.0]
    for f in findings:
        _fpr.note_guard(f['guard'], fired=f in fired, disposition=f['policy'],
                        value=f['value'], threshold=f['bar'], where=fn,
                        message=f['msg'] if f in fired else None)
    _fpr.note_resolved(fga_guard_refusing=[f['guard'] for f in fired
                                           if f['policy'] == 'error'])
    errs = sorted((f for f in fired if f['policy'] == 'error'),
                  key=lambda f: -f['over'])
    if errs:
        msg = errs[0]['msg']
        if len(errs) > 1:
            msg += '  Also refused here: ' + '; '.join(
                f"{f['guard']} ({f['value']:.2g} against {f['bar']:g})"
                for f in errs[1:]) + '.'
        raise _GuardRefusal(msg)
    for f in sorted((f for f in fired if f['policy'] == 'warn'),
                    key=lambda f: -f['over']):
        warnings.warn(f['msg'], RuntimeWarning, stacklevel=3)


#: Remedies named by the clip refusal: only those measured on the refused
#: rows (filled from the measurement; see the guard's docstring).
_CLIP_REMEDY = (
    "Use the split-step element (apply_real_lens) followed by the exact "
    "angular spectrum (angular_spectrum_propagate): the reference the "
    "numbers above are measured against (measured on the refused rows: a "
    "W 400 um beam a 0.9 mm stop cuts, a W 150 um beam decentred 150 um "
    "toward it, a beam 200 um off axis; exit plane and 5 mm).  ")


#: Loss bar of the FGA power balance (``on_power_gain`` judges both signs):
#: the output may carry no less than ``1 - _FGA_LOSS_BAR`` of the power the
#: element's own geometry passes.
_FGA_LOSS_BAR = 1e-2


@_fpr.records_numerics
def apply_real_lens_fga(
    E_in: np.ndarray,
    *,
    prescription: Dict[str, Any],
    wavelength: float,
    dx: float,
    dy: Optional[float] = None,
    output_plane_distance: float = 0.0,
    w0_factor: Optional[float] = None,
    w0: Optional[float] = None,
    on_beamlet_width: str = 'error',
    on_aperture_clip: str = 'error',
    on_ray_bending: str = 'warn',
    dq_step: Optional[int] = None,
    p_max: Optional[float] = None,
    n_p: Optional[int] = None,
    nsig: float = 3.0,
    mem_budget_mb: Optional[float] = None,
    chunk: Optional[int] = None,
    prune_frac: float = 1e-4,
    coeff_frac: float = 1e-4,
    separable: Any = "auto",
    coarse_stride: int = 1,
    exact_jacobian: Optional[bool] = None,
    cache_trace: bool = False,
    normalize_output: str = "none",
    momentum_sampling: str = "uniform",
    on_power_gain: str = "error",
    on_uncalibrated_scale: str = "error",
    geometry: Optional['LensGeometry'] = None,
    numerics: Optional['LensNumerics'] = None,
    resources: Optional['LensResources'] = None,
    config: Optional['LensConfig'] = None,
) -> np.ndarray:
    """Propagate ``E_in`` through a real lens ``prescription`` by the
    **Frozen Gaussian Approximation** and return the field at
    ``last-surface-vertex + output_plane_distance`` on the input grid.

    Caustic-accurate peer of :func:`lumenairy.elements.apply_real_lens_gbd`;
    reach for it near foci and fold/cusp caustics where GBD's thawed-beam phase
    mis-renders the interference (see the module docstring).  NumPy only;
    requires the optional ``numba`` accelerator.

    Parameters
    ----------
    E_in : (Ny, Nx) complex ndarray
        Input field.  Rectangular grids and anamorphic (``dx != dy``) pixel
        pitch are supported.
    prescription : dict
        Surface prescription (as consumed by
        :func:`lumenairy.raytrace.surfaces_from_prescription`).
    wavelength, dx : float
        Vacuum wavelength and x grid pitch [m].
    dy : float, optional
        y grid pitch [m] for anamorphic grids; ``None`` (default) uses ``dx``
        (square pixels).  The frozen beamlet stays isotropic with width
        ``w0 = w0_factor * sqrt(dx*dy)``; strong anisotropy (``>~ 3:1``) may need
        a larger ``w0_factor`` to keep the coarse-axis frame well sampled.  The
        momentum swarm is unchanged (``p`` is a physical direction cosine bounded
        by the NA, not by the pixel pitch).
    output_plane_distance : float
        Axial distance past the last surface vertex to evaluate [m].
    w0_factor, w0 : float, optional
        Frozen beamlet width, in units of the pixel pitch (``w0 = w0_factor *
        sqrt(dx*dy)``) or in metres.  ``None`` (default): MATCHED to the
        optics -- the width whose Rayleigh range is twice the optical path
        the beamlets travel (each gap's thickness over its index, air gaps
        included, plus the output distance), floored at the released
        ``5 sqrt(dx dy)``.  The floor is a COMPATIBILITY floor: where it binds
        the output is the released one, bitwise; 2-2.5 dx measured as
        accurate.  The released default tied the width to the pixel, and
        refining the grid shrank the beamlets until the frame lost power (a
        centred beam 0.131 off with P 0.78 on a 256 x 4 um grid).  Every
        width, matched or the caller's, is judged by ``on_beamlet_width``
        (refused when its Rayleigh range is below half the optical path) and
        recorded with its source.
    on_beamlet_width : {'error', 'warn', 'ignore'}
        Policy of that a-priori width check, and of the replica check of a
        stated ``n_p``: the momentum spacing ``dp = 2 p_max / (n_p - 1)``
        must meet ``wavelength / (dp w0) >= 6.8`` (replica level 1e-5).
        When ``p_max`` and ``n_p`` are both stated and the width is not, the
        automatic width is capped at ``wavelength / (6.8 dp)`` (floored at
        ``5 sqrt(dx dy)``; recorded as 'capped by the stated momentum
        grid'); a stated grid that breaks the condition at the width in use
        is refused, the message naming the ``n_p`` that meets it.
    on_aperture_clip : {'error', 'warn', 'ignore'}
        Policy of the two cut readings, recorded on every call: T, the share
        of the beamlet weight whose frozen footprint lies beyond a stop (the
        system stop and every surface's clear aperture and semi-diameter, at
        its own surface; bar ``_FGA_CLIP_BAR``), and the field's amplitude on
        its grid edge (bar ``_FGA_GRID_EDGE_BAR``).  This element applies no
        surface clear aperture itself: a beam one cuts is refused, not run.
    on_ray_bending : {'warn', 'error', 'ignore'}
        Policy of the deflection reading D: the power-weighted mean squared
        change of slope that the prescription gives the INPUT field's own
        rays (traced through it), fixed by the field and the lens -- not by
        the beamlet width or the output distance (bar ``_FGA_BEND_BAR``).
        Default ``'warn'``: the reading does not order the error across
        lenses (see ``_FGA_BEND_BAR``), so it warns and records rather than
        refusing.  Every reading (the cut readings, the width ratio and D)
        is judged before the transport: a call one refuses does not pay for
        it (its record says the power balance was not evaluated), and a
        refusal is led by the reading furthest over its bar.
    dq_step : int, optional
        Position-lattice stride (beamlet-centre spacing in pixels).  ``None``
        (default): 0.30 of the beamlet width in whole pixels, at least 2 (the
        published 2 px wherever the width floor ``5 dx`` binds); a stated
        stride is honoured.  Recorded as ``fga_dq_step`` with its source.
    p_max : float, optional
        Momentum (direction-cosine) half-range of the swarm.  ``None`` (default)
        auto-sizes it to the FIELD's angular content (capped by the system NA) --
        a diverging beam needs its real content covered, a collimated beam ~0.
    n_p : int, optional
        Momentum samples per transverse axis (swarm has ``n_p**2`` directions).
        ``None`` (default) auto-sizes it so the momentum spacing
        ``dp = 2*p_max/(n_p-1)`` is fine enough (``<~ lambda / field-extent``) to
        resolve the phase-space quadrature -- the lever that makes FGA accurate on
        diverging beams (their broad phase-space footprint under-samples at a
        fixed small ``n_p``).  Clamped to ``[7, 61]`` when auto.
        A stated ``n_p`` is honoured and judged by the replica check (see
        ``on_beamlet_width``).
    nsig : float
        Frozen-beamlet window radius in sigmas (per-beamlet cost scales as
        ``nsig**2``).  Default ``3.0``: overlapping beamlets fill the >3-sigma
        tail (`exp(-4.5)`), so the reconstruction is unchanged from the old
        ``4.0`` while ~1.8x faster (verified: fidelity and caustic peak-intensity
        error identical).
    mem_budget_mb : float, optional
        Cap peak memory (~MB) by processing the swarm in chunks.  It bounds BOTH
        dimensions: the MOMENTUM swarm (``chunk`` momenta per batch) AND the
        POSITION lattice (``Nq`` = aperture-support / ``dq_step^2``, chunked into
        ``nq_chunk`` blocks).  So a LARGE aperture runs within the budget as an
        additive sum over lattice chunks instead of OOMing -- the separable
        ``(nq_chunk*Np)`` coefficient array, the per-momentum ray trace (sized to
        the actual FD 9-ray / analytic single-ray Jacobian bundle), and the
        scatter are all bounded by ``nq_chunk``.  The chunked result is identical
        to the full swarm to float round-off (it only reorders an additive sum),
        so this is a pure memory lever.  ``None`` (the default) does NOT process
        the whole swarm unbounded: it defaults to ~25% of the available RAM
        (floored at 1000 MB) so the chunk loop engages and a large-N run does not
        OOM; pass an explicit value to pin a tighter budget, or a large one to
        effectively disable chunking.  Only an absurd budget (a single lattice
        point can't fit) raises.  (A 24 mm-aperture FGA is still impractically
        slow -- the ray trace scales with ``Nq`` -- so control ``Nq`` with
        ``dq_step`` / ``prune_frac`` / ``n_p`` and prefer a lighter propagator
        there, but it no longer OOMs.)

        On a SHARED box the 25%-of-RAM default is measured against the WHOLE
        machine, not this process's share, so it can over-commit.  Set the
        ``LUMENAIRY_MEM_BUDGET_MB`` environment variable to pin the default
        budget (MB) process-wide without threading ``mem_budget_mb`` through
        every call site, and call :func:`fga_memory_estimate` to size a run
        (grid floor + swarm peak, chunked and unchunked) before launching it.
    chunk : int, optional
        Explicit momenta-per-batch (overrides ``mem_budget_mb``).
    prune_frac : float
        Drop launch-lattice points whose windowed ``|E_in|`` is below this
        fraction of the peak -- those beamlets carry a negligible Gabor
        coefficient for every momentum (Cauchy-Schwarz), so the reconstruction is
        unchanged.  Default ``1e-4`` (a dropped beamlet contributes ``< 1e-4`` in
        amplitude / ``1e-8`` in energy): 3-5x faster on concentrated fields, a
        no-op on grid-filling ones.  ``0`` disables it.
    coeff_frac : float
        Skip whole momenta whose peak Gabor coefficient ``max_q |c(q, p)|`` is
        below this fraction of the running global peak -- the field carries ~no
        energy at that direction, so its beamlets (the whole ray trace + scatter)
        are dropped.  Default ``1e-4``: faster for spectrally-concentrated
        (smooth) fields, a no-op for broadband ones.  Conservative/no-loss (the
        running global peak only grows, so it never over-prunes).  ``0`` disables.
    separable : {'auto', True, False}
        Use the faster separable analysis (the tensor-``pv (x) pv`` momentum grid
        factorizes the 2-D Gabor transform into an x-transform reused across every
        ``py`` -- ~``n_p`` x on the analysis) and the recurrence scatter (the
        window phase / Gaussian advance by recurrences, hoisting the cos/sin/exp
        out of the inner loop).  Both are numerically equivalent to the direct
        kernels to well within the FGA error floor (each matches the exact oracle
        to the same fidelity), for a ~1.5-1.8x combined speedup.  ``'auto'``
        (default) enables them when ``n_p >= 5``.
    coarse_stride : int
        Opt-in (default ``1`` = off, exact) coarse-lattice trace.  The ray trace
        is the dominant FGA cost and the exit-vertex map ``(q,p) -> (xv,yv,ux,uy,
        opd,a)`` is smooth and single-valued at the launch plane (the caustic
        fold is DOWNSTREAM), so with ``coarse_stride=M`` only a stride-``M``
        position sub-lattice is traced per momentum and the smooth ray quantities
        are cubic-``map_coordinates``-interpolated to the full lattice (``AW`` is
        reconstructed, never interpolated).  No-loss (fidelity ~``1`` vs the full
        trace; validated), with a direct-trace RIM fallback at the vignetting
        boundary.  The interpolation has a fixed per-point overhead, so the NET
        speedup depends on the trace cost: it grows with the aperture (N) and the
        prescription complexity -- worthwhile for LARGE apertures / multi-surface
        / aspheric lenses (measured ~1.2-1.6x at N=256-384, growing with N), and
        marginal or negative for small grids or cheap (near-free-space) traces,
        where the default ``1`` is best.  Position pruning is not applied on this
        path (``M`` already thins the trace).  Use ``M`` ~ ``4-8``.
    exact_jacobian : bool, optional
        ``None`` (the default) AUTO-selects: the truncation-free analytic
        (forward-mode-AD) differential ray-transfer Jacobian for a
        rotationally-symmetric prescription (every surface a sphere / conic /
        even-asphere, no field-frame coordinate break), the finite-difference
        Jacobian otherwise.  The analytic form is exact vs the FD ``~1e-8``
        truncation, ~``1.2x`` faster on a large aperture, AND ~``5x`` lighter
        (one traced ray vs the FD 9-ray bundle), so a large-N full trace fits a
        memory budget that the FD path OOMs (H4c).  Pass ``True`` to force it
        (still falls back to FD for a freeform, a biconic or a field-frame
        decenter / tilt / sag callable, which the analytic primitive rejects --
        see :func:`_analytic_jacobian_applies`) or ``False`` to force the FD
        Jacobian.  Applies to the full-trace path (``coarse_stride=1``; the
        coarse path uses FD, where the interpolation dominates the accuracy
        budget anyway).
    cache_trace : bool
        Opt-in (default ``False``), effective only with ``coarse_stride > 1``.
        The coarse pre-trace (per-momentum coarse ray-data grids + alive masks)
        is FIELD-INDEPENDENT given the geometry AND the momentum lattice, so
        caching it lets a repeated propagation through the SAME optics skip the
        trace on subsequent calls (lever #2).  Reuse requires the SAME momentum
        lattice: pass EXPLICIT ``p_max`` / ``n_p`` (or vary only the field PHASE),
        since the default auto sampler sizes ``p_max`` from each field's angular
        content -- differing-content fields then get differing swarms and MISS
        the cache.  Bounded, FIFO-evicted cache; each entry is
        the coarse swarm (~ full swarm / ``coarse_stride^2``), so it trades memory
        for the trace time -- worthwhile for repeated same-optics propagations,
        pointless for a one-shot call.  The field-dependent rim is recomputed each
        call, so the result is identical whether cached or not.
    normalize_output : {'none', 'power'}
        ``'none'`` (default) returns the unscaled FGA field; ``'power'``
        rescales it so the output power equals the input power (energy
        conservation improves with ``w0_factor`` -- see the module docstring).
        ``'none'`` means none on EVERY path -- there is no silent rescale.  When
        the auto sampler takes the H5 near-collimated content-sizing path (see
        ``p_max``; a ``RuntimeWarning`` reports it) or
        ``momentum_sampling='adaptive'`` is set, the unscaled field's SHAPE is
        right but its absolute power is not the transmitted power, so
        ``'none'`` is REFUSED there (``on_uncalibrated_scale``).  Before the
        Unreleased change both paths rescaled even under an explicit
        ``'none'``.  The applied mode, the unscaled ``P_out / P_in`` and the
        scale factor are recorded in the numerics fingerprint
        (``resolved``).
    momentum_sampling : {'uniform', 'adaptive'}
        Momentum-swarm node placement.  ``'uniform'`` (default) is the equally
        spaced ``pv = linspace(-p_max, p_max, n_p)`` grid -- byte-identical to
        prior releases.  ``'adaptive'`` is CONTENT-adaptive: the ``n_p`` momentum
        nodes are IMPORTANCE-sampled by the inverse-CDF of the input field's
        (symmetrized) marginal angular power, concentrating samples where the
        field's spectrum -- hence the reconstruction integrand -- has mass, with
        the matching per-node trapezoidal quadrature weights folded into the
        beamlet normalization.  MEASURED (N6b): a NON-improvement -- uniform
        already converges (the reconstruction integrand is the spectrum broadened
        by the beamlet momentum width, so it is not concentrated enough for
        importance sampling to win), so this is opt-in for a genuinely SPARSE /
        multi-peak spectrum, NOT a general fidelity lever.  The nodes still span
        the full ``[-p_max, p_max]`` (beamlet-completeness coverage preserved).
        Because the non-uniform quadrature carries the correct RELATIVE per-node
        weights (the SHAPE) but not the calibrated uniform absolute scale, the
        adaptive output's absolute power is not the transmitted power; pass
        ``normalize_output='power'`` to rescale it (it is no longer rescaled
        automatically).
    on_power_gain : {'error', 'warn', 'ignore'}, default 'error'
        Passivity guard (:mod:`lumenairy._passivity`): the element is
        lossless, so an UNSCALED output power above ``1 + 1e-2`` of the input
        is wrong and the call refuses it (``PowerGainError``, a
        ``ValueError``) whichever ``normalize_output`` is asked for -- except
        ``momentum_sampling='adaptive'`` with ``'power'`` (uncalibrated scale
        by design; recorded as not judged).  Measured: a beam 15 mrad off
        axis on a coarse grid 1.46x, a plate at 50 mrad near Nyquist 4.4x.
        ``'warn'`` returns the result with a ``RuntimeWarning``; ``'ignore'``
        records only.  The ratio is recorded either way.  The check is
        NECESSARY, not sufficient: a result can pass it and still be wrong
        (a loss-direction failure, such as a missing stop, lowers the power).
    on_uncalibrated_scale : {'error', 'warn', 'ignore'}, default 'error'
        What to do when ``normalize_output='none'`` meets a momentum swarm whose
        unscaled power is not a physical quantity: an under-complete swarm,
        ``p_max`` at or below 0.75 of the beamlet completeness floor whoever chose
        it (the auto sampler's content-sized swarm: measured 0.065-0.29 of the
        transmitted power on an f ~ 6 mm singlet, falling as dx^2; an explicit
        p_max 0.005 gave 0.593), or the adaptive swarm (see
        ``PMAX_COMPLETE_FRACTION`` for the measured threshold).  ``'error'``
        raises ``UncalibratedScaleError`` (a ``ValueError``) naming the
        remedies (``normalize_output='power'``, or an explicit ``p_max`` above
        0.75 of the beamlet completeness floor -- the message prints the
        smallest such value to 3 significant figures, rounded up -- or uniform
        sampling);
        ``'warn'`` returns the unscaled field with a ``RuntimeWarning``;
        ``'ignore'`` records only.  Recorded as guard ``fga:uncalibrated_scale``.

    geometry, numerics, resources, config : optional
        :class:`~lumenairy.LensGeometry` / :class:`~lumenairy.LensNumerics` /
        :class:`~lumenairy.LensResources`, or the
        :class:`~lumenairy.LensConfig` that holds all three, as an alternative
        to spelling the settings out as keywords.  Purely ADDITIVE: every
        keyword above still works with the same default, and a call that
        passes none of the four runs exactly the code it ran before.  FGA
        shares only ``dy`` and ``output_plane_distance`` with its siblings --
        the rest of this signature is swarm-specific tuning and is
        deliberately keyword-only; see ``docs/lens_configuration.md``.  A set
        field this function has no parameter for RAISES, so use
        ``config.narrowed_to('apply_real_lens_fga')`` to reuse a config built
        for another engine.

    Returns
    -------
    (Ny, Nx) complex ndarray
        The field at the output plane.
    """
    from .._validation import _check_2d_scalar_field
    _check_2d_scalar_field(E_in, 'apply_real_lens_fga', input_kind='field')
    from .._guards import refuse_non_finite_scalars as _rnfs_entry
    _rnfs_entry('apply_real_lens_fga', wavelength=wavelength, dx=dx, dy=dy, output_plane_distance=output_plane_distance, w0_factor=w0_factor, w0=w0, p_max=p_max, nsig=nsig, mem_budget_mb=mem_budget_mb, prune_frac=prune_frac, coeff_frac=coeff_frac, n_p=n_p, dq_step=dq_step, chunk=chunk, coarse_stride=coarse_stride)
    _refuse_negative_infinite_budget(mem_budget_mb, 'apply_real_lens_fga')
    # Config objects, if any, are merged into the keywords and the call is
    # re-entered with them -- so the configured path is the SAME code as the
    # equivalent keyword call, by construction rather than by review.  Four
    # ``is not None`` tests when nothing is configured; nothing else changes.
    if _wants_config(geometry, numerics, resources, config):
        return apply_real_lens_fga(E_in, **_resolve_lens_config(
            apply_real_lens_fga, locals(), geometry=geometry,
            numerics=numerics, resources=resources, config=config))
    xp = array_namespace(E_in)
    if xp.__name__ != "numpy":
        raise NotImplementedError(
            "apply_real_lens_fga is NumPy-only (the ray trace + numba swarm "
            "sum). Pass a NumPy array.")
    # One NaN in the dark tail died here with an unrelated
    # "zero-size array to reduction operation" from the sampler; refuse it
    # with its cause and index.
    from .._guards import refuse_non_finite, refuse_non_finite_scalars
    refuse_non_finite(E_in, 'apply_real_lens_fga', xp=np)
    refuse_non_finite_scalars('apply_real_lens_fga', dx=dx, dy=dy,
                              wavelength=wavelength,
                              output_plane_distance=output_plane_distance)
    E_in = np.asarray(E_in, dtype=np.complex128)
    if normalize_output not in ("none", "power"):
        raise ValueError(
            "normalize_output must be 'none' or 'power', got "
            f"{normalize_output!r}.")
    if momentum_sampling not in ("uniform", "adaptive"):
        raise ValueError(
            "momentum_sampling must be 'uniform' or 'adaptive', got "
            f"{momentum_sampling!r}.")
    on_power_gain = _power_gain_policy(on_power_gain, "apply_real_lens_fga")
    on_uncalibrated_scale = _guard_policy('on_uncalibrated_scale', on_uncalibrated_scale,
                                          "apply_real_lens_fga")
    if mem_budget_mb is None:                       # H4a: engage the chunk loop
        mem_budget_mb = _default_mem_budget_mb()
    dyg = float(dx) if dy is None else float(dy)
    _w_auto, _dq_in = (w0 is None and w0_factor is None), dq_step
    w0, dq_step = _beamlet_frame(
        prescription, float(wavelength), float(dx), dyg,
        float(output_plane_distance), w0_factor=w0_factor, w0=w0,
        dq_step=dq_step, on_beamlet_width=on_beamlet_width, fn='apply_real_lens_fga',
        p_max=p_max, n_p=n_p)
    _w_lim, _dq_lim = _stop_limited_width(
        E_in, w0, _w_auto, float(dx), dyg, prescription, float(wavelength),
        float(output_plane_distance), _dq_in)
    if _dq_lim is not None:
        w0, dq_step = _w_lim, _dq_lim
    _findings = _aperture_clip_findings(E_in, w0, float(dx), dyg, prescription,
                                        float(wavelength), on_aperture_clip,
                                        'apply_real_lens_fga')
    _findings += _ray_bending_finding(E_in, float(dx), dyg, prescription,
                                      float(wavelength), on_ray_bending,
                                      'apply_real_lens_fga')
    _refuse_before_transport(_findings, 'apply_real_lens_fga')
    _m = _lattice_margin(E_in, w0, float(dx), dyg)
    E_run = np.pad(E_in, _m) if _m else E_in
    _samp = {}
    _n_p_stated = n_p is not None
    p_max, n_p = _resolve_sampling(E_in, float(dx), dyg, float(wavelength), w0,
                                   prescription, p_max, n_p, info=_samp)
    if _n_p_stated:
        _judge_stated_momentum_grid(float(wavelength), w0, p_max, n_p,
                                    on_beamlet_width, 'apply_real_lens_fga')
    _fga_uncalibrated_scale_guard(
        normalize_output, bool(_samp.get('content_override', False)), momentum_sampling,
        on_uncalibrated_scale, float(wavelength), w0, float(p_max), "apply_real_lens_fga")
    _judge_frame_focus(E_in, w0, float(dx), dyg, prescription, float(wavelength),
                       float(p_max), on_beamlet_width, 'apply_real_lens_fga')
    nodes = (None if momentum_sampling == "uniform" else
             _adaptive_momentum_nodes(E_in, float(dx), dyg, float(wavelength),
                                      w0, float(p_max), int(n_p)))
    chunk_eff = _chunk_from_budget(E_run.shape, int(dq_step), chunk, mem_budget_mb)
    _foot = {}
    out = _fga_through_lens(
        E_run, float(dx), dyg, prescription, float(wavelength), w0,
        float(output_plane_distance), int(dq_step), float(p_max), int(n_p),
        float(nsig), chunk=chunk_eff, prune_frac=float(prune_frac),
        coeff_frac=float(coeff_frac), separable=separable,
        mem_budget_mb=mem_budget_mb, coarse_stride=int(coarse_stride),
        exact_jacobian=exact_jacobian, cache_trace=bool(cache_trace),
        momentum_nodes=nodes, footprint=_foot, crop=_m)
    if _m:
        out = out[_m:-_m, _m:-_m]
    _judge_findings(_findings, 'apply_real_lens_fga')
    # Conventions audit item 9 (user decision 2026-12-05: no rescaling by default
    # for every method): 'none' means none.  Before, the H5 content-sized swarm
    # (near-collimated input, under-complete) and momentum_sampling='adaptive'
    # (uncalibrated absolute scale) rescaled to the input power EVEN under an
    # explicit 'none', and the record said 'none'.  Both now return the unscaled
    # field (its SHAPE is what those paths get right; the absolute power is
    # recorded so it can be judged) and rescale only on 'power'.
    out, _ = _fga_apply_normalisation(
        out, float(np.sum(np.abs(E_in) ** 2)), normalize_output,
        content_override=bool(_samp.get('content_override', False)),
        momentum_sampling=momentum_sampling, on_power_gain=on_power_gain,
        fn='apply_real_lens_fga', footprint=_foot)
    _off_grid_warning(_foot, on_aperture_clip, 'apply_real_lens_fga')
    return out


#: Fraction of the beamlet completeness floor below which a momentum swarm is
#: judged under-complete (review round 3, B1).  MEASURED, unscaled power vs an
#: explicit p_max / floor, uniform sampling (w0 = 5 dx):
#:   p_max/floor        0.25   0.50   0.60   0.70   0.75   0.80   0.90   1.00
#:   f 6 mm,  N 256     0.226  0.867  0.960  0.988  0.9916 0.9927 0.9922 0.9915
#:   f 6 mm,  N 384     0.328  0.933  0.981  0.9916 0.9928 0.9932 0.9933 0.9935
#:   f 30 mm, N 256     0.353  0.948  0.990  0.9985 0.9994 0.9997 0.9998 0.9998
#: (traced element 0.9926 / 0.9962 / 1.0000).  From 0.75 up the power sits on
#: its plateau to <= 1.1e-3; at 0.70 it is 4e-3 low.  So 0.75.  The bound is
#: INCLUSIVE (review round 4, B5): a swarm at or below 0.75 of the floor is
#: refused, 0.75 itself included to ``_PMAX_RATIO_RTOL`` relative, so that
#: 0.75 x floor computed with different floating-point round-off is refused
#: the same way every time (it used to be refused or not by one ulp).
PMAX_COMPLETE_FRACTION = 0.75

#: Relative round-off band on ``PMAX_COMPLETE_FRACTION`` counted as "at" the
#: bound (and so refused).  A tightening: it refuses ratios up to 0.75 (1 +
#: 1e-12), never accepts anything below 0.75.
_PMAX_RATIO_RTOL = 1e-12


def _pmax_refused(p_max, floor):
    """True when ``p_max`` is at or below ``PMAX_COMPLETE_FRACTION`` of the
    beamlet completeness ``floor`` -- the one comparison the guard and the
    printed remedy share."""
    ratio = float(p_max) / floor if floor > 0 else float('inf')
    return ratio <= PMAX_COMPLETE_FRACTION * (1.0 + _PMAX_RATIO_RTOL)


def _pmax_remedy(floor):
    """The smallest 3-significant-figure p_max, as printed, that the guard
    ACCEPTS (review round 4, B5: the message used to print 0.75 x floor
    rounded to nearest -- 0.75 x 0.013344 = 0.010008 printed "0.01", which is
    itself refused, ratio 0.7494).  Rounded UP, then checked by re-parsing the
    printed text through the guard's own comparison."""
    import math
    thr = PMAX_COMPLETE_FRACTION * floor
    step = 10.0 ** (math.floor(math.log10(thr)) - 2)
    p = math.ceil(thr / step) * step
    for _ in range(1000):
        s = f'{p:.3g}'
        if not _pmax_refused(float(s), floor):
            return s
        p += step
    raise AssertionError(f'no 3-significant-figure p_max above {thr!r} passes')  # pragma: no cover


def _fga_uncalibrated_scale_guard(normalize_output, content_override, momentum_sampling,
                                  policy, wavelength, w0, p_max, fn):
    """Refuse (policy 'error', the default), warn or record an
    under-complete momentum swarm under ANY normalisation (its shape is wrong
    too, so rescaling is no remedy), and ``normalize_output='none'`` on the
    adaptive swarm, whose UNSCALED power is not a physical quantity.

    The criterion judges the SWARM, whoever chose it (review round 3, B1): an
    under-complete swarm, ``p_max`` at or below ``PMAX_COMPLETE_FRACTION`` (0.75) of
    the beamlet completeness floor ``_PMAX_BEAMLET_C / (k w0)`` -- the auto
    sampler's content-sized swarm (always far below: p_max = 3x the field's
    content where the floor exceeds 10x it), an explicit small ``p_max``, or
    an NA-capped auto swarm -- or the adaptive swarm (absolute scale
    uncalibrated by design, 1.42-1.68 on smooth beams).

    Why the swarm's completeness and not the sampler's choice: the deficit is
    the frame's momentum truncation, whoever truncates it.  MEASURED on the
    content-sized path (collimated w = 0.6 mm beam, f ~ 6 mm N-BK7 singlet,
    2 mm aperture, 2.4 mm grid, traced element 0.993-0.996): unscaled power
    0.293 / 0.194 / 0.134 / 0.093 / 0.065 at N = 256 / 320 / 384 / 448 / 512
    (falling as dx^2.15); at fixed content-sized p_max it CONVERGES in n_p
    (0.293 / 0.230 / 0.206 at n_p 7 / 15 / 31, N 256) to a wrong value, so it
    is not a missing quadrature measure; neither the truncated frame's
    analytic coverage factor nor the swarm's own t = 0 reconstruction power
    corrects it at every pitch.  An explicit p_max 0.00366 / 0.005 (below the
    floor 0.0133) returned 0.2925 / 0.593 silently before this criterion.
    See the convergence table at ``PMAX_COMPLETE_FRACTION``."""
    floor = _PMAX_BEAMLET_C / ((2.0 * np.pi / wavelength) * w0)
    ratio = float(p_max) / floor if floor > 0 else float('inf')
    under = _pmax_refused(p_max, floor)
    path = ('content-sized' if content_override else
            'adaptive' if momentum_sampling == 'adaptive' else
            'under-complete' if under else None)
    # an under-complete swarm (the content-sized one included) is refused
    # whatever the normalisation: rescaling does not repair its shape; the
    # adaptive swarm only under 'none' (its absolute scale is the issue there)
    fired = bool(under) or (normalize_output == 'none' and path is not None)
    msg = None
    if fired and normalize_output != 'none':
        how = ("the auto sampler sized the momentum swarm to the field's angular "
               f"content (p_max {p_max:.3g}; a near-collimated input)"
               if content_override else
               f"the momentum swarm is under-complete (p_max {p_max:.3g})")
        msg = (f"{fn}: {how}: p_max is {ratio:.4f} of the beamlet completeness floor "
               f"{floor:.5g}, at or below {PMAX_COMPLETE_FRACTION}, so the swarm cannot "
               "reconstruct the field -- its shape is wrong as well as its power "
               "(measured 0.51 relative L2 after the best complex scale on an f ~ 6 mm "
               "singlet, 5.8e-3 on f ~ 50 mm), and "
               f"normalize_output={normalize_output!r} only rescales it.  Pass an "
               f"explicit p_max >= {_pmax_remedy(floor)} (above {PMAX_COMPLETE_FRACTION} "
               "of the floor, rounded up: a complete swarm).  "
               "on_uncalibrated_scale='warn' runs anyway.")
    elif fired:
        how = {
            'content-sized': ("the auto sampler sized the momentum swarm to the field's "
                              f"angular content (p_max {p_max:.3g}; a near-collimated input "
                              "into a strongly focusing system)"),
            'under-complete': (f"the momentum swarm is under-complete (p_max {p_max:.3g} is "
                               f"{ratio:.4f} of the beamlet completeness floor {floor:.5g}, "
                               f"at or below {PMAX_COMPLETE_FRACTION}, where it is refused; "
                               f"below {PMAX_COMPLETE_FRACTION} the unscaled power falls "
                               "short: 0.87 at 0.5, 0.23 at 0.25 on an f ~ 6 mm singlet)"),
            'adaptive': ("momentum_sampling='adaptive' places the momentum nodes by the "
                         "field's spectrum"),
        }[path]
        fix = (f"or an explicit p_max >= {_pmax_remedy(floor)} "
               f"(above {PMAX_COMPLETE_FRACTION} of the beamlet completeness floor, rounded "
               "up: a complete swarm whose unscaled power is physical, at the risk of the "
               "focused-halo artifact the content sizing avoids)"
               if path != 'adaptive' else "or momentum_sampling='uniform'")
        msg = (f"{fn}: normalize_output='none' was asked for, but {how}, and that "
               "swarm's absolute power scale is not calibrated (measured 0.065-0.29 of "
               "the transmitted power on an f ~ 6 mm singlet, falling as dx^2, for the "
               "content-sized swarm; 1.4-1.7x for the adaptive one).  Pass "
               f"{fix[3:]}.  normalize_output='power' does not fix it: it rescales the "
               "same swarm, whose shape is off too (measured 0.51 relative L2 after "
               "the best complex scale on an f ~ 6 mm singlet, 5.8e-3 on f ~ 50 mm; "
               "the adaptive swarm 2.4e-3 to 5.8e-3).  "
               "on_uncalibrated_scale='warn' returns the unscaled field anyway.")
    _fpr.note_guard('fga:uncalibrated_scale', fired=bool(fired), disposition=policy,
                    value=path, threshold=PMAX_COMPLETE_FRACTION, message=msg,
                    p_max_over_floor=ratio)
    if fired:
        if policy == 'error':
            _fpr.note_resolved(normalize_output_applied='refused',
                               refused_by='fga:uncalibrated_scale',
                               fga_content_override=bool(content_override),
                               fga_momentum_sampling=momentum_sampling)
            raise _UncalibratedScaleError(msg)
        if policy == 'warn':
            warnings.warn(msg, RuntimeWarning, stacklevel=3)


def _fga_apply_normalisation(out, pin, normalize_output, *, content_override,
                             momentum_sampling, extra=(), on_power_gain='error',
                             fn='apply_real_lens_fga', footprint=None):
    """Apply ``normalize_output`` to the transverse field ``out`` (one array, or
    a tuple of arrays whose powers add) and record what was applied: the
    applied mode, the unscaled ``P_out / P_in`` and the scale factor (1.0 when
    none).  ``extra`` arrays (E_z) are scaled with ``out`` but not counted.

    Passivity guard first (``on_power_gain``, :mod:`lumenairy._passivity`): the
    UNSCALED power is judged whatever ``normalize_output`` asks for -- except
    on the adaptive swarm with ``'power'``, whose unscaled scale is
    uncalibrated by design (measured 1.42-1.68x on smooth beams); that case is
    recorded as not judged rather than refused."""
    parts = out if isinstance(out, tuple) else (out,)
    with np.errstate(over='ignore', invalid='ignore'):
        pout = float(sum(np.sum(np.abs(a) ** 2) for a in parts))
    ratio = pout / pin if pin > 0.0 else float('nan')
    if momentum_sampling == "adaptive" and normalize_output == "power":
        _fpr.note_guard('fga:power_gain', fired=None, disposition=on_power_gain,
                        value=ratio, threshold=1.0 + _PASSIVITY_MARGIN,
                        message="not judged: momentum_sampling='adaptive' has no "
                                "calibrated absolute scale and 'power' was asked for")
    else:
        loss = {}
        if footprint is None:
            pass                                       # loss side not judged
        elif not footprint.get('total'):
            loss = dict(loss_skipped='the beamlet power budget was not '
                                     'accumulated on this path (coarse '
                                     'trace or an empty swarm)')
        elif momentum_sampling == "adaptive":
            loss = dict(loss_skipped="momentum_sampling='adaptive' has no "
                                     "calibrated absolute scale")
        else:
            tot = footprint['total']
            kept = 1.0 - (footprint['vignetted'] + footprint['off_grid']) / tot
            _fpr.note_resolved(
                fga_power_vignetted_frac=footprint['vignetted'] / tot,
                fga_power_off_grid_frac=footprint['off_grid'] / tot)
            loss = dict(p_expected=pin * kept, loss_bar=_FGA_LOSS_BAR,
                        loss_causes=(
                            "a beamlet frame that cannot hold the field -- "
                            "beamlets narrower than the element's own "
                            "propagation scale spread out of the swarm "
                            "(see the recorded Rayleigh-range ratio)"))
        _check_passive(
            pin, pout, policy=on_power_gain, fn=fn, guard='fga:power_gain',
            causes=("phase-space sampling too coarse for the field: an exit-plane "
                    "phase near the grid's Nyquist limit (residual tilt or a "
                    "coarse pitch -- refine dx), or a momentum swarm that does "
                    "not match the field (momentum_sampling='adaptive' under "
                    "'none' has no calibrated absolute scale)"), **loss)
    scale = 1.0
    if normalize_output == "power" and pout > 0.0 and pin > 0.0:
        scale = math.sqrt(pin / pout)
        parts = tuple(a * scale for a in parts)
        extra = tuple(a * scale for a in extra)
    _fpr.note_resolved(normalize_output_applied=normalize_output,
                       power_ratio_unscaled=ratio, normalize_scale=scale,
                       fga_content_override=bool(content_override),
                       fga_momentum_sampling=momentum_sampling)
    res = parts if isinstance(out, tuple) else parts[0]
    return res, extra


def fga_memory_estimate(
    N: Any,
    dx: float,
    prescription: Dict[str, Any],
    wavelength: float,
    *,
    dy: Optional[float] = None,
    E_in: Optional[np.ndarray] = None,
    output_plane_distance: float = 0.0,
    p_max: Optional[float] = None,
    n_p: Optional[int] = None,
    dq_step: Optional[int] = None,
    w0_factor: Optional[float] = None,
    w0: Optional[float] = None,
    nsig: float = 3.0,
    prune_frac: float = 1e-4,
    vector: bool = False,
    exact_jacobian: Optional[bool] = None,
    mem_budget_mb: Optional[float] = None,
) -> Dict[str, Any]:
    """Predict FGA peak memory for a run BEFORE launching it (C2 / H4 model).

    Exposes the same memory model the chunk sizer uses (via the shared
    :func:`_fga_lattice_point_bytes`), so a caller can size a large-aperture
    :func:`apply_real_lens_fga` / :func:`apply_real_lens_fga_vector` on a shared
    box -- pick ``dq_step`` / ``n_p`` / an explicit ``mem_budget_mb`` (or the
    ``LUMENAIRY_MEM_BUDGET_MB`` env override) -- instead of discovering an OOM at
    runtime (the H8 agent had to reverse-engineer these numbers).

    Three memory pools:

    * a FIXED full-grid floor (``grid_arrays_mb``) -- the input field, the
      ``outr``/``outi`` accumulators and the complex output; it does NOT shrink
      with the swarm chunking and is not bounded by ``mem_budget_mb``;
    * a FIXED Gabor-window pool (``gabor_window_mb``, v5.30 / audit P9) -- the
      shared separable window + phase tables and the per-numba-worker inner-x
      workspace, both sized by the window half-width ``int(nsig*w0/dx) + 1``.
      This is the only term ``nsig`` moves, and it is why ``nsig`` is read at
      all (see below).  Zero on the direct kernel (``n_p < 5``), which
      accumulates into scalars;
    * the beamlet SWARM (``swarm_peak_mb``) -- ``Nq`` position-lattice points x
      ``Np = n_p**2`` momenta; THIS is what ``mem_budget_mb`` bounds by chunking
      the ``Nq`` lattice into ``nq_chunk`` blocks, giving ``chunked_swarm_peak_mb``.

    ``peak_unchunked_mb`` / ``peak_chunked_mb`` are the two fixed pools plus the
    corresponding swarm term.

    Parameters
    ----------
    N : int or (Ny, Nx)
        Grid size (square when an int).  Ignored (and overridden) when ``E_in``
        is given.
    dx, wavelength : float
        Grid pitch and vacuum wavelength [m].
    prescription : dict
        Same surface prescription ``apply_real_lens_fga`` consumes (used for the
        NA cap and the analytic-vs-FD Jacobian selection).
    dy : float, optional
        y pitch for anamorphic grids; ``None`` -> ``dx``.
    E_in : ndarray, optional
        The actual input field.  When given, ``p_max`` / ``n_p`` are auto-sized
        from its true angular content (the accurate estimate); its shape sets
        ``N``.  When omitted, the auto momentum sizing uses the system-NA cone as
        an UPPER BOUND (``sampling_basis='na_cap_upper_bound'``) -- a diverging
        field's real ``p_max`` never exceeds it, so the estimate is conservative.
    p_max, n_p : optional
        Explicit swarm sampling (bypasses auto-sizing), matching the same kwargs
        on ``apply_real_lens_fga``.
    output_plane_distance : float, default 0.0
        The plane the run will read.  The automatic beamlet width is matched
        to the optical path INCLUDING this distance, and the centre spacing
        follows the width, so the estimate is of the run's frame only when the
        same distance is passed: left at 0 it estimates the exit-plane frame
        (a w 150 um beam on 256 x 4 um past an R +-25 mm singlet: 106 MB and
        13723 lattice points at 0, against 14.7 MB and 400 points for the
        frame a 50 mm run uses).
    dq_step, w0_factor, nsig, exact_jacobian, mem_budget_mb :
        As on :func:`apply_real_lens_fga`.  ``mem_budget_mb=None`` uses the
        library default (env override or 25%-of-RAM).  ``nsig`` sizes the
        Gabor-window pool (``gabor_window_mb``) -- see the pool list above.
    vector : bool, default False
        Size the vector (``apply_real_lens_fga_vector``) path: two input fields
        and a ``cfull_mult=2`` coefficient array.

    Returns
    -------
    dict
        ``Ny, Nx, dx, dy, p_max, n_p, Np, dq_step, Nq_full, use_separable,
        exact_jacobian, bytes_per_lattice_point, swarm_peak_mb,
        chunked_swarm_peak_mb, grid_arrays_mb, nsig, gabor_window_mb,
        peak_unchunked_mb, peak_chunked_mb, budget_mb, nq_chunk,
        swarm_fits_budget, sampling_basis, n_p_target``.
        ``Nq_full`` is the UN-pruned lattice
        (upper bound; ``prune_frac`` reduces it for a concentrated field), and
        ``n_p_target`` (when set) is the un-clamped ``n_p`` that would meet the
        ``dp`` target -- the memory of that finer swarm scales by
        ``(n_p_target / n_p)**2``.

    .. versionchanged:: 5.30
        ``nsig`` is now READ (audit P9).  It was documented as
        "as on :func:`apply_real_lens_fga`" but never consulted, so the
        whole estimate was bit-identical for ``nsig`` = 1.0 and 12.0 while
        the real path reads it six times.  It now sizes the new
        ``gabor_window_mb`` pool, and ``nsig`` itself is echoed back in the
        result dict.  Every other key is unchanged;
        ``peak_unchunked_mb`` / ``peak_chunked_mb`` grow by
        ``gabor_window_mb``.
    """
    from .._guards import refuse_non_finite_scalars as _rnfs_entry
    _rnfs_entry('fga_memory_estimate', N=N, dx=dx, wavelength=wavelength, dy=dy, output_plane_distance=output_plane_distance, p_max=p_max, w0_factor=w0_factor, w0=w0, nsig=nsig, prune_frac=prune_frac, mem_budget_mb=mem_budget_mb, n_p=n_p, dq_step=dq_step)
    _refuse_negative_infinite_budget(mem_budget_mb, 'fga_memory_estimate')
    from .._guards import refuse_non_finite as _rnf_entry
    if E_in is not None:
        _rnf_entry(E_in, 'fga_memory_estimate', skip_if_traced=True)
    from ..raytrace import surfaces_from_prescription

    if E_in is not None:
        Ny, Nx = int(np.shape(E_in)[0]), int(np.shape(E_in)[1])
    elif isinstance(N, (tuple, list)) and len(N) == 2:
        Ny, Nx = int(N[0]), int(N[1])
    else:
        Ny = Nx = int(N)
    dyg = float(dx) if dy is None else float(dy)
    w0, dq_step = _beamlet_frame(
        prescription, float(wavelength), float(dx), dyg,
        float(output_plane_distance), w0_factor=w0_factor, w0=w0,
        dq_step=dq_step, on_beamlet_width='ignore', fn='fga_memory_estimate',
        p_max=p_max, n_p=n_p)
    k = 2.0 * np.pi / float(wavelength)

    # ---- resolve the momentum swarm (p_max, n_p) -----------------------
    n_p_target = None
    if p_max is not None and n_p is not None:
        p_max_r, n_p_r = float(p_max), int(n_p)
        sampling_basis = 'explicit'
    elif E_in is not None:
        _info: Dict[str, Any] = {}
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')      # sizing call: no side warnings
            p_max_r, n_p_r = _resolve_sampling(
                np.asarray(E_in, dtype=np.complex128), float(dx), dyg,
                float(wavelength), w0, prescription, p_max, n_p, info=_info)
        n_p_target = _info.get('n_p_target')
        sampling_basis = 'field_content'
    else:
        # No field: size p_max from the system-NA cone (x1.5 tail) as an upper
        # bound, floored at the beamlet-completeness width, then n_p to the dp
        # target -- the same arithmetic _resolve_sampling uses, minus the
        # (field-dependent) content term.
        na_cap = _default_p_max(prescription, float(wavelength),
                                powerless_uncapped=True)
        beamlet_floor = _PMAX_BEAMLET_C / (k * w0)
        if p_max is not None:
            p_max_r = float(p_max)
        elif np.isfinite(na_cap):
            p_max_r = float(max(beamlet_floor, 1.5 * na_cap))
        else:
            p_max_r = float(beamlet_floor)
        if n_p is not None:
            n_p_r = int(n_p)
        else:
            n_p_want = int(np.ceil(2.0 * p_max_r / _dp_target(wavelength, w0))) | 1
            n_p_r = int(min(61, max(7, n_p_want)))
            if n_p_r < n_p_want:
                n_p_target = int(n_p_want)
        sampling_basis = 'na_cap_upper_bound'

    Np = int(n_p_r) * int(n_p_r)
    use_sep = n_p_r >= 5
    cfull_mult = 2.0 if vector else 1.0

    # ---- analytic (single-ray) vs FD (9-ray bundle) Jacobian -----------
    surfs = surfaces_from_prescription(prescription)
    analytic_ok = _analytic_jacobian_applies(surfs)
    exact = analytic_ok if exact_jacobian is None else bool(exact_jacobian)
    fd_bundle = not (exact and analytic_ok)

    # ---- lattice + per-point memory ------------------------------------
    # the lattice extension the run would apply (0 for a field dark at its
    # grid edge, and when no field is given)
    _m = (_lattice_margin(np.asarray(E_in), w0, float(dx), dyg)
          if E_in is not None else 0)
    Nq_full = (len(range(0, Nx + 2 * _m, int(dq_step)))
               * len(range(0, Ny + 2 * _m, int(dq_step))))
    if E_in is not None and float(prune_frac) > 0.0:
        # the run drops lattice points with negligible windowed |u0|
        # (_lattice_support_mask); count the ones it keeps, or a beam-sized
        # field is estimated as if it filled the grid (measured 5.0 / 14.2 GB
        # predicted at 256 / 512 x 10 um against a 0.44 GB peak)
        _Ei = np.asarray(E_in)
        Nq_full = int(np.count_nonzero(_lattice_support_mask(
            np.pad(_Ei, _m) if _m else _Ei, float(dx), dyg, int(dq_step), w0,
            float(nsig), float(prune_frac))))
    per = _fga_lattice_point_bytes(Np, Np, use_sep, cfull_mult, fd_bundle)
    swarm_peak_mb = Nq_full * per / 1e6
    grid_bytes = _FGA_GRID_BYTES_PER_PX_SCALAR * (2.0 if vector else 1.0)
    grid_arrays_mb = grid_bytes * float(Ny) * float(Nx) / 1e6

    # ---- audit P9: the nsig-sized Gabor-window pool ---------------------
    # ``nsig`` was documented here but never read, while ``_fga_coarse`` /
    # ``_gabor_coeff*`` / ``_lattice_support_mask`` read it 6x -- so the
    # estimate was bit-identical for nsig = 1 and nsig = 12 (measured).
    # This is a third FIXED pool alongside the grid floor: it does not
    # shrink with the lattice chunking and is not bounded by
    # ``mem_budget_mb`` (the chunk sizer bounds the swarm only).
    gabor_window_mb = _fga_gabor_window_bytes(
        float(nsig), w0, float(dx), dyg, int(n_p_r), use_sep,
        cfull_mult=cfull_mult) / 1e6
    fixed_mb = grid_arrays_mb + gabor_window_mb

    budget = (float(mem_budget_mb) if mem_budget_mb is not None
              else _default_mem_budget_mb())
    nq_chunk = _resolve_nq_chunk(Nq_full, Np, use_sep, Np, budget,
                                 'fga_memory_estimate', cfull_mult=cfull_mult,
                                 fd_bundle=fd_bundle)
    chunk_nq = Nq_full if nq_chunk is None else int(nq_chunk)
    chunked_swarm_peak_mb = chunk_nq * per / 1e6

    return {
        'Ny': Ny, 'Nx': Nx, 'dx': float(dx), 'dy': dyg,
        'p_max': float(p_max_r), 'n_p': int(n_p_r), 'Np': int(Np),
        'dq_step': int(dq_step), 'Nq_full': int(Nq_full),
        'use_separable': bool(use_sep), 'exact_jacobian': bool(exact),
        'bytes_per_lattice_point': float(per),
        'swarm_peak_mb': float(swarm_peak_mb),
        'chunked_swarm_peak_mb': float(chunked_swarm_peak_mb),
        'grid_arrays_mb': float(grid_arrays_mb),
        'nsig': float(nsig),
        'gabor_window_mb': float(gabor_window_mb),
        'peak_unchunked_mb': float(fixed_mb + swarm_peak_mb),
        'peak_chunked_mb': float(fixed_mb + chunked_swarm_peak_mb),
        'budget_mb': float(budget),
        'nq_chunk': (None if nq_chunk is None else int(nq_chunk)),
        'swarm_fits_budget': bool(nq_chunk is None),
        'sampling_basis': sampling_basis,
        'n_p_target': (None if n_p_target is None else int(n_p_target)),
    }


def _fga_vector_through_lens(Ex, Ey, dx, dyg, prescription, wavelength, w0,
                             z_image, dq_step, p_max, n_p, nsig, chunk=None,
                             prune_frac=0.0, coeff_frac=0.0, separable="auto",
                             mem_budget_mb=None, momentum_nodes=None):
    """Vector (Jones) FGA transport: returns ``(Ex, Ey, Ez)`` at the output
    plane.  The scalar transport (ray map + HK weight + OPL) is shared by both
    polarization channels; each beamlet additionally carries the per-beamlet 2x2
    Fresnel Jones matrix (polarization ray tracing, s/p per surface -- the s/p
    frame rotation IS the geometric phase), and the longitudinal ``Ez`` is added
    from the exit-ray directions (``E.k = 0``).  ``dx`` / ``dyg`` are the
    (possibly anamorphic) x / y pixel pitches.  ``separable`` (True/False/'auto')
    uses the faster ULP-identical separable analysis + recurrence scatter."""
    from ..propagators.gbd import _fresnel_jones_matrix_per_beamlet
    from ..raytrace import surfaces_from_prescription
    from ..raytrace.differential import ray_transfer_jacobian

    k = 2.0 * np.pi / wavelength
    Ny, Nx = Ex.shape
    x0 = -(Nx / 2) * dx
    y0 = -(Ny / 2) * dyg
    Ag = (1.0 / (np.pi * w0 ** 2)) ** 0.5
    qx, qy, px, py, dp, wp = _swarm_lattice(Ny, Nx, dx, dyg, x0, y0, dq_step,
                                            p_max, n_p, nodes=momentum_nodes)
    if prune_frac > 0.0:
        supp = np.sqrt(np.abs(Ex) ** 2 + np.abs(Ey) ** 2)
        keep = _lattice_support_mask(supp, dx, dyg, dq_step, w0, nsig,
                                     prune_frac)
        qx = qx[keep]
        qy = qy[keep]
    Nq = qx.shape[0]
    Np = px.shape[0]
    C = ((k / (2.0 * np.pi)) ** 2 * (dq_step ** 2 * dx * dyg) * (dp ** 2)) / 2.0
    Cp = (None if wp is None else
          ((k / (2.0 * np.pi)) ** 2 * (dq_step ** 2 * dx * dyg)) / 2.0 * wp)

    surfs = [_copy.copy(s) for s in surfaces_from_prescription(prescription)]
    surfs[-1].thickness = 0.0
    # WAVE5-E / VERIFY-WP-B12 O-3: the image leg below carries no exit index.
    _require_non_immersed_exit(surfs, wavelength, z_image,
                               'apply_real_lens_fga_vector')
    kw2 = k * w0 * w0

    cw = Np if (chunk is None or int(chunk) <= 0) else min(int(chunk), Np)
    use_sep = bool(separable) if separable != "auto" else (n_p >= 5)
    # Nq-chunking bounds mem_budget_mb (vector holds TWO whole-grid coeff arrays
    # cx + cy -> cfull_mult=2); additive over lattice chunks (audit F3).
    nq_chunk = _resolve_nq_chunk(Nq, Np, use_sep, cw, mem_budget_mb,
                                 "apply_real_lens_fga_vector", cfull_mult=2.0)
    qbounds = ([(0, Nq)] if nq_chunk is None
               else [(s, min(s + nq_chunk, Nq)) for s in range(0, Nq, nq_chunk)])

    def _cxy(qxc, qyc, pxc, pyc, full):
        # separable ALWAYS computes the whole tensor grid (pv = px[:n_p]); direct
        # takes the full 2-D grid (px, py) for the pre-pass or the chunk otherwise.
        if use_sep:
            return (_gabor_coeff_sep(Ex, qxc, qyc, px[:n_p], x0, y0, dx, dyg, w0,
                                     k, Ag, nsig),
                    _gabor_coeff_sep(Ey, qxc, qyc, px[:n_p], x0, y0, dx, dyg, w0,
                                     k, Ag, nsig))
        pa, pb = (px, py) if full else (pxc, pyc)
        return (_gabor_coeff(Ex, qxc, qyc, pa, pb, x0, y0, dx, dyg, w0, k, Ag,
                             nsig),
                _gabor_coeff(Ey, qxc, qyc, pa, pb, x0, y0, dx, dyg, w0, k, Ag,
                             nsig))

    # combined-|cx,cy| global per-momentum peak pre-pass (see the scalar path)
    def _chunk_peak(qs, qe):
        cxc, cyc = _cxy(qx[qs:qe], qy[qs:qe], px, py, True)
        return np.max(np.sqrt(np.abs(cxc) ** 2 + np.abs(cyc) ** 2), axis=0)
    keep_mom = _coeff_keep_mask(qbounds, Np, coeff_frac, _chunk_peak)

    exr = np.zeros((Ny, Nx))
    exi = np.zeros((Ny, Nx))
    eyr = np.zeros((Ny, Nx))
    eyi = np.zeros((Ny, Nx))
    ezr = np.zeros((Ny, Nx))
    ezi = np.zeros((Ny, Nx))
    for qs, qe in qbounds:                              # POSITION-lattice chunk
        qxc0 = qx[qs:qe]
        qyc0 = qy[qs:qe]
        nqc = qe - qs
        cx_full_c, cy_full_c = _cxy(qxc0, qyc0, px, py, True) if use_sep \
            else (None, None)
        gmax_c = 0.0
        for cs in range(0, Np, cw):                     # momentum chunk
            ce = min(cs + cw, Np)
            m = ce - cs
            pxc = px[cs:ce]
            pyc = py[cs:ce]
            if use_sep:
                cx = cx_full_c[:, cs:ce]
                cy = cy_full_c[:, cs:ce]
            else:
                cx, cy = _cxy(qxc0, qyc0, pxc, pyc, False)
            cmax_p = None
            if coeff_frac > 0.0 and keep_mom is None:
                cmax_p = np.max(np.sqrt(np.abs(cx) ** 2 + np.abs(cy) ** 2),
                                axis=0)
                gmax_c = max(gmax_c, float(cmax_p.max()))
            QX = np.empty((nqc, m))
            QY = np.empty((nqc, m))
            # PX/PY zero-init: coeff-pruned (skipped) columns must stay FINITE so
            # Wz = -(PX*Wx + PY*Wy)/PZ is 0 (Wx=Wy=0 there) not NaN from inf*0.
            PX = np.zeros((nqc, m))
            PY = np.zeros((nqc, m))
            Wx = np.zeros((nqc, m), dtype=np.complex128)
            Wy = np.zeros((nqc, m), dtype=np.complex128)
            for j in range(m):
                if coeff_frac > 0.0:
                    if keep_mom is not None:
                        if not keep_mom[cs + j]:
                            continue
                    elif cmax_p[j] < coeff_frac * gmax_c:
                        continue
                pxi = float(pxc[j])
                pyi = float(pyc[j])
                pz_in = math.sqrt(max(1.0 - pxi * pxi - pyi * pyi, 1e-12))
                uxin = np.full(nqc, pxi / pz_in)
                uyin = np.full(nqc, pyi / pz_in)
                dt = ray_transfer_jacobian(qxc0.copy(), qyc0.copy(), uxin,
                                           uyin, surfs, wavelength,
                                           per_surface=False,
                                           reference='exit_vertex')
                J, jalive = _fresnel_jones_matrix_per_beamlet(
                    qxc0.copy(), qyc0.copy(), uxin, uyin, prescription,
                    wavelength)
                uxo = dt.ux
                uyo = dt.uy
                xv = dt.x + z_image * uxo
                yv = dt.y + z_image * uyo
                opd_tot = dt.opd + z_image * np.sqrt(1.0 + uxo ** 2 + uyo ** 2)
                Mleg = np.tile(np.eye(4), (nqc, 1, 1))
                Mleg[:, 0, 2] = z_image
                Mleg[:, 1, 3] = z_image
                M = Mleg @ dt.jacobian
                # slope -> direction-cosine monodromy: SCALAR isotropic part of
                # the true 2x2 d(p)/d(u) Jacobian (O(u^2), NA/skew-limited --
                # see the full note at the ``_fga_coarse._trace`` site, audit
                # S2-16).
                go = 1.0 / (1.0 + uxo ** 2 + uyo ** 2) ** 1.5
                gi = (1.0 + (pxi / pz_in) ** 2 + (pyi / pz_in) ** 2) ** 1.5
                a = _hk_prefactor(M, go, gi, kw2, dt.jacobian, z_image)
                cj = C if Cp is None else Cp[cs + j]     # per-momentum quad weight
                base = cj * a * np.exp(1j * k * opd_tot)  # scalar beamlet weight
                invo = 1.0 / np.sqrt(1.0 + uxo ** 2 + uyo ** 2)
                QX[:, j] = xv
                QY[:, j] = yv
                PX[:, j] = uxo * invo
                PY[:, j] = uyo * invo
                cxi = cx[:, j]
                cyi = cy[:, j]
                # apply the 2x2 Jones to (Ex, Ey), weight by the scalar amplitude
                ex_out = J[:, 0, 0] * cxi + J[:, 0, 1] * cyi
                ey_out = J[:, 1, 0] * cxi + J[:, 1, 1] * cyi
                alv = np.asarray(dt.alive, bool) & np.asarray(jalive, bool)
                Wx[:, j] = np.where(alv, base * ex_out, 0.0)
                Wy[:, j] = np.where(alv, base * ey_out, 0.0)
            # longitudinal Ez per beamlet: E.k = 0 -> Ez = -(px*Ex + py*Ey)/pz
            PZ = np.sqrt(np.maximum(1.0 - PX ** 2 - PY ** 2, 1e-12))
            Wz = -(PX * Wx + PY * Wy) / PZ
            _reconstruct_into(exr, exi, QX, QY, PX, PY, Wx, x0, y0, dx, dyg,
                              Ny, Nx, w0, k, Ag, nsig, sep=use_sep)
            _reconstruct_into(eyr, eyi, QX, QY, PX, PY, Wy, x0, y0, dx, dyg,
                              Ny, Nx, w0, k, Ag, nsig, sep=use_sep)
            _reconstruct_into(ezr, ezi, QX, QY, PX, PY, Wz, x0, y0, dx, dyg,
                              Ny, Nx, w0, k, Ag, nsig, sep=use_sep)
    return exr + 1j * exi, eyr + 1j * eyi, ezr + 1j * ezi


@_fpr.records_numerics
def apply_real_lens_fga_vector(
    E_vec: np.ndarray,
    *,
    prescription: Dict[str, Any],
    wavelength: float,
    dx: float,
    dy: Optional[float] = None,
    output_plane_distance: float = 0.0,
    w0_factor: Optional[float] = None,
    w0: Optional[float] = None,
    on_beamlet_width: str = 'error',
    on_aperture_clip: str = 'error',
    on_ray_bending: str = 'warn',
    dq_step: Optional[int] = None,
    p_max: Optional[float] = None,
    n_p: Optional[int] = None,
    nsig: float = 3.0,
    mem_budget_mb: Optional[float] = None,
    chunk: Optional[int] = None,
    prune_frac: float = 1e-4,
    coeff_frac: float = 1e-4,
    separable: Any = "auto",
    return_longitudinal: bool = False,
    normalize_output: str = "none",
    momentum_sampling: str = "uniform",
    on_power_gain: str = "error",
    on_uncalibrated_scale: str = "error",
) -> np.ndarray:
    """Vector (Jones) FGA lens propagator -- the polarization-carrying,
    caustic-accurate peer of :func:`apply_real_lens_fga`.

    ``E_vec`` is a ``(2, Ny, Nx)`` transverse Jones field ``(E_x, E_y)``.  Each
    frozen beamlet carries the per-surface Fresnel s/p Jones matrix (polarization
    ray tracing, exactly as the GBD vector propagator), so the returned field
    captures diattenuation, retardance, and the geometric s/p frame rotation
    through the system, while remaining caustic-accurate.

    Returns ``(2, Ny, Nx)`` ``(E_x, E_y)`` by default, or ``(3, Ny, Nx)``
    ``(E_x, E_y, E_z)`` when ``return_longitudinal=True`` -- the longitudinal
    ``E_z`` (from ``E . k = 0``) is the high-NA piece a transverse-only model
    misses.  NumPy-only; requires ``numba``.  Other parameters as
    :func:`apply_real_lens_fga`.
    """
    from .._guards import refuse_non_finite_scalars as _rnfs_entry
    _rnfs_entry('apply_real_lens_fga_vector', wavelength=wavelength, dx=dx, dy=dy, output_plane_distance=output_plane_distance, w0_factor=w0_factor, w0=w0, p_max=p_max, nsig=nsig, mem_budget_mb=mem_budget_mb, prune_frac=prune_frac, coeff_frac=coeff_frac, n_p=n_p, dq_step=dq_step, chunk=chunk)
    _refuse_negative_infinite_budget(mem_budget_mb, 'apply_real_lens_fga_vector')
    E_vec = np.asarray(E_vec, dtype=np.complex128)
    if E_vec.ndim != 3 or E_vec.shape[0] != 2:
        raise ValueError(
            "apply_real_lens_fga_vector: E_vec must be (2, Ny, Nx) = (Ex, Ey).")
    from .._guards import refuse_non_finite, refuse_non_finite_scalars
    refuse_non_finite(E_vec, 'apply_real_lens_fga_vector', xp=np,
                      what='input Jones field (E_x, E_y)')
    refuse_non_finite_scalars('apply_real_lens_fga_vector', dx=dx, dy=dy,
                              wavelength=wavelength,
                              output_plane_distance=output_plane_distance)
    if normalize_output not in ("none", "power"):
        raise ValueError(
            "normalize_output must be 'none' or 'power', got "
            f"{normalize_output!r}.")
    if momentum_sampling not in ("uniform", "adaptive"):
        raise ValueError(
            "momentum_sampling must be 'uniform' or 'adaptive', got "
            f"{momentum_sampling!r}.")
    on_power_gain = _power_gain_policy(on_power_gain, "apply_real_lens_fga_vector")
    on_uncalibrated_scale = _guard_policy('on_uncalibrated_scale', on_uncalibrated_scale,
                                          "apply_real_lens_fga_vector")
    if mem_budget_mb is None:                       # H4a: engage the chunk loop
        mem_budget_mb = _default_mem_budget_mb()
    dyg = float(dx) if dy is None else float(dy)
    # auto-size the swarm from the higher-energy Jones component (both share the
    # beam geometry, so its extent/angular-content set the sampling for both)
    _rep = E_vec[0] if (np.sum(np.abs(E_vec[0]) ** 2)
                        >= np.sum(np.abs(E_vec[1]) ** 2)) else E_vec[1]
    _w_auto, _dq_in = (w0 is None and w0_factor is None), dq_step
    w0, dq_step = _beamlet_frame(
        prescription, float(wavelength), float(dx), dyg,
        float(output_plane_distance), w0_factor=w0_factor, w0=w0,
        dq_step=dq_step, on_beamlet_width=on_beamlet_width, fn='apply_real_lens_fga_vector',
        p_max=p_max, n_p=n_p)
    _w_lim, _dq_lim = _stop_limited_width(
        np.asarray(E_vec), w0, _w_auto, float(dx), dyg, prescription,
        float(wavelength), float(output_plane_distance), _dq_in)
    if _dq_lim is not None:
        w0, dq_step = _w_lim, _dq_lim
    _findings = _aperture_clip_findings(
        np.asarray(E_vec), w0, float(dx), dyg, prescription, float(wavelength),
        on_aperture_clip, 'apply_real_lens_fga_vector')
    _findings += _ray_bending_finding(np.asarray(E_vec), float(dx), dyg,
                                      prescription, float(wavelength),
                                      on_ray_bending, 'apply_real_lens_fga_vector')
    _refuse_before_transport(_findings, 'apply_real_lens_fga_vector')
    _m = _lattice_margin(np.asarray(E_vec), w0, float(dx), dyg)
    _samp = {}
    _n_p_stated = n_p is not None
    p_max, n_p = _resolve_sampling(_rep, float(dx), dyg, float(wavelength), w0,
                                   prescription, p_max, n_p, info=_samp)
    if _n_p_stated:
        _judge_stated_momentum_grid(float(wavelength), w0, p_max, n_p,
                                    on_beamlet_width, 'apply_real_lens_fga_vector')
    _fga_uncalibrated_scale_guard(
        normalize_output, bool(_samp.get('content_override', False)), momentum_sampling,
        on_uncalibrated_scale, float(wavelength), w0, float(p_max),
        "apply_real_lens_fga_vector")
    _judge_frame_focus(_rep, w0, float(dx), dyg, prescription, float(wavelength),
                       float(p_max), on_beamlet_width, 'apply_real_lens_fga_vector')
    nodes = (None if momentum_sampling == "uniform" else
             _adaptive_momentum_nodes(_rep, float(dx), dyg, float(wavelength),
                                      w0, float(p_max), int(n_p)))
    _ex_in = np.pad(E_vec[0], _m) if _m else E_vec[0]
    _ey_in = np.pad(E_vec[1], _m) if _m else E_vec[1]
    chunk_eff = _chunk_from_budget(_ex_in.shape, int(dq_step), chunk,
                                   mem_budget_mb)
    ex, ey, ez = _fga_vector_through_lens(
        _ex_in, _ey_in, float(dx), dyg, prescription, float(wavelength), w0,
        float(output_plane_distance), int(dq_step), float(p_max), int(n_p),
        float(nsig), chunk=chunk_eff, prune_frac=float(prune_frac),
        coeff_frac=float(coeff_frac), separable=separable,
        mem_budget_mb=mem_budget_mb, momentum_nodes=nodes)
    if _m:
        ex, ey, ez = (q[_m:-_m, _m:-_m] for q in (ex, ey, ez))
    _judge_findings(_findings, 'apply_real_lens_fga_vector')
    # 'none' means none (as in apply_real_lens_fga): the H5 content-sized swarm and
    # the adaptive swarm no longer rescale unless normalize_output='power'.  The
    # 'power' rescale is of the transverse (Ex, Ey) pair to the RAW input pair
    # (lossless assumption; E_z scaled with it), applied once, and recorded.
    pin = float(np.sum(np.abs(E_vec[0]) ** 2 + np.abs(E_vec[1]) ** 2))
    (ex, ey), (ez,) = _fga_apply_normalisation(
        (ex, ey), pin, normalize_output,
        content_override=bool(_samp.get('content_override', False)),
        momentum_sampling=momentum_sampling, extra=(ez,),
        on_power_gain=on_power_gain, fn='apply_real_lens_fga_vector')
    if return_longitudinal:
        return np.stack([ex, ey, ez], axis=0)
    return np.stack([ex, ey], axis=0)


def _global_mean_tilt(E_in, dx, dy, wavelength):
    """Intensity-weighted mean direction cosines ``(tx, ty)`` of a field.

    The beam's own propagation direction, i.e. the global linear phase ramp
    ``exp(i k0 (tx x + ty y))`` it carries.  Built from the library's one
    local-direction estimator (node form: the circular mean of the two
    conjugate-product steps either side of each pixel, so neither an FFT nor a
    global unwrap is needed), weighted by ``|E|^2``.  :func:`_tilt_dispersion`
    reads the same steps per PAIR instead (see there for why), so the two
    differ by the half-pixel placement of the steps, not in the estimator.

    A radially symmetric converging or diverging beam returns ``(0, 0)``: its
    local tilts are ``+-NA`` and cancel in the intensity-weighted mean.  A
    tilted beam returns its tilt.  The per-pixel estimator wraps at the grid
    Nyquist angle ``lambda / (2 dx)``, which is also the largest tilt the grid
    can represent at all.

    Returns
    -------
    (float, float)
        ``(tx, ty)`` in direction cosines; ``(0.0, 0.0)`` for an empty or
        zero-power field; ``(nan, nan)`` for a field holding a NaN / inf
        sample (it returned ``(0.0, 0.0)``, "untilted", which a caller could
        not tell from a real reading).
    """
    E = np.asarray(E_in)
    a2 = np.abs(E) ** 2
    tot = float(a2.sum())
    if not np.isfinite(tot):
        return float('nan'), float('nan')
    if tot <= 0.0:
        return 0.0, 0.0
    # The library's one local-direction estimator, NODE form (the mean of
    # the two steps either side of each pixel), weighted by the pixel's a2.
    # It replaced a forward difference stored at the lower pixel with the last
    # column / row left at 0, which read a uniform tilted plane wave 1/N low
    # (0.78 % at N 128) and a centred converging beam as tilted by dx/(2R)
    # (up to 11 mrad on the measurement table's NA fields).
    from .._math.local_direction import local_direction_cosines
    px, py = local_direction_cosines(E, float(dx), float(dy), wavelength,
                                     at='node', xp=np)
    return (float(np.sum(a2 * px) / tot), float(np.sum(a2 * py) / tot))


def _remove_global_tilt(E_in, dx, dy, wavelength):
    """Return ``E_in`` with its global linear phase ramp divided out.

    ``E * exp(-i k0 (tx x + ty y))`` with ``(tx, ty)`` from
    :func:`_global_mean_tilt`.  A pure change of reference DIRECTION: it moves
    no energy and changes no local wavefront CURVATURE, so any test of whether
    a beam is collimated / converging / aberrated must be invariant under it.

    S10 (audit): ``_universal_route``'s final escape hatch asked
    ``_carrier_residual_rms(E_in, None, ...) > _NONCOLLIMATED_RESID_THRESH``,
    and that residual is EXACTLY the tilt magnitude for a pure tilt (measured
    5.000e-03 / 2.000e-02 / 5.000e-02 / 1.000e-01 at tilt = 0.005 / 0.02 / 0.05
    / 0.1 rad).  So a 0.05 rad (2.9 deg) tilted PLANE WAVE read as "more
    non-collimated" than an R = 3 mm converging wavefront (4.056e-02) and was
    routed to the thin phase screen.
    """
    tx, ty = _global_mean_tilt(E_in, dx, dy, wavelength)
    if tx == 0.0 and ty == 0.0:
        return np.asarray(E_in)
    E = np.asarray(E_in)
    ny, nx = E.shape[-2], E.shape[-1]
    k0 = 2.0 * np.pi / float(wavelength)
    # library pixel-centre convention (i - N/2) d (conventions audit #11:
    # N // 2 put odd grids half a pixel off the rest of the library)
    xs = (np.arange(nx) - nx / 2) * float(dx)
    ys = (np.arange(ny) - ny / 2) * float(dy)
    ramp = np.exp(-1j * k0 * (tx * xs[None, :] + ty * ys[:, None]))
    return E * ramp


def _caustic_zone(E_in, dx, prescription, wavelength, n_rays=25):
    """Geometric-caustic axial extent [z_near, z_far] PAST the last vertex, or
    ``None`` if the field is not converging to a caustic.

    Traces a meridional ray fan whose launch DIRECTIONS follow the input field's
    local wavefront (phase gradient), so a converging/diverging input is handled
    -- not just the system's collimated focus.  Each converging exit ray crosses
    the axis at ``z = -x_exit / u_exit``; the 5th-95th percentile spread of those
    crossings is the (spherical-aberration-broadened) caustic zone.
    """
    from ..raytrace import surfaces_from_prescription
    from ..raytrace.differential import ray_transfer_jacobian

    N = E_in.shape[-1]
    k = 2.0 * np.pi / wavelength
    cx = N // 2                       # column (x) centre -- for the x grid
    cy = E_in.shape[0] // 2           # row (y) centre -- THE meridional row
    xgrid = (np.arange(N) - cx) * dx
    row = E_in[cy, :]                 # audit S2-21: was E_in[cx,:] (wrong row / an
    #                                   IndexError when Nx//2 >= Ny for a tall field)
    amp = np.abs(row)
    if amp.max() <= 0.0:
        return None
    # S11-6f NOT-CHANGED (AUDIT_SIBLING_PATTERN_SWEEP_2026_07_25 §1): the
    # caustic zone below is the 5th-95th percentile of the axial crossings of
    # an UNWEIGHTED, equally-radius-spaced meridional fan, so it weights every
    # pupil zone alike rather than by annular area (2*pi*r*dr) or by the local
    # |E|^2.  An area/amplitude-weighted percentile is the physically better
    # metric but is NOT bit-identical on any input, so it is left for a
    # deliberate metric-definition pass rather than folded into a hygiene fix.
    # local slope u = (1/k) d(arg E)/dx on the illuminated support (+x half)
    # (the library's one local-direction estimator, node form, on the row; a
    # dark pixel is zeroed so its pairs drop out.  Same reading as the former
    # np.unwrap + np.gradient of the row phase wherever that unwrap held.)
    from .._math.local_direction import local_phase_slope
    slope = local_phase_slope(np.where(amp > 1e-6 * amp.max(), row, 0.0),
                              dx, axis=-1, at='node', xp=np) / k
    half = slice(cx, N)
    xs_h = xgrid[half]
    amp_h = amp[half]
    sl_h = slope[half]
    good = amp_h > 0.05 * amp_h.max()
    if good.sum() < 3:
        return None
    rr = np.linspace(xs_h[good][0], xs_h[good][-1], n_rays)
    u_in = np.interp(rr, xs_h[good], sl_h[good])
    # S10 (audit): the fan is scored against the CHIEF ray, not against the
    # optical axis.  ``z = -x_exit / u_exit`` asks where each ray crosses the
    # AXIS, which is the caustic position only when the focus happens to sit on
    # it.  Give the input a global tilt ``theta`` and the focus moves off axis
    # by ~``f * theta``; the axis crossings are then a different quantity
    # entirely, and the zone comes back as junk -- measured [2.002, 11.020] mm
    # for a 0.05 rad tilt on an f = 1.2 mm singlet whose true caustic is
    # [1.021, 1.033] mm, which routed a high-NA plane INSIDE the caustic to the
    # thin phase screen.  The chief ray is the amplitude centroid of the
    # meridional row launched along the amplitude-weighted mean local slope; it
    # is traced in the SAME call as the fan (one extra element), so it costs
    # nothing and cannot drift from it.
    w_row = np.where(amp > 0.05 * amp.max(), amp, 0.0)
    w_tot = float(w_row.sum())
    if w_tot > 0.0:
        x_chief_in = float(np.sum(w_row * xgrid) / w_tot)
        u_chief_in = float(np.sum(w_row * slope) / w_tot)
    else:                                # unreachable: amp.max() > 0 above
        x_chief_in = u_chief_in = 0.0
    rr_all = np.append(rr, x_chief_in)
    u_all = np.append(u_in, u_chief_in)
    surfs = [_copy.copy(s) for s in surfaces_from_prescription(prescription)]
    surfs[-1].thickness = 0.0
    # WAVE5-E / VERIFY-WP-B12 O-3.  This routine adds no image leg of its own
    # (``z = -x/u`` is a geometric crossing), but the distance it returns IS
    # the ``output_plane_distance`` the three transports then run their
    # index-free leg over, so an immersed exit is refused here too -- with a
    # zero leg length, i.e. at the tolerance's 1e-3 floor.
    _require_non_immersed_exit(surfs, wavelength, 0.0, '_caustic_zone')
    zeros = np.zeros_like(rr_all)
    # reference='exit_vertex': ``z = -x/u`` is the crossing measured FROM the
    # last surface's vertex plane, which is the frame the caustic zone (and the
    # caller's ``output_plane_distance``) is expressed in.
    dt = ray_transfer_jacobian(rr_all, zeros, u_all, zeros, surfs, wavelength,
                               per_surface=False, reference='exit_vertex')
    alive_all = np.asarray(dt.alive, bool)
    xo, uo, alive = dt.x[:-1], dt.ux[:-1], alive_all[:-1]
    if alive_all[-1]:
        x_c, u_c = float(dt.x[-1]), float(dt.ux[-1])
    else:
        # A vignetted chief ray means the centroid missed the optic; fall back
        # to the axis, which is the pre-S10 metric (and the right answer for a
        # centred system) rather than to a garbage reference.
        x_c = u_c = 0.0
    dxr = xo - x_c
    dur = uo - u_c
    conv = alive & (dxr * dur < 0.0) & (np.abs(dur) > 1e-9)
    if conv.sum() < max(3, n_rays // 4):        # not meaningfully converging
        return None
    zf = -dxr[conv] / dur[conv]
    zf = zf[zf > 0.0]
    if zf.size < 3:
        return None
    return float(np.percentile(zf, 5)), float(np.percentile(zf, 95))


#: The refusals a router reads as "this member will not take the field":
#: a guard over its bar (before the member's transport) and the power balance
#: (after it).  Anything else a member raises propagates.
def _router_refusals():
    from .._passivity import PowerGainError, PowerLossError, UncalibratedScaleError
    return (_GuardRefusal, PowerGainError, PowerLossError,
            UncalibratedScaleError)


def _first_sentence(msg):
    """The refusal's reading: its text up to the first sentence end."""
    head = str(msg).split('.  ', 1)[0]
    return head if head.endswith('.') else head + '.'


def _try_member(call):
    """Run a member the router chose; ``(out, None)`` when it runs (its
    warnings re-issued), ``(None, refusal)`` when one of its guards or its
    power balance refuses (its warnings dropped -- it returned nothing)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            out = call()
        except _router_refusals() as e:
            return None, e
    for w in caught:
        warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    return out, None


#: Largest side of the zero-padded grid the routers' re-route runs the
#: split-step element on (see :func:`_split_step_member`).
_ROUTE_PAD_MAX_PX = 4096

#: The sentence every re-route warning carries when the padded split-step run
#: is taken (the measured worst case; see :func:`_split_step_member`).
_ROUTE_PAD_UNCHECKED = (
    "The padding's convergence is not checked: on a w 100 um beam with two "
    "waves of (r / w)^4 spherical aberration, cut by its 192 x 2 um grid and "
    "read 10 mm past an R +-25 mm singlet, the run zero-padded 4x was 7.6e-3 "
    "off the same run zero-padded 16x.")


#: Keywords of the split-step element whose ndarray value is tied to the
#: caller's grid (a field-shaped wavefront); the padded re-route cannot take
#: one.  Also read inside a ``geometry`` / ``config`` object.
_GRID_TIED_KWARGS = ('carrier', 'conjugate')

def _grid_tied_values(kwargs):
    """Names of the grid-tied ndarray values in split-step keywords."""
    found = []
    for name in _GRID_TIED_KWARGS:
        if np.ndim(kwargs.get(name)) >= 1:
            found.append(name)
    for holder in ('geometry', 'config'):
        obj = kwargs.get(holder)
        if obj is None:
            continue
        geo = getattr(obj, 'geometry', obj)
        for name in _GRID_TIED_KWARGS:
            if np.ndim(getattr(geo, name, None)) >= 1:
                found.append(f'{holder}.{name}' if geo is obj
                             else f'{holder}.geometry.{name}')
    return found


def _split_step_member(E_in, prescription, wavelength, dx, dy, opd,
                       pad=False, kwargs=None, fn='the router'):
    """The split-step element plus the exact angular spectrum to the output
    plane (the routers' 'phase_screen' member).  ``kwargs``: passed to the
    split-step element (the caller's ``method_kwargs['phase_screen']``).

    ``pad``: run it on a grid zero-padded 4x per axis, as the references the
    refusing members are measured against are (2x where 4x would pass
    ``_ROUTE_PAD_MAX_PX`` a side, none where 2x would), and return the
    caller's window; recorded as ``router_route_pad``.  On the caller's own
    grid a field that reaches its edge wraps: a pair of w 70 um beams at
    +-50 mrad on 128 x 2 um through an R +-4 mm singlet, read 1 mm past it,
    was 0.256 relative L2 off the 4x reference unpadded.  A surface's
    ``form_error`` map is continued into the pad by the convention of the
    traced element's padded reference (``_pad_form_error_maps``).  A
    grid-tied ndarray keyword (``_GRID_TIED_KWARGS``, also inside
    ``geometry`` / ``config``) is refused by name before the run.

    The 4x pad is not converged for every field: a w 100 um beam with two
    waves of (r / w)^4, cut by its 192 x 2 um grid, through an R +-25 mm
    singlet and read 5 mm past it is 4.7e-3 off the same run zero-padded
    16x (8x against 16x: 1.4e-4), and 7.6e-3 read 10 mm past it (the worst
    measured row, which the re-route warning states, ``_ROUTE_PAD_UNCHECKED``).
    The 2x-against-4x difference does not
    flag such rows: on 17 measured rows it reaches 0.14 where the 4x run is
    5.4e-4 off and is 5.1e-2 where it is 7.6e-3 off, so no reading of it is
    made."""
    from ..elements import apply_real_lens
    from ..elements._lens_traced import _pad_form_error_maps
    from .asm import angular_spectrum_propagate
    kwargs = dict(kwargs or {})
    E = np.asarray(E_in)
    ny, nx = E.shape[-2:]
    q = 1
    if pad:
        tied = _grid_tied_values(kwargs)
        if tied:
            raise ValueError(
                f"{fn}: method_kwargs['phase_screen'] holds {', '.join(tied)} "
                f"as an array tied to the caller's grid.  The re-route runs "
                f"the split-step element on a zero-padded grid and cannot take "
                f"a grid-shaped value.  method='phase_screen' takes it on the "
                f"caller's grid, where a field that reaches the grid edge "
                f"wraps; that call was not measured on this field.")
        q = next((f for f in (4, 2) if f * max(ny, nx) <= _ROUTE_PAD_MAX_PX), 1)
        _fpr.note_resolved(router_route_pad=q)

    py, px = (q - 1) * ny // 2, (q - 1) * nx // 2
    presc = prescription
    if q > 1:
        E = np.pad(E, [(0, 0)] * (E.ndim - 2) + [(py, py), (px, px)])
        presc = _pad_form_error_maps(prescription, ((py, py), (px, px)))
    out = apply_real_lens(E, prescription=presc, wavelength=wavelength,
                          dx=dx, dy=dy, **kwargs)
    if opd != 0.0:
        out = angular_spectrum_propagate(out, opd, wavelength, dx, dy)
    if q > 1:
        out = np.asarray(out)[..., py:py + ny, px:px + nx]
    return out


def _route_on(fn, refused, why, E_in, prescription, wavelength, dx, dyg,
              aberration_threshold, multivalued):
    """The member a router takes when the one it chose refuses the field:
    the split-step element plus the exact angular spectrum while the
    prescription is inside the sag-screen aberration budget (the reference
    the refusing members are measured against), else the traced element for
    a single-valued field.  A multi-valued field outside the budget has no
    member left: refused with a message naming what the caller can change.
    The re-route is recorded and warned."""
    aberr = _sag_screen_aberration_rad(E_in, float(dx), float(dyg),
                                       prescription, float(wavelength))
    reason = _first_sentence(why)
    if aberr <= float(aberration_threshold):
        to = 'phase_screen'
    elif not multivalued:
        to = 'traced'
    else:
        # MEASURED (the refusal is right): a pair of w 450 um beams at +-50
        # mrad through an R +-4 mm singlet (448 x 4 um, 1 mm; aberration 3.2
        # rad, grid edge 0.02).  Against the traced element run on each beam
        # alone and summed (each beam is single-valued; zero-padded 2x vs 4x
        # agree to 1.7e-3), the split-step element on a grid zero-padded 4x
        # is 0.39 off; on one beam it is 0.39 off the traced element, and the
        # obliquity-corrected screen sits 0.11 from the traced element and
        # 0.40 from the split-step one.
        if fn == 'apply_real_lens_auto':
            overrides = ("method='fga' (its refusing reading set to 'warn' "
                         "in fga_kwargs) or method='gbd' (with "
                         "on_multi_congruence='warn' in gbd_kwargs)")
        else:
            overrides = ("method='fga' (its refusing reading set to 'warn' "
                         "in method_kwargs), 'phase_screen' or 'traced'")
        raise _GuardRefusal(
            f"{fn}: no member takes this field.  It holds several beams "
            f"(read multi-valued), which only the frozen-Gaussian element "
            f"transports, and that element refuses it ({reason}); the "
            f"split-step element is outside its aberration budget here "
            f"({aberr:.1f} rad against {float(aberration_threshold):.1f} "
            f"rad): on a pair of beams through a fast singlet at 3.2 rad it "
            f"was 0.39 relative L2 off a per-beam traced reference.  This "
            f"entry point accepts {overrides}, each outside its measured "
            f"range here; none was measured to be accurate on such a field.")
    _fpr.note_resolved(router_refused=refused, router_refusal=reason,
                       router_route_on=to)
    warnings.warn(
        f"{fn}: the '{refused}' member refuses this field ({reason}); it "
        f"went to '{to}' instead"
        + (" (the split-step element plus the exact angular spectrum on a "
           "zero-padded grid, the reference that member is measured against).  "
           + _ROUTE_PAD_UNCHECKED
           if to == 'phase_screen'
           else " (the field is single-valued and the prescription outside "
                "the sag-screen aberration budget)."),
        RuntimeWarning, stacklevel=3)
    return to


@_fpr.records_numerics
def apply_real_lens_auto(
    E_in: np.ndarray,
    *,
    prescription: Dict[str, Any],
    wavelength: float,
    dx: float,
    dy: Optional[float] = None,
    output_plane_distance: float = 0.0,
    method: str = "auto",
    return_method: bool = False,
    caustic_pad_dof: float = 3.0,
    fga_kwargs: Optional[Dict[str, Any]] = None,
    gbd_kwargs: Optional[Dict[str, Any]] = None,
    multivalued: Optional[bool] = None,
    multivalued_threshold: float = 0.06,
    on_gbd_launch: Optional[str] = None,
):
    """GBD / FGA auto-dispatching lens propagator.

    ``method='auto'`` (default) routes the OUTPUT PLANE to the right beamlet
    method: the fast thawed-beamlet :func:`apply_real_lens_gbd` in smooth
    regions, and the caustic-accurate frozen-beamlet
    :func:`apply_real_lens_fga` when the plane lies inside (or within a
    depth-of-focus pad of) the field's geometric caustic zone -- i.e. near a
    focus / fold / cusp, where GBD's thawed-beam phase mis-renders the
    interference.  Both are ray-based (no thin-screen obliquity ceiling), so the
    dispatched result is high-NA-accurate as well as caustic-accurate.  Because
    FGA matches GBD in smooth regions, the dispatch is a SPEED choice biased
    toward accuracy: when the caustic detector is uncertain it prefers FGA.

    .. note::
       :func:`apply_real_lens_universal` is the **canonical** dispatcher -- a
       superset that also routes low-NA planes to the wave-exact phase-screen and
       high-NA collimated planes to the sub-nm ``traced`` OPL.  This 2-way GBD/FGA
       router is the beamlet-only subset (both members launch beamlets along the
       local phase gradient, so BOTH already handle a single-valued diverging beam
       -- unlike bare ``traced``, which is why ``universal`` needs its collimation
       split but this router does not).  Prefer ``universal`` unless you
       specifically want the GBD-vs-FGA choice.

       This 2-way router never selects the analytic phase-screen model (only
       ``gbd`` / ``fga``, both ray-based with no thin-screen obliquity ceiling), so
       ``universal``'s H2 sag-screen aberration gate does not apply here -- there
       is no analytic route to steer away from.

    ``method='gbd'`` / ``'fga'`` force the choice.  ``return_method=True`` also
    returns the ``'gbd'``/``'fga'`` string actually used.  ``fga_kwargs`` /
    ``gbd_kwargs`` forward extra arguments to the chosen propagator (e.g.
    ``fga_kwargs={'w0_factor': 4.0, 'n_p': 21}``).  ``dy`` (anamorphic y pitch)
    is forwarded to whichever propagator is chosen.

    A MULTI-VALUED input (several wave components crossing the same region:
    beam pairs, diffraction orders, speckle) goes to ``'fga'`` at every plane,
    decided before the caustic zone with the detector, threshold and override
    of :func:`apply_real_lens_universal`: ``multivalued=None`` (default)
    detects it (:func:`_tilt_dispersion` above ``multivalued_threshold``),
    ``True`` / ``False`` force it.  See :func:`_auto_route`.  A field routed
    to ``'gbd'`` (``multivalued=False``, or a pair this detector misses) is
    judged again by that member, which refuses several crossing beams by
    default (``on_multi_congruence``; pass it through
    ``gbd_kwargs``).  The detector
    can also flag a strongly aberrated SINGLE beam, which then takes
    ``'fga'`` at every plane too: a Gaussian (w 100 um, N 192, dx 2 um,
    1 um) with two waves of spherical aberration, ``exp(i 2 pi 2 (r/w)^4)``,
    scores 0.090 through the fast singlet of the routing tests and now takes
    ``'fga'`` at 0.5 / 0.9 mm, where the router without the detector chose
    ``'gbd'``.  The route changed because the detector flags the field,
    not because ``'fga'`` was shown better there.  The comparison on that
    field is INCONCLUSIVE: the two references differ from each other by
    0.62 / 0.59 relative L2, more than either member differs from them
    (against the traced member 0.587 / 0.569 for gbd and 0.582 / 0.560 for
    fga, centre-row intensity profile 0.204 / 0.237 and 0.210 / 0.248;
    against the phase screen 0.250 / 0.223 and 0.249 / 0.223), and the
    traced member refuses this input's sampling by default and was run with
    ``on_input_sampling='warn'``, so neither member is shown better or worse
    (validation/refactor/direction_estimator_round6.py 'routen1').

    Notes
    -----
    The caustic zone is detected geometrically (a meridional ray fan whose
    directions follow the input wavefront); ``caustic_pad_dof`` widens it by that
    many diffraction depth-of-focus units ``lambda / NA^2`` so the frozen method
    also covers the wave boundary layer around the geometric caustic.  It is
    read only for a single-valued field.

    ``on_gbd_launch`` (``None``: :data:`AUTO_GBD_LAUNCH_POLICY`, 'record')
    -- when the route lands on ``'gbd'``, the GBD member's launch readings
    (:func:`lumenairy.elements.lenses_gbd.gbd_launch_readings`, measured on
    this input with the launch settings ``gbd_kwargs`` asks for, before
    any transport) are recorded ('record', default; the route is
    unchanged) or skipped ('ignore').  'route' (opt-in) sends a field whose
    GBD launch reads over its bar to ``'fga'`` -- only to FGA, and only when
    the field's smooth phase step is within the largest one FGA was
    measured good at (:data:`_AUTO_FGA_SMOOTH_STEP_MAX`); when FGA refuses
    the field, or the step is past that limit, GBD is kept and the router
    warns.  It never refuses a field the default route would have
    answered.
    """
    from .._validation import _check_2d_scalar_field
    _check_2d_scalar_field(E_in, 'apply_real_lens_auto', input_kind='field')
    from .._guards import refuse_non_finite_scalars as _rnfs_entry
    _rnfs_entry('apply_real_lens_auto', wavelength=wavelength, dx=dx, dy=dy, output_plane_distance=output_plane_distance, caustic_pad_dof=caustic_pad_dof, multivalued_threshold=multivalued_threshold)
    # One NaN in the dark tail made every routing reading "flat,
    # single-valued" and the gbd member returned an ALL-ZERO field, silently.
    from .._guards import refuse_non_finite, refuse_non_finite_scalars
    refuse_non_finite(E_in, 'apply_real_lens_auto')
    refuse_non_finite_scalars('apply_real_lens_auto', dx=dx, dy=dy,
                              wavelength=wavelength,
                              output_plane_distance=output_plane_distance)
    if method not in ("auto", "gbd", "fga"):
        raise ValueError(f"method must be 'auto', 'gbd' or 'fga', got {method!r}.")
    fga_kwargs = dict(fga_kwargs or {})
    gbd_kwargs = dict(gbd_kwargs or {})

    chosen = method
    launch_rerouted = False
    if method == "auto":
        chosen = _auto_route(
            np.asarray(E_in), prescription, float(wavelength), float(dx),
            float(dx if dy is None else dy), float(output_plane_distance),
            caustic_pad_dof, multivalued, multivalued_threshold)
        if chosen == "gbd":
            chosen, _launch_note = _judge_gbd_launch(
                np.asarray(E_in), prescription, float(wavelength), float(dx),
                float(dx if dy is None else dy), gbd_kwargs, on_gbd_launch,
                'apply_real_lens_auto', float(output_plane_distance))
            launch_rerouted = chosen != "gbd"

    def _fga():
        return apply_real_lens_fga(
            E_in, prescription=prescription, wavelength=wavelength, dx=dx, dy=dy,
            output_plane_distance=output_plane_distance, **fga_kwargs)

    def _gbd():
        from ..elements import apply_real_lens_gbd  # lazy: avoid import cycle
        return apply_real_lens_gbd(
            E_in, prescription=prescription, wavelength=wavelength, dx=dx, dy=dy,
            output_plane_distance=output_plane_distance, **gbd_kwargs)

    if method != "auto":
        out = _fga() if chosen == "fga" else _gbd()
        return (out, chosen) if return_method else out
    if launch_rerouted:
        # sent off GBD by its launch readings: FGA only; a field FGA refuses
        # keeps GBD (with a warning), the route it had before
        out, why = _try_member(_fga)
        if out is not None:
            return (out, chosen) if return_method else out
        warnings.warn(
            f"apply_real_lens_auto: {_launch_note}, and the 'fga' member "
            f"refuses this field ({_first_sentence(why)}); GBD is kept.",
            RuntimeWarning, stacklevel=2)
        _fpr.note_resolved(router_gbd_launch_route_on='gbd (fga refuses)')
        chosen = "gbd"
    # The router chose the member: a member that refuses the field is not
    # the caller's refusal.  The other member is tried, then the split-step
    # element (see _route_on) -- except that a field the router reads as
    # multi-valued is never sent to GBD, which launches one direction per
    # point: it goes straight to _route_on.  MEASURED: a pair of w 150 um
    # beams at +-8 mrad through an R +-25 mm singlet with a 0.5 mm stop
    # (128 x 8 um, 5 mm), which FGA refuses, came back from GBD 4.4e-2 off
    # (power 0.92).
    order = ["fga", "gbd"] if chosen == "fga" else ["gbd", "fga"]
    out, why = _try_member(_fga if order[0] == "fga" else _gbd)
    refused = order[0]
    if out is None:
        dyg = float(dx if dy is None else dy)
        mv = _is_multivalued(np.asarray(E_in), float(dx), dyg, prescription,
                             float(wavelength), multivalued,
                             multivalued_threshold)
        # (a field FGA already refused under 'route' is not offered to it again)
        if not ((mv and order[1] == "gbd") or (launch_rerouted and order[1] == "fga")):
            out, why2 = _try_member(_fga if order[1] == "fga" else _gbd)
        if out is not None:
            _fpr.note_resolved(router_refused=refused,
                               router_refusal=_first_sentence(why),
                               router_route_on=order[1])
            warnings.warn(
                f"apply_real_lens_auto: the '{refused}' member refuses this "
                f"field ({_first_sentence(why)}); it went to '{order[1]}' "
                f"instead.", RuntimeWarning, stacklevel=2)
            chosen = order[1]
        else:
            chosen = _route_on(
                'apply_real_lens_auto', refused, why, np.asarray(E_in),
                prescription, wavelength, dx, dyg, _ABERRATION_MAX_RAD, mv)
            if chosen == "phase_screen":
                out = _split_step_member(E_in, prescription, wavelength, dx,
                                         dy, float(output_plane_distance),
                                         pad=True, fn='apply_real_lens_auto')
            else:
                from ..elements import apply_real_lens_traced
                from ..elements._lens_traced import _FIT_RADIUS_BEAM_FACTOR_DEFAULT
                out = apply_real_lens_traced(
                    E_in, prescription=prescription, wavelength=wavelength,
                    dx=dx, dy=dy,
                    fit_radius_beam_factor=_FIT_RADIUS_BEAM_FACTOR_DEFAULT)
                if float(output_plane_distance) != 0.0:
                    from .asm import angular_spectrum_propagate
                    out = angular_spectrum_propagate(
                        out, float(output_plane_distance), wavelength, dx, dy)
    return (out, chosen) if return_method else out


def _auto_route(E_in, prescription, wavelength, dx, dyg, opd, caustic_pad_dof,
                multivalued, multivalued_threshold):
    """Pure routing decision of :func:`apply_real_lens_auto` (no propagation):
    ``'fga'`` or ``'gbd'``.

    Multi-valuedness is decided FIRST, with the detector, the threshold and the
    override of :func:`_universal_route` (``multivalued=None``: the field is
    multi-valued when :func:`_tilt_dispersion` exceeds
    ``multivalued_threshold``; ``True`` / ``False`` force it), and a
    multi-valued field takes ``'fga'`` at every plane.  The caustic zone
    (:func:`_caustic_zone`, which launches ONE direction per pupil point) is
    read only for a single-valued field.

    Why: the zone of a field that carries two directions at each point is not
    defined, and on a symmetric two-beam field it read either a narrow zone
    or a wide one depending on a rounding-level imbalance between the beams,
    so the plane went to 'gbd' or 'fga' by accident.  'gbd' is not linear on
    such a field: two Gaussian beams at +-0.05 rad through a fast singlet,
    N 96, dx 4 um, read by 'gbd' differ from 'fga' by 0.33 relative L2 at
    0.5 mm and 0.39 at 2.0 mm past the lens, and 'gbd' of the sum differs
    from the sum of 'gbd' of each beam by 0.33, where 'fga' is linear to
    1.7e-14 (and the per-beam 'gbd' sum agrees with 'fga' of the sum to
    0.035 at 0.5 mm, 0.30 at 2.0 mm)."""
    if _is_multivalued(E_in, dx, dyg, prescription, wavelength, multivalued,
                       multivalued_threshold):
        return "fga"
    zone = _caustic_zone(E_in, dx, prescription, wavelength)
    if zone is not None:
        z_near, z_far = zone
        # depth-of-focus pad from the marginal NA (aperture / focal distance)
        na = _default_p_max(prescription, wavelength) / 1.6   # undo the pad
        na = max(na, 1e-3)
        dof = float(wavelength) / (na * na)
        pad = caustic_pad_dof * dof
        if (z_near - pad) <= float(opd) <= (z_far + pad):
            return "fga"
    return "gbd"


#: Default of :func:`apply_real_lens_auto`'s ``on_gbd_launch``: 'record'
#: (the GBD member's launch readings are measured and recorded, the route is
#: unchanged), 'route' (opt-in: a launch reading over its bar sends the field
#: to 'fga' when FGA takes it and the smooth phase step is within
#: ``_AUTO_FGA_SMOOTH_STEP_MAX``, else GBD is kept with a warning), 'ignore'
#: (not measured).
AUTO_GBD_LAUNCH_POLICY = 'record'
_AUTO_GBD_LAUNCH_POLICIES = ('record', 'route', 'ignore')
#: The GBD keywords that change what the member launches, and how it reads
#: the launch.
_GBD_LAUNCH_KWARGS = ('sample_step', 'beamlets_per_aperture', 'waist_factor',
                      'direction_sampling', 'launch', 'clip_aperture',
                      'mem_budget_mb', 'reexpand', 'per_surface')
#: The largest smooth phase step per pixel (rad; the GBD launch reading
#: ``smooth_phase_step``) at which a field is sent here under
#: ``on_gbd_launch='route'``: a field whose step is at most this value may
#: be routed, a field past it keeps GBD.  MEASURED on smooth curved w 150 um
#: beams on 96 x 8 and 96 x 10 um (converging beams read at the exit
#: vertex, diverging ones 1 to 5 mm past it) against the split-step element
#: plus the exact angular spectrum on the analytic input at half the pitch,
#: zero-padded (a wide-angle beam-propagation reference on the fast lens),
#: through three lenses: a fast R +-4 mm singlet at 1 um, an N-SF11
#: R +-8 mm singlet at 633 nm and a low-NA R +-20 mm N-BK7 singlet at 1 and
#: 1.55 um.  At steps 1.53 to 1.561 this element is 1.2e-3 to 2.8e-3 off
#: where GBD is 3.7e-3 to 4.0e-3 (the fast singlet 2.55e-3 / 2.82e-3 at
#: 1.561).  At 1.57 to 1.58 it is 3.0e-3 to 3.4e-3 off through the two fast
#: singlets -- over the 3e-3 target, and nearer than GBD (3.8e-3 to 4.1e-3)
#: by less than those references' uncertainty (5e-4 to 7e-4) -- and 1.8e-3
#: to 2.7e-3 through the low-NA singlet.  From 1.60 it is the worse of the
#: two through the fast singlets (4.2e-3 to 4.7e-3 against 3.8e-3 to
#: 4.1e-3), and through the low-NA singlet at 1 um it is 3.5e-3 at 1.60 and
#: 4.6e-3 at 1.62 (GBD 3.9e-3); on 128 x 8 um through that singlet, 5 mm
#: past it, a diverging beam is 5.4e-3 off at 1.64 (GBD 2.8e-3) and 4.4e-2
#: at 1.97, silently, while converging beams on that grid and lens are
#: within 7.4e-4 at 1.23 to 1.64.  No bar on the step alone separates (a
#: tilted beam at 2.01 is 1.0e-3; through the low-NA singlet at 1.55 um this
#: element stays at 1.8e-3 up to 1.61), so the limit is the largest step
#: measured within 3e-3 and better than GBD through every lens.  Between it
#: and about 1.60, ``apply_real_lens_fga`` can still be called directly
#: where its accuracy on the lens at hand is known.
_AUTO_FGA_SMOOTH_STEP_MAX = 1.56


def _judge_gbd_launch(E_in, prescription, wavelength, dx, dyg, gbd_kwargs,
                      policy, fn, output_plane_distance=0.0):
    """The router's reading of the GBD member's launch, before the member
    runs, on the launch the member will run (every ``gbd_kwargs`` setting
    that changes it): ``(route, note)``, ``route`` ``'gbd'``, or ``'fga'``
    under 'route' when a launch reading is over its bar and the field's
    smooth phase step is within ``_AUTO_FGA_SMOOTH_STEP_MAX`` (past it, GBD
    is kept and the router warns).  Recorded as guard ``auto:gbd_launch``
    (every reading)."""
    pol = AUTO_GBD_LAUNCH_POLICY if policy is None else policy
    if pol not in _AUTO_GBD_LAUNCH_POLICIES:
        raise ValueError(
            f"{fn}: on_gbd_launch={policy!r} is not valid; choose from "
            f"{_AUTO_GBD_LAUNCH_POLICIES!r}.")
    if pol == 'ignore' or gbd_kwargs.get('on_launch_readings') == 'ignore':
        _fpr.note_guard('auto:gbd_launch', fired=None, disposition=pol,
                        where=fn, message='not measured (ignore)')
        return "gbd", None
    from ..elements.lenses_gbd import _reading_bars, gbd_launch_readings
    kw = {k: gbd_kwargs[k] for k in _GBD_LAUNCH_KWARGS if k in gbd_kwargs}
    try:
        rd = gbd_launch_readings(E_in, prescription=prescription,
                                 wavelength=wavelength, dx=dx, dy=dyg,
                                 output_plane_distance=output_plane_distance,
                                 fn=fn, **kw)
    except MemoryError:
        raise
    except Exception as exc:
        # the member judges its own keywords and input when it runs; a
        # reading never makes the router fail where it ran before
        _fpr.note_guard('auto:gbd_launch', fired=None, disposition=pol,
                        where=fn, message=f'not measured: {exc}')
        return "gbd", None
    chosen = rd.get('launch', kw.get('launch', 'sampled'))
    bars = {k: b for k, b in _reading_bars(chosen).items() if b is not None}
    over = [k for k, b in bars.items()
            if rd.get(k) is not None and rd[k] > b]
    _fpr.note_guard('auto:gbd_launch', fired=(bool(over) if bars else None),
                    disposition=pol, value=rd, threshold=bars, where=fn)
    if not (over and pol == 'route'):
        return "gbd", None
    step = rd.get('smooth_phase_step')
    note = ("the GBD launch reads outside its measured range ("
            + ", ".join(f"{k} {rd[k]:.3g} over {bars[k]:g}" for k in over) + ")")
    if step is None or step > _AUTO_FGA_SMOOTH_STEP_MAX:
        _fpr.note_resolved(router_gbd_launch_over=over,
                           router_gbd_launch_smooth_step=step,
                           router_gbd_launch_route_on='gbd (step past the FGA limit)')
        warnings.warn(
            f"{fn}: {note}, but its smooth phase step "
            f"({'not measured' if step is None else f'{step:.3g} rad'}) is past "
            f"the largest one the 'fga' member was measured good at "
            f"({_AUTO_FGA_SMOOTH_STEP_MAX:g} rad per pixel); GBD is kept.",
            RuntimeWarning, stacklevel=3)
        return "gbd", note
    _fpr.note_resolved(router_gbd_launch_over=over,
                       router_gbd_launch_smooth_step=step,
                       router_gbd_launch_route_on='fga')
    return "fga", note


def _is_multivalued(E_in, dx, dyg, prescription, wavelength, multivalued,
                    multivalued_threshold):
    """The routers' multi-valued reading: ``multivalued`` when given, else
    :func:`_tilt_dispersion` over ``multivalued_threshold``."""
    if multivalued is not None:
        return bool(multivalued)
    na = _system_na(prescription, wavelength)
    return bool(_tilt_dispersion(E_in, dx, dyg, wavelength, na)
                > float(multivalued_threshold))


def _system_na(prescription, wavelength):
    """Marginal-ray NA estimate ~ aperture-radius / effective-focal-length."""
    return max(_default_p_max(prescription, wavelength) / 1.6, 1e-3)


def _tilt_dispersion(E_in, dx, dyg, wavelength, na):
    """Multi-valuedness score: the amplitude-weighted RMS spread of the LOCAL
    wavevector about its per-region mean, normalized by the system NA.

    A *single-valued* field has ONE well-defined ray direction at every pixel
    (plane wave, Gaussian, a single diverging/converging point source, an
    MLA-tilted beamlet, ANY smooth aberrated single beam): its local wavevector
    ``k_local = grad(arg E)/k0`` is a smooth function of position, so it equals
    its own local (few-pixel) mean and the score is ~0 (empirically <0.006 even
    for strong spherical/coma/astigmatism, strong divergence, and 6x6-MLA fields).
    A *multi-valued* field -- several wave components crossing the same region
    (multi-emitter, post-DOE diffraction orders, speckle) -- has NO single local
    direction: ``grad(arg E)`` swings pixel-to-pixel across the interference
    fringes while the mean sits near the (amplitude-weighted) average, so the
    residual is a real fraction of NA and the score is ~0.09-0.4 (a >10x
    separation from the single-valued ceiling).

    Note this is a LOCAL residual about the LOCAL mean, NOT the global
    ``|mean tilt|/rms tilt`` "coherence" -- a radially symmetric single
    diverging/converging beam has +/- local tilts that cancel in the global mean
    (coherence ~0) yet is perfectly single-valued (local residual ~0), so the
    global coherence would misclassify it; this local measure does not.

    It is exactly the quantity :func:`apply_real_lens_traced`'s input-aware ray
    launch smooths away -- i.e. it directly measures how far traced's
    single-direction-per-pixel model is from valid.  When it is large, traced
    silently collapses the crossing components to their mean direction and
    applies the wrong angle-dependent OPD; the dispatcher then prefers FGA, whose
    phase-space swarm transports every direction independently.

    Returns 0.0 for an empty/zero field and NaN for a field holding a NaN /
    inf sample (it returned 0.0, "single-valued", which sent such a field
    down the single-valued routes).  The local mean uses an
    amplitude-weighted Gaussian (sigma ~2 px) so low-amplitude pixels (fringe
    nulls, gaps between orders) can't drag the reading toward their noisy phase.
    """
    from scipy.ndimage import gaussian_filter
    E = np.asarray(E_in)
    a2 = np.abs(E) ** 2
    tot = float(a2.sum())
    if not np.isfinite(tot):
        return float('nan')
    if tot <= 0.0:
        return 0.0
    # per-pair phase steps from the library's one local-direction estimator
    # (wraps once to (-pi, pi] per pair, no unwrap); direction cosine
    # p = d(arg E)/(k0*d), each axis on its own pitch.  Deliberately the
    # PER-PAIR step stored at its lower pixel (last column / row 0), not the
    # node mean: this score measures the pixel-to-pixel swing of the step
    # across interference nulls, which the node mean of two steps halves, and
    # its cutoff and the chain's canonical form (``3.5 theta^1.5``) are
    # calibrated on the per-pair reading.  Measured on the +-10 / 23 / 46 mrad
    # crossing-beam oracle (N 512, dx 1 um, w 60 um): the node mean reads 0.70
    # of the per-pair score (2.09e-3 / 7.35e-3 / 2.11e-2 against 2.97e-3 /
    # 1.05e-2 / 3.00e-2), which would move the chain's stated ~19 mrad
    # detection floor to ~24 mrad.
    from .._math.local_direction import phase_steps
    k0 = 2.0 * np.pi / float(wavelength)
    px = np.zeros_like(a2)
    py = np.zeros_like(a2)
    px[:, :-1] = phase_steps(E, -1, xp=np) / (k0 * float(dx))
    py[:-1, :] = phase_steps(E, -2, xp=np) / (k0 * float(dyg))
    sig = 2.0

    def _wmean(f):                      # amplitude-weighted local Gaussian mean
        num = gaussian_filter(a2 * f, sig, mode='nearest')
        den = gaussian_filter(a2, sig, mode='nearest')
        return num / np.maximum(den, 1e-300)

    dpx = px - _wmean(px)
    dpy = py - _wmean(py)
    var = float(np.sum(a2 * (dpx * dpx + dpy * dpy)) / tot)
    rms = np.sqrt(max(var, 0.0))
    return rms / max(float(na), 1e-6)


# H2 aberration gate (hammer audit, docs/audit_real_lens_hammer_2026_07_19.md).
# The analytic sag-screen model ('phase_screen') is a per-surface plane-projection
# phase mask; it structurally cannot represent the transverse ray-displacement of
# high-order / orientation-dependent aberration, so its absolute spot size / EE
# drift once the per-surface spherical term grows (H2: the f/5 dual-oracle singlet
# converged to 40.5 um vs the 65 um truth; PCX orientation errs in BOTH directions,
# 60.4/60.9 um where truth is 43/128).  The dispatcher estimates that error cheaply
# at routing time and steers a heavily-aberrated prescription AWAY from
# 'phase_screen' (to the ray-based traced / fga members) even at low NA, and warns
# when 'phase_screen' is explicitly forced outside its envelope.
_ABERRATION_MAX_RAD = 2.0   # sag-screen wavefront-error budget (rad); see below


def _input_marginal_slope(E, a2, X, Y, dx, dyg, wavelength, r_beam):
    """Signed paraxial marginal-ray slope ``u_in`` (rad) of the input carrier at
    the first surface, from a least-squares fit of the field's local radial
    wavevector ``u_r(rho) = (1/R) * rho``::

        1/R  = sum(a2 * (px*X + py*Y)) / sum(a2 * (X^2 + Y^2)),   u_in = r_beam / R

    with ``px, py`` the wrapping-safe direction cosines at each pixel from the
    library's one local-direction estimator (node form: the circular mean of
    ``angle(E_{i+1} conj(E_i))`` and ``angle(E_i conj(E_{i-1}))``, over
    ``k*d``).  Returns ``0.0`` **exactly** for a
    real / globally-phased (flat-wavefront / collimated) field, so a collimated
    input leaves the paraxial height trace at ``h = r_beam`` -- byte-identical to
    the historical "input beam radius at every surface" for a single powered
    surface.  Handles a converging (``u_in < 0``) or diverging (``u_in > 0``)
    input so the marginal heights inside the lens are correct (G1 item 1c).

    The wrapping-safe per-pixel increments require the input carrier fringe to be
    RESOLVED by the grid (``dx < lambda*R/r`` at the beam edge); on a grid too
    coarse to sample a strongly curved carrier the increments alias and ``u_in``
    collapses toward 0 -- i.e. it falls back to the collimated (``h = r_beam``)
    trace, the CONSERVATIVE (never-under-trips) behaviour, so an under-sampled
    curved input is safe (routed to a ray member on the r_beam estimate), just not
    refined.
    """
    if not np.iscomplexobj(E):
        return 0.0
    from .._math.local_direction import local_direction_cosines
    px, py = local_direction_cosines(E, float(dx), float(dyg), wavelength,
                                     at='node', xp=np)
    den = float(np.sum(a2 * (X * X + Y * Y)))
    if den <= 0.0:
        return 0.0
    inv_R = float(np.sum(a2 * (px * X + py * Y))) / den
    return float(r_beam * inv_R)


def _sag_screen_aberration_rad(E_in, dx, dyg, prescription, wavelength):
    """Cheap estimate (radians of wavefront) of the analytic sag-screen model's
    leading spherical-aberration error over the whole prescription.

    Uses the audit's own error scaling -- the per-surface marginal-ray obliquity
    term ``k * |sag(r)| * theta^2`` with ``sag(r) = r^2/(2R)`` and ``theta = r/R``
    the local surface-normal tilt at the beam marginal radius ``r`` -- i.e.
    ``k * r^4 / (2 |R|^3)`` per powered *spherical* surface (the leading ``r^4``
    wavefront term the plane-projection phase screen gets wrong; H2).  Magnitudes
    are summed over surfaces (a symmetric biconvex's two surfaces contribute the
    SAME sign of physical spherical aberration; signed cancellation of the
    ``|sag|*theta^2`` obliquity magnitude would falsely exonerate it -- the H1
    sign trap).

    G1 generality extensions (docs/audit_real_lens_hammer_2026_07_19.md follow-up):

    * **Conic / aspheric surfaces (item 1a).**  The spherical ``r^4`` SAG
      coefficient ``1/(8R^3)`` in the obliquity term is generalized to the TRUE
      even-conic + aspheric coefficient ``c4 = (1+k)/(8R^3) + A4`` (A4 = the ``r^4``
      aspheric term).  ``k * r^4 / (2|R|^3) == k * r^4 * 4 * |1/(8R^3)|``, so a
      plain sphere (``k == 0``, no ``A4``) is byte-identical; a conic / asphere
      shifts the estimate to match its actual leading ``r^4`` sag.

    * **Multi-element per-surface height (item 1b).**  ``r`` is no longer the
      INPUT beam radius at every surface; a cheap paraxial marginal-ray y-nu trace
      (refraction + transfer) gives the marginal height ``h`` AT each surface, so a
      doublet / relay uses the converging beam's true per-surface radius.  For a
      single powered surface ``h == r_beam`` (unchanged).

    * **Converging / diverging input (item 1c).**  The marginal ray starts at the
      measured signed input slope ``u_in`` (:func:`_input_marginal_slope`), 0 for
      a collimated field, so the height trace is correct for a curved-wavefront
      input.

    ``r_beam`` is the input field's 1/e^2 radius (``sqrt(2 * <r^2>)``).  NOTE this
    remains a CONSERVATIVE per-surface curvature x beam-size bound on the
    sag-screen MODEL error (an obliquity upper bound), not a faithful system-SA
    estimate: it over-trips (routes to the accurate ray members, never wrong) on a
    well-corrected fast element -- see the G1 audit doc.

    Calibrated against the dual-oracle f/5 biconvex (R = +/-51.68 mm, w0 = 5 mm,
    lambda = 1.31 um): the sum is ~20 rad -- far above the ~2 rad budget, so the
    router steers it off 'phase_screen' -- while the benign small-beam regime
    (w0 = 0.5 mm) sums ~0.002 rad, well under budget.

    Returns 0.0 (never trips the gate) on an empty/zero field or a malformed
    prescription -- the same defensive fallback as :func:`_default_p_max`.
    """
    try:
        from ..glass import get_glass_index
        from ..raytrace import surfaces_from_prescription
        E = np.asarray(E_in)
        a2 = np.abs(E) ** 2
        tot = float(a2.sum())
        if not np.isfinite(tot) or tot <= 0.0:
            return 0.0
        ny, nx = E.shape
        # library pixel-centre convention (i - N/2) d (conventions audit #11)
        xs = (np.arange(nx) - nx / 2) * float(dx)
        ys = (np.arange(ny) - ny / 2) * float(dyg)
        X, Y = np.meshgrid(xs, ys)
        r_rms2 = float(np.sum(a2 * (X ** 2 + Y ** 2)) / tot)
        r_beam = math.sqrt(max(2.0 * r_rms2, 0.0))      # 1/e^2 radius (Gaussian)
        k = 2.0 * np.pi / float(wavelength)
        wl = float(wavelength)
        # Paraxial marginal-ray y-nu trace: start at the measured input slope.
        u_in = _input_marginal_slope(E, a2, X, Y, dx, dyg, wl, r_beam)
        surfs = list(surfaces_from_prescription(prescription))
        h = r_beam
        u = u_in
        total = 0.0
        n_last = len(surfs) - 1
        for i, s in enumerate(surfs):
            R = float(getattr(s, 'radius', np.inf))
            kc = float(getattr(s, 'conic', 0.0) or 0.0)
            asph = getattr(s, 'aspheric_coeffs', None) or {}
            A4 = float(asph.get(4, asph.get('4', 0.0)) or 0.0) if asph else 0.0
            try:
                n1 = float(get_glass_index(getattr(s, 'glass_before', 'air'), wl))
                n2 = float(get_glass_index(getattr(s, 'glass_after', 'air'), wl))
            except (ValueError, KeyError, LookupError, TypeError):
                n1 = n2 = 1.0       # unknown glass: no paraxial bend (heights hold)
            finite = np.isfinite(R) and R != 0.0
            # Per-surface leading r^4 sag-screen error at the marginal height h.
            # Spherical (k==0, no A4) uses the byte-identical historical form;
            # a conic / asphere uses the true r^4 sag coefficient c4.
            if finite and kc == 0.0 and A4 == 0.0:
                total += k * h ** 4 / (2.0 * abs(R) ** 3)
            elif finite:
                c4 = (1.0 + kc) / (8.0 * R ** 3) + A4
                total += k * h ** 4 * 4.0 * abs(c4)
            elif A4 != 0.0:
                total += k * h ** 4 * 4.0 * abs(A4)          # flat + r^4 asphere
            # Paraxial refraction (n2 u2 = n1 u1 - h phi) + transfer to next surf.
            phi = ((n2 - n1) / R) if finite else 0.0
            if n2 != 0.0:
                u = (n1 * u - h * phi) / n2
            if i < n_last:
                h = h + u * float(getattr(s, 'thickness', 0.0) or 0.0)
        return float(total)
    except (LookupError, TypeError, ValueError, AttributeError,
            ArithmeticError):
        return 0.0


# P7 Seidel true-SA gate (docs/plan_accuracy_niches_2026_07_19.md N8).
# ``_sag_screen_aberration_rad`` above is a per-surface |c4|*h^4 MAGNITUDE bound on
# the THIN sag-screen's obliquity error -- it cannot see cancellation, so a
# well-corrected (aplanatic / balanced-asphere) element trips it even though its
# SYSTEM spherical aberration is nulled (a false positive: safe, but routes to the
# slow ray members).  ``_seidel_sa_wfe_rad`` below is the SIGNED system Seidel S1
# (spherical) sum along the SAME paraxial marginal-ray trace, so a nulled system
# reads ~0.  When it is within the near-diffraction-limited budget the analytic
# member is accurate and the router steers the plane to the fast (obliquity-correct
# ``displaced``) analytic model instead of rays.  The Seidel machinery's S4/S5
# sign convention (v5.24.4) is trustworthy AND the S1 prediction is INDEPENDENTLY
# re-checked against a Debye-oracle W(h) r^4 fit (tests/unit/test_niche_p7_*.py):
# base-sphere S1 reproduces lumenairy.seidel_coefficients to machine precision and
# the base+conic/aspheric total matches the oracle r^4 coefficient to <1% on the
# near-paraxial designs (16-20% on an f/0.85 extreme where 3rd-order theory itself
# breaks down -- that regime is high-NA and never reaches this low-NA gate).
# Conservative "comfortably diffraction-limited" W_rms budget for reclaiming a
# plane onto the analytic model: lambda/20 RMS (Strehl ~ 0.91), a bar TIGHTER than
# the Marechal lambda/14 (Strehl 0.8) diffraction limit -- so only a clearly
# well-corrected (nulled-SA) element earns the fast analytic route; a borderline
# design stays on the exact ray members (safe, only slower).
_SEIDEL_SA_MAX_RAD = 2.0 * np.pi / 20.0     # lambda/20 W_rms budget (rad)
# W_rms of a pure 3rd-order spherical W = (1/8) S1 rho^4 at the paraxial focus is
# |S1|/(12 sqrt(5)); k * that is the wavefront RMS in radians.
_SEIDEL_RMS_C = 1.0 / (12.0 * math.sqrt(5.0))


def _seidel_sa_wfe_rad(E_in, dx, dyg, prescription, wavelength):
    """Signed system Seidel S1 (third-order spherical) wavefront RMS [rad] along
    the gate's paraxial marginal-ray trace, at the field's measured input
    congruence.  Returns ``(wfe_rad, all_classified)``.

    Per surface the marginal-ray refraction invariant ``A = n1 * (c*h + u)`` and
    ``Delta(u/n)`` give the base-sphere sum ``S1_base = -A^2 * h * Delta(u/n)``
    (byte-identical to :func:`lumenairy.seidel_coefficients` for a plain sphere),
    plus the conic / aspheric r^4 departure ``S1_asph = 8*(n2-n1)*G*h^4`` with
    ``G = k_conic/(8 R^3) + A4`` (the departure of the surface figure from its
    vertex sphere; ``G == 0`` for a plain sphere).  The signed contributions are
    summed -- so a system whose surfaces' spherical aberration CANCELS (an
    aplanatic conic, a balanced doublet) reads ~0, where the |c4| magnitude bound
    of :func:`_sag_screen_aberration_rad` cannot.

    The marginal ray starts at ``h = r_beam`` (the field 1/e^2 radius) with slope
    ``u_in`` (:func:`_input_marginal_slope`, 0 for a collimated field), matching
    the sag-screen gate's trace exactly, so the conjugate rides through.

    ``all_classified`` is False (and the c4 MAGNITUDE term is added as a fallback
    for that surface) when a surface cannot be Seidel-classified -- a mirror, a
    biconic / freeform / form-error surface, or an unresolvable glass -- so the
    caller can refuse the analytic route when the walk is incomplete (the c4 bound
    is retained as the conservative fallback the plan requires).

    Returns ``(0.0, False)`` on an empty / zero field or malformed prescription
    (never trips a rescue).
    """
    try:
        from ..glass import get_glass_index
        from ..raytrace import surfaces_from_prescription
        E = np.asarray(E_in)
        a2 = np.abs(E) ** 2
        tot = float(a2.sum())
        if not np.isfinite(tot) or tot <= 0.0:
            return 0.0, False
        ny, nx = E.shape
        # library pixel-centre convention (i - N/2) d (conventions audit #11)
        xs = (np.arange(nx) - nx / 2) * float(dx)
        ys = (np.arange(ny) - ny / 2) * float(dyg)
        X, Y = np.meshgrid(xs, ys)
        r_rms2 = float(np.sum(a2 * (X ** 2 + Y ** 2)) / tot)
        r_beam = math.sqrt(max(2.0 * r_rms2, 0.0))
        k = 2.0 * np.pi / float(wavelength)
        wl = float(wavelength)
        u_in = _input_marginal_slope(E, a2, X, Y, dx, dyg, wl, r_beam)
        surfs = list(surfaces_from_prescription(prescription))
        h = r_beam
        u = u_in
        s1_signed = 0.0
        fallback_rad = 0.0
        all_classified = True
        n_last = len(surfs) - 1
        for i, s in enumerate(surfs):
            R = float(getattr(s, 'radius', np.inf))
            kc = float(getattr(s, 'conic', 0.0) or 0.0)
            asph = getattr(s, 'aspheric_coeffs', None) or {}
            A4 = float(asph.get(4, asph.get('4', 0.0)) or 0.0) if asph else 0.0
            finite = np.isfinite(R) and R != 0.0
            c = (1.0 / R) if finite else 0.0
            classifiable = not bool(getattr(s, 'is_mirror', False))
            try:
                n1 = float(get_glass_index(getattr(s, 'glass_before', 'air'), wl))
                n2 = float(get_glass_index(getattr(s, 'glass_after', 'air'), wl))
            except (ValueError, KeyError, LookupError, TypeError):
                n1 = n2 = 1.0
                classifiable = False
            if classifiable and n2 != 0.0:
                i_ang = c * h + u
                A = n1 * i_ang
                u_after = (n1 * u - h * (n2 - n1) * c) / n2
                delta_un = u_after / n2 - u / n1
                s1_base = -(A ** 2) * h * delta_un
                G = (kc / (8.0 * R ** 3) + A4) if finite else A4
                s1_asph = 8.0 * (n2 - n1) * G * h ** 4
                s1_signed += s1_base + s1_asph
                u = u_after
            else:
                # Unclassifiable surface: keep the conservative c4 MAGNITUDE bound
                # (the plan's fallback) and flag the walk incomplete.
                all_classified = False
                if finite:
                    c4 = (1.0 + kc) / (8.0 * R ** 3) + A4
                    fallback_rad += k * h ** 4 * 4.0 * abs(c4)
                elif A4 != 0.0:
                    fallback_rad += k * h ** 4 * 4.0 * abs(A4)
                # no reliable paraxial bend for this surface: heights hold (u kept)
            if i < n_last:
                h = h + u * float(getattr(s, 'thickness', 0.0) or 0.0)
        wfe_rad = k * abs(s1_signed) * _SEIDEL_RMS_C + fallback_rad
        return float(wfe_rad), bool(all_classified)
    except (LookupError, TypeError, ValueError, AttributeError,
            ArithmeticError):
        return 0.0, False


def _displaced_compatible(prescription):
    """True when ``prescription`` is within ``surface_model='displaced'``'s
    rotationally-symmetric conic / aspheric envelope, so the dispatcher may route
    a Seidel-rescued plane to the obliquity-correct displaced analytic model
    instead of the ray members.  Mirrors, biconic (``radius_y``), analytic
    ``freeform_type``, ``form_error`` maps, and per-surface ``decenter`` / ``tilt``
    fall OUTSIDE the fast meridional path, so those refuse the rescue (-> rays)."""
    try:
        surfaces = prescription.get('surfaces') or []
    except AttributeError:
        return False
    if not surfaces:
        return False
    for s in surfaces:
        if not isinstance(s, dict):
            return False
        if bool(s.get('is_mirror', False)) or (
                isinstance(s.get('glass_after'), str)
                and s['glass_after'].upper() == 'MIRROR'):
            return False
        for _k in ('radius_y', 'freeform_type', 'form_error', 'sag_callable'):
            if s.get(_k) is not None:
                return False
        for _k in ('decenter', 'tilt'):
            _v = s.get(_k)
            if _v is not None and tuple(_v) != (0.0, 0.0):
                return False
    return True


def _universal_route(E_in, prescription, wavelength, dx, dyg, opd, na_threshold,
                     caustic_pad_dof, multivalued, multivalued_threshold,
                     aberration_threshold,
                     seidel_sa_threshold=_SEIDEL_SA_MAX_RAD):
    """Pure routing decision for :func:`apply_real_lens_universal` (no
    propagation, so the choice is cheaply unit-testable).  Returns the member name
    ('phase_screen' / 'displaced' / 'fga' / 'traced').  See the dispatcher docstring
    for the full regime map; the H2 aberration gate
    (:func:`_sag_screen_aberration_rad`) keeps a heavily-aberrated prescription off
    'phase_screen' even at low NA, and the P7 Seidel gate
    (:func:`_seidel_sa_wfe_rad`) reclaims a well-corrected (nulled-SA) element from
    the ray members onto the fast obliquity-correct 'displaced' analytic model."""
    na = _system_na(prescription, wavelength)
    aberrated = (_sag_screen_aberration_rad(E_in, dx, dyg, prescription,
                                            wavelength)
                 > float(aberration_threshold))
    if na < float(na_threshold) and not aberrated:
        # low NA + benign: the thin-element phase screen is angle-independent (a
        # linear operator on the field) + exact ASM, so it is wave-exact for ANY
        # (single- or multi-valued) field, and the fastest option.  H2 gate: a
        # low-NA-but-heavily-aberrated prescription (below na_threshold yet with a
        # large per-surface r^4 term) falls through to the ray-based members
        # instead of this sag-screen.
        return "phase_screen"
    if na < float(na_threshold) and aberrated:
        # P7 Seidel refinement.  The c4 obliquity bound above is a per-surface
        # MAGNITUDE sum, so it FALSE-POSITIVES on an element whose SYSTEM spherical
        # aberration is nulled across surfaces (an aplanatic conic / balanced
        # asphere) even though each |c4| is large.  The signed Seidel S1 sum sees
        # that cancellation; when the implied W_rms is within the near-diffraction-
        # limited budget AND every surface was Seidel-classifiable, the analytic
        # model IS accurate -- so route to the obliquity-correct 'displaced' model
        # (the thin sag-screen mis-renders the strong sag departure, but displaced
        # carries the true per-surface incidence cosines: measured ~2% vs the
        # diffraction oracle where thin reads ~40%).  Restricted to LOW NA, where
        # the 3rd-order term dominates and 5th-order (~NA^6) is negligible, and to
        # the displaced envelope (rotationally-symmetric conic / aspheric).  A
        # false negative here only costs speed (falls through to the exact ray
        # members); a false positive is prevented by requiring BOTH the classified
        # walk and the tight W_rms budget.
        seidel_rad, classified = _seidel_sa_wfe_rad(E_in, dx, dyg, prescription,
                                                    wavelength)
        if (classified and seidel_rad < float(seidel_sa_threshold)
                and _displaced_compatible(prescription)):
            return "displaced"
    # high NA, OR low-NA-but-aberrated: use a ray/beamlet member (no thin-screen
    # obliquity ceiling).  Multi-valued fields never route to traced.
    if _is_multivalued(E_in, dx, dyg, prescription, wavelength, multivalued,
                       multivalued_threshold):
        return "fga"
    zone = _caustic_zone(E_in, dx, prescription, wavelength)
    if zone is not None:
        pad = caustic_pad_dof * float(wavelength) / (na * na)
        if (zone[0] - pad) <= opd <= (zone[1] + pad):
            # At a caustic, a SINGLE-VALUED field inside the sag-screen
            # aberration envelope takes the thin screen plus the exact angular
            # spectrum, not 'fga'.  What 'fga' uniquely provides at a caustic is
            # the MULTI-VALUED field, and the branch above has already routed
            # that.
            #
            # This is a COST choice, not an accuracy rescue.  MEASURED
            # (WP-B12, 2026-09-14) against a brute-force Rayleigh-Sommerfeld
            # oracle built on an exact conic raytrace -- N-SF11 biconvex
            # R = +/-1.6 mm, t = 0.60 mm, 0.30 mm aperture, lambda = 633 nm,
            # w = 80 um, read at the traced best focus 926.0 um past the exit
            # vertex, on the N = 256 dx = 1.4 um grid:
            #
            #   member         fidelity   intensity-rms spot   cost
            #   oracle         1          2.112 um             --
            #   fga            0.9998     2.011 um             15.74 s
            #   phase_screen   0.9991     2.178 um              0.53 s
            #
            # (fga with its stop reading on 'warn': the beam reaches this
            # singlet's 0.30 mm aperture, stop reading 2.3e-3, so the default
            # fga call refuses this fixture.)
            #
            # so the screen is the seventh digit worse and ~30x cheaper here
            # (1.61 s against 0.02 s on the N = 192 dx = 1.8 um grid, where the
            # two fidelities read the same 0.9998 / 0.9991).  The screen is
            # also the closer member on the intensity rms width.
            #
            # WHY THE ORDERING MOVED.  5.47.0 routed here because 'fga' scored
            # 0.1251 against the screen's 0.9991 on exactly this fixture.  That
            # deficit was a reference-plane defect, not an FGA model limit:
            # ray_transfer_jacobian returned the base-ray state ON the last
            # SURFACE while this module added the image-side leg as if it were
            # on the exit VERTEX PLANE, so every beamlet carried a spurious
            # k * sag(r) -- 7.8 waves at the rim of this singlet, exactly zero
            # on a flat last surface.  The four sites now ask the primitive for
            # reference='exit_vertex' (WP-B12) and 'fga' reads 0.9998 at this
            # caustic and 0.9995 at the exit vertex, where it read 0.0737.
            #
            # The route is LEFT WHERE 5.47.0 put it.  Moving it back to 'fga'
            # buys the seventh digit for ~30x the time on the fixtures above,
            # and it is a default move on every caustic plane of every
            # single-valued field -- a maintainer decision (handoff section
            # 4.7), taken with these numbers rather than in place of them.
            #
            # The H2 aberration gate keeps the other half of the decision: a
            # prescription whose sag-screen estimate is OVER budget still never
            # reaches the thin screen, so it keeps 'fga' here.  That class is
            # the 2026-07-19 displaced / Debye-oracle regime where the analytic
            # model is 58-123 % wrong (the G1 matrix designs read 20 .. 2893 rad
            # against the 2.0 rad budget).  MEASURED for that class after the
            # repair (WP-B12): on an N-LASF9 plano-convex at 2.03 rad the gate
            # keeps 'fga' and 'fga' is the better member; on the f/5 dual-oracle
            # biconvex itself the caustic cannot be scored against a diffraction
            # oracle on any tractable grid (its Airy radius is 8.0 um on a
            # 100 um pitch, so a resolving grid is N ~ 6400 over the 12.8 mm
            # half-extent the 5 mm beam needs) -- see WP-B12_REPORT.md sec. 6.
            #
            # method='fga' is the only way to reach the swarm here.
            # caustic_pad_dof only narrows the ZONE -- inside the narrowed
            # zone this branch still answers the same way, and outside it the
            # plane leaves the caustic branch for 'traced' / 'phase_screen'
            # (measured: caustic_pad_dof=0.0 returns 'phase_screen' at all
            # three of [zone_near, mid, zone_far] on the plano-convex above,
            # and 'traced' at a plane the pad alone had brought in) -- so it
            # is not a route to 'fga'.
            return "fga" if aberrated else "phase_screen"
    # smooth plane: the sub-nm traced OPL, but traced launches rays along the local
    # phase gradient and is valid only for a ~collimated beam.  A single-valued but
    # DIVERGING beam would be blurred -> route a BENIGN diverging beam to the
    # wave-exact phase_screen (bounded thin-screen OPD, never a blur); an ABERRATED
    # beam must avoid the sag-screen -> traced, the H6-fixed reference for the
    # diverging real-surface class.  Uses traced's own collimation discriminator.
    from ..elements._lens_traced import (
        _NONCOLLIMATED_RESID_THRESH,
        _carrier_residual_rms,
    )
    # S10 (audit): score the collimation on the DE-TILTED field.  The residual
    # is exactly the tilt magnitude for a pure tilt, so a 0.05 rad tilted plane
    # wave -- which is perfectly collimated, and which ``traced`` launches along
    # its own local phase gradient without difficulty -- read 5.000e-02 and lost
    # to the 0.02 threshold, i.e. MORE "non-collimated" than an R = 3 mm
    # converging wavefront at 4.056e-02.  A global tilt is a change of reference
    # direction, not a divergence: see :func:`_remove_global_tilt`.
    spread = _carrier_residual_rms(
        _remove_global_tilt(E_in, dx, dyg, wavelength), None, wavelength, dx,
        dyg)
    if spread > _NONCOLLIMATED_RESID_THRESH and not aberrated:
        return "phase_screen"
    return "traced"


@_fpr.records_numerics
def apply_real_lens_universal(
    E_in: np.ndarray,
    *,
    prescription: Dict[str, Any],
    wavelength: float,
    dx: float,
    dy: Optional[float] = None,
    output_plane_distance: float = 0.0,
    method: str = "auto",
    na_threshold: float = 0.12,
    caustic_pad_dof: float = 3.0,
    multivalued: Optional[bool] = None,
    multivalued_threshold: float = 0.06,
    aberration_threshold: float = _ABERRATION_MAX_RAD,
    seidel_sa_threshold: float = _SEIDEL_SA_MAX_RAD,
    return_method: bool = False,
    method_kwargs: Optional[Dict[str, Any]] = None,
):
    """Universal (5-way) auto-dispatching lens propagator -- routes each output
    plane to the MOST ACCURATE propagator for its regime.

    ``method='auto'`` (default) picks:

    * ``'phase_screen'`` (:func:`lumenairy.elements.apply_real_lens`) -- LOW NA
      (``< na_threshold``) **and within the sag-screen aberration envelope**: the
      thin-element phase-screen model is accurate there and the exact
      angular-spectrum propagation handles focus/caustics, so it is wave-exact and
      fast, with no beamlet-discretization or ray-model cost.  Also the member for
      a SINGLE-VALUED field near a caustic at any NA, again within the aberration
      envelope: the exact angular spectrum renders the caustic and the thin screen
      is measurably the closer model there (see ``'fga'`` below);
    * ``'fga'`` (:func:`apply_real_lens_fga`) -- near a caustic with a
      MULTI-VALUED field (whose several local directions only a phase-space swarm
      transports), or near a caustic with a prescription OUTSIDE the sag-screen
      aberration envelope (where the thin screen is not available).  A
      single-valued field inside the envelope goes to ``'phase_screen'``
      because the screen is much the cheaper member there, NOT because it is
      the more accurate one: measured against a brute-force
      Rayleigh-Sommerfeld oracle on an N-SF11 f = 1.12 mm NA 0.160 singlet at
      its focus, fidelity 0.9998 for ``'fga'`` (with its stop reading on
      ``'warn'``: the beam reaches that singlet's aperture and the default
      ``'fga'`` call refuses it) against 0.9991 for
      ``'phase_screen'`` at roughly thirty times the cost (WP-B12; the
      0.1251-vs-0.9991 ordering 5.47.0 routed on was the reference-plane defect
      WP-B12 repaired).  Pass ``method='fga'`` to spend that time and take the
      seventh digit.  Near the aberration budget the gap widens and changes
      sign: on an N-LASF9 plano-convex at NA 0.150 whose sag-screen estimate is
      1.54 rad -- inside the 2.0 rad envelope, so this branch picks the screen
      -- the same oracle reads ``'fga'`` 0.9967 and ``'traced'`` 0.9978 against
      ``'phase_screen'`` 0.9639 (VERIFY-B7b), so a caller working there should
      consider ``method='traced'`` or ``method='fga'``;
    * ``'traced'`` (:func:`lumenairy.elements.apply_real_lens_traced`) -- HIGH NA,
      smooth, single-valued AND **~collimated**: per-pixel ray-traced OPL, sub-nm,
      no thin-screen ceiling.  A single-valued but **diverging** beam (large
      residual angular spread -- not multi-valued, but not collimated either) is
      routed to ``'phase_screen'`` instead: traced launches rays along the local
      phase gradient and would silently blur it, whereas the phase-screen +
      exact-ASM path is wave-exact in propagation (bounded thin-screen OPD error,
      never a blur).  The split uses traced's own collimation threshold.

    Multi-valued fields never route to ``traced``
    ---------------------------------------------
    ``traced`` launches one ray per pixel along the LOCAL phase gradient, so it is
    only valid where the field has a single well-defined direction at each pixel.
    A **multi-emitter / post-DOE / speckle** field is *multi-valued* -- several
    wave components cross the same region, so there is no single local direction,
    and traced silently collapses them to their amplitude-weighted MEAN direction
    (applying the wrong angle-dependent OPD to every component).  ``'auto'``
    therefore measures the field's multi-valuedness (:func:`_tilt_dispersion`, the
    NA-normalized spread of the local wavevector about its per-region mean) and
    routes multi-valued high-NA fields to ``'fga'``, whose phase-space swarm
    transports every direction independently.  ``multivalued`` overrides the
    detector: ``True`` forces the multi-valued path (never ``traced``), ``False``
    trusts the field as single-valued (allows ``traced``), ``None`` (default)
    auto-detects with cutoff ``multivalued_threshold`` (score above it => FGA).
    A false positive only costs speed (FGA is never *wrong*, just slower than
    traced on a truly single-valued field), so the detector is biased to prefer
    FGA when uncertain.

    Aberration gate: never route a heavily-aberrated prescription to the sag-screen
    -------------------------------------------------------------------------------
    The analytic ``'phase_screen'`` model is a per-surface plane-projection phase
    mask, which structurally cannot represent the transverse ray-displacement of
    high-order / orientation-dependent aberration (hammer audit H2, now
    dual-oracle-quantified: the f/5 biconvex converged to 40.5 um vs the 65 um
    truth; a plano-convex errs in BOTH orientations, 60.4/60.9 um where the truth is
    43/128 um).  ``'auto'`` therefore estimates that error cheaply at routing time
    (:func:`_sag_screen_aberration_rad`: the per-surface marginal-ray obliquity sum
    ``k * r^4 / (2|R|^3)``, the audit's own error scaling) and, when it exceeds
    ``aberration_threshold`` radians, routes AWAY from ``'phase_screen'`` even at
    low NA -- into the ray-based members via the same regime logic (near a caustic
    -> ``'fga'``; a smooth plane -> ``'traced'``, the H6-fixed reference for the
    diverging real-surface class).  The benign small-beam / low-NA well-corrected
    regime (estimate << the budget) keeps the fast wave-exact phase-screen dispatch
    unchanged.  When ``method='phase_screen'`` is explicitly FORCED outside the
    envelope, the call still runs but emits a ``RuntimeWarning`` citing the budget
    (the absolute spot size / EE are unreliable there).

    Seidel true-SA gate: reclaim a nulled-SA element from the ray members (P7)
    -------------------------------------------------------------------------
    The ``_sag_screen_aberration_rad`` bound above sums per-surface |c4| MAGNITUDES,
    so it cannot see cancellation: an aplanatic conic / balanced asphere whose
    SYSTEM spherical aberration is nulled still trips it (a false positive -- safe,
    but it pays for the slow ray members).  ``'auto'`` therefore also computes the
    SIGNED system Seidel S1 (:func:`_seidel_sa_wfe_rad`) along the same paraxial
    marginal-ray trace; a nulled system reads ~0.  When -- at LOW NA, where the
    3rd-order term dominates -- that trip is paired with a Seidel W_rms inside the
    near-diffraction-limited budget ``seidel_sa_threshold`` (lambda/20, Strehl ~0.91)
    AND every surface was classifiable AND the prescription is within the displaced
    envelope, the plane routes to ``'displaced'`` (:func:`lumenairy.apply_real_lens`
    ``surface_model='displaced'``, ``conjugate='auto'``) -- the obliquity-correct
    analytic model, which renders the strong corrected sag departure the thin screen
    cannot (measured ~2% vs the diffraction oracle where the thin screen reads
    ~40%).  A ``'displaced'`` plane, like ``'phase_screen'`` / ``'traced'``, returns
    at the exit vertex and finishes the leg with an exact angular-spectrum step.

    Exit-NA Nyquist guard (H3): orthogonal to this router.  When ``'auto'`` selects
    ``'traced'``, that member carries its OWN amplitude-aware exit-NA Nyquist guard
    (warns when the grid ``dx`` cannot resolve the converging exit wavefront; H3),
    which fires unchanged however traced is invoked -- the dispatcher neither
    suppresses nor duplicates it.  Pass ``method_kwargs={'traced':
    {'on_undersample': 'silent'}}`` to quiet it for a deliberately coarse grid.

    Aperture:beam cliff guard on the ``'traced'`` route (v5.31, audit W9-13)
    ----------------------------------------------------------------------
    This router now runs ``'traced'`` with ``fit_radius_beam_factor=2.0`` -- the
    P2 guard that is :func:`~lumenairy.propagate_traced_carrier_chain`'s default --
    rather than inheriting the element's historical ``None``.  Without it a
    physical aperture much larger than the beam lets wildly-aberrated marginal
    rays into the traced OPL fit and the focus collapses; MEASURED on the E4
    corrected relay at the element's own defaults, exit-wavefront Strehl
    0.9701 / 0.1085 / 0.0384 at 1.50x / 1.75x / 2.50x the beam diameter without
    the guard versus 0.9874 / 0.9820 / 0.9816 with it.  Only the ray-FIT domain
    is restricted -- no field energy is vignetted -- and the pre-cliff regime is
    unharmed.  Pass ``method_kwargs={'traced': {'fit_radius_beam_factor': None}}``
    for the aperture-only fit domain.  The chain's other three
    validated options are deliberately NOT adopted here: they are carrier-regime
    options and this router supplies no carrier (measured equal-or-worse without
    one).

    The two ray/wave-exact-surface members that are NOT caustic-native
    (``phase_screen``, ``traced``) return the field at the exit vertex, so the
    output-plane leg is finished with an exact angular-spectrum propagation.
    Force any member with ``method='phase_screen'|'gbd'|'traced'|'fga'``
    (``'gbd'`` -- the fast, differentiable, polarization-capable thawed beamlet --
    is not auto-selected because ``traced``/``fga`` dominate it on accuracy, but
    is available for those other strengths).  ``return_method=True`` also returns
    the chosen name; ``method_kwargs={'traced': {...}, 'fga': {...}, ...}``
    forwards per-method extra arguments.  ``dy`` (anamorphic y pitch) is
    forwarded to whichever member runs, including the exact angular-spectrum
    output leg.

    This is the **canonical** auto-dispatcher (:func:`apply_real_lens_auto` is the
    older GBD/FGA-only 2-way subset).

    .. note::
       **Split-step callers.**  The near-caustic decision keys on
       ``output_plane_distance`` (the geometric caustic lies DOWNSTREAM of the
       exit vertex).  A caller that applies the lens at ``output_plane_distance=0``
       and does its OWN downstream free-space propagation (a split-step BPM /
       manual ASM) therefore never reaches that branch -- at the vertex a
       single-valued field routes only to ``'phase_screen'`` / ``'traced'``
       (or ``'fga'`` if it is itself multi-valued).  Since a single-valued field
       inside the aberration envelope now takes ``'phase_screen'`` at a caustic
       too, and ``'phase_screen'`` returns at the exit vertex, that split costs
       such a caller nothing but the router's own leg; an aberrated or
       multi-valued field still wants the full ``output_plane_distance`` passed
       here (let the dispatcher finish the leg), or ``method='fga'``.
    """
    from .._validation import _check_2d_scalar_field
    _check_2d_scalar_field(E_in, 'apply_real_lens_universal',
                           input_kind='field')
    from .._guards import refuse_non_finite_scalars as _rnfs_entry
    _rnfs_entry('apply_real_lens_universal', wavelength=wavelength, dx=dx, dy=dy, output_plane_distance=output_plane_distance, na_threshold=na_threshold, caustic_pad_dof=caustic_pad_dof, multivalued_threshold=multivalued_threshold, aberration_threshold=aberration_threshold, seidel_sa_threshold=seidel_sa_threshold)
    # Every routing reading below is a whole-field reduction that a
    # NaN / inf sample turns into "no tilt, single-valued, collimated".
    from .._guards import refuse_non_finite, refuse_non_finite_scalars
    refuse_non_finite(E_in, 'apply_real_lens_universal')
    refuse_non_finite_scalars('apply_real_lens_universal', dx=dx, dy=dy,
                              wavelength=wavelength,
                              output_plane_distance=output_plane_distance)
    valid = ("auto", "phase_screen", "displaced", "gbd", "traced", "fga")
    if method not in valid:
        raise ValueError(f"method must be one of {valid}, got {method!r}.")
    mkw = dict(method_kwargs or {})
    E_in = np.asarray(E_in)
    opd = float(output_plane_distance)
    dyg = float(dx) if dy is None else float(dy)

    chosen = method
    if method == "auto":
        chosen = _universal_route(
            E_in, prescription, float(wavelength), float(dx), dyg, opd,
            na_threshold, caustic_pad_dof, multivalued, multivalued_threshold,
            aberration_threshold, seidel_sa_threshold)
    elif method == "phase_screen":
        # H2 gate: 'phase_screen' (analytic sag-screen) FORCED.  'auto' would have
        # re-routed a heavily-aberrated prescription away; when the user forces it,
        # honour the choice but warn if the estimated per-surface spherical-
        # aberration wavefront error is outside the sag-screen validity envelope,
        # so an unreliable absolute spot / EE is never returned silently.
        aberr = _sag_screen_aberration_rad(E_in, float(dx), dyg, prescription,
                                           float(wavelength))
        if aberr > float(aberration_threshold):
            warnings.warn(
                "apply_real_lens_universal: method='phase_screen' (analytic "
                "sag-screen) forced, but the estimated per-surface spherical-"
                f"aberration wavefront error is {aberr:.1f} rad, above the "
                f"{float(aberration_threshold):.1f} rad validity budget.  The "
                "plane-projection phase screen cannot represent this high-order / "
                "orientation-dependent aberration (audit H2: the f/5 singlet "
                "converged to 40.5 um vs the 65 um dual-oracle truth), so the "
                "absolute spot size / encircled energy will be unreliable.  Use "
                "method='traced' or 'fga' for absolute fidelity, or method='auto' "
                "to route automatically.",
                RuntimeWarning, stacklevel=2)

    out = None
    if chosen in ("fga", "gbd"):
        def _member(m=chosen):
            if m == "fga":
                return apply_real_lens_fga(
                    E_in, prescription=prescription, wavelength=wavelength,
                    dx=dx, dy=dy, output_plane_distance=opd,
                    **mkw.get("fga", {}))
            from ..elements import apply_real_lens_gbd
            return apply_real_lens_gbd(
                E_in, prescription=prescription, wavelength=wavelength, dx=dx,
                dy=dy, output_plane_distance=opd, **mkw.get("gbd", {}))
        if method == "auto":
            # The router chose the member: its refusal is not the caller's.
            # A guard's refusal comes before the member's transport, so the
            # re-route costs nothing but the readings (see _route_on).
            out, why = _try_member(_member)
            if out is None:
                chosen = _route_on(
                    'apply_real_lens_universal', chosen, why, E_in,
                    prescription, wavelength, dx, dyg, aberration_threshold,
                    _is_multivalued(E_in, float(dx), dyg, prescription,
                                    float(wavelength), multivalued,
                                    multivalued_threshold))
                if chosen == "phase_screen":
                    out = _split_step_member(
                        E_in, prescription, wavelength, dx, dy, opd, pad=True,
                        kwargs=mkw.get("phase_screen", {}),
                        fn='apply_real_lens_universal')
        else:
            out = _member()
    if out is None:
        # phase_screen / displaced / traced all return at the exit vertex -> finish
        # the output leg with an exact angular-spectrum propagation (the field is
        # smooth here, so ASM is wave-exact even through an intervening focus).
        from ..elements import apply_real_lens, apply_real_lens_traced
        extra = dict(mkw.get(chosen, {}))
        if chosen == "traced":
            # Adopt the P2 aperture:beam cliff GUARD as
            # this router's traced default.  ``apply_real_lens_traced``'s own
            # signature default is ``fit_radius_beam_factor=None`` (the
            # historical aperture-only ray-fit domain, kept for byte-identity
            # on the direct-call path), and this branch inherited it -- so
            # 'auto' routed high-NA collimated beams straight into the regime
            # the v5.29 P2 work exists to survive, with only the element's
            # warn-only ``on_aperture_beam`` RuntimeWarning for company.
            #
            # MEASURED (E4 corrected relay, N=1536, dx=7 um, beam w=2 mm, every
            # other option at the ELEMENT defaults -- i.e. exactly this branch's
            # configuration -- exit-wavefront Strehl in the carrier-referenced
            # envelope):
            #
            #   aperture   1.50x beam   1.75x beam   2.50x beam
            #   frbf=None      0.9701       0.1085       0.0384
            #   frbf=2.0       0.9874       0.9820       0.9816
            #
            # i.e. +0.87 and +0.94 Strehl past the cliff, and +0.017 (no harm)
            # before it.  The guard restricts only the ray-FIT domain -- no
            # field energy is vignetted -- so this is not an accuracy/energy
            # trade.  ``setdefault``: ``method_kwargs={'traced':
            # {'fit_radius_beam_factor': None}}`` still opts back out.
            #
            # NOT adopted: the chain's other three validated options
            # (``amplitude_model='ray_density'``, ``preserve_input_phase=
            # 'remap'``, ``remap_sampling='full'``).  Those are CARRIER-regime
            # options -- ``propagate_traced_carrier_chain`` applies them
            # together with ``carrier_reference='sphere'`` and an
            # element-supplied ``carrier=R_in``, which this router cannot
            # provide (it has no q-trace).  MEASURED on a single element with no
            # carrier they do not pay: exit Strehl deltas of -0.0025 / -0.0249 /
            # -0.1912 at 1.0x / 1.5x / 1.75x beam, i.e. equal or worse.
            from ..elements._lens_traced import _FIT_RADIUS_BEAM_FACTOR_DEFAULT
            extra.setdefault('fit_radius_beam_factor',
                             _FIT_RADIUS_BEAM_FACTOR_DEFAULT)
            exitf = apply_real_lens_traced(
                E_in, prescription=prescription, wavelength=wavelength, dx=dx,
                dy=dy, **extra)
        elif chosen == "displaced":
            # P7 Seidel-rescued analytic member: the obliquity-correct sag screen.
            # 'auto' fits the input congruence from E_in (collimated -> flat), so a
            # curved-wavefront input gets the correct per-surface incidence fan.
            extra.setdefault("surface_model", "displaced")
            extra.setdefault("conjugate", "auto")
            exitf = apply_real_lens(
                E_in, prescription=prescription, wavelength=wavelength, dx=dx,
                dy=dy, **extra)
        else:   # phase_screen (thin sag-screen)
            exitf = apply_real_lens(
                E_in, prescription=prescription, wavelength=wavelength, dx=dx,
                dy=dy, **extra)
        if opd != 0.0:
            from .asm import angular_spectrum_propagate
            exitf = angular_spectrum_propagate(exitf, opd, wavelength, dx, dy)
        out = exitf
    return (out, chosen) if return_method else out
