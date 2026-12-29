"""
v5.1.0 split: sequential trace engine + prescription/element loaders
+ ray-generator factories.

Extracted from ``lumenairy/raytrace/core.py`` as part of the v5.1.0
6-file split (ROADMAP Agent B).  Hosts:

* :func:`trace` -- sequential ray trace through a Surface list.
* :func:`validate_prescription`, :func:`surfaces_from_prescription`,
  :func:`find_stop` -- prescription dict validation / conversion.
* :func:`make_ray`, :func:`make_fan`, :func:`make_ring`,
  :func:`make_grid`, :func:`make_rings` -- ray generators.
* :func:`apply_doe_phase_traced` -- grating diffraction-order kick.
* :func:`trace_prescription` -- high-level convenience.
* :func:`surfaces_from_elements`, :func:`raytrace_system` -- system.py
  element-list compatibility bridge.

Every public name here is re-exported from
``lumenairy.raytrace.core`` so existing imports continue to resolve.

Contents are bit-for-bit copies of the implementations this module was
split out of; no physics change.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from ..glass import get_glass_index
from .intersection import (
    _apply_coord_break,
    _intersect_surface,
    _normalize_directions,
    _reflect,
    _refract,
    _transfer,
)
from .surface import (
    RAY_EVANESCENT,
    RAY_OK,
    RAY_TIR,
    RayBundle,
    Surface,
    TraceResult,
    _surface_copy_with,
)

# ============================================================================
# Sequential trace engine
# ============================================================================

def trace(
    rays: 'RayBundle',
    surfaces: List['Surface'],
    wavelength: float,
    output_filter: Union[str, Callable[..., Any]] = 'all',
    surface_diffraction: Optional[Dict[int, Tuple[float, float, float, float]]] = None,
    renormalize: str = 'exit',
    sphere_normal: str = 'analytic',
) -> 'TraceResult':
    """Trace a ray bundle through a sequential list of surfaces.

    Parameters
    ----------
    rays : RayBundle
        Input rays.  The bundle is *not* modified; a copy is traced.
    surfaces : list of Surface
        Ordered surface list.  ``surface.thickness`` gives the axial
        distance from this surface to the next.
    wavelength : float
        Vacuum wavelength [m] (used to resolve glass indices).
    output_filter : ``'all'`` (default) | ``'last'`` | callable
        Controls what per-surface state is retained in
        ``result.ray_history``.

        * ``'all'``  -- save a ``RayBundle.copy()`` after every
          surface (legacy behaviour).
        * ``'last'`` -- save only the final post-last-surface bundle
          in a one-element ``ray_history``.  ``result.image_rays``
          is still the expected object; every ``rays_at(i)`` for
          ``i < len(surfaces)-1`` raises ``IndexError``.  Use this
          for memory-constrained workloads where only the image-
          plane bundle is consumed -- most notably
          :func:`apply_real_lens_traced`, which at N=32768 avoids
          ~1-5 GB of transient ``RayBundle.copy()`` allocations per
          call.
        * ``callable`` -- any ``fn(rays, surf, index) -> Any``.  The
          return value is appended to ``ray_history``; return
          ``None`` to skip.  Enables user-defined per-surface
          recording (e.g. store only (x, y, opd) as a
          ``NamedTuple``, or accumulate running spot centroids).
    surface_diffraction : dict or None, optional
        Per-surface diffractive-order kicks.  Maps surface index
        ``i`` (zero-based) to a tuple ``(order_x, order_y, period_x,
        period_y)`` interpreted as the grating equation::

            L_new = L + order_x * wavelength / period_x
            M_new = M + order_y * wavelength / period_y

        applied AFTER refraction at surface ``i`` (so the rays
        continue propagation through the post-surface medium with the
        diffractive kick applied).  A ZERO or NON-FINITE period on
        either axis means "no grating along that axis" and contributes
        a zero kick (``np.inf`` for a 1-D grating is the idiomatic
        spelling; ``0.0`` / ``nan`` take the same branch since R-13,
        matching ``jax_trace._apply_doe_kick_jax``).  ``order_x`` /
        ``order_y`` may be half-integer
        (Dammann-style even-N splitters).  Orders that turn evanescent
        (``L_new**2 + M_new**2 > 1``) are flagged
        ``alive=False`` with ``error_code=RAY_EVANESCENT``.  See also
        :func:`apply_doe_phase_traced`.
    renormalize : ``'exit'`` (the default) | ``'surface'``
        Where the refracted / reflected direction cosines are rescaled
        to unit length.

        * ``'exit'`` (the default) -- once, on the bundle that leaves
          the last surface.  Exact vector Snell with a unit normal
          returns a unit vector identically, so each per-surface rescale
          only removes ~1e-16 of rounding drift; hoisting it saves
          ``np.maximum`` + three divisions per surface.  The
          degenerate-direction diagnosis (``|d| < 1e-30`` or non-finite
          -> ``RAY_NAN`` + killed) still runs at every surface, so a
          collapsed direction is still attributed to the surface that
          produced it.
        * ``'surface'`` -- after every refraction and reflection, as the
          trace did before this default moved, and byte-identical to it.

        **THIS DEFAULT MOVED** (WP-C2, alongside ``sphere_normal``; the
        CHANGELOG entry carries the release number).  Pass
        ``renormalize='surface'`` for the arithmetic it replaced.

        NOT BIT-IDENTICAL: the surviving drift enters the next surface's
        ray-sphere quadratic, which assumes ``a = |d|**2 = 1``.
        Measured on a ladder of 3 to 13 surface spherical and conic
        stacks x 4000 rays, both normal routes (WP-C2,
        ``validation/probe_c2_analytic_normal/renorm_ladder.py``, both
        builds, identical to the last digit): ``max |dx| = 6.6e-17 m``,
        ``max |dopd| = 1.7e-16 m``, ``max |dL| = 7.2e-16``, with the
        ``alive`` masks and every error code equal on every rung.  The
        difference does NOT accumulate with surface count -- it stays
        between 0.11 and 0.39 of the derived ``n_surfaces * eps * |t|``
        envelope and peaks in the middle of the ladder, not at its end.

        NO MEASURABLE SPEED-UP, on either build.  WP-B9 reported
        1.03x-1.10x.  WP-C2 measured 0.95x to 1.13x over five
        prescriptions on two builds, medians 1.00x and 0.99x, on a box
        whose own resolution (measured from prescriptions the sibling
        switch cannot touch) is about +-7 % -- i.e. an effect of
        WP-B9's size is smaller than either measurement can resolve
        under load.  The default moved on the structural argument (one
        rescale instead of N, with the fault diagnosis unmoved), not on
        a timing number.

        HISTORY BUNDLES ARE NOT UNIT.  Under ``output_filter='all'``
        only the FINAL bundle is rescaled, so the intermediate
        ``ray_history`` bundles carry ``| |d| - 1 |`` BOUNDED BY
        ``2 * n_surfaces * eps`` -- measured 6.7e-16 on a 3-surface
        stack rising to **1.8e-15 on a 13-surface stack**.

        ``n_surfaces * eps`` is NOT a bound.  It holds on a ladder of
        one element repeated and is exceeded on ordinary stacks of
        different radii and glasses: measured over 90 combinations of
        surface count (3, 5, 7, 9, 13), glass (N-BK7, N-SF5, N-SF11),
        radius pair and field angle (0, 2, 5 deg), **21 exceed it**,
        worst **1.6667** on a THREE-surface N-SF11 stack at 5 deg
        (1.1102e-15 against 6.6613e-16) -- so a consumer who sizes a
        tolerance from ``n_surfaces * eps`` on a triplet, the commonest
        case, is 40 % under.  ``2 * n_surfaces * eps`` holds on all 90
        with the worst reading at **0.8333** of it, i.e. 1.2x to spare.
        Every one of the 90 is identical to the last digit on both
        development builds.

        The coefficient in front of ``n_surfaces * eps`` is NOT
        constant either: across the same 90 it runs **1.00 to 1.67 at
        three surfaces down to 0.50-0.96 at thirteen**.  So size a
        tolerance from ``2 n_surfaces eps``.

        ``1e-15`` -- the bound this docstring carried before the default
        moved -- is first exceeded between the **THIRD and the SEVENTH**
        surface depending on the stack (measured 1.1102e-15 at three on
        the N-SF11 ladder and 1.22e-15 at seven on the repeated N-BK7
        one), not the eighth.  The final bundle is unit to 2.2e-16 on
        every one of the 90.  A consumer that reads HISTORY direction
        cosines as exactly unit should pass ``renormalize='surface'``.
    sphere_normal : ``'analytic'`` (the default) | ``'generic'``
        Which route computes the surface normal at a PURE SPHERE
        (:func:`surface._is_pure_spherical`: finite radius, no conic,
        aspheric, biconic, freeform or field-frame extension).

        * ``'analytic'`` (the default) -- the closed form
          ``(-x/R, -y/R, sqrt(1 - h^2/R^2))``, five array operations
          instead of about fourteen, with no division by a small ``h``
          near the vertex.  It selects on the SAME predicate as the
          closed-form ray-sphere intersection, which is what the failed
          v4.12.0 attempt lacked.
        * ``'generic'`` -- ``sqrt(x^2+y^2)``, a ``np.where(h > 0, ...)``
          guard, two divisions by ``h``, a second ``sqrt`` inside
          ``_surface_sag_derivative`` and the normalising ``sqrt`` + three
          divisions of ``_surface_normal``.  The arithmetic callers got
          before this default moved, and byte-identical to it.

        **THIS DEFAULT MOVED** (WP-C2; the CHANGELOG entry carries the
        release number, and the maintainer's decision is section 1.3 of
        ``docs/audits/AUDIT_ADVERSARIAL_EXHAUSTIVE_2026_09_11/MAINTAINER_DECISIONS_2026_09.md``).
        Pass ``sphere_normal='generic'`` for the arithmetic it replaced,
        which is byte-identical to what 5.48.1 produced.

        WHY.  Against an 80-digit ``decimal`` oracle with EXACT input
        conversion, over 1056 points (eight radii of both signs from 2 mm
        to 1 m, eleven heights from the vertex to the domain clamp, six
        azimuths, refracting and mirror alike), the closed form is within
        **1.50 ULP** everywhere out to ``h = 0.95 |R|`` against the
        generic route's 1.75, is never worse there by more than 1 ULP at
        any of the 672 points in that band, and is strictly closer at
        55-56 % of all points against 12 % the other way.  It is a unit
        vector to <= 1.5 ULP by construction.  Above ``0.95 |R|`` BOTH
        routes enter the conditioning limit of ``sqrt(1 - h^2/R^2)``
        together (7.1 ULP at ``0.999 |R|``, **46 against 91** at the
        clamp) and neither dominates point by point: at 14 of 1056 points
        (Windows; 18 on WSL), all at ``h >= 0.99 |R|``, the closed form
        rounds worse by more than one unit, by up to 22.8 (Windows) /
        35.3 (WSL).  So "more accurate" is a mean and a bound out to
        0.95, not a bound everywhere.  (The earlier reading -- 1.75
        against 2.25, and 57 against 76 at the clamp -- came from an
        oracle that converted its own inputs with ``repr(float(x))``,
        the shortest ROUND-TRIPPING decimal rather than the exact value;
        ``sqrt(1 - u)`` amplifies that by ``u / (2 (1 - u))``, so above
        about ``0.9 |R|`` the probe was measuring itself.  Both routes
        read better against the corrected oracle and the margin between
        them widens.)  Measured speed-up on the whole trace: **1.08x to
        1.44x** over three sphere-bearing prescriptions on two builds
        (medians 1.12x Windows, 1.19x WSL), against 0.93x to 1.03x on
        prescriptions with no pure sphere, which is the measurement's own
        resolution on a loaded box; the normal block falls from 16.1 % to
        9.8 % of the profile (Windows) and 19.6 % to 10.4 % (WSL).

        NOT BIT-IDENTICAL, and one behaviour moves.  Measured
        ``max |dx| = 2.8e-17 m``, ``max |dopd| = 8.3e-17 m``,
        ``max |dL| = 2.8e-16`` on a 1500-ray sweep; prescriptions with no
        pure sphere are byte-identical either way.  The two routes gate
        the domain from different expressions, so within about 1 ULP of
        ``h^2 = 0.9999 R^2`` -- a rim band one ULP of ``h`` wide at
        ``0.99995 |R|`` -- they land on opposite sides of the clamp and
        one route refuses a ray the other refracts.  A directed
        ``nextafter`` walk finds such points; 360 000 traced rays over
        twelve prescription and field-angle combinations, three of them
        shipped fixtures, move ZERO ``alive`` flags and ZERO error codes.
        See ``renormalize`` for the other default this work package moved.

    Returns
    -------
    result : TraceResult

    Notes
    -----
    **Per-surface step order (R-14).**  This loop runs
    intersect-(and-aperture-clip)-then-refract: the clear-aperture
    vignette lives inside :func:`_intersect_surface`, so a ray clipped at
    surface ``i`` is already ``alive=False`` when :func:`_refract` runs
    and keeps its INCIDENT direction cosines (``_refract`` updates
    ``L/M/N`` under ``np.where(rays.alive, ...)``).  The JAX backend
    (``jax_trace._trace_body_static`` / ``_trace_body_traced``) clips
    AFTER refracting, so its clipped rows carry the REFRACTED direction
    instead.  The two are exactly equivalent for every ALIVE ray -- the
    alive mask is the same conjunction either way, and the clip depends
    only on ``(x, y)``, which refraction does not touch: measured
    0.0 (bit-identical) alive-row ``L`` and ``x`` across the backends on
    a 4-ray probe straddling a 4 mm semi-diameter, with the alive masks
    equal.  Only DEAD-row direction cosines differ (measured up to
    ``|dL| = 0.187`` on the clipped rows), i.e. post-mortem bookkeeping.
    Do not read ``L/M/N`` of a dead row and expect cross-backend
    agreement; read ``alive`` / ``error_code``.
    """
    if renormalize not in ('surface', 'exit'):
        raise ValueError(
            f"trace: renormalize must be 'surface' or 'exit'; "
            f"got {renormalize!r}.")
    if sphere_normal not in ('generic', 'analytic'):
        raise ValueError(
            f"trace: sphere_normal must be 'generic' or 'analytic'; "
            f"got {sphere_normal!r}.")
    _renorm_surface = (renormalize == 'surface')
    _sph_norm = sphere_normal
    r = rays.copy()
    history = [] if output_filter != 'last' else None
    final = None
    _diff = dict(surface_diffraction) if surface_diffraction else {}
    _last = len(surfaces) - 1

    # Pre-resolve all glass indices once per wavelength.  Each
    # get_glass_index call has module-level LRU caching, so repeated
    # Python dispatch overhead is the only cost saved -- tiny per
    # surface, noticeable at high repeated-trace counts (focus
    # sweeps pre-3.1.8 retraced from scratch; the pattern survives
    # in user code that does its own iteration).  Underscore-
    # prefixed names to avoid colliding with the transfer-step
    # ``n_after = n2`` rebind later in this loop.
    _n_pre  = [get_glass_index(s.glass_before, wavelength) for s in surfaces]
    _n_post = [get_glass_index(s.glass_after,  wavelength) for s in surfaces]

    for i, surf in enumerate(surfaces):
        n1 = _n_pre[i]
        n2 = _n_post[i]

        # 3.7.0: Coord-break surfaces are pure frame transforms --
        # decenter + tilt with no intersection / OPL.  Apply the
        # transform, record the post-transform bundle in history (so
        # downstream consumers indexing by surface number stay
        # aligned), and continue to the transfer step below.
        if surf.is_coordbrk:
            _apply_coord_break(r, surf)
            if not _renorm_surface and i == _last:
                _normalize_directions(r)
            if output_filter == 'all':
                history.append(r.copy())
            elif callable(output_filter):
                item = output_filter(r, surf, i)
                if item is not None:
                    history.append(item)
            if i == len(surfaces) - 1:
                final = r.copy() if output_filter == 'last' else None
            if i < len(surfaces) - 1:
                # Coord-break thickness is the air gap to the next
                # surface in the (post-transform) frame, exactly
                # like a regular surface's DISZ.  Use the post-cb
                # n2 (which equals n1 -- coord-breaks are inside a
                # single medium) so the OPL bookkeeping matches.
                _transfer(r, surf.thickness, n2)
            continue

        # 1. Intersect with surface (accumulates OPL in glass_before)
        _intersect_surface(r, surf, n_medium=n1)

        # 2. Refract or reflect
        if surf.is_mirror:
            _reflect(r, surf, renormalize=_renorm_surface,
                     sphere_normal=_sph_norm)
        else:
            _refract(r, surf, n1, n2, renormalize=_renorm_surface,
                     sphere_normal=_sph_norm)

        # 2.5. Diffractive-order kick (if this surface is registered as
        # a grating in surface_diffraction).  Modifies (L, M, N) in
        # place AND adds the DOE's linear OPL contribution
        # ``m * lambda * (x, y) / Lambda`` -- which apply_doe_phase_traced
        # explicitly excludes but the LG aberration fit needs to see in
        # order to give correct (0, 0) piston phases per emitter.  The
        # linear part of this OPL is geometric and gets absorbed by the
        # piston-coherence merit's linear fit; any non-linear part comes
        # from the per-emitter chief rays hitting the DOE at non-paraxial
        # positions, and is precisely the corner-frame coherence content
        # we want the optimizer to see.
        _diff_spec = _diff.get(i)
        if _diff_spec is not None:
            _mx, _my, _px, _py = _diff_spec
            # R-13 (AUDIT_ADVERSARIAL_CODEBASE_2026_07_25): a zero or
            # non-finite period means "no grating along that axis" and
            # yields a ZERO kick -- exactly the JAX twin's contract
            # (``jax_trace._apply_doe_kick_jax._kick``: "Returns 0.0 when
            # ``period`` is non-finite or zero").  Dividing unguarded
            # here makes ``period=0.0`` raise ``ZeroDivisionError``
            # mid-trace and ``period=nan`` silently NaN-poison (L, M)
            # (measured: numpy (nan, nan) vs jax
            # (0.0, 0.0)).  ``inf`` already gave 0.0 by IEEE division, so
            # that case is bit-identical.
            _px_f = float(_px)
            _py_f = float(_py)
            # R5 (AUDIT_ADVERSARIAL_EXHAUSTIVE_2026_09_11): the grating
            # equation conserves the TANGENTIAL WAVEVECTOR,
            # ``n2 L' = n1 L + m lambda_vac / Lambda``, so the kick applied
            # to the post-refraction DIRECTION COSINES carries a ``1 / n2``.
            # Applying ``m lambda / Lambda`` directly to (L, M) AFTER
            # refracting into ``glass_after`` is exact in air (n2 = 1) but
            # high by exactly n2 at any interface into glass.
            # Measured (Lambda = 5 um, lambda = 1.31 um, m = 1, into
            # N-BK7): library L = 0.26200000 vs the grating equation's
            # 0.17425045, ratio 1.503583 == n(N-BK7) exactly -- a 50%
            # direction error (15.2 deg instead of 10.0 deg).
            # The OPL term below is the grating's own phase screen
            # ``m lambda_vac x / Lambda`` and is index-INDEPENDENT: its
            # transverse gradient must equal ``n2 L' - n1 L``, which is
            # exactly ``m lambda / Lambda``.  Hence the two separate
            # quantities: ``_gL`` (the phase-screen gradient, unchanged)
            # and ``_dL = _gL / n2`` (the direction kick, fixed).
            _gL = (float(_mx) * wavelength / _px_f
                   if (np.isfinite(_px_f) and _px_f != 0.0) else 0.0)
            _gM = (float(_my) * wavelength / _py_f
                   if (np.isfinite(_py_f) and _py_f != 0.0) else 0.0)
            _dL = _gL / n2
            _dM = _gM / n2
            r.L = r.L + _dL
            r.M = r.M + _dM
            _sumsq = r.L * r.L + r.M * r.M
            _evan = _sumsq > 1.0
            _propagating = ~_evan
            _N_new = np.zeros_like(r.N)
            np.sqrt(np.maximum(1.0 - _sumsq, 0.0),
                    out=_N_new, where=_propagating)
            # Preserve the sign of the longitudinal cosine (forward
            # vs. backward propagation).  The original N's sign was
            # set by the propagation direction; the diffraction kick
            # only shifts (L, M) so the new N has the same sign.
            r.N = np.where(r.N < 0, -_N_new, _N_new)
            # Add the constant grating-order OPL contribution evaluated
            # at the ray's DOE-plane intersection (x, y).  This is the
            # integral of the grating's PHASE-SCREEN gradient
            # ``m * lambda_vac / Lambda`` (``_gL`` / ``_gM``), not of the
            # direction kick -- see the R5 note above.
            r.opd = r.opd + _gL * r.x + _gM * r.y
            if np.any(_evan) and r.alive is not None:
                r.alive = r.alive & _propagating
                if r.error_code is not None:
                    r.error_code = np.where(
                        _evan & (r.error_code == RAY_OK),
                        np.uint8(RAY_EVANESCENT),
                        r.error_code,
                    )

        # 2.9. renormalize='exit': the one direction rescale the
        # per-surface calls skipped, applied to the bundle that leaves
        # the last surface -- before it is snapshotted, so ``image_rays``
        # satisfies |(L, M, N)| = 1 on every output_filter.
        if not _renorm_surface and i == _last:
            _normalize_directions(r)

        # Save state after this surface, per output_filter
        if output_filter == 'all':
            history.append(r.copy())
        elif callable(output_filter):
            item = output_filter(r, surf, i)
            if item is not None:
                history.append(item)
        # 'last' branch: retain only the final bundle, copied below

        # Remember the final bundle so 'last' mode can cheaply snapshot
        # after the loop without an extra walk.
        if i == len(surfaces) - 1:
            final = r.copy() if output_filter == 'last' else None

        # 3. Transfer to next surface (accumulates the bulk
        # vertex-to-vertex axial leg in glass_after; the small
        # sag-correction at the next surface is added by the next
        # _intersect_surface call).
        if i < len(surfaces) - 1:
            n_after = n2  # medium after this surface
            _transfer(r, surf.thickness, n_after)

    if output_filter == 'last':
        history = [final] if final is not None else []

    return TraceResult(
        surfaces=surfaces,
        ray_history=history,
        input_rays=rays,
        wavelength=wavelength,
    )


# ============================================================================
# Prescription → Surface list conversion
# ============================================================================

def validate_prescription(
    prescription: Dict[str, Any],
    *,
    strict: bool = True,
) -> Optional[List[Tuple[str, str]]]:
    """Sanity-check a lens prescription dict.

    Catches the common errors that otherwise cause
    :func:`surfaces_from_prescription` (and every downstream trace) to
    fail with cryptic ``KeyError`` / ``IndexError`` messages, or worse,
    silently accept a degenerate prescription.

    Checks performed:

    * ``prescription`` is a dict with the required keys ``'surfaces'``
      and ``'thicknesses'``.
    * ``len(surfaces) >= 1``.
    * ``len(thicknesses)`` is either ``len(surfaces)`` (each surface
      has a forward thickness) or ``len(surfaces) - 1`` (legacy
      "between-surfaces" thicknesses; padded to match).  Other
      mismatches raise.
    * Each per-surface dict contains a finite, real ``radius`` (or the
      special infinity sentinel ``np.inf``).  Stops and detectors can
      have ``radius = np.inf``.
    * Each per-surface dict contains ``glass_before`` and
      ``glass_after``.  ``None`` is allowed (taken as "air"); empty
      strings are flagged.
    * If ``'aperture_diameter'`` is present, it is a positive finite
      number.

    Parameters
    ----------
    prescription : dict
        The prescription to validate.
    strict : bool, default True
        If True, raise ``ValueError`` on any failure.  If False, return
        a list of (key, reason) tuples describing each failure (empty
        list on success) so callers can decide whether to proceed.

    Returns
    -------
    list of (str, str)
        Only returned when ``strict=False``.  Empty list = valid.

    Raises
    ------
    ValueError
        When ``strict=True`` and any check fails.

    Examples
    --------
    >>> from lumenairy.raytrace import validate_prescription
    >>> p = {'surfaces': [{'radius': 0.05, 'glass_before': 'air',
    ...                    'glass_after': 'N-BK7'},
    ...                   {'radius': -0.05, 'glass_before': 'N-BK7',
    ...                    'glass_after': 'air'}],
    ...      'thicknesses': [0.005, 0.1]}
    >>> validate_prescription(p)  # raises nothing
    """
    issues: list[tuple[str, str]] = []

    def _fail(key: str, reason: str) -> None:
        issues.append((key, reason))

    def _nonfinite_array(where, v):
        """Fail when ``v`` (an array, list, tuple or dict of numbers) holds
        a NaN or infinite entry; anything not numeric is left alone."""
        if v is None or isinstance(v, (str, bytes, bool)):
            return
        vals = list(v.values()) if isinstance(v, dict) else v
        try:
            a = np.asarray(vals, dtype=complex)
        except (TypeError, ValueError):
            return
        if a.size and not np.all(np.isfinite(a)):
            _fail(where, f'must be finite: {int(np.size(a) - np.count_nonzero(np.isfinite(a)))} '
                         f'non-finite entr(y/ies)')

    if not isinstance(prescription, dict):
        _fail('prescription',
              f'must be a dict, got {type(prescription).__name__}')
    else:
        if 'surfaces' not in prescription:
            _fail('surfaces', "required key 'surfaces' missing")
        if 'thicknesses' not in prescription:
            _fail('thicknesses', "required key 'thicknesses' missing")

        if 'surfaces' in prescription:
            surfs = prescription['surfaces']
            if not isinstance(surfs, (list, tuple)):
                _fail('surfaces',
                      f'must be a list, got {type(surfs).__name__}')
            elif len(surfs) < 1:
                _fail('surfaces',
                      'must contain at least 1 surface (got 0)')
            else:
                if 'thicknesses' in prescription:
                    thicks = prescription['thicknesses']
                    if not isinstance(thicks, (list, tuple)):
                        _fail('thicknesses',
                              f'must be a list, got '
                              f'{type(thicks).__name__}')
                    elif len(thicks) not in (len(surfs), len(surfs) - 1):
                        _fail('thicknesses',
                              f'length mismatch: {len(thicks)} '
                              f'thicknesses for {len(surfs)} surfaces. '
                              f'Expected either equal length (each '
                              f'surface has a forward thickness) or '
                              f'len(surfaces) - 1 (between-surface '
                              f'thicknesses).')
                    else:
                        # a NaN thickness gave an all-zero field at the
                        # beamlet elements; an infinite one is no element
                        for _ti, _t in enumerate(thicks):
                            try:
                                _tf = float(_t)
                            except (TypeError, ValueError):
                                continue
                            if not np.isfinite(_tf):
                                _fail(f'thicknesses[{_ti}]',
                                      f'must be finite, got {_t!r}')

                for i, ps in enumerate(surfs):
                    if not isinstance(ps, dict):
                        _fail(f'surfaces[{i}]',
                              f'must be a dict, got '
                              f'{type(ps).__name__}')
                        continue
                    if 'radius' not in ps:
                        _fail(f'surfaces[{i}]',
                              "missing 'radius' key")
                    else:
                        r = ps['radius']
                        if r is None:
                            _fail(f'surfaces[{i}].radius',
                                  "is None (use np.inf for a flat "
                                  "surface)")
                        else:
                            try:
                                rf = float(r)
                                if not (np.isfinite(rf) or np.isinf(rf)):
                                    _fail(f'surfaces[{i}].radius',
                                          f'is {r!r} (NaN); use a '
                                          f'real number or np.inf')
                            except (TypeError, ValueError):
                                _fail(f'surfaces[{i}].radius',
                                      f'is {r!r}, not a real number')
                    # the shape fields of the surface must be finite (a
                    # NaN / inf conic gave an all-zero field at the beamlet
                    # elements, silently); a radius may be inf.  The
                    # aperture fields keep their published meaning: an
                    # infinite semi-diameter / clear aperture is an open
                    # stop, and a NaN one falls back to the default
                    for nk in ('conic', 'conic_y', 'radius_y'):
                        nv = ps.get(nk)
                        if nv is None:
                            continue
                        try:
                            nf = float(nv)
                        except (TypeError, ValueError):
                            continue
                        if np.isnan(nf) or (np.isinf(nf)
                                            and nk != 'radius_y'):
                            _fail(f'surfaces[{i}].{nk}',
                                  f'must be finite, got {nv!r}')
                    for vk in ('decenter', 'tilt'):
                        vv = ps.get(vk)
                        if vv is None:
                            continue
                        try:
                            vf = [float(t) for t in vv]
                        except (TypeError, ValueError):
                            continue
                        if not all(np.isfinite(t) for t in vf):
                            _fail(f'surfaces[{i}].{vk}',
                                  f'must be finite, got {vv!r}')
                    for ak in ('aspheric_coeffs', 'aspheric_coeffs_y'):
                        ac = ps.get(ak)
                        if isinstance(ac, dict):
                            for pw, cv in ac.items():
                                try:
                                    cf = float(cv)
                                except (TypeError, ValueError):
                                    continue
                                if not np.isfinite(cf):
                                    _fail(f'surfaces[{i}].{ak}[{pw}]',
                                          f'must be finite, got {cv!r}')
                        elif isinstance(ac, (list, tuple, np.ndarray)):
                            _nonfinite_array(f'surfaces[{i}].{ak}', ac)
                    # numeric maps and coefficient sets: a sag map
                    # (form_error) and the freeform coefficients, in the
                    # unified 'freeform' dict or the flat keys.  An all-NaN
                    # map gave a finite answer at the beamlet elements.
                    _nonfinite_array(f'surfaces[{i}].form_error',
                                     ps.get('form_error'))
                    ffd = ps.get('freeform')
                    for fk in ('xy_coeffs', 'zernike_coeffs', 'cheb_coeffs',
                               'q_bfs_coeffs', 'q_con_coeffs', 'norm_radius',
                               'norm_x', 'norm_y', 'r_max'):
                        _nonfinite_array(f'surfaces[{i}].{fk}', ps.get(fk))
                        if isinstance(ffd, dict):
                            _nonfinite_array(f'surfaces[{i}].freeform.{fk}',
                                             ffd.get(fk))
                    for gk in ('glass_before', 'glass_after'):
                        if gk not in ps:
                            _fail(f'surfaces[{i}]',
                                  f"missing '{gk}' key")
                        elif isinstance(ps[gk], str) and not ps[gk]:
                            _fail(f'surfaces[{i}].{gk}',
                                  "is an empty string; use None or "
                                  "'air' for the ambient medium")
                    # RT-nit (AUDIT_RAYTRACE_CORE): only EVEN aspheric powers
                    # are supported.  The sag uses ``coeff * h**2 ** (p//2)``
                    # (== h**p for even p) but the NumPy normal uses
                    # ``p*h**(p-1)`` and the JAX normal ``p*h**(p-2)*x``; an
                    # ODD power therefore yields a sag/normal-INCONSISTENT
                    # surface (differently inconsistent per backend).  Reject
                    # it at validation instead of silently flooring ``p//2``.
                    for ak in ('aspheric_coeffs', 'aspheric_coeffs_y'):
                        ac = ps.get(ak)
                        if isinstance(ac, dict) and ac:
                            odd = []
                            for p in ac:
                                try:
                                    if int(p) % 2 != 0:
                                        odd.append(p)
                                except (TypeError, ValueError):
                                    _fail(f'surfaces[{i}].{ak}',
                                          f'has non-integer power key {p!r}')
                            if odd:
                                _fail(f'surfaces[{i}].{ak}',
                                      f'contains ODD aspheric power(s) '
                                      f'{sorted(odd)}; only EVEN powers are '
                                      f'supported (sag uses h**(p//2) while '
                                      f'the normal uses p*h**(p-1), so an odd '
                                      f'power is sag/normal-inconsistent).')

    if isinstance(prescription, dict) and 'aperture_diameter' in prescription:
        ad = prescription['aperture_diameter']
        if ad is not None:
            try:
                adf = float(ad)
                if not (np.isfinite(adf) and adf > 0.0):
                    _fail('aperture_diameter',
                          f'must be positive and finite; got {ad!r}')
            except (TypeError, ValueError):
                _fail('aperture_diameter',
                      f'must be a number; got {ad!r}')

    if strict and issues:
        msg = '\n  '.join(f'{k}: {r}' for k, r in issues)
        raise ValueError(
            f'validate_prescription: {len(issues)} issue(s) found:\n  {msg}'
        )
    if not strict:
        return issues


def resolve_semi_diameters(prescription):
    """Resolve the effective per-surface clear semi-aperture [m].

    The ONE resolver of the per-surface aperture semantics, used by
    :func:`surfaces_from_prescription`, by the JAX backends
    (``jax_trace``) and by the traced element's stop handling, so the
    identical prescription vignettes identically everywhere:

    1. Default: ``aperture_diameter / 2`` (``inf`` when absent).
    2. A finite, positive per-surface ``'semi_diameter'`` REPLACES the
       default and WINS OUTRIGHT; ``None`` / non-finite / <= 0 falls
       back (audit P2-35).
    3. ``prescription['elements']`` is consulted ONLY when the
       per-surface key is absent or invalid -- it is the fallback for
       producers that carry their apertures there rather than on the
       surface dicts -- and then TIGHTENS the default via ``min()``
       when its ``'semi_diameter'`` is finite and positive.  Which
       entry matches surface ``i`` depends on the prescription's shape:
       positionally when ``surfaces`` itself carries mirrors and the
       two lists are the same length (the designer UI's chronological
       export), by index within the ``element_type == 'surface'``
       entries otherwise (the .zmx / CodeV lens-only layout, whose
       ``surfaces`` list excludes the mirrors that ``elements`` holds).

    Audit U2: before rule 2 won outright, a present per-surface key was
    ``min()``-ed against a refracting-only match whose index counts
    mirrors, so every mirror shifted the mapping by one and a fold was
    clamped to the FOLLOWING lens's aperture (measured: a 25 mm fold
    mirror resolved to 6 mm).

    The JAX builders must consult ``'elements'`` as well as the per-surface
    ``'semi_diameter'`` key: a Zemax-loaded prescription keeps its apertures
    in ``'elements'``, so reading only ``'semi_diameter'`` vignettes under
    the NumPy trace but not under trace_jax / trace_jax_with_params.
    Returns a list of Python
    floats (static -- never a JAX tracer), so it is jit/grad safe.
    """
    surfaces_raw = prescription.get('surfaces', [])
    aperture_d = prescription.get('aperture_diameter')
    default_semi = (aperture_d / 2.0
                    if aperture_d is not None else float('inf'))
    elements = prescription.get('elements', None)
    refr_elems = ([e for e in elements
                   if e.get('element_type') == 'surface']
                  if elements is not None else [])
    semi_ds = []
    for i, s in enumerate(surfaces_raw):
        sd = default_semi
        ps_sd = s.get('semi_diameter')
        if ps_sd is not None and np.isfinite(ps_sd) and ps_sd > 0:
            sd = float(ps_sd)
        elif elements is not None:
            chronological = (len(elements) == len(surfaces_raw)
                             and any(_s.get('is_mirror')
                                     for _s in surfaces_raw))
            if chronological:
                match = elements[i] if i < len(elements) else None
            else:
                match = refr_elems[i] if i < len(refr_elems) else None
            if isinstance(match, dict):
                # ``None`` is what the .zmx loader stores when the file
                # carries no DIAM for that surface; ``> 0`` on it is a
                # TypeError, so test for it before comparing.
                elem_sd = match.get('semi_diameter', np.inf)
                if (elem_sd is not None and np.isfinite(elem_sd)
                        and elem_sd > 0):
                    sd = min(sd, float(elem_sd))
        semi_ds.append(float(sd))
    return semi_ds


def surfaces_from_prescription(
    prescription: Dict[str, Any],
    include_coord_breaks: bool = False,
) -> List['Surface']:
    """Convert a lens prescription dict to a list of Surface objects.

    Accepts the same prescription format returned by
    :func:`prescriptions.load_zemax_prescription_data_txt`,
    :func:`prescriptions.load_zemax_zmx`,
    :func:`prescriptions.make_singlet`, etc.

    Parameters
    ----------
    prescription : dict
        Must contain ``'surfaces'`` and ``'thicknesses'`` keys.
        Optionally ``'aperture_diameter'``.
    include_coord_breaks : bool, default False
        When True, interleave
        ``prescription['coord_breaks']`` into the returned list as
        ``is_coordbrk`` Surfaces (positioned by ``surf_num``) so the
        plain local-frame :func:`trace` handles folded prescriptions.
        Expects the LOADER thickness convention (see
        :func:`_insert_coord_break_surfaces`).  Default False is the
        historical behaviour: coord breaks are ignored entirely
        (use :func:`world_surfaces_from_prescription` +
        :func:`trace_world` instead).

    Returns
    -------
    surfaces : list of Surface

    Notes
    -----
    The prescription is validated via :func:`validate_prescription`
    before any conversion; obviously-malformed input (empty dict,
    missing thicknesses, NaN radius, ...) raises a ``ValueError``
    with a precise message rather than producing a partially-built
    surface list.
    """
    validate_prescription(prescription, strict=True)

    p_surfs = prescription['surfaces']
    p_thick = prescription['thicknesses']
    # the clear semi-aperture of every surface: ONE resolver, shared with the
    # JAX backend and with the traced element's stop handling
    semi_ds = resolve_semi_diameters(prescription)

    surface_list = []
    for i, ps in enumerate(p_surfs):
        sd = semi_ds[i]

        thickness = p_thick[i] if i < len(p_thick) else 0.0

        # Freeform departure (optional).  Accept either a unified
        # 'freeform' dict or the legacy flat keys used by the
        # prescription-level freeform helpers.
        ff = ps.get('freeform')
        if ff is None and ps.get('freeform_type') is not None:
            # v4.15.1 P1-NEW-D: include Forbes Q-bfs / Q-con keys
            # (``q_bfs_coeffs``, ``q_con_coeffs``, ``r_max``) in the
            # flat-keys gather so a prescription with
            # ``freeform_type='q_bfs'`` and ``q_bfs_coeffs=[...]``
            # actually carries its coefficients into the Surface
            # dataclass.  A dispatcher that routes the freeform_type
            # correctly but drops the coefficient list makes Forbes Q a
            # no-op on flat-keys prescriptions (the unified-dict shape
            # works).
            ff = {k: v for k, v in ps.items()
                  if k in ('freeform_type', 'xy_coeffs',
                           'zernike_coeffs', 'cheb_coeffs',
                           'q_bfs_coeffs', 'q_con_coeffs',
                           'norm_radius', 'norm_x', 'norm_y',
                           'r_max')}

        # Aperture-stop flag.  Zemax parsers store the STOP keyword
        # on the per-surface dict ('is_stop': True); the prescription
        # dict may also carry a 'stop_index' (the index of the stop
        # in the surface list), which the wave-optics side already
        # honours.  Prefer per-surface flag if both are present.
        is_stop_flag = bool(ps.get('is_stop', False))
        if not is_stop_flag:
            stop_idx = prescription.get('stop_index')
            if stop_idx is not None and int(stop_idx) == i:
                is_stop_flag = True

        # 4.5: honour the per-surface `is_mirror` flag from the
        # prescription dict.  Loaders mark mirrors when the .zmx glass
        # column says ``MIRROR``; a folded design built by hand
        # carries the same flag.  Infer ``is_mirror`` when
        # ``glass_after`` is the marker string ``'MIRROR'``
        # (case-insensitive); in that case the marker is replaced by
        # ``glass_before`` because reflection does not change the
        # surrounding medium and ``'MIRROR'`` is not a real glass.
        glass_before = ps['glass_before']
        glass_after = ps['glass_after']
        is_mirror_flag = bool(ps.get('is_mirror', False))
        if (isinstance(glass_after, str)
                and glass_after.upper() == 'MIRROR'):
            is_mirror_flag = True
            glass_after = glass_before

        # N10a (2026-07-20): per-surface FIELD-FRAME decenter / tilt / freeform
        # sag_callable (the ``apply_real_lens`` displaced-pointwise / P3
        # convention -- sag(x-dx, y-dy) + small-angle tilt ramp + tilted
        # normal).  These carry the transverse ray walk-off (true induced coma)
        # into the ray-based models (``apply_real_lens_traced`` /
        # ``apply_real_lens_gbd``) via the shared ``_surface_sag_xy`` /
        # ``_surface_normal`` helpers.  Absent / (0, 0) -> byte-identical to the
        # pre-N10a Surface (the zero-decenter regression pin).  Distinct from
        # the rigid-body coordinate-break fields (``decenter_x_m`` /
        # ``tilt_x_deg``), which are threaded from ``prescription['coord_breaks']``.
        _field_dec = ps.get('decenter')
        _field_tilt = ps.get('tilt')
        _field_sag_cb = ps.get('sag_callable')
        if _field_sag_cb is not None and not callable(_field_sag_cb):
            raise ValueError(
                f"surfaces_from_prescription: surfaces[{i}].sag_callable must "
                f"be callable (xs, ys) -> sag [m], got "
                f"{type(_field_sag_cb).__name__}.")

        surface_list.append(Surface(
            radius=ps['radius'],
            conic=ps.get('conic', 0.0),
            aspheric_coeffs=ps.get('aspheric_coeffs'),
            semi_diameter=sd,
            glass_before=glass_before,
            glass_after=glass_after,
            is_mirror=is_mirror_flag,
            is_stop=is_stop_flag,
            thickness=thickness,
            label=ps.get('comment', f'S{i+1}'),
            surf_num=ps.get('surf_num', i + 1),
            # Biconic / anamorphic (optional, default None = rotationally
            # symmetric)
            radius_y=ps.get('radius_y'),
            conic_y=ps.get('conic_y'),
            aspheric_coeffs_y=ps.get('aspheric_coeffs_y'),
            freeform=ff,
            # Reflective-coating material for a mirror (complex-index metal ->
            # Fresnel r_s / r_p with diattenuation + retardance).
            coating=ps.get('coating'),
            # Field-frame decenter / tilt / freeform (N10a).
            field_decenter=_field_dec,
            field_tilt=_field_tilt,
            field_sag_callable=_field_sag_cb,
        ))

    if include_coord_breaks:
        cbs = prescription.get('coord_breaks') or []
        if cbs:
            surface_list = _insert_coord_break_surfaces(
                surface_list, cbs, prescription)

    return surface_list


def _coord_break_surface(cb: Dict[str, Any], medium: str) -> 'Surface':
    """Build an ``is_coordbrk`` Surface from a loader coord-break dict.

    ``medium`` is the glass the break sits inside (the preceding
    optical surface's ``glass_after``); the trace loop transfers the
    break's own ``thickness`` in that medium, so ``glass_before`` /
    ``glass_after`` must both carry it for correct OPL bookkeeping.
    """
    sn = int(cb.get('surf_num', -1) or -1)
    return Surface(
        radius=np.inf,
        semi_diameter=np.inf,
        glass_before=medium,
        glass_after=medium,
        is_coordbrk=True,
        decenter_x_m=float(cb.get('decenter_x_m', 0.0) or 0.0),
        decenter_y_m=float(cb.get('decenter_y_m', 0.0) or 0.0),
        tilt_x_deg=float(cb.get('tilt_x_deg', 0.0) or 0.0),
        tilt_y_deg=float(cb.get('tilt_y_deg', 0.0) or 0.0),
        tilt_z_deg=float(cb.get('tilt_z_deg', 0.0) or 0.0),
        coordbrk_order=int(cb.get('order', 0) or 0),
        thickness=float(cb.get('thickness_m', 0.0) or 0.0),
        label=f'CB{sn}',
        surf_num=sn,
    )


def _insert_coord_break_surfaces(
    surface_list: List['Surface'],
    cbs: List[Dict[str, Any]],
    prescription: Dict[str, Any],
) -> List['Surface']:
    """Interleave coord-break Surfaces into a lens-only surface list.

    Positioning uses the Zemax ``surf_num`` carried by
    ``prescription['elements']`` (the lens-only ``surfaces`` dicts from
    the .zmx loader do not carry one; the Surface's own ``surf_num``
    falls back to the list position).  A break sharing a ``surf_num``
    with a surface goes BEFORE it, matching
    :func:`world_surfaces_from_prescription`'s tie rule.

    Thickness convention (LOADER dicts): the ZX-1 fix folds each
    strictly-between coord break's own DISZ into the preceding optical
    surface's flat gap, so inserting the break with its own
    ``thickness`` must subtract that thickness back out of the
    preceding gap or the leg is double-counted.  The subtraction
    mirrors ZX-1's fold condition exactly (breaks strictly between two
    consecutive optical surfaces); leading / trailing breaks were never
    folded and keep the preceding gap untouched.
    """
    elements = prescription.get('elements') or []
    refr_elems = [e for e in elements
                  if e.get('element_type') == 'surface']

    sns: List[int] = []
    for i, s in enumerate(surface_list):
        sn = None
        if i < len(refr_elems):
            sn = refr_elems[i].get('surf_num')
        if sn is None:
            sn = s.surf_num
        sns.append(int(sn))

    cbs_sorted = sorted(cbs, key=lambda cb: int(cb.get('surf_num', 0) or 0))
    out: List['Surface'] = []
    ci = 0
    for i, s in enumerate(surface_list):
        while ci < len(cbs_sorted):
            cb = cbs_sorted[ci]
            cb_sn = int(cb.get('surf_num', 0) or 0)
            if cb_sn > sns[i]:
                break
            if i > 0 and sns[i - 1] < cb_sn < sns[i]:
                # Reverse the ZX-1 fold: this break's DISZ already
                # lives inside the preceding surface's gap.
                surface_list[i - 1].thickness = (
                    float(surface_list[i - 1].thickness)
                    - float(cb.get('thickness_m', 0.0) or 0.0))
            out.append(_coord_break_surface(cb, s.glass_before))
            ci += 1
        out.append(s)
    tail_medium = surface_list[-1].glass_after if surface_list else 'air'
    while ci < len(cbs_sorted):
        out.append(_coord_break_surface(cbs_sorted[ci], tail_medium))
        ci += 1
    return out


def find_stop(surfaces: List['Surface']) -> int:
    """Return the index of the aperture stop in ``surfaces``.

    Dispatch order:

    1. First surface with ``is_stop=True``.  If multiple surfaces
       are flagged, a ``RuntimeWarning`` is emitted and the earliest
       match is returned -- callers should explicitly set one stop
       per system to avoid ambiguity.
    2. First surface with a finite, user-declared ``semi_diameter``
       (legacy fallback, matches pre-3.1.8 implicit behaviour).
    3. Surface 0, with a ``UserWarning`` when the system has more
       than one surface (the stop guess is almost certainly wrong
       in that case, but we preserve behaviour rather than raise).

    Parameters
    ----------
    surfaces : list of Surface

    Returns
    -------
    stop_index : int

    Notes
    -----
    No trace work is performed here.  The function is O(N_surfaces)
    and safe to call inside hot loops, though ``compute_pupils`` and
    ``seidel_coefficients`` only need it once per system.
    """
    if not surfaces:
        raise ValueError("find_stop: empty surface list")
    flagged = [i for i, s in enumerate(surfaces) if s.is_stop]
    if len(flagged) > 1:
        import warnings
        warnings.warn(
            f"find_stop: multiple surfaces marked is_stop=True "
            f"(indices {flagged}); returning the first match "
            f"{flagged[0]}. Clear the extras to disambiguate.",
            RuntimeWarning, stacklevel=2)
    if flagged:
        return flagged[0]
    # Legacy fallback: first finite semi-diameter
    for i, s in enumerate(surfaces):
        if np.isfinite(s.semi_diameter):
            return i
    if len(surfaces) > 1:
        import warnings
        warnings.warn(
            "find_stop: no surface flagged is_stop=True and none have "
            "a finite semi_diameter; defaulting to surface 0.  "
            "Set is_stop=True on the intended aperture-stop surface "
            "for correct chief-ray behaviour.",
            UserWarning, stacklevel=2)
    return 0


# ============================================================================
# Ray generation helpers
# ============================================================================

def _make_bundle(x, y, L, M, wavelength, *, opd_seed='plane'):
    """Create a RayBundle from position and direction arrays.

    Parameters
    ----------
    x, y : array-like
        Launch positions on the ``z = 0`` plane [m].
    L, M : array-like
        Transverse direction cosines; ``N`` follows from
        ``L**2 + M**2 + N**2 == 1``.
    wavelength : float
        Vacuum wavelength [m].
    opd_seed : {'plane', 'eikonal'}, default 'plane'
        What ``opd`` starts at.

        * ``'plane'`` (default, the historical behaviour) -- ``0`` for
          every ray, i.e. OPL is measured from the ``z = 0`` PLANE.
        * ``'eikonal'`` -- ``L*x + M*y``, the **entrance eikonal**: the
          optical path each ray has already travelled since crossing the
          incident WAVEFRONT through the origin (the plane ``d . r = 0``
          normal to the common direction ``d = (L, M, N)``).

    Notes
    -----
    R2 (AUDIT_ADVERSARIAL_EXHAUSTIVE_2026_09_11).  For a TILTED bundle
    the ``z = 0`` plane is not a wavefront, so with ``opd_seed='plane'``
    every OPL difference across the bundle carries a spurious
    ``-(L*x + M*y)`` tilt.  Measured through ``opd_fan_data`` on an f/4
    plano-convex singlet (25 mm pupil, 587.6 nm): the fitted linear term
    of the fan was ``-185.64`` waves at 0.5 deg against
    ``y_max*sin(theta)/lambda = +185.64`` (ratio ``-1.0000``), and
    ``-1879.86`` waves at 5 deg against 37.6 waves of real (quartic)
    aberration -- a 50:1 contamination of the off-axis fan.

    The default stays ``'plane'`` because ``_make_bundle`` is the shared
    launcher for ~20 consumers, several of which add their own entrance
    eikonal downstream (``elements/_lens_traced.py``'s v5.25.1 H6
    ``_carrier_W_fn`` term is exactly this quantity for a general
    carrier) and would double-count it.  :func:`opd_fan_data` /
    :func:`opd_fan_data_world` -- where the audit measured the defect --
    opt in.  The two seeds are bit-identical whenever ``L == M == 0``,
    i.e. for every on-axis bundle in the library.

    A caller that OVERWRITES ``bundle.z`` after construction (to launch
    from a finite object plane, as ``analysis/image_plane_wfe.py`` and
    ``propagators/asymptotic_canonical_fit.py`` do) moves the launch
    plane, and the full eikonal there is ``L*x + M*y + N*z0``; the
    ``N*z0`` term is NOT constant across a bundle with spread direction
    cosines.  ``'eikonal'`` seeds the ``z = 0`` form only, so such a
    caller must add ``N*z0`` itself.
    """
    if opd_seed not in ('plane', 'eikonal'):
        raise ValueError(
            f"_make_bundle: opd_seed must be one of {{'plane', 'eikonal'}}; "
            f"got {opd_seed!r}.")
    x = np.atleast_1d(np.asarray(x, dtype=np.float64))
    y = np.atleast_1d(np.asarray(y, dtype=np.float64))
    L = np.atleast_1d(np.asarray(L, dtype=np.float64))
    M = np.atleast_1d(np.asarray(M, dtype=np.float64))

    n = max(len(x), len(y), len(L), len(M))
    x = np.broadcast_to(x, n).copy()
    y = np.broadcast_to(y, n).copy()
    L = np.broadcast_to(L, n).copy()
    M = np.broadcast_to(M, n).copy()
    N = np.sqrt(np.maximum(1.0 - L ** 2 - M ** 2, 0.0))

    opd = (L * x + M * y) if opd_seed == 'eikonal' else np.zeros(n)

    return RayBundle(
        x=x, y=y, z=np.zeros(n),
        L=L, M=M, N=N,
        wavelength=wavelength,
        alive=np.ones(n, dtype=bool),
        opd=opd,
    )


def seed_entrance_eikonal(rays: 'RayBundle') -> 'RayBundle':
    """Add the entrance eikonal ``L*x + M*y + N*z`` to ``rays.opd``.

    The functional form of ``_make_bundle(..., opd_seed='eikonal')``, for
    callers that build (or reposition) a bundle themselves.  After this
    call the bundle's OPL is measured from the incident WAVEFRONT through
    the origin rather than from the ``z = 0`` plane, which is the only
    convention under which OPL DIFFERENCES across a tilted bundle are a
    wavefront error (R2, AUDIT_ADVERSARIAL_EXHAUSTIVE_2026_09_11).

    Unlike the ``_make_bundle`` seed this includes the ``N*z`` term, so it
    is correct for a bundle launched off the ``z = 0`` plane (e.g. one
    whose ``z`` was set to ``-object_distance``).

    Modifies and returns ``rays`` in place, like the other
    underscore-free bundle helpers in this module.  Idempotence is NOT
    claimed -- calling it twice adds the term twice.
    """
    rays.opd = rays.opd + (rays.L * rays.x + rays.M * rays.y
                           + rays.N * rays.z)
    return rays


def make_ray(
    x: float = 0.0,
    y: float = 0.0,
    L: float = 0.0,
    M: float = 0.0,
    *,
    wavelength: float,
) -> 'RayBundle':
    """Create a single ray.

    Parameters
    ----------
    x, y : float
        Ray position at z = 0 [m].
    L, M : float
        Direction cosines in x and y.
    wavelength : float
        Vacuum wavelength [m].

    Returns
    -------
    RayBundle with one ray.
    """
    return _make_bundle([x], [y], [L], [M], wavelength)


def make_fan(
    axis: str = 'y',
    semi_aperture: float = 12.7e-3,
    n_rays: int = 21,
    field_angle: float = 0.0,
    wavelength: float = 550e-9,
) -> 'RayBundle':
    """Create a 1-D fan of rays across the pupil.

    Parameters
    ----------
    axis : str
        ``'x'`` or ``'y'`` — fan direction.
    semi_aperture : float
        Pupil semi-diameter [m].
    n_rays : int
        Number of rays (odd recommended to include the chief ray).
    field_angle : float
        Off-axis field angle [radians].  Applied as a direction cosine
        tilt ALONG THE FAN AXIS: ``axis='y'`` tilts in ``M``,
        ``axis='x'`` tilts in ``L``.  Each ``make_fan`` call therefore
        builds the MERIDIONAL (tangential) fan of the plane that
        contains ``axis`` -- ``make_fan('x', fa)`` is the y-fan rotated
        90 deg about z, not the sagittal fan of a +y field.
    wavelength : float
        Vacuum wavelength [m].

    Returns
    -------
    RayBundle

    Notes
    -----
    R-15 (AUDIT_ADVERSARIAL_CODEBASE_2026_07_25): this per-axis field
    convention DIFFERS from :func:`make_ring` / :func:`make_grid`, which
    always tilt in ``M`` regardless of the sampling pattern.  The
    difference is deliberate and load-bearing, NOT a bug:

    * ``ray_fan_data`` / ``ray_fan_data_world`` / ``opd_fan_data`` /
      ``opd_fan_data_world`` (``raytrace/ray_fan.py``) reference each
      fan against a chief ray of the SAME orientation (``chief_y``
      tilted in ``M``, ``chief_x`` tilted in ``L``) precisely so that
      ``ey(0) == ex(0) == 0`` -- the RT-5 invariant.  Putting the field
      angle in ``M`` for the x-fan would break it at all four sites.
    * Callers that want a true sagittal fan at a +y field must build
      the bundle directly, as ``analysis.field.field_aberration_sweep``
      does (see its 4.10 comment, which documents exactly this trap:
      using ``make_fan('x', fa)`` for "sag" and ``make_fan('y', fa)``
      for "tan" compares two TANGENTIAL fans at two DIFFERENT fields) --
      spread in ``x`` with the chief tilted in ``M``.  Do NOT reach for
      ``make_fan('x', field_angle)`` for that.

    Pinned by ``tests/unit/test_niche_audit_w3_raytrace_sources.py`` so
    the convention cannot silently flip.
    """
    t = np.linspace(-1, 1, n_rays)
    if axis == 'y':
        x = np.zeros(n_rays)
        y = t * semi_aperture
        L = np.zeros(n_rays)
        M = np.full(n_rays, np.sin(field_angle))
    else:
        x = t * semi_aperture
        y = np.zeros(n_rays)
        L = np.full(n_rays, np.sin(field_angle))
        M = np.zeros(n_rays)

    return _make_bundle(x, y, L, M, wavelength)


def make_ring(
    semi_aperture: float = 12.7e-3,
    n_rays: int = 36,
    field_angle: float = 0.0,
    wavelength: float = 550e-9,
    fraction: float = 1.0,
) -> 'RayBundle':
    """Create a ring of rays at a given fractional pupil radius.

    Parameters
    ----------
    semi_aperture : float
        Pupil semi-diameter [m].
    n_rays : int
        Number of rays around the ring.
    field_angle : float
        Off-axis angle [radians] applied as M direction cosine.
    wavelength : float
        Vacuum wavelength [m].
    fraction : float
        Fractional pupil radius (0 to 1).

    Returns
    -------
    RayBundle
    """
    theta = np.linspace(0, 2 * np.pi, n_rays, endpoint=False)
    r = semi_aperture * fraction
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    L = np.zeros(n_rays)
    M = np.full(n_rays, np.sin(field_angle))
    return _make_bundle(x, y, L, M, wavelength)


def make_grid(
    semi_aperture: float = 12.7e-3,
    n_across: int = 11,
    field_angle: float = 0.0,
    wavelength: float = 550e-9,
    pattern: str = 'square',
) -> 'RayBundle':
    """Create a 2-D grid of rays across the pupil.

    Parameters
    ----------
    semi_aperture : float
        Pupil semi-diameter [m].
    n_across : int
        Number of rays along each axis.
    field_angle : float
        Off-axis angle [radians] applied as M direction cosine.
    wavelength : float
        Vacuum wavelength [m].
    pattern : str
        ``'square'`` — full rectangular grid.
        ``'circular'`` — only rays inside the pupil circle.

    Returns
    -------
    RayBundle
    """
    t = np.linspace(-1, 1, n_across)
    tx, ty = np.meshgrid(t, t)
    tx = tx.ravel()
    ty = ty.ravel()

    if pattern == 'circular':
        r_sq = tx ** 2 + ty ** 2
        mask = r_sq <= 1.0
        tx = tx[mask]
        ty = ty[mask]

    x = tx * semi_aperture
    y = ty * semi_aperture
    L = np.zeros_like(x)
    M = np.full_like(y, np.sin(field_angle))
    return _make_bundle(x, y, L, M, wavelength)


def make_rings(
    semi_aperture: float = 12.7e-3,
    num_rings: int = 6,
    rays_per_ring: int = 36,
    field_angle: float = 0.0,
    wavelength: float = 550e-9,
    include_chief: bool = True,
    *,
    pattern: str = 'rings',
) -> 'RayBundle':
    """Create a pupil ray bundle (good for spot diagrams).

    Parameters
    ----------
    semi_aperture : float
        Pupil semi-diameter [m].
    num_rings : int
        Number of concentric rings (``pattern='rings'``), or one factor
        of the ray count (``pattern='vogel'``).
    rays_per_ring : int
        Rays per ring (each ring has this many), or the other factor of
        the Vogel ray count.
    field_angle : float
        Off-axis angle [radians].
    wavelength : float
        Vacuum wavelength [m].
    include_chief : bool
        If True, add the on-axis chief ray at the centre.
    pattern : ``'rings'`` (default) | ``'vogel'``
        Pupil sampling geometry.  Both produce
        ``num_rings * rays_per_ring`` pupil rays (plus the chief).

        * ``'rings'`` -- concentric equal-radius, equal-count rings.  The
          library default, unchanged.
        * ``'vogel'`` -- the Vogel / sunflower disk ``r_i = R sqrt(i/N)``,
          ``theta_i = i * pi * (3 - sqrt(5))`` (the golden angle), which
          is AREA-UNIFORM.

    Returns
    -------
    RayBundle

    Notes
    -----
    ``'rings'`` is equally spaced in radius (``r = semi_aperture * ring /
    num_rings``) with the SAME ``rays_per_ring`` on every ring, so the
    pupil AREAL sampling density falls off as ``~1/r`` -- rays are packed
    more densely near the axis than at the rim.  Consequences:

    * The best-focus LOCATION found by scanning ``spot_rms`` vs. focus is
      robust to this weighting (the minimum is insensitive to a monotone
      radial reweight).
    * An UNWEIGHTED ``spot_rms`` over these rays is center-biased SMALL --
      it is not an area-representative RMS.  For an area-true wavefront /
      spot statistic weight each ray by its annulus area (``propto r``) or
      pass ``pattern='vogel'``.

    Measured at the defaults (``num_rings=6``, ``rays_per_ring=36``,
    ``include_chief=True``, 217 rays):

    | quantity | ``'rings'`` | ``'vogel'`` | area-uniform limit |
    |---|---|---|---|
    | mean ``r/R``     | 0.580645 | 0.665834 | 2/3      |
    | mean ``r^2/R^2`` | 0.419355 | 0.500000 | 1/2      |

    The ``r^2`` row is EXACT for ``'vogel'`` with the chief included:
    ``r_i^2/R^2 = i/N`` for ``i = 1..N`` plus the chief's 0 averages to
    ``((N+1)/2)/(N+1) = 1/2`` for every ``N``.

    The default stays ``'rings'``: every spot number the library has ever
    published carries that weighting, and moving it silently would move
    them all -- measured at the same counts, ``spot_rms`` reads +2.14 %
    on an f/4 plano-convex N-BK7 singlet (108.2226 -> 110.5391 um) and
    +10.37 % on a biconvex R = +-60 mm (106.1941 -> 117.2050 um).
    ``'vogel'`` is the opt-in for an area-true statistic.
    """
    if pattern not in ('rings', 'vogel'):
        raise ValueError(
            f"make_rings: pattern must be 'rings' or 'vogel'; got "
            f"{pattern!r}.  'rings' is the equal-radius / equal-count "
            f"concentric default; 'vogel' is the area-uniform "
            f"sunflower disk.")
    all_x = []
    all_y = []

    if include_chief:
        all_x.append(0.0)
        all_y.append(0.0)

    if pattern == 'vogel':
        # Vogel (1979) / Fibonacci sunflower: equal AREA per ray.
        # ``sqrt(i/N)`` maps a uniform index to a uniform-area radius and
        # the golden angle ``pi (3 - sqrt(5))`` (== 2 pi / phi**2)
        # maximises the angular irrationality, so no ray count produces
        # radial spokes.  ``i`` runs 1..N so the outermost ray sits
        # exactly on the rim, as the outer ring of ``'rings'`` does.
        n_pupil = int(num_rings) * int(rays_per_ring)
        i = np.arange(1, n_pupil + 1, dtype=np.float64)
        r = semi_aperture * np.sqrt(i / n_pupil)
        theta = i * (np.pi * (3.0 - np.sqrt(5.0)))
        all_x.append(r * np.cos(theta))
        all_y.append(r * np.sin(theta))
    else:
        for ring in range(1, num_rings + 1):
            frac = ring / num_rings
            theta = np.linspace(0, 2 * np.pi, rays_per_ring, endpoint=False)
            r = semi_aperture * frac
            all_x.append(r * np.cos(theta))
            all_y.append(r * np.sin(theta))

    x = np.concatenate([np.atleast_1d(xi) for xi in all_x])
    y = np.concatenate([np.atleast_1d(yi) for yi in all_y])
    L = np.zeros_like(x)
    M = np.full_like(y, np.sin(field_angle))
    return _make_bundle(x, y, L, M, wavelength)


# ============================================================================
# Diffraction-order direction shift (gratings / DOEs in the traced path)
# ============================================================================

def apply_doe_phase_traced(
    rays: 'RayBundle',
    order_x: Union[float, int, Sequence[float], np.ndarray],
    order_y: Union[float, int, Sequence[float], np.ndarray] = 0,
    *,
    period_x: float,
    period_y: Optional[float] = None,
    wavelength: Optional[float] = None,
    n_medium: float = 1.0,
) -> 'RayBundle':
    """Apply a grating diffraction-order direction shift to a ray bundle.

    Each ray's transverse direction cosines are shifted by the grating
    equation::

        L_new = L + order_x * lambda / (n_medium * period_x)
        M_new = M + order_y * lambda / (n_medium * period_y)

    The longitudinal cosine is recomputed from
    ``L_new**2 + M_new**2 + N_new**2 == 1``.  Orders for which
    ``L_new**2 + M_new**2 > 1`` are evanescent (do not propagate); those
    rays are flagged ``alive=False`` with ``error_code = RAY_EVANESCENT``.

    Ray positions ``(x, y, z)`` and the OPL accumulator are *not*
    modified -- the grating is treated as a thin diffractive surface
    that only redirects each ray.  If you need to add the constant
    grating-order phase shift to ``opd``, do so manually after the call.

    The function supports two calling conventions:

    1. **Single order** -- pass scalar ``order_x`` and ``order_y``.
       The returned bundle has the same length as ``rays``.

    2. **Order array** -- pass 1-D arrays of equal length for
       ``order_x`` and ``order_y``.  The returned bundle is replicated
       ``len(order_x)`` times in *order-major* layout::

           out[order=k, ray=i] = out[k * n_rays + i]

       i.e. all rays for order 0, then all rays for order 1, ...

    Typical use: split a ray bundle at a Dammann-grating plane into a
    set of diffraction orders, then continue tracing each order through
    the post-grating optics with a single :func:`trace` call on the
    flattened bundle.

    Parameters
    ----------
    rays : RayBundle
        Input bundle.  Not modified in place.
    order_x : float, int, or 1-D array-like
        Diffraction order along the grating's x-axis.  Half-integer
        orders are allowed (e.g. for even-N Dammann splitters).
    order_y : float, int, or 1-D array-like, default 0
        Diffraction order along the grating's y-axis.  When passing
        arrays, ``order_x`` and ``order_y`` must broadcast to the same
        1-D length.
    period_x : float
        Grating period along x [m].  Required keyword.
    period_y : float, optional
        Grating period along y [m].  Defaults to ``period_x`` (square
        crossed grating).  Use ``np.inf`` to disable diffraction along
        one axis (1-D grating).
    wavelength : float, optional
        Vacuum wavelength [m].  Defaults to ``rays.wavelength``.
    n_medium : float, default 1.0
        Refractive index of the medium the DIFFRACTED rays travel in
        (i.e. the medium on the output side of the grating).  R5
        (AUDIT_ADVERSARIAL_EXHAUSTIVE_2026_09_11): the grating equation
        conserves the tangential wavevector,
        ``n2 L' = n1 L + m lambda_vac / Lambda``, so the direction-cosine
        kick is ``m lambda_vac / (n2 Lambda)``.  The default 1.0
        kick is ``m lambda_vac / (n2 Lambda)``.  The default 1.0 is
        correct for a grating in air; pass the glass index for a grating
        on the glass side of an interface, where omitting it makes the
        kick high by exactly ``n2`` (measured 0.26200000 vs 0.17425045
        into N-BK7 at Lambda = 5 um, lambda = 1.31 um, m = 1 -- a 50 %
        direction error; docs/history/lumenairy.raytrace.trace.md).  The
        in-trace kicks (``trace`` / ``trace_world``'s
        ``surface_diffraction``) resolve this index automatically from
        the surface's ``glass_after``.

    Returns
    -------
    RayBundle
        New bundle (positions copied, directions shifted).  Length equals
        ``len(rays)`` for scalar orders or ``n_orders * len(rays)`` for
        order arrays.

    Notes
    -----
    The grating equation here is written in DIRECTION COSINES:
    ``n2 L_new = n1 L_in + m * lambda_vac / Lambda``.  For in-plane
    diffraction this form is EXACT.  It does NOT neglect "the cosine
    factor that distinguishes ``sin`` from the direction cosine" -- the
    only approximation the function makes is the ``1 / n2``, exposed as
    the grating is treated as a phase discontinuity at a single plane
    (no thickness, no Bragg selectivity, no order-dependent efficiency).

    See Also
    --------
    trace : Geometric ray tracer (call after this function with the
        post-grating surfaces).
    lumenairy.doe.makedammann2d : 2-D Dammann period derivation.
    """
    if wavelength is None:
        wavelength = rays.wavelength
    if period_y is None:
        period_y = period_x
    n_medium = float(n_medium)
    if not np.isfinite(n_medium) or n_medium <= 0.0:
        raise ValueError(
            f"apply_doe_phase_traced: n_medium must be a positive, finite "
            f"refractive index (the medium the diffracted rays travel in); "
            f"got {n_medium!r}.")

    # Normalize order args; track whether the caller passed scalars
    # (single-order convention) or arrays (multi-order replication).
    mx = np.asarray(order_x, dtype=np.float64)
    my = np.asarray(order_y, dtype=np.float64)
    scalar_input = (mx.ndim == 0 and my.ndim == 0)
    mx = np.atleast_1d(mx)
    my = np.atleast_1d(my)
    if mx.ndim != 1 or my.ndim != 1:
        raise ValueError(
            f"order_x and order_y must be scalar or 1-D, got shapes "
            f"{mx.shape} and {my.shape}")
    try:
        mx, my = np.broadcast_arrays(mx, my)
    except ValueError as e:
        raise ValueError(
            f"order_x (length {len(mx)}) and order_y (length {len(my)}) "
            f"must broadcast to the same 1-D length") from e
    n_orders = mx.size
    n_rays = len(rays.x)

    # Per-order direction increments.  R5: the tangential-wavevector
    # form carries ``1 / n_medium`` (see the ``n_medium`` parameter doc).
    dL = (mx * wavelength / (n_medium * period_x)).reshape(n_orders, 1)
    dM = (my * wavelength / (n_medium * period_y)).reshape(n_orders, 1)

    # Broadcast to (n_orders, n_rays); reshape input direction cosines.
    L_new = rays.L.reshape(1, n_rays) + dL
    M_new = rays.M.reshape(1, n_rays) + dM

    sum_sq = L_new ** 2 + M_new ** 2
    propagating = sum_sq <= 1.0
    N_new = np.zeros_like(L_new)
    np.sqrt(np.maximum(1.0 - sum_sq, 0.0), out=N_new, where=propagating)

    # Preserve the sign of the
    # longitudinal direction cosine.  The diffraction kick only shifts
    # the transverse (L, M) components; the propagation direction along
    # z is unchanged.  Returning a positive ``N_new`` unconditionally
    # would diverge from the inline DOE kick in :func:`trace`, which
    # preserves the sign (see ``r.N = np.where(r.N < 0, -_N_new,
    # _N_new)``).  Match the inline
    N_sign = np.where(rays.N.reshape(1, n_rays) < 0, -1.0, 1.0)
    N_new = N_new * N_sign

    # Per-order alive / error_code grids.
    alive_in = np.asarray(rays.alive, dtype=bool).reshape(1, n_rays)
    alive_new = alive_in & propagating

    if rays.error_code is not None:
        ec_in = np.asarray(rays.error_code).reshape(1, n_rays)
        ec_new = np.broadcast_to(ec_in, (n_orders, n_rays)).copy()
    else:
        ec_new = np.zeros((n_orders, n_rays), dtype=np.uint8)
        ec_new[~alive_in.repeat(n_orders, axis=0)] = RAY_TIR
    # First-failure-wins: only stamp RAY_EVANESCENT on rays that were
    # alive coming in but became non-propagating from the order shift.
    newly_dead = (~propagating) & alive_in
    ec_new[newly_dead] = RAY_EVANESCENT

    if scalar_input:
        # Single-order convention: same shape as input.
        return RayBundle(
            x=rays.x.copy(), y=rays.y.copy(), z=rays.z.copy(),
            L=L_new[0], M=M_new[0], N=N_new[0],
            wavelength=wavelength,
            alive=alive_new[0],
            opd=rays.opd.copy(),
            error_code=ec_new[0],
        )

    # Order-major flatten: all rays for order 0, then order 1, ...
    return RayBundle(
        x=np.tile(rays.x, n_orders),
        y=np.tile(rays.y, n_orders),
        z=np.tile(rays.z, n_orders),
        L=L_new.reshape(-1),
        M=M_new.reshape(-1),
        N=N_new.reshape(-1),
        wavelength=wavelength,
        alive=alive_new.reshape(-1),
        opd=np.tile(rays.opd, n_orders),
        error_code=ec_new.reshape(-1),
    )


# ============================================================================
# High-level trace functions
# ============================================================================

#: The two keywords :func:`trace` / :func:`world_trace.trace_world` carry as
#: the way back to the pre-WP-C2 arithmetic.  Every exported entry point that
#: traces INTERNALLY repeats them verbatim -- same names, same accepted
#: values -- so a caller needs one keyword per flip and never has to drop to
#: :func:`trace` to get the arithmetic it used to get.
_WAY_BACK_KEYWORDS = ('renormalize', 'sphere_normal')

_LIBRARY_TRACE_DEFAULTS: Dict[str, Any] = {}


def _library_trace_default(keyword: str) -> Any:
    """Whatever :func:`trace` currently defaults ``keyword`` to.

    A DIRECT caller of :func:`intersection._refract` / ``_reflect`` -- one
    that owns its own surface loop and so never reaches :func:`trace` --
    asks this instead of writing ``'analytic'`` down, so that the day the
    library's default moves again the caller moves with it rather than
    silently pinning the route this release happens to ship.  That is the
    difference between "the ghost path agrees with ``trace``" and "the
    ghost path agrees with the route ``trace`` happened to ship with".

    The private defaults of ``_refract`` / ``_reflect`` do NOT move: they
    stay ``sphere_normal='generic'`` / ``renormalize=True``, which is what
    keeps every OTHER direct caller (the finite-difference differential
    path) unchanged by construction.  A caller that wants the public
    arithmetic opts in through this helper, one call site at a time.

    Read from ``inspect.signature`` and cached per keyword, so it costs one
    dict lookup inside a per-surface loop.
    """
    try:
        return _LIBRARY_TRACE_DEFAULTS[keyword]
    except KeyError:
        pass
    import inspect
    value = inspect.signature(trace).parameters[keyword].default
    _LIBRARY_TRACE_DEFAULTS[keyword] = value
    return value


def _way_back_kwargs(renormalize=None, sphere_normal=None):
    """Build the ``**kwargs`` an internally-tracing entry point forwards.

    ``None`` -- the default of every one of those keywords -- means "do not
    name it at all", so the forwarded call takes whatever :func:`trace`'s
    OWN default is at the time it runs.  That is deliberate and it is the
    whole point of the sentinel: an entry point that defaulted its keyword
    to today's ``'exit'`` / ``'analytic'`` would freeze today's default into
    every call site the day the library's default moves again, which is
    exactly the failure WP-C2 was written to avoid.  A call that omits both
    keywords is therefore byte-identical to one that passes ``None`` for
    both (asserted, not assumed: see
    ``tests/unit/test_c2_analytic_normal_default.py``).

    Parameters
    ----------
    renormalize : ``None`` (the library default) | ``'exit'`` | ``'surface'``
    sphere_normal : ``None`` (the library default) | ``'analytic'`` | ``'generic'``

    Returns
    -------
    kwargs : dict
        Zero, one or two entries, ready to splat into a ``trace`` /
        ``trace_world`` call.  The VALUES are not validated here -- the
        tracer raises on an unknown spelling, and validating twice would
        mean two places to keep in step.
    """
    kwargs = {}
    if renormalize is not None:
        kwargs['renormalize'] = renormalize
    if sphere_normal is not None:
        kwargs['sphere_normal'] = sphere_normal
    return kwargs


def trace_prescription(
    prescription: Dict[str, Any],
    wavelength: float,
    semi_aperture: Optional[float] = None,
    field_angle: float = 0.0,
    num_rings: int = 6,
    rays_per_ring: int = 36,
    ray_pattern: str = 'rings',
    n_across: int = 11,
    image_distance: Optional[float] = None,
    *,
    renormalize: Optional[str] = None,
    sphere_normal: Optional[str] = None,
) -> 'TraceResult':
    """Trace rays through a lens prescription.

    Convenience wrapper that converts a prescription dict to surfaces,
    generates rays, traces, and optionally propagates to a custom image
    distance.

    Parameters
    ----------
    prescription : dict
        Lens prescription (from :func:`prescriptions.make_singlet` etc.).
    wavelength : float
        Vacuum wavelength [m].
    semi_aperture : float or None
        Pupil semi-diameter [m].  If None, uses
        ``prescription['aperture_diameter'] / 2``.
    field_angle : float
        Off-axis field angle [radians].
    num_rings, rays_per_ring : int
        Parameters for the ``'rings'`` / ``'vogel'`` patterns.
    ray_pattern : str
        ``'rings'`` (default), ``'vogel'``, ``'grid'``, or ``'fan_xy'``.
        ``'vogel'`` is the area-uniform sunflower pupil sampling of
        :func:`make_rings`; ``'rings'`` is the equal-radius / equal-count
        concentric default.
    n_across : int
        Grid size for the ``'grid'`` pattern.
    image_distance : float or None
        If given, add a final flat surface at this distance after the
        last prescription surface.  Useful for evaluating the spot at a
        specific image plane.
    renormalize : ``None`` (default) | ``'exit'`` | ``'surface'``
        Forwarded verbatim to the internal :func:`trace` call -- WP-C2's
        way back, one keyword per flipped default.  ``None`` means
        "whatever the library's default is", so an unkeyworded call is
        unchanged and no call site pins today's default.
    sphere_normal : ``None`` (default) | ``'analytic'`` | ``'generic'``
        Forwarded verbatim to the same call.  Pass
        ``renormalize='surface'`` and ``sphere_normal='generic'`` together
        for the arithmetic this entry point produced before WP-C2 moved
        the two tracer defaults -- byte-identical, pinned archive to
        archive.

    Returns
    -------
    TraceResult
    """
    surfaces = surfaces_from_prescription(prescription)

    if semi_aperture is None:
        ap = prescription.get('aperture_diameter')
        semi_aperture = ap / 2.0 if ap else 12.7e-3

    # Generate rays
    if ray_pattern in ('rings', 'vogel'):
        rays = make_rings(semi_aperture, num_rings, rays_per_ring,
                          field_angle, wavelength, pattern=ray_pattern)
    elif ray_pattern == 'grid':
        rays = make_grid(semi_aperture, n_across, field_angle,
                         wavelength, pattern='circular')
    elif ray_pattern == 'fan_xy':
        fan_y = make_fan('y', semi_aperture, 2 * rays_per_ring + 1,
                         field_angle, wavelength)
        fan_x = make_fan('x', semi_aperture, 2 * rays_per_ring + 1,
                         field_angle, wavelength)
        # Merge (skip duplicate chief ray)
        rays = _make_bundle(
            np.concatenate([fan_y.x, fan_x.x[fan_x.x != 0]]),
            np.concatenate([fan_y.y, fan_x.y[fan_x.x != 0]]),
            np.concatenate([fan_y.L, fan_x.L[fan_x.x != 0]]),
            np.concatenate([fan_y.M, fan_x.M[fan_x.x != 0]]),
            wavelength,
        )
    else:
        raise ValueError(f"Unknown ray_pattern: {ray_pattern!r}")

    # If image_distance is specified, set the last surface thickness and
    # append a flat image-plane surface so the trace engine transfers
    # the rays to the image plane before the final intersection.
    if image_distance is not None and surfaces:
        # Determine the medium after the last optical surface
        last_glass = surfaces[-1].glass_after
        # Clone the last surface with the new
        # thickness instead of mutating it in place.  The Surface
        # dataclass is not frozen and surfaces_from_prescription
        # builds the list from a possibly-shared prescription -- an
        # in-place mutation here was a tripwire for shared-state bugs
        # in callers that reuse the prescription across multiple
        # trace_prescription invocations with different image_distance
        # arguments.  Matches the lens_abcd ``_surface_copy_with``
        # pattern at raytrace/core.py:2510.
        surfaces[-1] = _surface_copy_with(
            surfaces[-1], thickness=image_distance)
        surfaces.append(Surface(
            radius=np.inf, conic=0.0,
            semi_diameter=np.inf,
            glass_before=last_glass, glass_after=last_glass,
            is_mirror=False, thickness=0.0,
            label='Image',
        ))

    return trace(rays, surfaces, wavelength,
                 **_way_back_kwargs(renormalize, sphere_normal))


# ============================================================================
# Compatibility bridge: system.py element-list format → Surface list
# ============================================================================

def surfaces_from_elements(
    elements: List[Dict[str, Any]],
    wavelength: float,
) -> List['Surface']:
    """Convert a ``propagate_through_system`` element list to Surfaces.

    This allows the same element-list used for wave-optics simulation
    to be ray-traced geometrically, enabling quick cross-validation::

        # Wave-optics
        E_out, _ = propagate_through_system(E_in, elements, wv, dx)

        # Geometric ray trace — same element list
        result = raytrace_system(elements, wv, semi_aperture=5e-3)
        spot_diagram(result)

    Supported element types:

    - ``'propagate'`` — free-space gap (converted to thickness on the
      preceding surface).
    - ``'lens'`` — thin lens (one surface with power = 1/f).
    - ``'real_lens'`` — multi-surface prescription (expanded in-line).
    - ``'mirror'`` — flat or curved reflector.
    - ``'aperture'`` — sets the semi-diameter of the preceding surface.

    Parameters
    ----------
    elements : list of dict
        Element list in the same format as :func:`system.propagate_through_system`.
    wavelength : float
        Vacuum wavelength [m] (needed to resolve glass indices for
        real-lens prescriptions).

    Returns
    -------
    surfaces : list of Surface
        Sequential surface list for :func:`trace`.
    """
    surfaces = []
    pending_thickness = 0.0  # accumulated free-space before next surface

    for elem in elements:
        etype = elem['type']

        if etype in ('propagate', 'propagate_tilted'):
            pending_thickness += elem['z']

        elif etype == 'lens':
            f = elem['f']
            # A thin lens is a flat surface with power phi = 1/f.
            # We model it as two flat air→air surfaces separated by zero
            # thickness, with the refraction equivalent encoded as a
            # curved surface with R = 2*f (mirror equivalent of a thin lens).
            # Simpler: single surface with radius = -f (for convergent).
            # Actually the cleanest approach: use the ABCD-equivalent
            # pair: a flat surface that applies the thin-lens deflection.
            # For ray tracing, a thin lens with focal length f is equivalent
            # to a curved mirror surface with R = 2f, but since we want
            # refraction not reflection, we use a single surface with
            # R such that phi = (n2-n1)/R = 1/f.  With n1=n2=1 (air),
            # this doesn't work.  Instead, we encode thin lenses as two
            # surfaces of a fictitious glass element:
            # Surface 1: R = f*(n-1)/1 = 2*f, glass air→glass (n=2)
            # This is too hacky.  Better: just store the focal length
            # and handle thin lenses specially in the trace engine.
            #
            # Pragmatic solution: approximate a thin lens as a very thin
            # high-index singlet.  With d≈0 and n_lens chosen so
            # 1/f = (n-1)*(1/R1 - 1/R2), a symmetric biconvex with
            # R1 = -R2 = R gives 1/f = (n-1)*2/R → R = 2*f*(n-1).
            # With n=1.5, R = f.  This is exact in the paraxial limit.
            R_val = f  # R = 2*f*(n-1) = 2*f*0.5 = f for n=1.5
            sd = np.inf
            if 'aperture_diameter' in elem:
                sd = elem['aperture_diameter'] / 2.0

            # Flush any pending thickness
            if surfaces:
                surfaces[-1].thickness += pending_thickness
            pending_thickness = 0.0

            surfaces.append(Surface(
                radius=R_val, conic=0.0, semi_diameter=sd,
                glass_before='air', glass_after='__thin_lens__',
                thickness=0.0, label=f'Lens f={f*1e3:.1f}mm (front)',
            ))
            surfaces.append(Surface(
                radius=-R_val, conic=0.0, semi_diameter=sd,
                glass_before='__thin_lens__', glass_after='air',
                thickness=0.0, label=f'Lens f={f*1e3:.1f}mm (back)',
            ))

        elif etype == 'real_lens':
            rx = elem['prescription']
            rx_surfaces = surfaces_from_prescription(rx)

            # Flush pending thickness
            if surfaces:
                surfaces[-1].thickness += pending_thickness
            pending_thickness = 0.0

            surfaces.extend(rx_surfaces)

        elif etype == 'mirror':
            R = elem.get('radius', np.inf)
            sd = np.inf
            if 'aperture_diameter' in elem:
                sd = elem['aperture_diameter'] / 2.0

            if surfaces:
                surfaces[-1].thickness += pending_thickness
            pending_thickness = 0.0

            surfaces.append(Surface(
                radius=R if R is not None else np.inf,
                conic=elem.get('conic', 0.0),
                semi_diameter=sd,
                glass_before='air', glass_after='air',
                is_mirror=True, thickness=0.0,
                label='Mirror',
            ))

        elif etype == 'aperture':
            # Apply aperture as a semi-diameter constraint on the
            # most recent surface, or add a dummy flat surface.
            params = elem.get('params', {})
            diameter = params.get('diameter', np.inf)
            sd = diameter / 2.0 if np.isfinite(diameter) else np.inf

            if surfaces:
                surfaces[-1].thickness += pending_thickness
            pending_thickness = 0.0

            surfaces.append(Surface(
                radius=np.inf, semi_diameter=sd,
                glass_before='air', glass_after='air',
                thickness=0.0, label='Aperture',
            ))

        elif etype == 'spherical_lens':
            if surfaces:
                surfaces[-1].thickness += pending_thickness
            pending_thickness = 0.0

            n_lens = elem['n_lens']
            sd = np.inf
            if 'aperture_diameter' in elem:
                sd = elem['aperture_diameter'] / 2.0

            # Register the pseudo-glass under a content-derived name.
            # The name was id(elem)-derived, but
            # CPython recycles ids after GC, so two builds with
            # different n_lens could share a name and the second
            # registration retargets previously built surface lists
            # to the wrong index (trace() resolves glass at trace
            # time).  Content-derived names are idempotent (same
            # content -> same name -> bounded registry growth) and
            # collision-correct (same name -> same index).
            _glass_name = f'__spherical_{float(n_lens)!r}'
            # Store a fixed-index material
            _register_fixed_index(_glass_name, n_lens, wavelength)

            surfaces.append(Surface(
                radius=elem['R1'], conic=0.0, semi_diameter=sd,
                glass_before='air', glass_after=_glass_name,
                thickness=elem['d'],
                label='Spherical lens (front)',
            ))
            surfaces.append(Surface(
                radius=elem['R2'], conic=0.0, semi_diameter=sd,
                glass_before=_glass_name, glass_after='air',
                thickness=0.0,
                label='Spherical lens (back)',
            ))

        elif etype == 'aspheric_lens':
            if surfaces:
                surfaces[-1].thickness += pending_thickness
            pending_thickness = 0.0

            n_lens = elem['n_lens']
            sd = np.inf
            if 'aperture_diameter' in elem:
                sd = elem['aperture_diameter'] / 2.0

            # Content-derived name; see the spherical_lens branch
            # comment (v5.17.1, audit P1-07).
            _glass_name = f'__aspheric_{float(n_lens)!r}'
            _register_fixed_index(_glass_name, n_lens, wavelength)

            surfaces.append(Surface(
                radius=elem['R1'],
                conic=elem.get('k1', 0.0),
                aspheric_coeffs=elem.get('A1'),
                semi_diameter=sd,
                glass_before='air', glass_after=_glass_name,
                thickness=elem['d'],
                label='Aspheric lens (front)',
            ))
            surfaces.append(Surface(
                radius=elem['R2'],
                conic=elem.get('k2', 0.0),
                aspheric_coeffs=elem.get('A2'),
                semi_diameter=sd,
                glass_before=_glass_name, glass_after='air',
                thickness=0.0,
                label='Aspheric lens (back)',
            ))

        # Silently skip unsupported element types (mask, zernike, etc.)
        # — these have no geometric-optics equivalent.

    # Flush any trailing thickness
    if surfaces and pending_thickness > 0:
        surfaces[-1].thickness += pending_thickness

    return surfaces


# Thin-lens helper: register a fixed-index "glass" for spherical/aspheric lenses
def _register_fixed_index(name, n, wavelength):
    """Register a fixed refractive index as a temporary glass entry.

    R7 (AUDIT_ADVERSARIAL_EXHAUSTIVE_2026_09_11): the two global writes
    below are now made under ``glass._GLASS_CACHE_LOCK``.  They are a
    read-modify-write on exactly the two dicts the GL-2 comment says the
    lock exists to serialise, and ``surfaces_from_elements`` calls this
    from whatever thread the user's trace runs on; an unlocked write
    racing a concurrent ``get_glass_index`` LRU ``move_to_end`` could
    tear the cache.  ``_invalidate_glass_name`` takes the same lock, so
    it stays OUTSIDE (the lock is not reentrant) -- the ordering
    (invalidate, then install) is unchanged.
    """
    from ..glass import (
        _GLASS_CACHE_LOCK,
        GLASS_REGISTRY,
        _glass_cache,
        _invalidate_glass_name,
    )

    class _FixedIndex:
        def __init__(self, n_val):
            self._n = n_val
        def get_refractive_index(self, wv_nm, unit='nm'):
            return self._n

    # GL-2 (AUDIT_GLASS_POLARIZATION): purge any stale cached resolution for
    # this name through the lock-correct glass.py helper FIRST.  The previous
    # inline ``for k in _glass_value_cache: del`` iterate-and-delete ran
    # WITHOUT ``_GLASS_CACHE_LOCK`` -- a concurrent ``get_glass_index`` LRU
    # ``move_to_end`` could raise "OrderedDict mutated during iteration", and
    # the torn read-modify-write is exactly what the P3-40 lock serialises.
    # ``_invalidate_glass_name`` also pops ``_glass_cache[name]``, which the
    # overwrite below immediately restores (harmless).
    _invalidate_glass_name(name)
    # The '__user__' sentinel is what
    # get_glass_index's user-fixed branch matches (glass.py), so the
    # lookup resolves from _glass_cache without the optional
    # refractiveindex package.  The previous
    # ('__fixed__', '__fixed__', '__fixed__') tuple fell through to
    # the refractiveindex.info branch and raised ImportError on
    # minimal installs.
    with _GLASS_CACHE_LOCK:
        GLASS_REGISTRY[name] = ('__user__', '__fixed__', '__fixed__')
        _glass_cache[name] = _FixedIndex(n)


# Also register the thin-lens pseudo-glass.  This runs at IMPORT time
# and mutates two ``glass`` module globals.  That is deliberate and
# load-bearing (``surfaces_from_elements``'s ``'lens'`` branch emits
# ``glass_before/after='__thin_lens__'`` surfaces, ``glass.py`` lists the
# name among its sentinels, and
# ``tests/unit/test_audit_p1_glass_registration.py`` pins
# ``get_glass_index('__thin_lens__', wl) == 1.5`` on a minimal install),
# so it is NOT made lazy -- but it is now a locked write (see
# ``_register_fixed_index``).  Note for callers: the registry grows one
# entry per DISTINCT ``n_lens`` value ever passed to
# ``surfaces_from_elements``; the names are content-derived (hence
# idempotent per value) but unbounded in the number of distinct indices.
_register_fixed_index('__thin_lens__', 1.5, 550e-9)


def raytrace_system(
    elements: List[Dict[str, Any]],
    wavelength: float,
    semi_aperture: Optional[float] = None,
    field_angle: float = 0.0,
    num_rings: int = 6,
    rays_per_ring: int = 36,
    ray_pattern: str = 'rings',
    n_across: int = 11,
    image_distance: Optional[float] = None,
    *,
    renormalize: Optional[str] = None,
    sphere_normal: Optional[str] = None,
) -> Tuple['TraceResult', List['Surface']]:
    """Ray-trace the same element list used by propagate_through_system.

    This is the geometric-optics counterpart to
    :func:`system.propagate_through_system`.  It accepts the same
    element-list format, converts it to a sequential surface list,
    generates rays, and traces them.

    Parameters
    ----------
    elements : list of dict
        Element list (same format as ``propagate_through_system``).
    wavelength : float
        Vacuum wavelength [m].
    semi_aperture : float or None
        Entrance pupil semi-diameter [m].  If None, inferred from the
        first aperture or lens element.
    field_angle : float
        Off-axis field angle [radians].
    num_rings, rays_per_ring, ray_pattern, n_across : int/str
        ``ray_pattern`` accepts ``'rings'`` (default), ``'vogel'`` (the
        area-uniform sunflower pupil of :func:`make_rings`) and
        ``'grid'``; anything else falls back to ``'rings'``.
        Ray generation parameters (see :func:`trace_prescription`).
    image_distance : float or None
        Distance from last surface to image plane [m].  If None, uses
        the paraxial back focal length.
    renormalize : ``None`` (default) | ``'exit'`` | ``'surface'``
        Forwarded verbatim to the internal :func:`trace` call -- WP-C2's
        way back, one keyword per flipped default.  ``None`` means
        "whatever the library's default is", so an unkeyworded call is
        unchanged and no call site pins today's default.
    sphere_normal : ``None`` (default) | ``'analytic'`` | ``'generic'``
        Forwarded verbatim to the same call.  Pass
        ``renormalize='surface'`` and ``sphere_normal='generic'`` together
        for the arithmetic this entry point produced before WP-C2 moved
        the two tracer defaults -- byte-identical, pinned archive to
        archive.

    Returns
    -------
    result : TraceResult
    surfaces : list of Surface
        The converted surface list (useful for further analysis).
    """
    # Local import to avoid circular dependency: raytrace_system needs
    # system_abcd from seidel.py, which itself imports
    # surfaces_from_prescription from this module.
    from .seidel import system_abcd

    surfaces = surfaces_from_elements(elements, wavelength)

    if not surfaces:
        raise ValueError("No traceable surfaces found in the element list.")

    # Infer semi-aperture if not given
    if semi_aperture is None:
        for s in surfaces:
            if np.isfinite(s.semi_diameter):
                semi_aperture = s.semi_diameter
                break
        if semi_aperture is None:
            semi_aperture = 12.7e-3

    # Find image distance
    if image_distance is None:
        try:
            _, _, bfl, _ = system_abcd(surfaces, wavelength)
            if np.isfinite(bfl) and bfl > 0:
                image_distance = bfl
        except (ValueError, RuntimeError, ZeroDivisionError,
                np.linalg.LinAlgError, IndexError):
            # system_abcd failure leaves image_distance as None; the
            # caller picks a default further down.
            pass

    # Generate rays.  Anything that is not 'grid' falls back to the
    # concentric-ring launcher, which is what every unrecognised
    # ``ray_pattern`` has always done here.
    if ray_pattern == 'grid':
        rays = make_grid(semi_aperture, n_across, field_angle,
                         wavelength, pattern='circular')
    else:
        rays = make_rings(
            semi_aperture, num_rings, rays_per_ring, field_angle,
            wavelength,
            pattern='vogel' if ray_pattern == 'vogel' else 'rings')

    # Add image plane if we have a distance.
    # R7 (AUDIT_ADVERSARIAL_EXHAUSTIVE_2026_09_11): CLONE the last
    # surface with the new thickness instead of mutating it in place.
    # ``surfaces_from_elements`` happens to return fresh objects today,
    # but ``surfaces`` is also RETURNED to the caller, and the in-place
    # write is exactly the pattern ``trace_prescription`` was moved away
    # from.  A caller that passes a hand-built element list containing a
    # shared ``Surface`` -- or that calls ``raytrace_system`` twice on the
    # same converted list -- otherwise sees its prescription silently
    # re-thicknessed.
    if image_distance is not None and surfaces:
        last_glass = surfaces[-1].glass_after
        surfaces[-1] = _surface_copy_with(surfaces[-1],
                                          thickness=image_distance)
        surfaces.append(Surface(
            radius=np.inf, semi_diameter=np.inf,
            glass_before=last_glass, glass_after=last_glass,
            label='Image',
        ))

    result = trace(rays, surfaces, wavelength,
                   **_way_back_kwargs(renormalize, sphere_normal))
    return result, surfaces


__all__ = [
    # Trace engine
    'trace',
    # Prescription conversion / validation / stop lookup
    'validate_prescription', 'surfaces_from_prescription', 'find_stop',
    # Ray generators
    '_make_bundle', 'make_ray', 'make_fan', 'make_ring',
    'make_grid', 'make_rings', 'seed_entrance_eikonal',
    # DOE / grating helper
    'apply_doe_phase_traced',
    # High-level convenience
    'trace_prescription',
    # system.py element-list bridge
    'surfaces_from_elements', 'raytrace_system',
]
