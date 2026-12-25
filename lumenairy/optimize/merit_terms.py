"""
lumenairy.optimize.merit_terms -- individual merit-term classes.

Split out of ``lumenairy/optimize/core.py``.
Hosts the leaf-level merit-term classes consumed by ``design_optimize``:
focal-length / Strehl / wavefront / spot-size / OPD / Zernike /
Laguerre-Gauss aberration penalties, the geometric-constraint merits
(min/max thickness, min BFL, max f/#), and the chromatic focal-shift
merit.  Composite + Callable merit terms also live here for cohesion.

Wrapper merits (``MultiWavelengthMerit`` / ``MultiFieldMerit`` /
``ToleranceAwareMerit``) and JAX merits (``JaxMeritTerm`` /
``make_lg_aberration_merit_jax``) live in their own submodules.  All
public names are re-exported from ``optimize/core.py``, which remains
the documented import path.

THE PUPIL MASK OF THE WAVEFRONT MERITS.  The merits that read
``ctx.opd_map`` (``RMSWavefrontMerit``, ``MatchIdealThinLensMerit``,
``MatchIdealSystemMerit``, ``MatchTargetOPDMerit``,
``ZernikeCoefficientMerit``) read the map of
:func:`~lumenairy.analysis.wave_opd_2d`, whose mask is the aperture
samples above its amplitude floor (``OPD_AMPLITUDE_FLOOR`` = 1e-6 of the
peak amplitude), and they weight every sample in it equally.  With a
filled pupil, or one apodised to 1e-5 of its peak or more at the rim, the
mask does not move with the design.  With an UNDER-FILLED beam it does:
samples cross the floor as the design moves, so the merit steps.
Measured (Gaussian beam of 1/e^2 radius w, fixed wavefront 0.3 waves
defocus + 0.15 waves spherical, w scanned over +3 % in 120 steps): at
w = 0.25 / 0.20 / 0.15 of the aperture radius the mask changed on
104 / 84 / 60 steps and the unweighted map RMS jumped by up to
6.0e-4 / 2.6e-4 / 3.0e-5 waves (4.0e-3 / 5.7e-3 / 4.1e-3 of the RMS);
filled and apodised pupils: no change on any step.  Before the floor the
mask was ``|E| > 0`` and the same beams' dark tails carried FFT noise
into the map (whole-wave slips).  A gradient-based optimizer on an
under-filled beam therefore sees a piecewise-constant mask; an
amplitude-weighted merit would remove the steps.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Sequence, Union

import numpy as np

from .context import MeritTerm, ctx_is_valid, zernike_higher_order_rms_waves

# =========================================================================
# Geometric merits (fast, no wave leg)
# =========================================================================

class FocalLengthMerit(MeritTerm):
    """Penalise deviation from target focal length.

    ``contribution = weight * (efl - target)^2 / target^2``

    When ``target == 0`` (afocal / collimator), the normalised-error
    formula is ill-defined; the merit falls back to a penalty on the
    *optical power* ``1/efl`` (in m^-1, equivalently dioptres).  This
    drives the merit to zero as the system becomes truly afocal
    (``efl -> infinity``) and grows without bound as ``efl -> 0``
    (point-image collapse), which is the right gradient direction for
    a collimator design.

    Use ``target > 0`` for a finite-EFL target; use ``target == 0``
    for an afocal / collimator target.  There is no use case for
    ``target < 0`` (a virtual-image lens) -- pass the positive EFL
    instead and rely on ABCD sign conventions in the prescription.

    Native scale (audit S4-18 / :class:`NormalizedMerit`): ``1.0`` for
    ``target > 0`` (the contribution is already a dimensionless fractional
    EFL error squared); ``dioptre^2`` (m^-2) for ``target == 0`` (the
    afocal ``(1/efl)^2`` penalty) -- reference-less, so wrap with an
    explicit ``NormalizedMerit(..., scale=)`` in the afocal case.
    """

    needs_wave = False
    name = 'FocalLength'

    def __init__(self, target: float, weight: float = 1.0) -> None:
        self.target = float(target)
        self.weight = float(weight)
        # S4-18/B3: dimensionless for a finite target; the afocal
        # (1/efl)^2 penalty is dioptre^2 with no natural reference scale.
        self.native_scale = 1.0 if self.target != 0.0 else None

    def evaluate(self, ctx: Any) -> float:
        efl = getattr(ctx, 'efl', float('nan'))
        if not ctx_is_valid(ctx, 'efl'):
            return self.weight  # graceful large-but-finite penalty
        if self.target == 0.0:
            # Afocal / collimator: minimise 1/|efl| so merit -> 0 as
            # efl -> infinity.  Clamp efl below to keep the merit
            # finite when the optimiser walks through near-zero EFL
            # during the search.
            efl_clamped = max(abs(efl), 1e-12)
            power = 1.0 / efl_clamped  # dioptres
            return self.weight * power * power
        err = (efl - self.target) / self.target
        return self.weight * err * err


class BackFocalLengthMerit(MeritTerm):
    """Penalise deviation from target back focal length.

    Same zero-target behaviour as :class:`FocalLengthMerit`: BFL ->
    infinity drives the merit toward zero, BFL -> 0 explodes it.

    Native scale (audit S4-18 / :class:`NormalizedMerit`): as
    :class:`FocalLengthMerit` -- ``1.0`` for ``target > 0``, ``dioptre^2``
    (reference-less) for ``target == 0``.
    """

    needs_wave = False
    name = 'BackFocalLength'

    def __init__(self, target: float, weight: float = 1.0) -> None:
        self.target = float(target)
        self.weight = float(weight)
        self.native_scale = 1.0 if self.target != 0.0 else None

    def evaluate(self, ctx: Any) -> float:
        bfl = getattr(ctx, 'bfl', float('nan'))
        if not ctx_is_valid(ctx, 'bfl'):
            return self.weight
        if self.target == 0.0:
            bfl_clamped = max(abs(bfl), 1e-12)
            power = 1.0 / bfl_clamped
            return self.weight * power * power
        err = (bfl - self.target) / self.target
        return self.weight * err * err


class SphericalSeidelMerit(MeritTerm):
    """Minimise Seidel spherical aberration coefficient S_I.

    Fast, geometric-only term.

    Native scale (audit S4-18 / :class:`NormalizedMerit`): ``S_I^2`` in the
    units ``aberration_summary`` reports -- reference-less, so wrap with an
    explicit ``NormalizedMerit(..., scale=)``.
    """

    needs_wave = False
    name = 'SphericalSeidel'

    def __init__(self, weight: float = 1.0) -> None:
        self.weight = float(weight)

    def evaluate(self, ctx: Any) -> float:
        # 4.10.2: guard against the NaN-filled sentinel that
        # aberration_summary returns on failed Seidel computation
        # (4.10.1).  Pre-4.10.2 read ctx.seidel[0] blindly and
        # returned NaN, which scipy.optimize then refused as an
        # invalid objective.  Treat invalid Seidel as a moderate
        # penalty so the optimiser sees a finite value and can
        # step away from the bad region.
        s = ctx.seidel
        if s is None or len(s) == 0 or not np.isfinite(s[0]):
            return self.weight
        return self.weight * float(s[0]) ** 2


class StrehlMerit(MeritTerm):
    """Penalise Strehl ratio below ``min_strehl``.

    ``contribution = weight * max(0, min_strehl - best_strehl)^2``

    Native scale (audit S4-18 / :class:`NormalizedMerit`): ``1.0`` --
    the Strehl deficit is already dimensionless and O(1).
    """

    needs_wave = True
    name = 'Strehl'
    native_scale = 1.0

    def __init__(self, min_strehl: float = 0.8, weight: float = 1.0) -> None:
        self.min_strehl = float(min_strehl)
        self.weight = float(weight)

    def evaluate(self, ctx: Any) -> float:
        # Coerce ``ctx.strehl_best`` via ``float()`` so the
        # ``_FAILED_SCAN_STREHL_SENTINEL_OBJ`` singleton written by
        # ``MultiFieldMerit`` / ``ToleranceAwareMerit`` collapses to
        # its scalar fallback (0.0) for arithmetic.  An identity check
        # against the singleton is available before the cast, for
        # callers that want to distinguish a real-zero Strehl from a
        # failed-scan zero.
        strehl_best = float(ctx.strehl_best)
        deficit = max(0.0, self.min_strehl - strehl_best)
        return self.weight * deficit * deficit


class RMSWavefrontMerit(MeritTerm):
    """Penalise RMS wavefront error above a target (waves).

    The OPD map's pupil mask moves with an under-filled beam, so this
    merit steps as a design variable moves; measured sizes in the module
    docstring ("THE PUPIL MASK OF THE WAVEFRONT MERITS").

    Uses Zernike decomposition to exclude the first
    ``exclude_low_order`` OSA/ANSI-ordered modes.

    The default ``exclude_low_order=4`` drops OSA
    indices [0:4] = piston + 2 tilts + OBLIQUE ASTIGMATISM, and KEEPS
    defocus (OSA index 4).  In OSA/ANSI order the low modes are
    0=piston, 1=tilt-Y, 2=tilt-X, 3=oblique-astig, 4=defocus,
    5=vertical-astig, so contiguous slicing of ``coeffs[N:]`` cannot
    remove defocus while keeping the two astigmatism orientations:
    defocus (index 4) sits between them.  Removing defocus by raising
    the cut to 5 would also remove oblique astigmatism, and removing
    BOTH astigmatism orientations needs index 6.  A genuinely
    defocus-insensitive, astigmatism-sensitive RMS therefore requires a
    future (n, m)-explicit mode exclusion rather than a leading-count
    slice; that is the real defocus-insensitive fix.  ``exclude_low_order``
    is documented here as a leading-OSA-index count, not a
    'piston/tilt/defocus' selector.

    Native scale (audit S4-18 / :class:`NormalizedMerit`): ``1.0`` --
    the RMS excess is in waves (dimensionless), O(1).
    """

    needs_wave = True
    name = 'RMSWavefront'
    # I7: reads ctx.opd_map only (built from ctx.bfl), never
    # strehl_best / z_best / rms_radius_best -- so the 31-plane
    # through-focus scan is pure waste for this term.
    needs_focus_scan = False
    native_scale = 1.0

    def __init__(self, max_rms_waves: float = 0.07,
                 n_modes: int = 21,
                 exclude_low_order: int = 4,
                 weight: float = 1.0) -> None:
        self.max_rms_waves = float(max_rms_waves)
        self.n_modes = int(n_modes)
        self.exclude_low_order = int(exclude_low_order)
        self.weight = float(weight)

    def evaluate(self, ctx: Any) -> float:
        rms_waves = ctx.rms_wavefront_waves(
            n_modes=self.n_modes,
            exclude_low_order=self.exclude_low_order)
        excess = max(0.0, rms_waves - self.max_rms_waves)
        return self.weight * excess * excess


class SpotSizeMerit(MeritTerm):
    """Penalise RMS spot radius at best focus above a target.

    Native scale (audit S4-18 / :class:`NormalizedMerit`): absolute
    ``max_rms_radius^2`` [m^2] -- tiny (~1e-10 for a micron target), which
    is exactly the family the audit flags as swamped in a mixed merit sum.
    :class:`NormalizedMerit` auto-resolves this scale from the configured
    ``max_rms_radius`` (so a spot at 2x the target contributes O(weight)).
    """

    needs_wave = True
    name = 'SpotSize'

    def __init__(self, max_rms_radius: float, weight: float = 1.0) -> None:
        self.max_rms_radius = float(max_rms_radius)
        self.weight = float(weight)
        # S4-18/B3: the target radius squared is the natural scale.
        self.native_scale = (self.max_rms_radius ** 2
                             if self.max_rms_radius > 0.0 else None)

    def evaluate(self, ctx: Any) -> float:
        r = ctx.rms_radius_best
        # S4-5 (AUDIT_V5_24_2): ``rms_radius_best`` defaults to
        # ``np.inf`` and STAYS inf when the through-focus scan is
        # skipped (|BFL| out of range early-return in the driver) or
        # produced no finite slice.  A raw ``inf`` excess injects
        # ``inf`` into the scipy merit sum and stalls the L-BFGS-B
        # line search.  Coerce a non-finite radius to a large-but-
        # FINITE quadratic penalty (``excess = 10 * max_rms_radius``)
        # so a failed wave leg reads as a very-bad-but-usable design
        # rather than crashing the optimiser.
        if not np.isfinite(r):
            excess = 10.0 * self.max_rms_radius
            return self.weight * excess * excess
        excess = max(0.0, r - self.max_rms_radius)
        return self.weight * excess * excess


class MatchIdealThinLensMerit(MeritTerm):
    """Penalise deviation of the actual exit-pupil OPD from an
    idealised thin-lens wavefront with the same target focal length.

    The OPD map's pupil mask moves with an under-filled beam, so this
    merit steps as a design variable moves; measured sizes in the module
    docstring ("THE PUPIL MASK OF THE WAVEFRONT MERITS").

    This is the merit term you want when you're asking "make this real
    lens behave as much like an ideal thin lens of focal length f as
    possible".  At each evaluation:

    1. The actual exit-pupil OPD is extracted from the wave-optics
       output (using `wave_opd_2d`, with reference-sphere subtraction
       for numerical stability).
    2. An ideal thin-lens OPD ``OPD_ideal(r) = -r^2 / (2*f_target)`` is
       computed on the same grid.
    3. Their difference -- the *aberration wavefront* -- is masked to
       the pupil and its RMS computed.
    4. ``contribution = weight * RMS_diff^2 / wavelength^2`` (in
       wavelength-squared units, so weights of 1.0 produce
       ``waves^2`` of penalty).

    The result of optimizing against this merit is a wavefront whose
    departure from a perfect spherical converging wave is minimised
    -- which is the formal definition of "diffraction-limited" up to
    a tolerable RMS wavefront error.

    Parameters
    ----------
    target_focal_length : float
        Focal length [m] of the ideal thin lens to match.
    weight : float, default 1.0
    exclude_low_order : int, default 1
        Number of Zernike modes to exclude from the RMS (default 1 =
        piston only).  Set to 3 to also exclude tilts (so a lateral
        decenter doesn't dominate the merit), or 4 to also exclude
        defocus (so the merit becomes "match the ideal except for an
        arbitrary focus shift").
    n_modes : int, default 21
        How many Zernike modes the OPD is decomposed into to compute
        the high-order RMS.
    """

    needs_wave = True
    name = 'MatchIdealThinLens'
    # I7: reads ctx.opd_map only (built from ctx.bfl), never
    # strehl_best / z_best / rms_radius_best -- so the 31-plane
    # through-focus scan is pure waste for this term.
    needs_focus_scan = False
    # S4-18/B3 native scale: 1.0 (contribution is waves^2, dimensionless).
    native_scale = 1.0

    def __init__(self, target_focal_length: float, weight: float = 1.0,
                 exclude_low_order: int = 1, n_modes: int = 21) -> None:
        self.target_focal_length = float(target_focal_length)
        self.weight = float(weight)
        self.exclude_low_order = int(exclude_low_order)
        self.n_modes = int(n_modes)

    def evaluate(self, ctx: Any) -> float:
        if ctx.opd_map is None:
            return 0.0
        ap = ctx.prescription.get('aperture_diameter')
        if ap is None:
            return 0.0
        # Compute the ideal thin-lens OPD on the pupil grid
        Ny, Nx = ctx.opd_map.shape
        x = (np.arange(Nx) - Nx / 2) * ctx.dx
        y = (np.arange(Ny) - Ny / 2) * ctx.dx
        X, Y = np.meshgrid(x, y)
        opd_ideal = -(X ** 2 + Y ** 2) / (2.0 * self.target_focal_length)
        diff = ctx.opd_map - opd_ideal
        # Decompose into Zernikes; high-order RMS = aberration RMS
        # (excluding the requested low-order modes which represent
        # piston / tilt / defocus -- usually NOT what you want to
        # penalise unless you've fixed alignment).
        from ..analysis import zernike_decompose as _zd
        # R-6 (AUDIT_ADVERSARIAL_CODEBASE_2026_07_25): pass the RAW OPD
        # difference.  ``zernike_decompose`` drops non-finite pupil samples
        # from BOTH the design matrix and the RHS itself (zernike.py:
        # ``finite = isfinite(opd_flat)``), so NaN means "no measurement
        # here".  Zero-filling first turned an in-pupil vignetted annulus
        # into a genuine 0-waves OPD and biased the fit: on a rho > 0.8 NaN
        # annulus the injected coefficients went defocus 0.300 -> 0.126 and
        # primary spherical +0.100 -> -0.017 waves (a SIGN FLIP, i.e. the
        # wrong descent direction), where the raw map recovers both exactly.
        try:
            coeffs, _ = _zd(diff, ctx.dx, ap, n_modes=self.n_modes)
        except (ValueError, RuntimeError, np.linalg.LinAlgError,
                ZeroDivisionError):
            # zernike_decompose can fail on under-sampled pupils
            # (ValueError) or singular bases (LinAlgError); the
            # convention is to return a 0 merit so the optimizer
            # doesn't get derailed.
            return 0.0
        # v5.24.x (audit S4-18): shared higher-order-RMS quadrature.
        rms_waves = zernike_higher_order_rms_waves(
            coeffs, self.exclude_low_order, ctx.wavelength)
        return self.weight * rms_waves * rms_waves


# =========================================================================
# Full-system "match this ideal thin-lens architecture" merit
# =========================================================================

class MatchIdealSystemMerit(MeritTerm):
    """Match the real system's output field to that of an idealised
    thin-lens reference system.

    The OPD map's pupil mask moves with an under-filled beam, so this
    merit steps as a design variable moves; measured sizes in the module
    docstring ("THE PUPIL MASK OF THE WAVEFRONT MERITS").

    Native scale (audit S4-18 / :class:`NormalizedMerit`): a field-match
    residual whose magnitude depends on the chosen field metric and
    normalization -- treated as reference-less, so wrap with an explicit
    ``NormalizedMerit(..., scale=)``.

    Unlike :class:`MatchIdealThinLensMerit` -- which operates on the
    exit-pupil OPD of a single lens and compares it to a bare
    converging sphere -- this merit propagates a reference source
    through BOTH an ideal thin-lens element list AND the real
    prescription (wrapped in an optional pre/post-propagation envelope)
    and then compares the resulting **complex output fields**.

    Use cases:

    * Replace a paraxial thin lens with a singlet / doublet / aspheric
      while preserving the output radiation pattern + relative phase.
    * Replace a Keplerian / Galilean telescope's thin-lens pair with
      real achromats.
    * Replace a 4f imaging system's two thin lenses with two real
      lenses, jointly optimised.
    * Any architecture expressible as
      ``propagate_through_system(source, ideal_elements)``.

    The merit is designed for the common situation where the real
    system is **slightly longer** than the ideal (because real lenses
    have nonzero thickness) but otherwise functionally equivalent.
    Approximately preserving aperture and inter-element distances is
    the user's responsibility; the merit will drive whatever free
    variables it can to make the output fields match.

    Parameters
    ----------
    ideal_elements : list of dict
        Element list for the ideal reference system, in the same
        format as :func:`propagate_through_system`.  Typically a mix
        of ``{'type': 'lens', 'f': ...}`` and
        ``{'type': 'propagate', 'z': ...}`` elements, optionally with
        apertures / mirrors / masks.
    real_elements : list of dict, optional
        Element list for the real system.  Dicts with
        ``type='_prescription_'`` are replaced at evaluation time
        with the current ``ctx.prescription`` wrapped as a
        ``'real_lens'`` element.  (The ``'real_lens_traced'`` variant
        is not reachable through a flag -- write that
        element out explicitly here if you want it.)
        Default: a single-lens drop-in,
        ``[{'type': '_prescription_'}]``, which is correct when the
        ideal is a single thin lens + propagate pair and the real
        prescription replaces that thin lens.
    source_fn : callable or None
        Factory returning the complex input field at the first plane.
        Signature ``source_fn(N, dx, wavelength) -> ndarray``.  The
        merit uses ``ctx.N``, ``ctx.dx``, ``ctx.wavelength``.  Default
        (``None``) is a uniform plane wave of unit amplitude inside
        the prescription's aperture (if specified) or the full grid
        (otherwise).
    match : ``'field_overlap'`` | ``'field_mse'`` | ``'intensity_mse'`` | ``'intensity_overlap'``
        Similarity metric:

        * ``'field_overlap'`` (**default**, recommended): coupling
          efficiency
          ``|<E_ideal | E_real>|^2 / (||E_ideal||^2 ||E_real||^2)``.
          Bounded in [0, 1], invariant to a global phase and to an
          overall amplitude scaling.  Merit = ``weight * (1 - overlap)``;
          drops to zero when the real field differs from the ideal only
          by a global phase factor and overall amplitude.  **This is
          the right choice for "match the radiation pattern + relative
          phase"** as requested -- global phase is not a physical
          observable.
        * ``'field_mse'``: power-normalised + phase-aligned MSE of the
          field difference.  Merit is roughly the squared "fraction"
          of energy in the difference.  More sensitive to absolute
          phase shape than ``field_overlap``.
        * ``'intensity_mse'``: MSE of ``|E|^2``, phase-blind.  Use
          this when only the radiation pattern (not phase) matters
          (e.g. matching a target irradiance profile).
        * ``'intensity_overlap'``: correlation of ``|E|^2`` patterns,
          phase-blind.

        .. note::
           R-17 (AUDIT_ADVERSARIAL_CODEBASE_2026_07_25): the DEFAULT
           ``'field_overlap'`` is the only value exercised anywhere in
           the repo.  The other three kernels
           (:meth:`_field_mse_penalty`,
           :meth:`_intensity_mse_penalty`,
           :meth:`_intensity_overlap_penalty`) have ZERO callers and are
           therefore not covered by CI.  They are NOT deprecated -- the
           metric choice is a legitimate documented feature, unlike the
           ``use_traced_lens`` / ``focus_search`` booleans that were
           REMOVED in v5.30 -- but validate their numbers on a known
           case before optimising against them.
    aperture_mask : ndarray or None
        Optional boolean / real mask applied to BOTH output fields
        before the comparison.  Use it to restrict the match to a
        region of interest (e.g. the intended image area) and avoid
        letting low-intensity grid edges dominate.
    wavelengths : list of float, optional
        If given, evaluate the merit at each wavelength and average
        the results.  Drives the glass-index dispersion through
        ``apply_real_lens`` + ``propagate_through_system``.  Useful
        for broadband / chromatic-matching optimisation without
        needing a separate ``MultiWavelengthMerit`` wrapper.
    field_angles : list of (theta_x, theta_y) tuples, optional
        Off-axis tilts (radians) to evaluate.  Each field angle adds
        a carrier phase to the source so the merit penalises the
        real lens's output for multiple input beam directions
        simultaneously.  Combines Cartesian-product-wise with
        ``wavelengths``.
    weight : float

    .. versionchanged:: 5.30
        ``use_traced_lens``, ``ray_subsample``, ``focus_search``,
        ``focus_search_range`` and ``focus_search_n`` are **REMOVED**
        (deprecated earlier in v5.30; W5 shim-removal wave).  R-17
        grep-verified ZERO callers repo-wide -- library, tests,
        validation, examples, UI -- so neither the
        ``apply_real_lens_traced`` branch nor ``_focus_search_penalty``
        was ever exercised by CI.  Passing any of them raises
        ``TypeError``.  Migration:

        * ``use_traced_lens=True`` / ``ray_subsample=`` -> put an explicit
          ``{'type': 'real_lens_traced', 'prescription': ...,
          'ray_subsample': ...}`` entry in ``real_elements`` (the
          ``_prescription_`` placeholder now always expands to
          ``'real_lens'``).
        * ``focus_search=True`` / ``focus_search_range=`` /
          ``focus_search_n=`` -> add an explicit
          ``{'type': 'propagate', 'z': dz}`` offset to ``ideal_elements``
          (or sweep ``dz`` yourself and take the minimum penalty).
          ``_focus_search_penalty`` is deleted with the flag -- it had no
          other caller.

        The three non-default ``match=`` metric kernels are NOT affected:
        ``match`` is a live documented feature, not a deprecation.

    Notes
    -----
    * The ideal system is propagated with ``propagate_through_system``;
      each thin lens applies the paraxial phase screen
      ``exp(-i k r^2 / 2f)``.  This is exact in the small-angle limit
      and close to correct for f/2 or slower systems.  For systems
      with non-paraxial focusing, consider using
      ``{'type': 'lens', 'f': ..., 'lens_model': 'nonparaxial'}`` in
      ``ideal_elements``.
    * ``field_overlap`` is the physical "coupling efficiency" metric
      used in fiber / optical-mode matching.  It's bounded and
      dimensionless, which makes it numerically well-behaved for the
      optimizer and meaningful as an absolute number (0.99 = nearly
      perfect; 0.50 = significant mismatch).
    * Multi-lens architectures where two or more prescriptions are
      independently varied require multiple
      :class:`DesignParameterization` -- not yet supported by the
      single-template design.  Open a PR if you hit this.
    """

    needs_wave = True
    name = 'MatchIdealSystem'
    # I7: reads ctx.opd_map only (built from ctx.bfl), never
    # strehl_best / z_best / rms_radius_best -- so the 31-plane
    # through-focus scan is pure waste for this term.
    needs_focus_scan = False

    def __init__(self, ideal_elements: Sequence[Dict[str, Any]],
                 real_elements: Optional[Sequence[Dict[str, Any]]] = None,
                 source_fn: Optional[Callable] = None,
                 match: str = 'field_overlap',
                 aperture_mask: Optional[np.ndarray] = None,
                 wavelengths: Optional[Sequence[float]] = None,
                 field_angles: Optional[Sequence[float]] = None,
                 weight: float = 1.0) -> None:
        self.ideal_elements = list(ideal_elements)
        self.real_elements = (list(real_elements)
                              if real_elements is not None
                              else [{'type': '_prescription_'}])
        self.source_fn = source_fn
        self.match = str(match)
        self.aperture_mask = aperture_mask
        self.weight = float(weight)
        # ``wavelengths`` and ``field_angles`` drive built-in sweeps
        # (averaged penalty).  Both default to None = single
        # wavelength / on-axis.
        self.wavelengths = (list(wavelengths)
                            if wavelengths is not None else None)
        self.field_angles = (list(field_angles)
                             if field_angles is not None else None)
        valid = ('field_overlap', 'field_mse',
                 'intensity_mse', 'intensity_overlap')
        if self.match not in valid:
            raise ValueError(
                f"match must be one of {valid}; got {self.match!r}")

    # -- Helpers -----------------------------------------------------

    def _make_source(self, ctx, wavelength, field_angle=(0.0, 0.0)):
        """Build the reference input field at the first plane.

        Parameters
        ----------
        ctx : EvaluationContext
            Provides ``N``, ``dx``, ``prescription`` (for default
            aperture clipping).
        wavelength : float
            Wavelength [m] used both by ``source_fn`` (if supplied)
            and for the field-angle carrier phase.
        field_angle : (float, float)
            Off-axis tilt ``(theta_x, theta_y)`` in radians.  A linear
            phase ``exp(i * k_x X + i * k_y Y)`` is applied on top of
            whatever source the factory produced, with
            ``k_x = 2 pi sin(theta_x) / wavelength``.
        """
        from ..propagators.propagation import get_default_complex_dtype
        cdtype = get_default_complex_dtype()  # 4.10.2: honour precision knob
        if self.source_fn is not None:
            E = self.source_fn(ctx.N, ctx.dx, wavelength)
            E = np.asarray(E, dtype=cdtype)
        else:
            # Three branches matching the canonical _ZERO_APERTURE_MASK
            # semantics shared by ``MultiWavelengthMerit.evaluate``,
            # ``MultiFieldMerit.evaluate`` and ``ToleranceAwareMerit.evaluate``:
            #
            #   * ``ap`` finite and > 0   -> circular boolean mask.
            #
            #   * ``ap`` finite and <= 0  -> deliberate-zero aperture; block all
            #     light by zeroing E entirely.  Without the ``<= 0`` arm the
            #     check falls through to the ``else`` branch and produces a
            #     full-grid plane wave, which apply_real_lens then propagates
            #     as a bright on-axis "source" -- the same failure the
            #     wrapper-merit cache guards against with its own sentinel
            #     branch.
            #
            #   * ``ap`` is None or non-finite -> no aperture specified;
            #     full-grid plane wave.
            ap = (ctx.prescription.get('aperture_diameter')
                  if ctx.prescription else None)
            if ap is not None and np.isfinite(ap) and ap > 0:
                E = np.ones((ctx.N, ctx.N), dtype=cdtype)
                x = (np.arange(ctx.N) - ctx.N / 2) * ctx.dx
                X, Y = np.meshgrid(x, x)
                mask = (X * X + Y * Y) <= (ap / 2.0) ** 2
                # Dtype-aware zero so a complex64 cdtype is not
                # silently upcast to complex128 by the 0.0+0.0j
                # literal.  Mirrors the sweep at
                # apply_aperture / apply_mirror / _lens_thin /
                # _lens_real.
                E = np.where(mask, E, np.zeros((), dtype=cdtype))
            elif ap is not None and np.isfinite(ap) and ap <= 0:
                E = np.zeros((ctx.N, ctx.N), dtype=cdtype)
            else:
                E = np.ones((ctx.N, ctx.N), dtype=cdtype)

        # Field-angle tilt: apply a linear phase ramp for off-axis
        # illumination.  Identity for on-axis (0, 0).
        tx, ty = field_angle
        if tx or ty:
            x = (np.arange(ctx.N) - ctx.N / 2) * ctx.dx
            X, Y = np.meshgrid(x, x)
            k0 = 2.0 * np.pi / wavelength
            E = E * np.exp(1j * (k0 * np.sin(tx) * X
                                   + k0 * np.sin(ty) * Y))
        return E

    def _build_real_elements(self, ctx):
        """Expand ``_prescription_`` sentinels into real-lens elements.

        The sentinel supports an optional ``'index'`` key that selects
        from ``ctx.prescriptions`` (populated when using
        :class:`MultiPrescriptionParameterization`).  With no index
        supplied, falls back to ``ctx.prescription`` -- the
        single-prescription (backward-compatible) case.
        """
        # ``use_traced_lens`` does not exist, so the placeholder always
        # expands to the default ``'real_lens'`` element.  A caller who
        # wants the traced propagator writes that element out in
        # ``real_elements`` explicitly (with its own ``ray_subsample``).
        lens_type = 'real_lens'

        prescriptions = ctx.prescriptions
        if prescriptions is None:
            prescriptions = [ctx.prescription]

        expanded = []
        for elem in self.real_elements:
            if elem.get('type') == '_prescription_':
                idx = int(elem.get('index', 0))
                if not (0 <= idx < len(prescriptions)):
                    raise IndexError(
                        f"'_prescription_' placeholder index {idx} out "
                        f"of range (ctx has {len(prescriptions)} "
                        f"prescriptions)")
                expanded.append({
                    'type': lens_type,
                    'prescription': prescriptions[idx],
                    # Preserve any user-specified bandlimit / per-
                    # element overrides passed through the sentinel,
                    # except for the meta keys we've already consumed.
                    **{k: v for k, v in elem.items()
                       if k not in ('type', 'index')},
                })
            else:
                expanded.append(dict(elem))
        return expanded

    def _propagate(self, elements, E_in, ctx, wavelength):
        from ..propagators.system import propagate_through_system
        E_out, _ = propagate_through_system(
            E_in, elements, wavelength, ctx.dx)
        return E_out

    # -- Main evaluate ----------------------------------------------

    def evaluate(self, ctx: Any) -> float:
        if ctx.prescription is None:
            return self.weight

        wavelengths = self.wavelengths or [ctx.wavelength]
        field_angles = self.field_angles or [(0.0, 0.0)]

        penalties = []
        for wl in wavelengths:
            for fa in field_angles:
                try:
                    p = self._evaluate_one(ctx, wavelength=float(wl),
                                            field_angle=tuple(fa))
                except (ValueError, RuntimeError, ZeroDivisionError,
                        KeyError, np.linalg.LinAlgError, IndexError,
                        AttributeError, TypeError):
                    # Per-(wavelength, field) evaluation can fail at
                    # extreme corners; substitute the worst-case
                    # weight so the optimizer steers away rather than
                    # crashing.
                    p = self.weight
                penalties.append(p)
        # Arithmetic mean across all (wavelength, field) combinations.
        return float(np.mean(penalties))

    def _evaluate_one(self, ctx, wavelength, field_angle):
        """Compute the merit for a single wavelength + field-angle pair."""
        E_in = self._make_source(ctx, wavelength, field_angle)
        E_ideal = self._propagate(self.ideal_elements, E_in, ctx, wavelength)
        real_elems = self._build_real_elements(ctx)
        E_real = self._propagate(real_elems, E_in, ctx, wavelength)

        if E_ideal.shape != E_real.shape:
            return self.weight

        mask = self.aperture_mask
        if mask is not None:
            E_ideal = E_ideal * mask
            E_real = E_real * mask

        # There is no optional axial focus search: to decouple "correct
        # focal plane" from "aberration quality", put an explicit
        # ``{'type': 'propagate', 'z': dz}`` offset in
        # ``ideal_elements``.
        return self._compute_penalty(E_ideal, E_real)

    def _compute_penalty(self, E_ideal, E_real):
        if self.match == 'field_overlap':
            return self._field_overlap_penalty(E_ideal, E_real)
        if self.match == 'field_mse':
            return self._field_mse_penalty(E_ideal, E_real)
        if self.match == 'intensity_mse':
            return self._intensity_mse_penalty(E_ideal, E_real)
        # intensity_overlap
        return self._intensity_overlap_penalty(E_ideal, E_real)

    # -- Metric kernels ---------------------------------------------

    @staticmethod
    def _field_overlap_penalty_raw(E_ideal, E_real):
        """Return (1 - coupling_efficiency).  Returns 1.0 if either
        field is zero (worst case)."""
        num = abs(np.vdot(E_ideal.ravel(), E_real.ravel())) ** 2
        p_i = float(np.sum(np.abs(E_ideal) ** 2))
        p_r = float(np.sum(np.abs(E_real) ** 2))
        den = p_i * p_r
        if den < 1e-60:
            return 1.0
        overlap = float(num / den)
        return 1.0 - overlap

    def _field_overlap_penalty(self, E_ideal, E_real):
        return self.weight * self._field_overlap_penalty_raw(E_ideal, E_real)

    def _field_mse_penalty(self, E_ideal, E_real):
        """Power-normalised, global-phase-aligned, squared L2 of the
        field residual.  Roughly the "fraction of energy in the
        difference" when amplitude-normalised.

        R-17: reachable ONLY via the non-default ``match='field_mse'``,
        for which the audit grep-verified zero callers repo-wide -- so
        this kernel is NOT exercised by CI.  Kept (the metric is a
        legitimate documented choice, unlike the zero-caller flags
        REMOVED in v5.30), but validate your own numbers before
        trusting it in a merit sum."""
        p_i = float(np.sum(np.abs(E_ideal) ** 2))
        p_r = float(np.sum(np.abs(E_real) ** 2))
        if p_i < 1e-30 or p_r < 1e-30:
            return self.weight
        scale = np.sqrt(p_i / p_r)
        inner = np.vdot(E_ideal.ravel(), E_real.ravel())
        phase_align = (np.conj(inner) / abs(inner)) if abs(inner) > 1e-30 else 1.0 + 0.0j
        E_real_aligned = E_real * scale * phase_align
        mse = float(np.sum(np.abs(E_ideal - E_real_aligned) ** 2) / p_i)
        return self.weight * mse

    def _intensity_mse_penalty(self, E_ideal, E_real):
        """Phase-blind: compares |E|^2 patterns, normalised to equal
        total power.

        R-17: reachable ONLY via the non-default
        ``match='intensity_mse'`` (zero callers repo-wide) -- NOT
        exercised by CI.  See :meth:`_field_mse_penalty`."""
        I_i = np.abs(E_ideal) ** 2
        I_r = np.abs(E_real) ** 2
        p_i = float(np.sum(I_i))
        p_r = float(np.sum(I_r))
        if p_i < 1e-30 or p_r < 1e-30:
            return self.weight
        I_r_norm = I_r * (p_i / p_r)
        return self.weight * float(np.sum((I_i - I_r_norm) ** 2) / (p_i ** 2))

    def _intensity_overlap_penalty(self, E_ideal, E_real):
        """Phase-blind correlation of the two |E|^2 patterns.

        R-17: reachable ONLY via the non-default
        ``match='intensity_overlap'`` (zero callers repo-wide) -- NOT
        exercised by CI.  See :meth:`_field_mse_penalty`."""
        I_i = np.abs(E_ideal) ** 2
        I_r = np.abs(E_real) ** 2
        num = float(np.sum(I_i * I_r))
        den = np.sqrt(float(np.sum(I_i ** 2)) * float(np.sum(I_r ** 2)))
        if den < 1e-30:
            return self.weight
        return self.weight * (1.0 - num / den)

    # -- Convenience -------------------------------------------------

    @classmethod
    def single_lens(cls, focal_length, post_distance=None, **kwargs):
        """Shortcut for the single-lens drop-in replacement case.

        Generates ``ideal_elements`` = [thin_lens(f), propagate(z=f
        or post_distance)].  Equivalent real_elements is the default
        single-``_prescription_`` drop-in.

        Parameters
        ----------
        focal_length : float
            Ideal thin-lens focal length [m].
        post_distance : float, optional
            Propagation distance from the lens to the output plane
            [m].  Default: ``focal_length`` (i.e. evaluate at the
            paraxial focus).
        kwargs : forwarded to :meth:`__init__`.
        """
        post = float(focal_length) if post_distance is None else float(post_distance)
        ideal = [
            {'type': 'lens', 'f': float(focal_length)},
            {'type': 'propagate', 'z': post},
        ]
        real_elems = kwargs.pop('real_elements', None)
        if real_elems is None:
            real_elems = [
                {'type': '_prescription_'},
                {'type': 'propagate', 'z': post},
            ]
        return cls(ideal_elements=ideal,
                   real_elements=real_elems,
                   **kwargs)


class MatchTargetOPDMerit(MeritTerm):
    """Penalise deviation of the actual exit-pupil OPD from a
    user-supplied target OPD map (or callable returning one).

    The OPD map's pupil mask moves with an under-filled beam, so this
    merit steps as a design variable moves; measured sizes in the module
    docstring ("THE PUPIL MASK OF THE WAVEFRONT MERITS").

    Use this when you have a desired wavefront -- not necessarily a
    perfect sphere -- that the lens should produce at its exit pupil.
    Examples: matching a measured wavefront, copying an existing
    well-corrected design, or shaping a beam with a target phase
    profile.

    Parameters
    ----------
    target_opd : ndarray or callable
        - If ndarray (shape (Ny, Nx) matching the simulation grid):
          used directly.
        - If callable: called as ``target_opd(X, Y, prescription)``
          and expected to return an ndarray of OPD [m] over the
          pupil grid.  Useful when the target depends on the current
          prescription (e.g. "match a target with the same EFL").
    weight : float, default 1.0
    exclude_low_order : int, default 1
        Number of Zernike modes to remove from the residual before
        computing RMS.
    n_modes : int, default 21
    """

    needs_wave = True
    name = 'MatchTargetOPD'
    # I7: reads ctx.opd_map only (built from ctx.bfl), never
    # strehl_best / z_best / rms_radius_best -- so the 31-plane
    # through-focus scan is pure waste for this term.
    needs_focus_scan = False
    # S4-18/B3 native scale: 1.0 (contribution is waves^2, dimensionless).
    native_scale = 1.0

    def __init__(self, target_opd: Union[np.ndarray, Callable],
                 weight: float = 1.0,
                 exclude_low_order: int = 1,
                 n_modes: int = 21) -> None:
        self.target_opd = target_opd
        self.weight = float(weight)
        self.exclude_low_order = int(exclude_low_order)
        self.n_modes = int(n_modes)

    def evaluate(self, ctx: Any) -> float:
        if ctx.opd_map is None:
            return 0.0
        ap = ctx.prescription.get('aperture_diameter')
        if ap is None:
            return 0.0
        Ny, Nx = ctx.opd_map.shape
        x = (np.arange(Nx) - Nx / 2) * ctx.dx
        y = (np.arange(Ny) - Ny / 2) * ctx.dx
        X, Y = np.meshgrid(x, y)
        if callable(self.target_opd):
            target = np.asarray(self.target_opd(X, Y, ctx.prescription))
        else:
            target = np.asarray(self.target_opd)
        if target.shape != ctx.opd_map.shape:
            raise ValueError(
                f'target_opd shape {target.shape} does not match '
                f'opd_map shape {ctx.opd_map.shape}')
        diff = ctx.opd_map - target
        from ..analysis import zernike_decompose as _zd
        # R-6: raw OPD -- ``zernike_decompose`` masks non-finite samples
        # itself; zero-filling turns in-pupil vignetting into genuine
        # 0-waves OPD and flips the fitted coefficients' sign (see
        # MatchIdealThinLensMerit.evaluate for the measured numbers).
        try:
            coeffs, _ = _zd(diff, ctx.dx, ap, n_modes=self.n_modes)
        except (ValueError, RuntimeError, np.linalg.LinAlgError,
                ZeroDivisionError):
            return 0.0
        # v5.24.x (audit S4-18): shared higher-order-RMS quadrature.
        rms_waves = zernike_higher_order_rms_waves(
            coeffs, self.exclude_low_order, ctx.wavelength)
        return self.weight * rms_waves * rms_waves


class ZernikeCoefficientMerit(MeritTerm):
    """Penalise (or target) specific Zernike-mode coefficients of the
    actual exit-pupil OPD.

    The OPD map's pupil mask moves with an under-filled beam, so this
    merit steps as a design variable moves; measured sizes in the module
    docstring ("THE PUPIL MASK OF THE WAVEFRONT MERITS").

    Lets you express design intents like:
    - "Eliminate spherical aberration" -- target mode 12 (Z_4^0) = 0
    - "Allow some defocus but no tilt or coma" -- target tilts (1,2),
      vertical/horizontal coma (7,8), and trefoils (6,9) all = 0
    - "Match a measured aberration profile mode-by-mode"

    Parameters
    ----------
    targets : dict of {int: float}
        Map from OSA Zernike index to target coefficient [m].  Modes
        not in this dict are unconstrained.
    weight : float, default 1.0
    n_modes : int, default 21
        Number of modes to fit (must exceed max key in ``targets``).
    """

    needs_wave = True
    name = 'ZernikeCoefficient'
    # I7: reads ctx.opd_map only (built from ctx.bfl), never
    # strehl_best / z_best / rms_radius_best -- so the 31-plane
    # through-focus scan is pure waste for this term.
    needs_focus_scan = False
    # S4-18/B3 native scale: 1.0 (sum of (coeff_err/wavelength)^2 in
    # waves^2, dimensionless).
    native_scale = 1.0

    def __init__(self, targets: Dict[int, float],
                 weight: float = 1.0, n_modes: int = 21) -> None:
        self.targets = {int(j): float(v) for j, v in targets.items()}
        self.weight = float(weight)
        self.n_modes = max(int(n_modes), max(self.targets) + 1
                           if self.targets else int(n_modes))

    def evaluate(self, ctx: Any) -> float:
        if ctx.opd_map is None:
            return 0.0
        ap = ctx.prescription.get('aperture_diameter')
        if ap is None:
            return 0.0
        from ..analysis import zernike_decompose as _zd
        # R-6: raw OPD -- ``zernike_decompose`` masks non-finite samples
        # itself; zero-filling turns in-pupil vignetting into genuine
        # 0-waves OPD and flips the fitted coefficients' sign (see
        # MatchIdealThinLensMerit.evaluate for the measured numbers).
        try:
            coeffs, _ = _zd(ctx.opd_map, ctx.dx, ap, n_modes=self.n_modes)
        except (ValueError, RuntimeError, np.linalg.LinAlgError,
                ZeroDivisionError):
            return 0.0
        total = 0.0
        for j, target in self.targets.items():
            err_waves = (coeffs[j] - target) / ctx.wavelength
            total = total + err_waves * err_waves
        return self.weight * total


class LGAberrationMerit(MeritTerm):
    """Penalise specified Laguerre-Gaussian aberration-tensor channels
    via the closed-form modal asymptotic propagator (
    Section 7).

    Native scale (audit S4-18 / :class:`NormalizedMerit`): every channel is
    reported as ``|L|^2 / |L_ref(0, 0)|^2`` -- DIMENSIONLESS, referenced to
    the aberration-free twin of the same optic (v5.46, see
    ``strehl_branch``).  Before v5.46 it was the bare ``|L|^2``, which after
    the Van Vleck normalisation landed (audit Y2) is ~1e14 on a stock
    singlet: ``1 - |L|^2`` was then -4.79e+14, not a Strehl deficit.

    Each entry ``L_{(p, ell), n}(s_2^img)`` of the LG aberration tensor
    is the projection of the system's leading-order asymptotic
    image-plane field onto a named classical aberration channel:
    ``(0, 0)`` is piston/Strehl, ``(1, 0)`` is defocus, ``(2, 0)`` is
    primary spherical, ``(0, +-1)`` is tilt, ``(1, +-1)`` is coma,
    ``(0, +-2)`` is astigmatism, ``(0, +-3)`` is trefoil.  Driving a
    given ``|L_{(p, ell), 0}|^2`` to zero suppresses that aberration
    in the merit-function loop without invoking the wave leg.

    The merit is computed from a Chebyshev tensor-product fit of the
    prescription's canonical map ``Phi(s2, v2), s1(s2, v2)``
    -- a single fit drives all targeted
    aberration channels at all chosen field points.

    Parameters
    ----------
    targets : dict
        Map from output LG index ``(p, ell)`` to a float weight.  Each
        listed channel contributes ``|L_{(p, ell), 0}(s_2^img)|^2``
        times the entry weight -- EXCEPT ``(0, 0)``, which is the
        piston/Strehl AMPLITUDE channel and therefore contributes the
        Strehl DEFICIT ``1 - |L_{(0, 0), 0}|^2`` (OPT-1 / R-5; matches the
        JAX twin :func:`make_lg_aberration_merit_jax`).  Since
        ``design_optimize`` MINIMISES the merit, listing ``(0, 0)``
        MAXIMISES the on-axis Strehl, while listing any other channel
        SUPPRESSES that aberration.  Channels not listed are
        unconstrained.  Common targets:

            {(2, 0): 1.0, (1, 1): 1.0, (1, -1): 1.0, (0, 2): 1.0, (0, -2): 1.0}

        suppresses primary spherical, both coma orientations, and
        both astigmatism orientations.
    field_points : list of (float, float), optional
        Source-plane points [m] at which to evaluate the tensor.
        Default: a single on-axis point ``[(0.0, 0.0)]``.  Each field
        point's contribution is summed.
    image_points : list of (float, float), optional
        Image-plane evaluation points (one per field point).  If None,
        defaults to the chief-ray landing of each source point (which
        the merit evaluator finds via Newton).
    w_s, w_p : float
        Source-plane and pupil-plane Gaussian waists [m and direction
        cosine].  Defaults: ``w_s = 50e-6`` (50 um), ``w_p = 0.05``
        (50 mrad).
    w_o : float, optional
        Output Gaussian waist [m].  Default: derived per-pixel from
        the local complex beam matrix.
    fit_kwargs : dict, optional
        Additional keyword arguments passed to
        ``fit_canonical_polynomials``:  ``poly_order``,
        ``source_box_half``, ``pupil_box_half``, ``n_field``,
        ``n_pupil``, ``extract_linear_phase``, ``object_distance``.
    strehl_branch : {'sigma', 'closed_form'}, default 'sigma'
        Which ``aberration_tensor`` branch supplies ``L`` (v5.46, audit Y2
        follow-up).  Both divide by ``|L_ref(0, 0)|^2`` from the
        aberration-free twin
        (:func:`~lumenairy.propagators.asymptotic.aberration_free_reference_fit`),
        so both are dimensionless and both read EXACTLY 1.0 -- bit-for-bit,
        the same computation twice -- on an unaberrated optic.  They differ
        in whether that ratio behaves like a Strehl:

        * ``'sigma'`` (default) routes through the sigma-grid OVERLAP, which
          is a true mode overlap.  Measured on an f/2.5 N-BK7 plano-convex
          singlet with its cubic-and-higher pupil phase scaled by
          0 / 0.25 / 0.5 / 1 / 2 / 4: ``1.000000 / 0.902949 / 0.818530 /
          0.680291 / 0.489330 / 0.286701`` on an 8-mode request at the
          adaptive grid, and ``1.000000 / - / 0.811431 / 0.659170 /
          0.447292`` on this class's own 2-mode request at
          ``sigma_grid_n = 64`` -- monotone, in [0, 1], either way.  On the
          classic orientation pair: 0.815601 (curved side toward the source,
          25.8 waves of cubic+ phase) vs 0.731874 (flat side toward it,
          39.8 waves).  Cost: two tensor calls; the RATIO is insensitive to
          the grid (identical to 6 significant figures from
          ``sigma_grid_n = 32`` to 256, because numerator and reference
          alias together), so the cheap default below is not an accuracy
          compromise.  It is a Strehl ratio up to a small POSITIVE bias on a
          near-diffraction-limited chart -- the leading-order asymptotic
          evaluator does not conserve energy exactly -- measured 1.002838 on
          a plano-convex R1 = 500 mm / 4 mm singlet carrying only 1.36e-03
          waves of cubic+ pupil phase, and stable to 8 digits from
          ``sigma_grid_n`` 32 to 256, i.e. not a grid artefact.  So
          ``1 - coupling`` can be ~-3e-03 at best focus; it rises through
          +0.258 / +0.851 / +0.99994 as the image point walks 20 / 50 /
          100 um off the chief ray, which is the property a minimiser needs.
        * ``'closed_form'`` keeps the pure-``(0, 0)`` point-sampling branch
          the JAX twin :func:`make_lg_aberration_merit_jax` is restricted to.
          It is ~2x cheaper and is what the cross-backend parity pin
          compares -- but it is NOT a Strehl: a truncated leading-order
          saddle expansion does not conserve energy, and the same ratio
          RISES with aberration on the same two ladders (1.000000 ->
          1.024914 -> 1.095510; 1.024914 vs 1.033099).  Selecting it emits a
          ``RuntimeWarning`` saying so.
    sigma_grid_n : int or None, default 64
        ``sigma_grid_n`` forwarded to ``aberration_tensor`` on the
        ``'sigma'`` branch (``None`` = the library's adaptive default, which
        is ~14x more expensive here for no change in the ratio).
    weight : float, default 1.0
    name : str, optional

    See Also
    --------
    lumenairy.asymptotic.aberration_tensor :  raw tensor evaluator.
    SphericalSeidelMerit :  Seidel-coefficient-based primary-spherical
        merit (uses paraxial coefficients; LGAberrationMerit's full
        non-paraxial generalisation is preferred for high-NA work).
    """

    needs_wave = False
    name = 'LGAberration'

    def __init__(self, targets: Dict[Any, float],
                 field_points: Optional[Sequence[Any]] = None,
                 image_points: Optional[Sequence[Any]] = None,
                 w_s: float = 50e-6, w_p: float = 0.05,
                 w_o: Optional[float] = None,
                 fit_kwargs: Optional[Dict[str, Any]] = None,
                 strehl_branch: str = 'sigma',
                 sigma_grid_n: Optional[int] = 64,
                 weight: float = 1.0,
                 name: Optional[str] = None) -> None:
        if not targets:
            raise ValueError("LGAberrationMerit: targets dict is empty")
        if strehl_branch not in ('sigma', 'closed_form'):
            raise ValueError(
                f"LGAberrationMerit: strehl_branch must be 'sigma' or "
                f"'closed_form', got {strehl_branch!r}")
        self.strehl_branch = str(strehl_branch)
        self.sigma_grid_n = (None if sigma_grid_n is None
                             else int(sigma_grid_n))
        if self.strehl_branch == 'closed_form':
            import warnings as _w
            _w.warn(
                "LGAberrationMerit(strehl_branch='closed_form'): the pure "
                "(0, 0) point-sampling branch is a leading-order saddle "
                "value, and a truncated saddle expansion does not conserve "
                "energy -- its aberration-free-referenced coupling RISES "
                "with aberration (measured 1.000000 -> 1.024914 -> 1.095510 "
                "as the cubic+ pupil phase of an f/2.5 singlet is scaled by "
                "0 / 1 / 4), so 1 - coupling is a NEGATIVE departure, not a "
                "Strehl deficit, and minimising it rewards aberration.  It "
                "exists only for parity with make_lg_aberration_merit_jax, "
                "which has no sigma branch.  Use the default "
                "strehl_branch='sigma' for a merit (measured 1.000000 -> "
                "0.680291 -> 0.286701 on the same ladder).",
                RuntimeWarning, stacklevel=2)
        self.targets = {tuple(k): float(v) for k, v in targets.items()}
        if field_points is None:
            field_points = [(0.0, 0.0)]
        self.field_points = [tuple(p) for p in field_points]
        if image_points is None:
            self.image_points = None
        else:
            ips = list(image_points)
            if len(ips) != len(self.field_points):
                raise ValueError(
                    f"LGAberrationMerit: image_points length "
                    f"{len(ips)} must match field_points length "
                    f"{len(self.field_points)}")
            self.image_points = [tuple(p) for p in ips]
        self.w_s = float(w_s)
        self.w_p = float(w_p)
        self.w_o = None if w_o is None else float(w_o)
        self.fit_kwargs = dict(fit_kwargs) if fit_kwargs else {}
        self.weight = float(weight)
        if name is not None:
            self.name = str(name)

    def evaluate(self, ctx: Any) -> float:
        # Lazy import to avoid bootstrap cycles.
        from ..propagators.asymptotic import (
            aberration_free_reference_fit,
            aberration_tensor,
            fit_canonical_polynomials,
        )
        # Canonical-fit cache: when a CompositeMerit contains several
        # LGAberrationMerit terms with the same fit_kwargs (typical:
        # one term per emitter class -- centre / edge / corner -- all
        # using the same source/pupil sampling box), build the fit
        # once per merit eval and reuse across terms.  Cache lives
        # only for the lifetime of one ctx; the next merit_fn(x) call
        # gets a fresh context.  Audit perf #2 (3.5.5).
        try:
            cache = ctx._canonical_fit_cache
        except AttributeError:
            cache = None
        # Hash key: wavelength + repr of sorted fit_kwargs items.
        # repr() handles nested dicts (e.g. surface_diffraction).
        # Different field_points with the SAME fit_kwargs share the
        # fit -- the fit is purely a property of (prescription,
        # wavelength, fit_kwargs); field_points are evaluation points
        # within the fit's domain.
        cache_key = None
        if cache is not None:
            try:
                cache_key = (float(ctx.wavelength),
                             repr(sorted(self.fit_kwargs.items(),
                                         key=lambda kv: kv[0])))
            except (TypeError, ValueError, AttributeError):
                # Unhashable / unsortable fit_kwargs (rare -- user
                # passed a non-stringifiable value).  Skip caching.
                cache_key = None
        if cache_key is not None and cache_key in cache:
            fit = cache[cache_key]
            if fit is None:
                # Previous attempt at this fit failed; short-circuit
                # to the same penalty.
                return 1e20
        else:
            try:
                fit = fit_canonical_polynomials(
                    ctx.prescription,
                    wavelength=ctx.wavelength,
                    **self.fit_kwargs,
                )
            except (ValueError, RuntimeError, ZeroDivisionError, KeyError,
                    np.linalg.LinAlgError, IndexError, AttributeError,
                    TypeError):
                # If the fit can't be built (e.g., aperture clipping
                # kills too many rays for the current prescription),
                # assign a large penalty so the optimiser steers away.
                if cache_key is not None and cache is not None:
                    cache[cache_key] = None
                return 1e20
            if cache_key is not None and cache is not None:
                cache[cache_key] = fit

        # The output modes are exactly the target keys, plus (0, 0)
        # for piston (always useful diagnostically).
        target_keys = list(self.targets.keys())
        output_modes = list(set([(0, 0)] + target_keys))
        # v5.46: the 'sigma' branch needs at least one non-(0, 0) output mode
        # to engage (``aberration_tensor`` routes a pure [(0, 0)] request to
        # the closed form).  (1, 0) is the cheapest extra mode and is the
        # first defocus channel, so it costs one column of L, not a second
        # grid.
        tensor_kwargs: Dict[str, Any] = {}
        if self.strehl_branch == 'sigma':
            if all(tuple(k) == (0, 0) for k in output_modes):
                output_modes = output_modes + [(1, 0)]
            if self.sigma_grid_n is not None:
                tensor_kwargs['sigma_grid_n'] = int(self.sigma_grid_n)
        fit_ref = aberration_free_reference_fit(fit)

        # The aberration-free reference is a pure function of (fit, s2_image,
        # source_point, w_s, w_p, w_o, branch, sigma grid), so it rides in the
        # SAME per-context cache the canonical fit uses.  A CompositeMerit
        # with several LGAberrationMerit terms on one fit -- the common "one
        # term per emitter class" layout -- then pays for the reference ONCE
        # per (fit, field point) instead of once per term, and so does a
        # repeated evaluation inside one context. Measured on an f/2.5 N-BK7
        # plano-convex singlet, three terms sharing
        # one fit: 4.17 s -> 1.51 s for the composite (the first term still
        # pays both calls).  ``ref_cache_key`` is None whenever the fit itself
        # was uncacheable, so the two stay consistent.
        #
        # The reference is requested on a FIXED minimal mode set rather than
        # on this term's ``output_modes``: only its (0, 0) entry is ever read,
        # and pinning the request makes every channel of every term on the
        # same optic divide by the SAME constant -- which is what lets a
        # CompositeMerit compare its channels at all -- as well as letting one
        # cached reference serve every term.
        ref_modes = ([(0, 0), (1, 0)] if self.strehl_branch == 'sigma'
                     else [(0, 0)])

        def _reference_tensor(src, w_o_used):
            ref_key = None
            if cache_key is not None and cache is not None:
                ref_key = ('lg_ref', cache_key, tuple(src),
                           float(self.w_s), float(self.w_p),
                           None if w_o_used is None else float(w_o_used),
                           self.strehl_branch, self.sigma_grid_n)
                if ref_key in cache:
                    return cache[ref_key]
            out = aberration_tensor(
                fit_ref,
                s2_image=(fit.s2x_centre, fit.s2y_centre),
                source_point=src,
                source_modes=[(0, 0)],
                pupil_modes=[(0, 0)],
                output_modes=ref_modes,
                w_s=self.w_s, w_p=self.w_p, w_o=w_o_used,
                **tensor_kwargs,
            )
            if ref_key is not None:
                cache[ref_key] = out
            return out

        total = 0.0
        for ifp, src in enumerate(self.field_points):
            if self.image_points is None:
                # Use the nominal chief-ray landing computed from the
                # paraxial back-map at v2_centre = 0.  fit's s2_centre/
                # halfrange box is centered on the actual landing
                # distribution, so s2_centre is a good chief estimate.
                s2_img = (fit.s2x_centre, fit.s2y_centre)
            else:
                s2_img = self.image_points[ifp]
            try:
                tensor = aberration_tensor(
                    fit,
                    s2_image=s2_img,
                    source_point=src,
                    source_modes=[(0, 0)],
                    pupil_modes=[(0, 0)],
                    output_modes=output_modes,
                    w_s=self.w_s, w_p=self.w_p, w_o=self.w_o,
                    **tensor_kwargs,
                )
                # The same evaluation on the aberration-free twin, with the
                # SAME w_o, so every dimensional factor (the Van Vleck weight
                # sqrt(|det J|)/lam, N_s, N_p, N_o, pi/sqrt(det M)) cancels in
                # the ratio and what is left is a pure coupling.
                #
                # The reference is evaluated at the twin's OWN chief-ray
                # landing, not at ``s2_img``: a Strehl ratio is referenced to
                # the DIFFRACTION-LIMITED PEAK, so walking the image point off
                # the chief ray has to LOWER it.  Referencing at ``s2_img``
                # instead divides the off-point falloff out of both sides and
                # leaves the merit blind to image-point placement -- measured
                # -2.84e-03 / -2.98e-03 / -3.77e-03 / -1.05e-02 at
                # dy = 0 / 20 / 50 / 100 um, i.e. FALLING as the aberration
                # grows, which is the OPT-1 descent-direction defect again.
                # With ``image_points=None`` (the default) the two points
                # coincide, ``fit_ref is fit`` for an unaberrated optic, and
                # the two calls are then bit-identical -> ratio exactly 1.0.
                tensor_ref = _reference_tensor(src, tensor.w_o)
            except (ValueError, RuntimeError, ZeroDivisionError, KeyError,
                    np.linalg.LinAlgError, IndexError, AttributeError,
                    TypeError):
                # Aberration tensor evaluation can diverge on
                # singular pupil sums or out-of-domain field points;
                # max-penalty so the optimizer steers away.
                return 1e20
            # Index of each target in output_modes
            idx_map = {m: i for i, m in enumerate(output_modes)}
            _ref = complex(tensor_ref.L[ref_modes.index((0, 0)), 0])
            ref_sq = _ref.real * _ref.real + _ref.imag * _ref.imag
            if not np.isfinite(ref_sq) or ref_sq <= 0.0:
                # The aberration-free reference vanished -- the ratio is
                # undefined, so steer the optimiser away rather than
                # returning an arbitrary number.
                return 1e20
            # The reference is only a REFERENCE SPHERE when the pupil phase
            # it removes is a perturbation.  On a chart whose v2-cubic-and-
            # higher content is thousands of waves -- reachable with a finite
            # ``object_distance`` and a wide ``pupil_box_half`` -- zeroing it
            # builds a DIFFERENT optic whose focus is somewhere else, the
            # reference coupling collapses, and the ratio stops being a
            # Strehl ratio.  Measured on the validation suite's 51.5 mm
            # singlet at object_distance = 200 mm, pupil_box_half = 0.02:
            # 4.206e+05 waves removed, |L_ref(0,0)|^2 = 6.16e-10 against
            # |L(0,0)|^2 = 0.799, i.e. a coupling of 1.30e+09.  Say so once
            # rather than report that as a Strehl.
            _c00 = complex(tensor.L[idx_map[(0, 0)], 0])
            _cpl00 = (_c00.real * _c00.real
                      + _c00.imag * _c00.imag) / ref_sq
            if (not np.isfinite(_cpl00)) or _cpl00 > 10.0:
                import warnings as _w
                _removed = float(np.sum(np.abs(np.asarray(
                    [c for c, k in zip(np.asarray(fit.coef_phi),
                                       fit.multi_indices)
                     if (k[2] + k[3]) >= 3]))))
                _w.warn(
                    f"LGAberrationMerit: the aberration-free reference "
                    f"coupling |L(0,0)/L_ref(0,0)|^2 = {_cpl00:.3e} is far "
                    f"outside [0, 1], so the reported channels are NOT "
                    f"Strehl-normalised on this chart.  The reference zeroes "
                    f"{_removed:.3e} waves of cubic-and-higher pupil phase, "
                    f"which is not a reference-sphere perturbation but a "
                    f"different optic -- its focus moves and its coupling "
                    f"collapses.  The channels are still mutually consistent "
                    f"and still monotone in aberration, so an optimiser "
                    f"behaves; only the SCALE is meaningless.  Narrow "
                    f"fit_kwargs['pupil_box_half'] (or raise poly_order) so "
                    f"the fit's high-order pupil phase is a few waves, not "
                    f"thousands.",
                    RuntimeWarning, stacklevel=2)
            for (p, ell), wgt in self.targets.items():
                try:
                    i = idx_map[(p, ell)]
                except KeyError:
                    continue
                val = complex(tensor.L[i, 0])
                mag_sq = (val.real * val.real + val.imag * val.imag) / ref_sq
                if (p, ell) == (0, 0):
                    # OPT-1 (AUDIT_OPTIMIZE_MERITS) / R-5
                    # (AUDIT_ADVERSARIAL_CODEBASE_2026_07_25): the (0, 0)
                    # channel is the leading STREHL AMPLITUDE -- |L|^2 -> 1
                    # for a perfect system and -> 0 as aberration grows.  So
                    # the (0, 0) contribution must be the Strehl DEFICIT
                    # ``1 - |L|^2`` (0 for a perfect system, growing with
                    # aberration), NOT ``|L|^2``: ``design_optimize``
                    # MINIMISES the weighted merit sum, so ``|L|^2``
                    # itself would drive the design toward
                    # |Strehl| = 0 (MAXIMUM aberration).  The JAX twin
                    # ``make_lg_aberration_merit_jax`` carries the same
                    # form (jax_merits.py: ``piston_weight *
                    # (1 - |res|^2)``); the two agree numerically on
                    # the (0, 0) target.  Every OTHER (p, ell) channel
                    # keeps ``|L|^2`` -- driving a named aberration
                    # channel to zero IS the intent there.
                    #
                    # ``mag_sq`` is ``|L|^2 / |L_ref(0,0)|^2``,
                    # dimensionless and exactly 1.0 on an
                    # aberration-free optic, so ``1 - mag_sq`` is a real
                    # deficit in [0, 1] on the default 'sigma' branch.
                    # The bare ``|L|^2`` is NOT a Strehl ratio -- it
                    # measures 4.79e+14 on the stock singlet after the
                    # Van Vleck normalisation (audit Y2) and 3.2e-03
                    # before it; that number only LOOKED like one
                    # because the missing lambda*sqrt(|det J|) (a
                    # LENGTH) cancelled the closed-form branch's
                    # 1/length^2 by dimensional accident.
                    total = total + wgt * (1.0 - mag_sq)
                else:
                    total = total + wgt * mag_sq

        return self.weight * total


# =========================================================================
# Composite / Callable / Chromatic helpers
# =========================================================================

class CompositeMerit(MeritTerm):
    """Combine multiple sub-merits into one weighted sum.

    Useful for composing a complex objective from simpler pieces,
    or for grouping merits that share an expensive intermediate
    (e.g., the Zernike decomposition of the exit-pupil OPD).
    """

    name = 'Composite'

    def __init__(self, sub_merits: Sequence[MeritTerm],
                 weight: float = 1.0) -> None:
        self.sub_merits = list(sub_merits)
        self.weight = float(weight)
        self.needs_wave = any(m.needs_wave for m in self.sub_merits)
        # I7: a composite needs the focus scan iff any wave sub-merit does.
        self.needs_focus_scan = any(
            getattr(m, 'needs_focus_scan', True)
            for m in self.sub_merits if getattr(m, 'needs_wave', False))

    def evaluate(self, ctx: Any) -> float:
        s = 0.0
        for m in self.sub_merits:
            s = s + m.evaluate(ctx)
        return self.weight * s


class CallableMerit(MeritTerm):
    """Generic merit term that delegates to a user-supplied callable.

    Use for one-off custom objectives that don't fit the prebuilt
    classes:

        def my_merit(ctx):
            # ctx.efl, ctx.bfl, ctx.seidel, ctx.E_exit, ctx.opd_map,
            # ctx.strehl_best, ctx.rms_radius_best, ctx.prescription, ...
            return some_scalar

        merit = CallableMerit(my_merit, weight=1.0, needs_wave=True)
    """

    name = 'Callable'

    def __init__(self, fn: Callable, weight: float = 1.0,
                 needs_wave: bool = False,
                 name: Optional[str] = None) -> None:
        self.fn = fn
        self.weight = float(weight)
        self.needs_wave = bool(needs_wave)
        if name is not None:
            self.name = name

    def evaluate(self, ctx: Any) -> float:
        return self.weight * float(self.fn(ctx))


class NormalizedMerit(MeritTerm):
    """Opt-in scale-aware wrapper that rescales a merit term to a common
    dimensionless scale.

    The built-in merit families evaluate on
    WILDLY different native scales -- a focal-length penalty is
    dimensionless (or dioptre^2 in the afocal case), a spot-size penalty
    is absolute m^2 (~1e-10 for a micron spot), a thickness constraint is
    m^2 (~1e-6 for a mm gap).  Summing them in one merit forces the user
    to pre-compensate ~1e12 in the weights.  This wrapper divides a term's
    contribution by a characteristic ``scale`` so every wrapped family
    lands near ``O(weight)`` at its reference deviation::

        contribution = inner.evaluate(ctx) / scale

    **This is strictly OPT-IN.**  An unwrapped merit term is unaffected
    (the ``design_optimize`` default path does not wrap anything);
    wrapping is a deliberate choice that re-bases the weight calibration
    onto the common dimensionless scale, so re-tune weights when you
    adopt it.

    Parameters
    ----------
    inner : MeritTerm
        The merit term to rescale.
    scale : float, optional
        Positive divisor in the inner family's native squared units.  When
        ``None`` (default) the wrapper reads ``inner.native_scale`` -- set
        for the config-derived families (spot / thickness / BFL: the
        target value squared) and the dimensionless families (== 1.0).
        Families whose native scale is genuinely reference-less leave
        ``native_scale = None`` and REQUIRE an explicit ``scale=``.

    Native scales of the built-in families (the value to divide by):

    ==============================  =========================================
    family                          native scale
    ==============================  =========================================
    FocalLengthMerit(target>0)      1.0  (dimensionless fractional-EFL err^2)
    FocalLengthMerit(target==0)     dioptre^2 -- reference-less, pass scale=
    BackFocalLengthMerit            as FocalLengthMerit
    StrehlMerit                     1.0  (dimensionless Strehl-deficit^2)
    RMSWavefrontMerit               1.0  (waves^2)
    MatchIdealThinLensMerit         1.0  (waves^2)
    MatchTargetOPDMerit             1.0  (waves^2)
    ZernikeCoefficientMerit         1.0  (waves^2, summed over targets)
    MaxFNumberMerit                 1.0  (dimensionless f/# excess^2)
    SpotSizeMerit                   max_rms_radius^2  [m^2]
    MinThicknessMerit               min_thickness^2   [m^2]
    MaxThicknessMerit               max_thickness^2   [m^2]
    MinBackFocalLengthMerit         min_bfl^2         [m^2]
    SphericalSeidelMerit            S_I^2 -- reference-less, pass scale=
    ChromaticFocalShiftMerit        (delta EFL)^2 [m^2] -- pass scale=
    LGAberrationMerit               |L|^2 -- reference-less, pass scale=
    MatchIdealSystemMerit           field-residual -- reference-less, scale=
    ==============================  =========================================

    Notes
    -----
    ``needs_wave`` / ``needs_ray`` / ``weight`` are forwarded from
    ``inner`` so the driver's wave/ray-leg gating is unchanged.  The
    wrapper is a plain ``MeritTerm``: an ``isinstance``-based special-case
    in the driver (the JAX-gradient routing, the ``MultiWavelengthMerit`` /
    ``MultiFieldMerit`` / ``ToleranceAwareMerit`` propagator warning) does
    NOT see through it, so wrap the leaf scalar merits rather than those
    wrapper merits.
    """

    name = 'Normalized'

    def __init__(self, inner: MeritTerm,
                 scale: Optional[float] = None) -> None:
        if not isinstance(inner, MeritTerm):
            raise TypeError(
                f"NormalizedMerit: inner must be a MeritTerm, got "
                f"{type(inner).__name__}.")
        self.inner = inner
        if scale is None:
            scale = getattr(inner, 'native_scale', None)
            if scale is None:
                raise ValueError(
                    f"NormalizedMerit: {type(inner).__name__} has no auto "
                    f"native scale (it is reference-less); pass an explicit "
                    f"scale= (see the NormalizedMerit native-scale table).")
        scale = float(scale)
        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError(
                f"NormalizedMerit: scale must be a positive finite float, "
                f"got {scale}.")
        self.scale = scale
        # Forward scheduling flags + weight so the driver behaves as if the
        # inner term were used directly (only the magnitude is rescaled).
        self.weight = float(getattr(inner, 'weight', 1.0))
        self.needs_wave = bool(getattr(inner, 'needs_wave', False))
        self.needs_ray = bool(getattr(inner, 'needs_ray', True))
        # I7: forward the focus-scan requirement from the wrapped merit.
        self.needs_focus_scan = bool(
            getattr(inner, 'needs_focus_scan', True))
        self.name = f'Normalized({getattr(inner, "name", "Merit")})'

    def evaluate(self, ctx: Any) -> float:
        return self.inner.evaluate(ctx) / self.scale


class ChromaticFocalShiftMerit(MeritTerm):
    """Penalise focal-length variation across wavelengths.

    Native scale (audit S4-18 / :class:`NormalizedMerit`): the squared
    EFL peak-to-valley spread, absolute ``m^2`` -- reference-less (depends
    on the EFL magnitude), so wrap with an explicit
    ``NormalizedMerit(..., scale=)``.

    4.10.2: this term is now self-contained.  Pass the wavelengths
    explicitly at construction.  Pre-4.10.2 it depended on
    ``ctx.efls_per_wavelength`` being populated as a SIDE EFFECT of
    a prior ``MultiWavelengthMerit.evaluate()`` call earlier in the
    merit-term list -- if the ordering put this term first, the
    constraint silently disabled.

    Parameters
    ----------
    wavelengths : sequence of float, optional
        Wavelengths [m] to evaluate the EFL at.  When ``None`` falls
        back to the pre-4.10.2 behaviour of reading
        ``ctx.efls_per_wavelength`` (which requires a
        ``MultiWavelengthMerit`` to populate it earlier in the term
        list).
    """

    needs_wave = False
    name = 'ChromaticFocalShift'

    def __init__(self, weight: float = 1.0,
                 wavelengths: Optional[Sequence[float]] = None) -> None:
        self.weight = float(weight)
        self.wavelengths = ([float(w) for w in wavelengths]
                            if wavelengths is not None else None)

    def evaluate(self, ctx: Any) -> float:
        if self.wavelengths is not None:
            # 4.10.2: self-contained per-wavelength EFL evaluation.
            from ..raytrace import surfaces_from_prescription, system_abcd
            efls = []
            for wl in self.wavelengths:
                try:
                    surfs = surfaces_from_prescription(ctx.prescription)
                    _, efl, _, _ = system_abcd(surfs, wl)
                    if np.isfinite(efl):
                        efls.append(float(efl))
                except (ValueError, RuntimeError, ZeroDivisionError,
                        KeyError, np.linalg.LinAlgError, IndexError,
                        AttributeError, TypeError):
                    # EFL unobtainable at this wavelength (degenerate
                    # ABCD / missing glass entry); drop from the
                    # spread accumulator.
                    pass
            if len(efls) < 2:
                return 0.0
            pv = max(efls) - min(efls)
            return self.weight * pv * pv
        # Legacy fallback: read context-attached EFLs.
        if (getattr(ctx, 'efls_per_wavelength', None) is None
                or len(ctx.efls_per_wavelength) < 2):
            return 0.0
        pv = (np.max(ctx.efls_per_wavelength)
              - np.min(ctx.efls_per_wavelength))
        return self.weight * pv * pv


# =========================================================================
# Constraint-style merits (geometric, fast)
# =========================================================================

def _thickness_slot_is_air(surfaces: Any, i: int) -> bool:
    """True iff the ``i``-th thickness gap sits in air / vacuum.

    v5.24.x (audit S4-18 dedup): the single implementation of the
    glass-vs-air classification shared by :class:`MinThicknessMerit` and
    :class:`MaxThicknessMerit`.  The gap's medium is the ``glass_after``
    of the ``i``-th surface (the material the ``i``-th thickness sits in);
    a missing surface, or a ``glass_after`` in {air, vacuum, empty},
    counts as air.  The classification is byte-identical to the pre-dedup
    inline logic in ``MinThicknessMerit`` (the ``None`` sentinel in the
    membership tuple is retained verbatim; it is unreachable given the
    ``isinstance(glass, str)`` guard but kept for exact parity).
    """
    glass = 'air'
    if i < len(surfaces):
        surf = surfaces[i]
        glass = (surf.get('glass_after', 'air')
                  if isinstance(surf, dict)
                  else getattr(surf, 'glass_after', 'air'))
    return isinstance(glass, str) and glass.lower() in (
        'air', 'vacuum', '', None)


class MinThicknessMerit(MeritTerm):
    """Penalise any GLASS thickness below a minimum.

    ``contribution = weight * sum_glass_thicknesses max(0, min_t - t_i)^2``

    4.10: only glass thicknesses count; air gaps are skipped.  Pre-4.10
    iterated every entry in ``prescription['thicknesses']`` which
    included air gaps that legitimately need to be small (e.g. cemented
    interfaces, near-zero gap between two surfaces).

    Parameters
    ----------
    min_thickness : float
        Minimum acceptable GLASS thickness [m].  Use
        ``MinAirGapMerit`` (if added) for air-gap constraints.
    weight : float
    include_air : bool, optional
        Set True to restore the pre-4.10 behaviour and also penalise
        small air gaps.  Default False.

    Native scale (audit S4-18 / :class:`NormalizedMerit`): absolute
    ``min_thickness^2`` [m^2]; :class:`NormalizedMerit` auto-resolves it
    from the configured ``min_thickness``.
    """

    needs_wave = False
    name = 'MinThickness'

    def __init__(self, min_thickness: float = 1e-3,
                 weight: float = 1.0,
                 include_air: bool = False) -> None:
        self.min_thickness = float(min_thickness)
        self.weight = float(weight)
        self.include_air = bool(include_air)
        # S4-18/B3: the min-thickness target squared is the natural scale.
        self.native_scale = (self.min_thickness ** 2
                             if self.min_thickness > 0.0 else None)

    def evaluate(self, ctx: Any) -> float:
        thicknesses = ctx.prescription.get('thicknesses', [])
        surfaces = ctx.prescription.get('surfaces', [])
        total = 0.0
        for i, t in enumerate(thicknesses):
            if not self.include_air and _thickness_slot_is_air(surfaces, i):
                # Shared glass/air classification (the
                # :class:`MaxThicknessMerit` sibling uses the same helper).
                continue
            deficit = max(0.0, self.min_thickness - float(t))
            total = total + deficit * deficit
        return self.weight * total


class MaxThicknessMerit(MeritTerm):
    """Penalise any GLASS thickness above a maximum.

    Only glass thicknesses count; air gaps are skipped, matching the
    documented intent ("glass thickness") and the
    :class:`MinThicknessMerit` sibling.  Counting every entry in
    ``prescription['thicknesses']`` would penalise a large object- or
    image-space air gap, which is not a manufacturability constraint on
    the glass (docs/history/lumenairy.optimize.merit_terms.md).

    Parameters
    ----------
    max_thickness : float
        Maximum acceptable GLASS thickness [m].
    weight : float
    include_air : bool, optional
        Set True to also penalise large air gaps.  Default False.

    Native scale (audit S4-18 / :class:`NormalizedMerit`): absolute
    ``max_thickness^2`` [m^2]; :class:`NormalizedMerit` auto-resolves it
    from the configured ``max_thickness``.
    """

    needs_wave = False
    name = 'MaxThickness'

    def __init__(self, max_thickness: float = 20e-3,
                 weight: float = 1.0,
                 include_air: bool = False) -> None:
        self.max_thickness = float(max_thickness)
        self.weight = float(weight)
        self.include_air = bool(include_air)
        self.native_scale = (self.max_thickness ** 2
                             if self.max_thickness > 0.0 else None)

    def evaluate(self, ctx: Any) -> float:
        thicknesses = ctx.prescription.get('thicknesses', [])
        surfaces = ctx.prescription.get('surfaces', [])
        total = 0.0
        for i, t in enumerate(thicknesses):
            if not self.include_air and _thickness_slot_is_air(surfaces, i):
                continue
            excess = max(0.0, float(t) - self.max_thickness)
            total = total + excess * excess
        return self.weight * total


def edge_thickness(prescription: Dict[str, Any], slot: int,
                   semi_diameter: Optional[float] = None) -> float:
    """Edge thickness [m] of the glass in gap ``slot`` of ``prescription``.

    ``t_edge = t_centre + sag(R2, k2, h) - sag(R1, k1, h)`` evaluated at the
    clear semi-diameter ``h``, where surface 1 bounds the gap on the entry
    side and surface 2 on the exit side.

    Sign convention check (the case the audit's probe list flags): for a
    BICONVEX element ``R1 > 0`` so ``sag(R1, h) > 0`` and ``R2 < 0`` so
    ``sag(R2, h) < 0`` -- both terms shrink the edge below the centre
    thickness, which is right.  For a CONCAVE-FIRST MENISCUS (``R1 < 0``,
    ``R2 < 0``) the two sags have the same sign and partly cancel, so the
    edge can be thicker than the centre -- also right, and exactly the case
    a formula written as ``t_c - |sag1| - |sag2|`` gets wrong.

    Parameters
    ----------
    prescription : dict
        Any prescription carrying ``surfaces`` and ``thicknesses``.
    slot : int
        Index into ``thicknesses`` (the gap AFTER ``surfaces[slot]``).
    semi_diameter : float, optional
        Radial height at which to evaluate [m].  Defaults to the smaller
        of the two bounding surfaces' ``semi_diameter``, else half the
        prescription's ``aperture_diameter``.

    Returns
    -------
    float
        Edge thickness [m].  ``nan`` when the slot or the height cannot
        be resolved.

    Notes
    -----
    I7 (AUDIT_ADVERSARIAL_EXHAUSTIVE 2026-09-11): before v5.46 nothing in
    the library computed an edge thickness -- ``MinThicknessMerit`` /
    ``MaxThicknessMerit`` constrain the CENTRE thickness only, while their
    "minimum acceptable GLASS thickness" docstring reads as
    manufacturability coverage.  Edge thickness is the constraint an
    unconstrained radius optimisation violates first (a strongly biconvex
    or steeply aspheric element goes knife-edged long before its centre
    thins), which is why every commercial code ships it (``ETGT``/``ETVA``
    in OpticStudio, ``ETH`` in CODE V).
    """
    from ..elements.lenses import surface_sag_general
    surfaces = prescription.get('surfaces') or []
    thicknesses = prescription.get('thicknesses') or []
    if slot < 0 or slot >= len(thicknesses) or slot + 1 >= len(surfaces):
        return float('nan')
    s1, s2 = surfaces[slot], surfaces[slot + 1]
    if semi_diameter is None:
        cands = [s.get('semi_diameter') for s in (s1, s2)]
        cands = [float(c) for c in cands
                 if c is not None and np.isfinite(c) and float(c) > 0.0]
        if cands:
            semi_diameter = min(cands)
        else:
            ap = prescription.get('aperture_diameter')
            if ap is None or not np.isfinite(ap):
                return float('nan')
            semi_diameter = 0.5 * float(ap)
    # 1-element 1-D array, not a 0-d scalar: ``surface_sag_general`` writes
    # through ``out=`` so it needs a real ndarray buffer.
    h_sq = np.array([float(semi_diameter) ** 2], dtype=np.float64)
    sag1 = float(surface_sag_general(
        h_sq, s1.get('radius', float('inf')),
        float(s1.get('conic', 0.0) or 0.0), s1.get('aspheric_coeffs'))[0])
    sag2 = float(surface_sag_general(
        h_sq.copy(), s2.get('radius', float('inf')),
        float(s2.get('conic', 0.0) or 0.0), s2.get('aspheric_coeffs'))[0])
    return float(thicknesses[slot]) + sag2 - sag1


class MinEdgeThicknessMerit(MeritTerm):
    """Penalise any GLASS element whose EDGE thickness falls below a minimum.

    ``contribution = weight * sum_glass_slots max(0, min_edge - t_edge_i)^2``

    The edge thickness is ``t_c + sag(R2, k2, h) - sag(R1, k1, h)`` at the
    clear semi-diameter ``h`` -- see :func:`edge_thickness` for the sign
    convention and the meniscus case.  A negative result means a knife edge
    (the surfaces have already crossed), which the quadratic penalty
    punishes hard.  A slot whose edge thickness is not finite -- one of its
    surfaces does not reach ``h`` at all, so there is no edge -- is scored as
    a MAXIMAL violation (``deficit = min_edge``) rather than skipped, so an
    optimiser is pushed away from that geometry instead of being rewarded for
    reaching it.

    I7 (AUDIT_ADVERSARIAL_EXHAUSTIVE 2026-09-11): the library had no edge
    constraint at all -- ``MinThicknessMerit`` / ``MaxThicknessMerit``
    constrain the CENTRE thickness, and a repo-wide grep for
    ``edge_thickness|EdgeThickness|edge thickness`` hit only two incidental
    comments.  This is the constraint an unconstrained radius optimisation
    violates first.

    Parameters
    ----------
    min_edge : float, default 0.5e-3
        Minimum acceptable edge thickness [m].  Typical shop minima are
        0.5-1.0 mm for a 25 mm element.
    weight : float
    semi_diameter : float, optional
        Evaluate at this height [m] instead of the per-surface /
        aperture-derived default.
    include_air : bool, default False
        Also constrain AIR gaps (the air-space equivalent is the
        clearance between two elements' rims).

    Native scale (audit S4-18 / :class:`NormalizedMerit`): absolute
    ``min_edge^2`` [m^2].

    Examples
    --------
    >>> import lumenairy as la
    >>> rx = la.make_singlet(25e-3, -25e-3, 3e-3, 'N-BK7', aperture=25e-3)
    >>> m = la.MinEdgeThicknessMerit(min_edge=1e-3)   # doctest: +SKIP
    """

    needs_wave = False
    needs_ray = False
    name = 'MinEdgeThickness'

    def __init__(self, min_edge: float = 0.5e-3,
                 weight: float = 1.0,
                 semi_diameter: Optional[float] = None,
                 include_air: bool = False) -> None:
        if not np.isfinite(min_edge):
            raise ValueError(
                f"MinEdgeThicknessMerit: min_edge must be finite, "
                f"got {min_edge!r}")
        if semi_diameter is not None and not (
                np.isfinite(semi_diameter) and semi_diameter > 0):
            raise ValueError(
                f"MinEdgeThicknessMerit: semi_diameter must be finite and "
                f"> 0 when given, got {semi_diameter!r}")
        self.min_edge = float(min_edge)
        self.weight = float(weight)
        self.semi_diameter = (None if semi_diameter is None
                              else float(semi_diameter))
        self.include_air = bool(include_air)
        self.native_scale = (self.min_edge ** 2
                             if self.min_edge > 0.0 else None)

    def evaluate(self, ctx: Any) -> float:
        pres = ctx.prescription
        surfaces = pres.get('surfaces', [])
        thicknesses = pres.get('thicknesses', [])
        total = 0.0
        for i in range(len(thicknesses)):
            if not self.include_air and _thickness_slot_is_air(surfaces, i):
                continue
            t_edge = edge_thickness(pres, i, self.semi_diameter)
            if not np.isfinite(t_edge):
                # VERIFY-A10 (V3): a non-finite edge means the slot has no
                # edge to measure -- ``surface_sag_general`` returns NaN
                # outside the conic domain, i.e. one of the two surfaces does
                # not reach the clear semi-diameter (R < h on a sphere, or a
                # hyperbolic / oblate conic that ends before the rim).  That
                # is a geometry an optimiser must be pushed AWAY from, so it
                # counts as a maximal violation, not as "satisfied".
                # Skipping it scored such an element 0.0 -- the same
                # reward-the-failure shape S4-5 fixed for a NaN
                # ``strehl_best`` in ``driver.py``, where a degenerate wave
                # leg is coerced to 0.0 so it is PENALISED.
                deficit = self.min_edge
            else:
                deficit = max(0.0, self.min_edge - t_edge)
            total = total + deficit * deficit
        return self.weight * total


class MinBackFocalLengthMerit(MeritTerm):
    """Penalise BFL below a minimum (e.g. to keep clearance for
    a sensor package).

    Native scale (audit S4-18 / :class:`NormalizedMerit`): absolute
    ``min_bfl^2`` [m^2]; auto-resolved from the configured ``min_bfl``.
    """

    needs_wave = False
    name = 'MinBFL'

    def __init__(self, min_bfl: float = 5e-3,
                 weight: float = 1.0) -> None:
        self.min_bfl = float(min_bfl)
        self.weight = float(weight)
        self.native_scale = (self.min_bfl ** 2
                             if self.min_bfl > 0.0 else None)

    def evaluate(self, ctx: Any) -> float:
        # 4.10: ctx.bfl is set to the sentinel 1e9 when the ray leg
        # fails.  Pre-4.10 deficit = max(0, min_bfl - 1e9) = 0, so
        # invalid prescriptions silently scored as "satisfies clearance".
        # Penalise them with a large finite value instead.
        if not ctx_is_valid(ctx, 'bfl'):
            return self.weight * (self.min_bfl ** 2)
        deficit = max(0.0, self.min_bfl - ctx.bfl)
        return self.weight * deficit * deficit


class MaxFNumberMerit(MeritTerm):
    """Penalise an f/# above a maximum (force faster lens).

    Native scale (audit S4-18 / :class:`NormalizedMerit`): ``1.0`` --
    the f/# excess is dimensionless and O(1).
    """

    needs_wave = False
    name = 'MaxFNumber'
    native_scale = 1.0

    def __init__(self, max_f_number: float = 8.0,
                 weight: float = 1.0) -> None:
        self.max_f_number = float(max_f_number)
        self.weight = float(weight)

    def evaluate(self, ctx: Any) -> float:
        # 4.10: guard against the ctx.efl = 1e9 sentinel.  Pre-4.10 a
        # failed ray leg produced fnum = 1e9 / aperture ~ 1e12, squared
        # to ~ 1e24 -- swamping every other merit term in the sum so the
        # optimizer "saw" only this penalty when the ray leg failed.
        if not ctx_is_valid(ctx, 'efl'):
            return self.weight
        ap = ctx.prescription.get('aperture_diameter', 1e-3)
        # v5.17.x (AUDIT_V5_17_0 P3-48): ``aperture_diameter`` present
        # with value ``None`` is a legal "no aperture" prescription
        # state (every sibling merit None-guards it); dict.get's
        # default does NOT fire for an existing None, and ``None > 0``
        # raised TypeError out of scipy.minimize, aborting the run.
        # Route None to the existing ap <= 0 fallback penalty below.
        if ap is None:
            ap = 0.0
        fnum = abs(ctx.efl) / ap if ap > 0 else 1e9
        excess = max(0.0, fnum - self.max_f_number)
        return self.weight * excess * excess
