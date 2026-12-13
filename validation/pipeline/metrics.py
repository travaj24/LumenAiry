# validation/pipeline/metrics.py -- the per-frame scoring vocabulary.
#
# VERBATIM IN BEHAVIOUR from ``sumap_score_willow.spot`` / ``.compare`` (which
# are themselves ``fan_multi_willow.py``'s own per-frame spot block), and that is
# a requirement, not a convenience: the acceptance of this pipeline is that it
# reproduces PROBE_SUM_AT_APERTURE's printed numbers, and a metric that
# differed in its ring binning or in its core mask would make "reproduces" a
# claim about two different quantities.  The one thing added is that the EE
# radii are a parameter instead of three literals, because a generic driver
# cannot hard-code a design's spot size.
#
# ENCLOSED-ENERGY COLUMNS SAY WHAT THEY MEAN (conventions audit finding 8).
# The campaign's ``ee3`` was the fraction of the readout TILE's power within
# 3 um of the PEAK PIXEL.  A frame that lost power still reads nominal on it
# (the tile is its own denominator), and a spot whose peak is off the chief
# ray reads its EE about the wrong point.  Every EE column is therefore named
#
#     ee_frac_of_<denominator>_about_<centre>_r<radius>um
#
#   ee_frac_     a FRACTION in [0, 1] (not percent)
#   of_tile      / the power of the whole readout tile, sum |F|^2 dx_out^2
#   of_launched  / the power LAUNCHED into the beam the frame belongs to
#                  (the caller's ``launched_power``; the driver takes it from
#                  the chain artifact, see ``driver._launched_power``)
#   about_peak   disc centred on the brightest PIXEL of the tile
#   about_chief  disc centred on the EXACT chief-ray landing (the caller's
#                ``chief_ray_offset`` from the tile's centre pixel; the driver
#                takes it from the decomposer's exact skew-ray trace,
#                ``beam.payload['chief_exact']``)
#   r<radius>um  disc RADIUS in MICROMETRES ('2p5' = 2.5 um)
#
# HOW THE DISC IS COUNTED.  ``ee_frac_of_tile_about_peak_*`` (the old
# ``ee<r>``) keeps the campaign's HARD count -- whole pixels whose centres lie
# within the radius -- so it stays bit-identical to the numbers already
# published.  The three NEW columns integrate an AREA-WEIGHTED disc, by one
# of two estimators:
#
#   FIELD (the default; the pipeline's readout frame is a complex field) --
#     :class:`_FieldDiscs`: the field is up-sampled x4 by the library's
#     band-limited resampler (``mft.resample_field(method='chirpz')``, gain 1
#     to Nyquist, power-exact), every fine pixel counts the pixel mean of the
#     local quadratic of |E|^2 (>= 0), and a fine pixel the circle crosses
#     counts the fraction of its |E|^2 inside the disc, from 8 x 8 samples of
#     the field through the ONE shared resampler
#     ``lumenairy._math.complex_resample`` (D7).  Non-negative weights and
#     fractions in [0, 1] that grow with R make the disc <= the tile's power
#     and non-decreasing in R by construction.  Measured worst errors at dx
#     0.2 um: Gaussian closed forms (centred, and displaced via the
#     non-central chi-square / Marcum-Q cdf; w 1.5-3 um, R 1 / 3 / 5 um,
#     off-pixel landings) 8.5e-5; Airy pattern sampled at the FIELD NYQUIST
#     limit (closed form 1 - J0^2 - J1^2, nulls and rings) 9.3e-4, at twice
#     it 7.5e-4.  (The quintic spline alone loses ~8 % of the energy of
#     Nyquist content -- 0.10 error on that Airy -- hence the chirp-Z step.)
#     Cost: ~3.4 s for a 1024-pixel tile with radii 3 / 6 / 12 um.
#   INTENSITY (``input_kind='intensity'``) -- :class:`_QuadraticDiscs`: the
#     local quadratic of the INTENSITY samples (interior pixels I + (Ixx +
#     Iyy)/24, crossed pixels 32 x 32 sub-samples; Gaussian errors <= 2.6e-4
#     at a 1/e^2 radius >= 7 px), REFUSED (NaN plus the reason) where the
#     quadratic dips below -1e-3 of the peak -- it goes negative between
#     samples on sharp content (EE up to 1.18 of the tile, drops of 3 points
#     in R, 0.21 off an Airy at Nyquist).
#
# BOTH estimators refuse a spot under 3 px FWHM (half-maximum area of a disc
# of that diameter): its samples misstate its own power -- a FWHM 1 px
# Gaussian holds 0.889 .. 1.117 of its continuous power depending on where
# it lands -- so a launched fraction read from them can be wrong with
# nothing to show it.  (The field estimator itself reads an Airy pattern at
# the field Nyquist limit -- intensity FWHM 1.03 px -- to 9.3e-4, but that
# accuracy is in the interpolant, not in the power the samples carry; an
# Airy pattern is read through spot() from 4x Nyquist, FWHM 4.1 px.)
#
# Both are CHECKED before they are written (tile fraction in [0, 1 + 1e-9]
# and non-decreasing, launched fraction <= 1 + 1e-9; else NaN plus the
# reason).  The hard count misses the same closed forms by up to 2e-2 at R
# = 1 um and 8.5e-3 at 3 um, so compare about_peak with about_chief inside
# the area-weighted family (``launched_about_peak`` vs
# ``launched_about_chief``), not across it.
#
# A column whose denominator or centre is not available is NaN and the
# reason is in ``ee_status`` -- never a silent fall back to the tile or the
# peak.  A disc that leaves the tile (its radius beyond the outermost pixel
# centre) is NaN on the three new columns; the tile / peak column keeps its
# (partial) hard count for bit identity and ``ee_status['peak']`` flags it.
# The old ``ee<r>`` keys stay as DEPRECATED ALIASES of
# ``ee_frac_of_tile_about_peak_r<r>um`` (refactor decision D5: no public name
# is removed, and a wrapper records that it was used -- see
# :func:`deprecated_column_reads`).
#
# cp1252-safe ASCII only.
from __future__ import annotations

import collections
import math
import re
import threading
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

#: Denominators and centres, in the order the report prints them.
EE_DENOMINATORS = ('tile', 'launched')
EE_CENTRES = ('peak', 'chief')

#: The version line the deprecated aliases are announced under (D6: no
#: version bump on the refactor line, so the alias names the base release).
_ALIAS_SINCE = '5.51.2+refactor'

_LEGACY_RE = re.compile(r'^ee(\d+(?:p\d+)?)$')


def _ee_label(r):
    """``3e-6 -> '3'``, ``12e-6 -> '12'``, ``2.5e-6 -> '2p5'`` -- a stable,
    filesystem- and JSON-safe key so a report column name is a property of the
    radius and not of the order it was listed in.  The label is in
    MICROMETRES."""
    um = float(r) * 1e6
    if abs(um - round(um)) < 1e-9:
        return str(int(round(um)))
    return ('%g' % um).replace('.', 'p')


def ee_column(r, of: str = 'tile', about: str = 'peak') -> str:
    """The column name of one enclosed-energy value (see the module header).

    ``r`` is the disc radius in METRES; the name carries it in micrometres.
    ``of`` is ``'tile'`` or ``'launched'``; ``about`` is ``'peak'`` or
    ``'chief'``."""
    if of not in EE_DENOMINATORS:
        raise ValueError(f"ee_column: of={of!r} must be one of "
                         f"{EE_DENOMINATORS}.")
    if about not in EE_CENTRES:
        raise ValueError(f"ee_column: about={about!r} must be one of "
                         f"{EE_CENTRES}.")
    return f'ee_frac_of_{of}_about_{about}_r{_ee_label(r)}um'


def legacy_ee_column(r) -> str:
    """The DEPRECATED pre-refactor name of
    ``ee_column(r, 'tile', 'peak')``: ``'ee3'`` for 3 um."""
    return f'ee{_ee_label(r)}'


def column_doc(ee_radii) -> Dict[str, Any]:
    """Units and normalisation of every column :func:`spot` writes, keyed by
    column name -- written into the readout artifact so a reader of the JSON
    does not need this file to know what a number means."""
    doc: Dict[str, Any] = {
        'fwhm': 'metres; full width at half maximum of the radial profile '
                'about the PEAK pixel, azimuthally averaged in one-pixel '
                'rings (quantised to dx_out)',
        'power': 'power in the readout TILE, sum |F|^2 dx_out^2 (field '
                 'units squared times m^2; the same units as '
                 'power_launched_into_beam)',
        'peak': 'peak pixel intensity |F|^2',
        'peak_ij': '[row, column] of the peak pixel',
        'power_launched_into_beam': 'power launched into the beam this '
                                    'frame belongs to (denominator of the '
                                    'ee_frac_of_launched_* columns); source '
                                    'in power_launched_source',
        'tile_power_frac_of_launched': 'power / power_launched_into_beam '
                                       '(fraction; < 1 when the frame lost '
                                       'power)',
        'chief_ray_offset_m': '[x, y] metres from the tile centre pixel '
                              '(N/2, N/2) to the exact chief-ray landing; '
                              'source in chief_ray_source',
        'ee_status': 'per denominator / centre: "ok", or why the columns are '
                     'NaN, or "partial" (a disc leaves the tile); "estimator" '
                     'names the area-weighted estimator used (or why it was '
                     'refused)',
        'deprecated_aliases': 'old column name -> new column name (D5)',
    }
    names = {'tile': 'the readout TILE power (sum |F|^2 dx_out^2)',
             'launched': 'the power LAUNCHED into the beam '
                         '(power_launched_into_beam)'}
    centres = {'peak': 'the centre of the brightest PIXEL of the tile',
               'chief': 'the EXACT chief-ray landing (chief_ray_offset_m)'}
    for r in ee_radii:
        for of in EE_DENOMINATORS:
            for about in EE_CENTRES:
                hard = (of, about) == ('tile', 'peak')
                doc[ee_column(r, of, about)] = (
                    f'fraction (0..1, not percent) of {names[of]} inside a '
                    f'disc of radius {float(r) * 1e6:g} um about '
                    f'{centres[about]}; '
                    + ('HARD count: whole pixels whose centres lie within the '
                       'radius (bit-identical to the old column; a partial '
                       'disc is counted and flagged in ee_status.peak)'
                       if hard else
                       'AREA-WEIGHTED disc (estimator in '
                       'ee_status.estimator; field input: band-limited field '
                       'interpolant, <= 1e-4 against Gaussian and <= 1e-3 '
                       'against Airy-at-Nyquist closed forms at dx 0.2 um); '
                       'NaN when the disc leaves the tile or fails the [0, 1] '
                       '/ monotonic check'))
        doc[legacy_ee_column(r)] = (
            f'DEPRECATED alias of {ee_column(r, "tile", "peak")}')
    return doc


# ---------------------------------------------------------------------------
# deprecated-alias use record (D5)
# ---------------------------------------------------------------------------
_READS_LOCK = threading.Lock()
_READS: 'collections.Counter[str]' = collections.Counter()


def deprecated_column_reads() -> Dict[str, int]:
    """``{old column name: times read}`` in this process.

    The process-wide half of the D5 record.  The per-object half is
    ``SpotMetrics.deprecated_reads``; on top of both, every read issues a
    ``DeprecationWarning`` through ``lumenairy._deprecation`` (so the numerics
    fingerprint copies it into an active record, as it does every lumenairy
    warning) and notes ``alias -> canonical`` on the active fingerprint record
    with ``lumenairy._fingerprint.note_resolved`` (a no-op without one)."""
    with _READS_LOCK:
        return dict(_READS)


def reset_deprecated_column_reads() -> None:
    """Clear the process-wide record (tests)."""
    with _READS_LOCK:
        _READS.clear()


def _note_alias_use(old: str, new: str, owner, stacklevel: int) -> None:
    with _READS_LOCK:
        _READS[old] += 1
    owner.deprecated_reads.append(old)
    try:
        from lumenairy import _fingerprint as _fp
        nr = getattr(_fp, 'note_resolved', None)
        if nr is not None:
            nr(**{f'deprecated_pipeline_column.{old}': new})
    except ImportError:                                   # pragma: no cover
        pass
    from lumenairy._deprecation import warn_deprecated_kwarg
    warn_deprecated_kwarg(
        old, new,
        function=('validation.pipeline spot record (column names state their '
                  'denominator, centre and radius unit)'),
        version_added=_ALIAS_SINCE, version_removed=None,
        stacklevel=stacklevel)


class SpotMetrics(dict):
    """The per-frame spot record: a ``dict`` of the NEW column names, plus
    read-only DEPRECATED ALIASES (``'ee3'`` -> ``'ee_frac_of_tile_about_peak_
    r3um'``) that return the same value and record their use.

    Iteration, ``keys()``, ``items()``, ``len()`` and ``dict(s)`` see only the
    new names; ``s['ee3']``, ``s.get('ee3')`` and ``'ee3' in s`` resolve the
    alias.  :meth:`to_record` is the on-disk form (the new names, a copy of
    every alias so a raw-JSON reader keeps working, and the alias map);
    :meth:`from_record` restores the alias behaviour from it, and also reads
    a record written before the rename."""

    def __init__(self, data=(), aliases: Optional[Mapping[str, str]] = None):
        super().__init__(data)
        self.aliases: Dict[str, str] = dict(aliases or {})
        self.deprecated_reads: list = []

    # alias resolution ----------------------------------------------------
    def _alias_target(self, k):
        if isinstance(k, str) and not dict.__contains__(self, k):
            new = self.aliases.get(k)
            if new is not None and dict.__contains__(self, new):
                return new
        return None

    def __getitem__(self, k):
        new = self._alias_target(k)
        if new is None:
            return dict.__getitem__(self, k)
        # user -> __getitem__ -> _note_alias_use -> warn_deprecated_kwarg ->
        # _emit -> warnings.warn: the user's line is 5 frames above _emit.
        _note_alias_use(k, new, self, stacklevel=5)
        return dict.__getitem__(self, new)

    def get(self, k, default=None):
        new = self._alias_target(k)
        if new is None:
            return dict.get(self, k, default)
        _note_alias_use(k, new, self, stacklevel=5)
        return dict.__getitem__(self, new)

    def __contains__(self, k):
        return dict.__contains__(self, k) or self._alias_target(k) is not None

    def __reduce__(self):
        return (_rebuild_spot, (dict(self), dict(self.aliases)))

    def copy(self):
        return SpotMetrics(dict(self), self.aliases)

    # on-disk form --------------------------------------------------------
    def to_record(self) -> Dict[str, Any]:
        rec = dict(self)
        for old, new in self.aliases.items():
            if new in rec and old not in rec:
                rec[old] = rec[new]
        rec['deprecated_aliases'] = dict(self.aliases)
        return rec

    @classmethod
    def from_record(cls, rec: Mapping[str, Any]) -> 'SpotMetrics':
        d = dict(rec)
        aliases = dict(d.pop('deprecated_aliases', None) or {})
        for old in list(aliases):
            d.pop(old, None)
        # A record written before the rename: ``ee<r>`` IS the tile / peak
        # value, so it moves to its new name and stays reachable as an alias.
        for k in [k for k in d if _LEGACY_RE.match(k)]:
            new = f'ee_frac_of_tile_about_peak_r{_LEGACY_RE.match(k).group(1)}um'
            d.setdefault(new, d[k])
            del d[k]
            aliases[k] = new
        return cls(d, aliases)


def _rebuild_spot(data, aliases):
    return SpotMetrics(data, aliases)


def wrap_spot_records(rows: Mapping[str, Any]) -> Dict[str, Any]:
    """Return ``rows`` (a readout ``payload['rows']``) with every ``'spot'``
    and ``'reference_spot'`` record turned back into :class:`SpotMetrics`, so
    a resumed or re-read run keeps the alias record."""
    out = {}
    for k, r in rows.items():
        r = dict(r)
        for f in ('spot', 'reference_spot'):
            if isinstance(r.get(f), Mapping):
                r[f] = SpotMetrics.from_record(r[f])
        out[k] = r
    return out


def records_for_disk(rows: Mapping[str, Any]) -> Dict[str, Any]:
    """The inverse of :func:`wrap_spot_records`: every :class:`SpotMetrics`
    in ``rows`` as its :meth:`~SpotMetrics.to_record`."""
    out = {}
    for k, r in rows.items():
        r = dict(r)
        for f in ('spot', 'reference_spot'):
            if isinstance(r.get(f), SpotMetrics):
                r[f] = r[f].to_record()
        out[k] = r
    return out


# ---------------------------------------------------------------------------
# the metric
# ---------------------------------------------------------------------------
def _finite_positive(v) -> bool:
    try:
        return v is not None and math.isfinite(float(v)) and float(v) > 0.0
    except (TypeError, ValueError):
        return False


def spot(F, dx_out, ee_radii=(3e-6, 6e-6, 12e-6), *,
         launched_power: Optional[float] = None,
         launched_power_source: Optional[str] = None,
         chief_ray_offset: Optional[Sequence[float]] = None,
         chief_ray_source: Optional[str] = None,
         input_kind: str = 'field') -> SpotMetrics:
    """FWHM, enclosed energy, window power and peak of one frame.

    The FWHM is read off a RADIAL PROFILE about the peak pixel, azimuthally
    averaged in one-pixel rings -- not from a Gaussian fit and not from a
    row cut -- because that is what the campaign's published columns are.
    ``nb`` is capped at 400 rings for the same reason (a 1024-tile at 0.2 um
    would otherwise bin out to 102 um, far past anything the profile means).

    ENCLOSED ENERGY, for every radius in ``ee_radii`` (METRES), in four
    columns named ``ee_frac_of_{tile|launched}_about_{peak|chief}_r<um>um``
    (module header).  ``of_tile`` divides by the tile's own power;
    ``of_launched`` by ``launched_power`` -- the power launched into the beam
    this frame belongs to, in the SAME units as ``power`` (sum |F|^2 dx^2 of
    the launch field, times the beam's |weight|^2).  ``about_peak`` centres
    the disc on the brightest pixel; ``about_chief`` on the exact chief-ray
    landing, given as ``chief_ray_offset = (dx, dy)`` METRES from the tile's
    centre pixel ``(N/2, N/2)`` (the readout's own grid convention,
    x_j = (j - N/2) dx_out + centre_out).  The landing is not snapped to a
    pixel.

    ``tile_about_peak`` is the campaign's hard pixel count (bit identity with
    the old ``ee<R>``); the other three are AREA-WEIGHTED discs whose
    estimator depends on ``input_kind`` (module header):

    * ``'field'`` (the default; ``F`` is the complex -- or real -- FIELD, as
      the pipeline's readout frame is): the band-limited field interpolant
      (:class:`_FieldDiscs`);
    * ``'intensity'`` (``F`` is an INTENSITY, real and >= 0): the local
      quadratic of the intensity samples (:class:`_QuadraticDiscs`), REFUSED
      (NaN plus the reason in ``ee_status['estimator']``) where the quadratic
      dips below -1e-3 of the peak.

    Both are REFUSED, the same way, on a spot narrower than 3 px FWHM
    (half-maximum area of a disc of that diameter): its samples misstate its
    own power, so a launched fraction read from them can be wrong with
    nothing to show it.

    Either way the values are CHECKED before they are written: every
    tile-referenced value in [0, 1 + 1e-9] and non-decreasing in R, every
    launched-referenced value <= 1 + 1e-9; a family that fails is NaN with
    the reason (``ee_status['peak'|'chief'|'launched']``).

    Missing inputs never fall back: without ``launched_power`` the
    ``of_launched`` columns are NaN, without ``chief_ray_offset`` the
    ``about_chief`` columns are NaN, and an area-weighted disc that leaves the
    tile is NaN for that radius (it would count only part of the disc).  The
    tile / peak column keeps its partial hard count and ``ee_status['peak']``
    says so.  ``ee_status`` says which and why.  ``*_source`` strings are
    recorded verbatim so the artifact says where each input came from.
    """
    if input_kind not in ('field', 'intensity'):
        raise ValueError(f"spot: input_kind={input_kind!r} must be 'field' or "
                         f"'intensity'.")
    F = np.asarray(F)
    nt = F.shape[-1]
    dxo = float(dx_out)
    if input_kind == 'intensity':
        if np.iscomplexobj(F):
            raise ValueError("spot(input_kind='intensity'): F must be a real, "
                             "non-negative intensity, got a complex array.")
        I = np.asarray(F, dtype=float)
        if I.size and float(I.min()) < 0.0:
            raise ValueError("spot(input_kind='intensity'): F must be a real, "
                             "non-negative intensity.")
    else:
        I = np.abs(F) ** 2
    tot = float(I.sum())
    ny, nx = I.shape
    iy, ix = np.unravel_index(np.argmax(I), I.shape)
    rr = np.hypot((np.arange(I.shape[1]) - ix)[None, :] * dxo,
                  (np.arange(I.shape[0]) - iy)[:, None] * dxo)
    nb = min(nt // 2, 400)
    ring = np.clip((rr / dxo).astype(int), 0, nb)
    s = np.bincount(ring.ravel(), weights=I.ravel(), minlength=nb + 1)
    cn = np.bincount(ring.ravel(), minlength=nb + 1)
    prof = (s[:nb] / np.maximum(cn[:nb], 1)) / I[iy, ix]
    rb = (np.arange(nb) + 0.5) * dxo
    idx = np.where(prof < 0.5)[0]
    p_tile = tot * dxo * dxo
    out: Dict[str, Any] = {
        'fwhm': float(2 * rb[idx[0]]) if len(idx) else float('nan'),
        'power': p_tile, 'peak': float(I[iy, ix]),
        'peak_ij': [int(iy), int(ix)]}

    # ---- denominators ------------------------------------------------------
    status: Dict[str, str] = {}
    if _finite_positive(launched_power):
        p_launch = float(launched_power)
        status['launched'] = 'ok'
    else:
        p_launch = None
        status['launched'] = (
            f"unavailable: no launched power for this frame "
            f"(launched_power={launched_power!r}); the ee_frac_of_launched_* "
            f"columns are NaN"
            + (f" -- {launched_power_source}" if launched_power_source
               else ''))
    out['power_launched_into_beam'] = (p_launch if p_launch is not None
                                       else float('nan'))
    out['power_launched_source'] = launched_power_source
    out['tile_power_frac_of_launched'] = (p_tile / p_launch
                                          if p_launch is not None
                                          else float('nan'))
    status['tile'] = 'ok' if tot > 0.0 else 'unavailable: the tile is dark'

    # ---- centres -----------------------------------------------------------
    off = None
    if chief_ray_offset is not None:
        try:
            off = (float(chief_ray_offset[0]), float(chief_ray_offset[1]))
        except (TypeError, ValueError, IndexError):
            off = None
        if off is not None and not all(math.isfinite(v) for v in off):
            off = None
    # (cx, cy) in fractional PIXEL coordinates; r_fit = the largest disc that
    # lies wholly on the tile (pixel CENTRES span 0 .. n-1), in metres.
    centres: Dict[str, Optional[Tuple[float, float, float]]] = {
        'peak': (float(ix), float(iy), _r_fit(ix, iy, nx, ny) * dxo)}
    status['peak'] = 'ok'
    if off is not None:
        cx = nx / 2.0 + off[0] / dxo        # fractional pixel of the landing
        cy = ny / 2.0 + off[1] / dxo
        centres['chief'] = (cx, cy, _r_fit(cx, cy, nx, ny) * dxo)
        status['chief'] = 'ok'
    else:
        centres['chief'] = None
        status['chief'] = (
            f"unavailable: no exact chief-ray landing for this frame "
            f"(chief_ray_offset={chief_ray_offset!r}); the *_about_chief_* "
            f"columns are NaN -- NOT re-centred on the peak or the frame centre"
            + (f" -- {chief_ray_source}" if chief_ray_source else ''))
    out['chief_ray_offset_m'] = list(off) if off is not None else None
    out['chief_ray_source'] = chief_ray_source

    nan = float('nan')
    radii = [float(r) for r in ee_radii]
    aliases: Dict[str, str] = {}
    for r in radii:
        # the campaign's HARD count about the peak pixel (bit identity)
        e_hard = float(I[rr <= r].sum()) if tot > 0.0 else nan
        out[ee_column(r, 'tile', 'peak')] = (e_hard / tot if tot > 0.0
                                             else nan)
        aliases[legacy_ee_column(r)] = ee_column(r, 'tile', 'peak')

    # ---- the NEW columns: area-weighted disc, NaN off the tile -------------
    outside: Dict[str, list] = {'peak': [], 'chief': []}
    want: Dict[str, list] = {}
    for about in EE_CENTRES:
        c = centres[about]
        if c is None:
            continue
        for r in radii:
            if r > c[2]:
                outside[about].append(r)
            else:
                want.setdefault(about, []).append(r)
    est, refusal = None, None
    if tot <= 0.0:
        refusal = 'the tile is dark'
    elif want:
        r_max_px = max(max(rs) for rs in want.values()) / dxo
        cs = [centres[a] for a in want]
        fwhm_px = _halfmax_fwhm_px(I)
        if fwhm_px < _MIN_FWHM_PX:
            # BOTH estimators: a spot this narrow is not sampled well enough
            # for a sub-pixel disc -- its samples misstate its own power
            # (a FWHM 1 px Gaussian holds 0.889 .. 1.117 of its continuous
            # power depending on where it lands), and a launched fraction
            # read from them can be low with nothing to show it.
            refusal = (f"{input_kind} input: the spot's half-maximum area is "
                       f"that of a {fwhm_px:.3g} px FWHM disc, under "
                       f"{_MIN_FWHM_PX:g} px -- too coarse for a sub-pixel "
                       f"disc (its samples misstate its power)")
        elif input_kind == 'field':
            est, refusal = _FieldDiscs.build(F, cs, r_max_px)
        else:
            est, refusal = _QuadraticDiscs.build(I, cs, r_max_px)
    status['estimator'] = (est.describe() if est is not None else
                           (f"refused: {refusal}; the area-weighted columns "
                            f"are NaN" if refusal else 'no disc requested'))
    values: Dict[str, Dict[float, float]] = {a: {} for a in EE_CENTRES}
    if est is not None:
        for about, rs in want.items():
            c = centres[about]
            for r in rs:
                values[about][r] = est.integral(c[0], c[1], r / dxo)

    # ---- (iii) checks: refuse rather than report an impossible number -------
    launched_refused = []
    for about, rs in want.items():
        if est is None:
            continue
        seq = [(r, values[about][r] / est.total) for r in sorted(rs)]
        lo = min(v for _r, v in seq)
        hi = max(v for _r, v in seq)
        drop = max([a[1] - b[1] for a, b in zip(seq, seq[1:])] + [0.0])
        if lo < -1e-12 or hi > 1.0 + 1e-9 or drop > 1e-12:
            values[about] = {r: nan for r in rs}
            status[about] = (
                f"refused: the area-weighted disc about the {about} gave "
                f"fractions of the tile in [{lo:.6g}, {hi:.6g}] with a largest "
                f"decrease in R of {drop:.3g} (must lie in [0, 1] and not "
                f"decrease); the area-weighted columns are NaN")
            continue
        if p_launch is not None:
            hl = max(values[about][r] * dxo * dxo / p_launch for r in rs)
            if hl > 1.0 + 1e-9:
                launched_refused.append(about)
                status['launched'] = (
                    f"refused about the {' and '.join(launched_refused)}: the "
                    f"disc holds up to {hl:.6g} of the launched power (> 1); "
                    f"the samples misstate the power (under-sampled or "
                    f"aliased input, or a launched power from another "
                    f"normalisation); those ee_frac_of_launched_* columns are "
                    f"NaN")

    for about in EE_CENTRES:
        for r in radii:
            v = values[about].get(r, nan)
            if about == 'chief':
                out[ee_column(r, 'tile', 'chief')] = (
                    v / est.total if est is not None else nan)
            out[ee_column(r, 'launched', about)] = (
                v * dxo * dxo / p_launch
                if p_launch is not None and about not in launched_refused
                else nan)
    for about in EE_CENTRES:
        if outside[about]:
            c = centres[about]
            radii_s = ', '.join('%g um' % (v * 1e6) for v in outside[about])
            msg = (
                f"partial: the disc about the "
                f"{'chief-ray landing' if about == 'chief' else 'peak pixel'} "
                f"leaves the tile for radius {radii_s} (largest disc on the "
                f"tile {max(c[2], 0.0) * 1e6:.4g} um); the area-weighted "
                f"columns are NaN there"
                + ("; ee_frac_of_tile_about_peak keeps its hard count of the "
                   "PARTIAL disc (bit identity) -- read it as a lower bound"
                   if about == 'peak' else ''))
            status[about] = (msg if status.get(about) == 'ok'
                             else f"{status[about]}; {msg}")
    out['ee_status'] = status
    return SpotMetrics(out, aliases)


#: Band-limited up-sampling factor of the field estimator (a constant: the
#: estimator is linear in the field and reads nothing of its content).
_FIELD_UPSAMPLE = 4
#: Sub-samples per side on a FINE pixel the circle crosses (8 x 8 per fine
#: pixel = 32 x 32 per readout pixel; 16 halves the error and doubles the cost).
_FIELD_SUBSAMPLES = 8
#: Fine pixels kept around the discs so the spline prefilter's edge transient
#: (quintic pole 0.43 per pixel) has decayed below 1e-8 where it is sampled.
_FIELD_MARGIN = 24


class _FieldDiscs:
    """Area-weighted discs on the BAND-LIMITED interpolant of a field.

    1. The field is up-sampled x ``_FIELD_UPSAMPLE`` with the library's own
       band-limited resampler, ``lumenairy.propagators.mft.resample_field(
       method='chirpz')`` -- the trigonometric interpolant of the samples,
       gain exactly 1 at every frequency the grid holds, and on exactly one
       period so the fine grid carries the tile's power to round-off.  (The
       quintic spline ALONE loses ~8 % of the energy of content at the field
       Nyquist limit: measured 0.10 error on an Airy pattern there.)
    2. On the fine grid every fine pixel counts the pixel mean ``J`` of the
       local quadratic of |E|^2 (>= 0 by construction; it sums exactly to the
       fine power); a fine pixel the circle crosses counts ``J`` times the
       FRACTION of its |E|^2 inside the disc, from ``_FIELD_SUBSAMPLES``^2
       samples of the field through the library's ONE shared resampler,
       ``lumenairy._math.complex_resample`` (D7), then |E|^2.
    Because every weight is >= 0 and every fraction is in [0, 1] and grows
    with R, the disc can neither exceed the tile's power nor shrink as R
    grows -- by construction, not by tolerance.  ``total`` is the fine
    power in coarse-pixel units (the tile power to round-off)."""

    def __init__(self, J, coeffs, i0, j0, total, u):
        self.J, self.coeffs, self.i0, self.j0 = J, coeffs, i0, j0
        self.total, self.u = float(total), int(u)

    @classmethod
    def build(cls, F, centres, r_max_px):
        F = np.asarray(F)
        ny, nx = F.shape
        if ny != nx:
            return None, (f"the field estimator needs a square tile, got "
                          f"{ny} x {nx}")
        from lumenairy._math.complex_resample import complex_spline_coeffs
        from lumenairy.propagators.mft import resample_field
        u = _FIELD_UPSAMPLE
        Ef, _dx = resample_field(F.astype(np.complex128), 1.0, 1.0 / u,
                                 N_out=nx * u, method='chirpz')
        If = np.abs(Ef) ** 2
        total = float(If.sum()) / (u * u)
        m = _FIELD_MARGIN
        xs = [c[0] for c in centres]
        ys = [c[1] for c in centres]
        j0 = max(int(math.floor((min(xs) - r_max_px - 1) * u)) - m, 0)
        j1 = min(int(math.ceil((max(xs) + r_max_px + 1) * u)) + m + 1, nx * u)
        i0 = max(int(math.floor((min(ys) - r_max_px - 1) * u)) - m, 0)
        i1 = min(int(math.ceil((max(ys) + r_max_px + 1) * u)) + m + 1, ny * u)
        Ew = Ef[i0:i1, j0:j1]
        J = _quadratic_cells(If[i0:i1, j0:j1])[6]
        return cls(J, complex_spline_coeffs(Ew), i0, j0, total, u), None

    def describe(self):
        return ("field: band-limited x%d up-sample (lumenairy.propagators.mft."
                "resample_field, chirpz), fine-pixel means of |E|^2, crossed "
                "fine pixels split by %dx%d samples of the shared quintic "
                "resampler (lumenairy._math.complex_resample)"
                % (self.u, _FIELD_SUBSAMPLES, _FIELD_SUBSAMPLES))

    def integral(self, cx, cy, r_px):
        """Disc integral about COARSE fractional pixel ``(cx, cy)``, radius
        ``r_px`` coarse pixels, in coarse pixel-area units."""
        from lumenairy._math.complex_resample import complex_spline_sample
        u = self.u
        fx = cx * u - self.j0           # coarse index c <-> fine index c * u
        fy = cy * u - self.i0
        fr = r_px * u
        J = self.J
        ny, nx = J.shape
        h = 1.0 / math.sqrt(2.0)
        a0 = max(int(math.floor(fx - fr - 1)), 0)
        a1 = min(int(math.ceil(fx + fr + 1)) + 1, nx)
        b0 = max(int(math.floor(fy - fr - 1)), 0)
        b1 = min(int(math.ceil(fy + fr + 1)) + 1, ny)
        jj = np.arange(a0, a1, dtype=float)[None, :]
        ii = np.arange(b0, b1, dtype=float)[:, None]
        d = np.hypot(jj - fx, ii - fy)
        total = float(J[b0:b1, a0:a1][d <= fr - h].sum())
        by, bx = np.nonzero((d > fr - h) & (d < fr + h))
        if by.size:
            by = by + b0
            bx = bx + a0
            s = _FIELD_SUBSAMPLES
            o = (np.arange(s) + 0.5) / s - 0.5
            ou, ov = np.meshgrid(o, o)
            rows = by[:, None] + ov.ravel()[None, :]
            cols = bx[:, None] + ou.ravel()[None, :]
            w = np.abs(complex_spline_sample(self.coeffs, rows, cols)) ** 2
            inside = np.hypot(cols - fx, rows - fy) <= fr
            ws = w.sum(axis=1)
            frac = np.where(ws > 0.0,
                            (w * inside).sum(axis=1) / np.where(ws > 0.0, ws,
                                                                1.0),
                            inside.mean(axis=1))
            total += float((J[by, bx] * frac).sum())
        return total / (u * u)


class _QuadraticDiscs:
    """Area-weighted discs on the local QUADRATIC of the INTENSITY samples
    (:func:`_disc_integral`) -- the estimator when only an intensity is
    given.  It is fair only for a well-sampled spot (Gaussian errors <= 2e-4
    at a 1/e^2 radius of 7 px), so it REFUSES a spot whose half-maximum area
    is that of a disc narrower than ``_QUAD_MIN_FWHM_PX`` and a fit that dips
    below ``-_QUAD_MAX_DIP`` of the peak anywhere in the discs' window (it
    goes negative between samples on sharp content and then misplaces energy
    across the disc edge: measured EE 1.18 of the tile and drops of 3
    points in R on a single bright pixel)."""

    def __init__(self, quad, total):
        self.quad, self.total = quad, float(total)

    @classmethod
    def build(cls, I, centres, r_max_px):
        # (the FWHM >= _MIN_FWHM_PX guard is applied in spot(), to both
        # estimators)
        I = np.asarray(I, dtype=float)
        peak = float(I.max())
        quad = _quadratic_cells(I)
        dip = min(_quadratic_min(quad, c[0], c[1], r_max_px + 1)
                  for c in centres)
        if dip < -_QUAD_MAX_DIP * peak:
            return None, (f"intensity input: the intensity quadratic dips to "
                          f"{dip / peak:.3g} of the peak inside the discs "
                          f"(limit -{_QUAD_MAX_DIP:g}); the samples are too "
                          f"sharp for it (pass the FIELD instead)")
        return cls(quad, float(quad[6].sum())), None

    def describe(self):
        return ("intensity: local quadratic of the intensity samples, crossed "
                "pixels %dx%d sub-samples (guards: FWHM >= %g px, dip >= -%g "
                "of the peak)" % (_DISC_SUBSAMPLES, _DISC_SUBSAMPLES,
                                  _QUAD_MIN_FWHM_PX, _QUAD_MAX_DIP))

    def integral(self, cx, cy, r_px):
        return _disc_integral(self.quad, cx, cy, r_px)


#: Narrowest spot either area-weighted estimator integrates: the FWHM of the
#: disc whose area equals the spot's half-maximum area (:func:`_halfmax_fwhm_px`).
_MIN_FWHM_PX = 3.0
#: Intensity-quadratic guards (B-C3 (ii)); the FWHM guard is the shared one.
_QUAD_MIN_FWHM_PX = _MIN_FWHM_PX
_QUAD_MAX_DIP = 1e-3


def _halfmax_fwhm_px(I) -> float:
    """FWHM in PIXELS of the disc whose area equals the number of pixels at or
    above half the peak: 2 sqrt(count / pi).  A pixel count, so it is coarse
    for tiny spots, which is all the guard needs."""
    I = np.asarray(I)
    peak = float(I.max())
    return 2.0 * math.sqrt(float((I >= 0.5 * peak).sum()) / math.pi)


def _quadratic_min(quad, cx, cy, r_px, sub=8) -> float:
    """Minimum of the intensity quadratic over the pixels within ``r_px`` of
    ``(cx, cy)``, sampled ``sub`` x ``sub`` per pixel."""
    c, gx, gy, gxx, gyy, gxy, _J = quad
    ny, nx = c.shape
    j0 = max(int(math.floor(cx - r_px)), 0)
    j1 = min(int(math.ceil(cx + r_px)) + 1, nx)
    i0 = max(int(math.floor(cy - r_px)), 0)
    i1 = min(int(math.ceil(cy + r_px)) + 1, ny)
    o = (np.arange(sub) + 0.5) / sub - 0.5
    lo = np.inf
    sl = (slice(i0, i1), slice(j0, j1))
    for u in o:
        for v in o:
            q = (c[sl] + gx[sl] * u + gy[sl] * v + 0.5 * gxx[sl] * u * u
                 + 0.5 * gyy[sl] * v * v + gxy[sl] * u * v)
            lo = min(lo, float(q.min()))
    return lo


def _r_fit(cx, cy, nx, ny) -> float:
    """Distance, in PIXELS, from ``(cx, cy)`` to the nearest outermost pixel
    centre: the largest disc that lies wholly on the tile."""
    return float(min(cx, (nx - 1) - cx, cy, (ny - 1) - cy))


#: Sub-samples per side on a pixel the circle crosses (see the module header
#: for the measured accuracy).
_DISC_SUBSAMPLES = 32


def _quadratic_cells(I):
    """Per-pixel coefficients of the local QUADRATIC interpolant of ``I``.

    In pixel units about each pixel centre, I(u, v) ~ c + gx u + gy v
    + gxx u^2 / 2 + gyy v^2 / 2 + gxy u v, from central differences on an
    edge-padded copy.  Returns ``(c, gx, gy, gxx, gyy, gxy, J)`` with ``J`` the
    quadratic's mean over its pixel, c + (gxx + gyy) / 24; with edge padding
    the Laplacian telescopes, so ``J.sum() == I.sum()`` up to round-off."""
    P = np.pad(np.asarray(I, dtype=float), 1, mode='edge')
    c = P[1:-1, 1:-1]
    gx = 0.5 * (P[1:-1, 2:] - P[1:-1, :-2])
    gy = 0.5 * (P[2:, 1:-1] - P[:-2, 1:-1])
    gxx = P[1:-1, 2:] - 2.0 * c + P[1:-1, :-2]
    gyy = P[2:, 1:-1] - 2.0 * c + P[:-2, 1:-1]
    gxy = 0.25 * (P[2:, 2:] - P[2:, :-2] - P[:-2, 2:] + P[:-2, :-2])
    return c, gx, gy, gxx, gyy, gxy, c + (gxx + gyy) / 24.0


def _disc_integral(quad, cx, cy, r_px, sub=_DISC_SUBSAMPLES) -> float:
    """Integral of the local quadratic interpolant over the disc of radius
    ``r_px`` PIXELS about ``(cx, cy)`` (fractional pixel coordinates), in units
    of intensity x pixel area -- i.e. on the same scale as ``I.sum()``.

    Pixels wholly inside the disc (centre within r - 1/sqrt(2)) count their
    pixel mean ``J``; pixels the circle may cross (centre within r +-
    1/sqrt(2)) count the quadratic sub-sampled ``sub`` x ``sub`` times and
    masked by the disc.  Pixels wholly outside count nothing."""
    c, gx, gy, gxx, gyy, gxy, J = quad
    ny, nx = c.shape
    h = 1.0 / math.sqrt(2.0)
    j0 = max(int(math.floor(cx - r_px - 1)), 0)
    j1 = min(int(math.ceil(cx + r_px + 1)) + 1, nx)
    i0 = max(int(math.floor(cy - r_px - 1)), 0)
    i1 = min(int(math.ceil(cy + r_px + 1)) + 1, ny)
    jj = np.arange(j0, j1, dtype=float)[None, :]
    ii = np.arange(i0, i1, dtype=float)[:, None]
    d = np.hypot(jj - cx, ii - cy)
    total = float(J[i0:i1, j0:j1][d <= r_px - h].sum())
    by, bx = np.nonzero((d > r_px - h) & (d < r_px + h))
    if by.size:
        by = by + i0
        bx = bx + j0
        o = (np.arange(sub) + 0.5) / sub - 0.5
        ou, ov = np.meshgrid(o, o)
        u = ou.ravel()[None, :]
        v = ov.ravel()[None, :]
        q = (c[by, bx][:, None] + gx[by, bx][:, None] * u
             + gy[by, bx][:, None] * v + 0.5 * gxx[by, bx][:, None] * u * u
             + 0.5 * gyy[by, bx][:, None] * v * v
             + gxy[by, bx][:, None] * u * v)
        inside = np.hypot(bx[:, None] + u - cx, by[:, None] + v - cy) <= r_px
        total += float((q * inside).sum()) / float(sub * sub)
    return total


def compare(A, B) -> Dict[str, float]:
    """Field-to-field comparison: relative L2, PISTON, and core phase rms.

    ``piston`` is ``arg(<A, B>)`` -- the intensity-weighted global phase
    between the two frames -- and the core phase rms is measured with that
    piston REMOVED over the region above 10 % of peak amplitude.  Splitting
    them is the whole reason this function exists rather than a bare relative
    L2: a chain-to-chain piston shows up in one column and a shape error in
    the other, and PROBE_SUM_AT_APERTURE S1.2 is the case where the two
    diverge by six decades (a library edit moved the global phase 2.88 rad
    while every intensity metric held to 0.001 EE points)."""
    A = np.asarray(A)
    B = np.asarray(B)
    nA = float(np.linalg.norm(A))
    ip = complex(np.vdot(A, B))
    piston = float(np.angle(ip))
    a = np.abs(A)
    msk = a > 0.1 * a.max()
    d = np.angle(B[msk] * np.conj(A[msk])) - piston
    d = (d + np.pi) % (2 * np.pi) - np.pi
    w = a[msk] ** 2
    return {'rel_l2': float(np.linalg.norm(B - A) / nA), 'piston': piston,
            'phase_rms_core': float(np.sqrt((w * d * d).sum() / w.sum())),
            'amp_ratio': float(np.linalg.norm(B) / nA)}


__all__ = ['spot', 'compare', 'SpotMetrics', 'ee_column', 'legacy_ee_column',
           'column_doc', 'deprecated_column_reads',
           'reset_deprecated_column_reads', 'wrap_spot_records',
           'records_for_disk', 'EE_DENOMINATORS', 'EE_CENTRES']
