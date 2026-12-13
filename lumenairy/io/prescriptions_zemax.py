"""
Zemax ``.zmx`` / ``.txt`` prescription I/O.

Loaders for Zemax sequential ``.zmx`` text files and Zemax
*Analyze -> Reports -> Prescription Data* ``.txt`` exports, plus the
matching exporters (``export_zemax_lens_data``, ``export_zemax_zmx``).

v5.1.0 split (Agent F): extracted from ``lumenairy/io/prescriptions.py``
without any logic change.  Public API is unchanged: every name in this
module is re-exported through ``lumenairy.io.prescriptions`` and
``lumenairy``.

Author: Andrew Traverso
"""

from __future__ import annotations

import os
import re
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..glass import GLASS_REGISTRY

# ============================================================================
# Zemax .zmx file parser
# ============================================================================

def _reassign_stop_off_coordbrk(surfaces_raw, filepath):
    """ZX-5 (AUDIT_IO_ZEMAX residual): Zemax permits the STOP flag on a
    COORDBRK row, but coordinate breaks are filtered out of the optical
    surface list, so the stop silently vanished and the aperture fell
    back to max-DIAM.  Zemax's physical intent is the next optical
    surface; reassign the flag there and warn.  Mutates in place."""
    for i, s in enumerate(surfaces_raw):
        if not (s['is_stop'] and s['is_coordbrk']):
            continue
        s['is_stop'] = False
        nxt = next((t for t in surfaces_raw[i + 1:]
                    if not t['is_coordbrk']), None)
        if nxt is None:
            warnings.warn(
                f"{filepath}: STOP declared on trailing COORDBRK surface "
                f"{s['surf_num']} with no optical surface after it; the "
                f"stop flag is dropped (aperture falls back to max DIAM).",
                UserWarning, stacklevel=3)
        else:
            nxt['is_stop'] = True
            warnings.warn(
                f"{filepath}: STOP declared on COORDBRK surface "
                f"{s['surf_num']}; reassigned to the next optical surface "
                f"{nxt['surf_num']} (Zemax physical intent -- coordinate "
                f"breaks carry no aperture).",
                UserWarning, stacklevel=3)


# ---------------------------------------------------------------------------
# DGRATING (diffractive) import -- niche D4, roadmap
# ROADMAP_DESIGN_WILLOW_FULL_CONFIGURATION_2026_07_27 P2
# ---------------------------------------------------------------------------
# A ``DGRATING`` surface imports as a flat/conic optical surface -- its
# GEOMETRY, not its diffraction; its PARM table is NOT aspheric
# coefficients.  The diffractive payload (PARM 1, lines per micrometre;
# PARM 2, the design diffraction order) is ATTACHED rather than dropped:
# per surface on ``elements[i]['diffractive']``, and collected at the top
# level under ``'diffractives'`` together with the axial gaps to the
# neighbouring optical elements, which is what lets
# :func:`lumenairy.propagate_traced_carrier_chain` bookkeep those gaps
# itself (its ``groups`` list accepts ``{'doe': rx['diffractives'][k]}``).
# Dropping the payload is what leaves "the prescription the wave chain
# sees has never contained the DOE", forcing a consumer to hand-build the
# grating, hand-split the chain at the DOE plane and hand-fold its axial
# gaps into a neighbouring group -- the manual fold that produced a wrong
# answer once in the design-willow study
# (docs/history/lumenairy.io.prescriptions_zemax.md).
#
# Two rules make that drop-in safe, both learned the hard way:
#   * A DGRATING is an air-to-air flat, so the lens-window auto-detect has to
#     count it as an ACTIVE surface.  Otherwise the window clips to the glass
#     span and any DOE outside it -- a fan-out behind a collimator, a fan-out
#     behind the last glass -- is discarded before the diffractive collector
#     runs, leaving ``'diffractives'`` empty with nothing said.
#   * Each axial leg must be recorded EXACTLY ONCE across the diffractives,
#     because the chain adds ``gap_before + gap_after`` per entry.  See the
#     GAP CONVENTION in :func:`_collect_diffractives`.
#
# Zemax convention notes, all load-bearing:
#   * The lines are ruled PARALLEL TO LOCAL x, so the grating vector (and the
#     fan) is along LOCAL y: ``angle_deg`` is 90 for positive lines/um before
#     any coordinate-break roll.  Until the fix that pinned it against ZOS-API
#     landings the loader used 0, which transposed every imported fan.
#   * PARM 1 is in LINES PER MICROMETRE regardless of the file's ``UNIT``
#     record (unlike every length field here, which scales with it).  Its SIGN
#     carries the grating-vector direction, which this loader folds into
#     ``angle_deg`` so ``period`` is always the positive physical pitch.
#   * PARM 2 is the single order Zemax's sequential trace follows.  A fan
#     (Dammann, beam splitter, ...) has many orders and the .zmx names only
#     the one it traces -- typically the extreme corner, e.g. design willow's
#     ``-4`` / ``-2`` on an 8x4 fan.  It is imported as ``order`` and used as
#     the chain DOE entry's DEFAULT order, so a bare drop-in reproduces the
#     Zemax nominal trace rather than silently picking order 0.
_DGRATING_LINE_UNIT = 1e-6      # PARM 1 is lines per MICROMETRE, always


def _raw_surface_is_dgrating(s):
    """True when a RAW surface record is a ``DGRATING`` that carries a usable
    ``PARM 1`` (grating lines/um), i.e. one that will import a grating.

    Cheap and SILENT (no warning) because it runs during the lens-window
    auto-detect, before :func:`_dgrating_surface_data` -- which owns the
    "DGRATING with no usable PARM 1" warning -- has run.  A DGRATING without
    PARM 1 is not diffractive at all, so it must NOT widen the window: it is
    an ordinary flat air-to-air plane and stays wherever the glass span puts
    it, exactly as before v5.32."""
    if (s.get('type') or 'STANDARD').upper() != 'DGRATING':
        return False
    lines_per_um = float((s.get('aspheric_params') or {}).get(1, 0.0) or 0.0)
    return lines_per_um != 0.0 and bool(np.isfinite(lines_per_um))


# I2 (AUDIT_ADVERSARIAL_EXHAUSTIVE 2026-09-11): Zemax SURFTYPEs that act on a
# ray WITHOUT any glass on either side -- an ideal lens, an ABCD black box, a
# phase/hologram surface.  They never enter the glass span, so a
# glass/mirror-only window auto-detect deletes them (and their STOP flag)
# BEFORE the unsupported-SURFTYPE branch can warn.  Measured: a ``PARAXIAL
# f=100 mm`` + STOP ahead of a glass singlet imports as the singlet alone,
# ``stop_index=None``, zero warnings.
# s1-apertures step 2 (coordinator ruling): the surface TYPEs this loader
# imports WITH their optical effect.  Any other type inside the imported
# window is REFUSED by default (a new type stays refused until someone adds it
# here), unless the caller names it in ``ignore_surface_types``.  DGRATING is
# listed because its grating data is carried in ``'diffractives'`` (applied by
# the chain's DOE entries; that hand-off is unchanged).
_ZEMAX_FULLY_IMPORTED_TYPES = frozenset({
    'STANDARD', 'EVENASPH', 'COORDBRK', 'DGRATING',
})
#: s1-surface-types review C1: type names this loader decodes by ITS OWN
#: convention (Forbes Q-bfs / Q-con: PARM 0 = normalisation radius, PARM n =
#: a_(n-1), DIAM as the fallback radius).  OpticStudio 2023 R1 never writes
#: these names (its Q types are QED_TYPE and QFREEFORM, both refused), so the
#: decode is not verified against OpticStudio.  They still load (no behaviour
#: change), with one warning and ``'library_convention_surface_types'``.
_ZEMAX_LIBRARY_CONVENTION_TYPES = frozenset({'QBFS', 'QCON'})
#: What the loader drops for the types it knows it cannot import (for the
#: refusal text); any other type: its parameters, undecoded.
_ZEMAX_DROPPED_EFFECT = {
    'BINARY_1': 'the binary-optic diffractive phase (XDAT coefficient rows)',
    'BINARY_2': ('the radial diffractive phase (XDAT coefficient rows) and '
                 'its even-asphere sag terms (PARM 1..8)'),
    'BINARY_3': 'the zoned diffractive phase (XDAT coefficient rows)',
    'BINARY_4': 'the zoned diffractive phase (XDAT coefficient rows)',
    'PARAXIAL': 'the ideal-lens focal length (PARM 1)',
    'PARAXIALXY': 'the ideal-lens x / y focal lengths (PARM table)',
    'PARAX_XY': 'the ideal-lens x / y focal lengths (PARM table)',
    'TOROIDAL': 'the second radius of the toric sag (PARM table)',
    'BICONICX': 'the x radius and x conic of the biconic sag (PARM table)',
    'BICONIC': 'the x radius and x conic of the biconic sag (PARM table)',
    'QED_TYPE': ('the rotationally symmetric Q-type asphere terms '
                 '(PARM / XDAT)'),
    'USERSURF': 'the user-defined (DLL) sag / phase and its PARM table',
    'HOLOGRM1': 'the hologram phase (PARM table)',
    'GRID_PHA': 'the grid phase (its grid data)',
    'SZERNPHA': 'the Zernike standard phase terms (PARM / XDAT)',
    'FZERNPHA': 'the Zernike fringe phase terms (PARM / XDAT)',
    'RGRATING': 'the radial grating phase (PARM table)',
    'ZONEPLAT': 'the zone-plate phase (PARM table)',
    'GRINSUR1': 'the gradient-index medium (PARM table; no GLAS row)',
}


# The ``.txt`` (PRESCRIPTION DATA) loader's air-powered list -- unchanged from
# before the s1 packages; the ``.zmx`` loader no longer uses it (see below).
_ZEMAX_AIR_POWERED_TYPES = frozenset({
    'PARAXIAL', 'PARAXIALXY', 'PARAXIALX', 'PARAXIALY', 'IDEAL', 'IDEAL2',
    'ABCD', 'BINARY_1', 'BINARY_2', 'BINARY_3', 'BINARY_4', 'BINARYOPT',
    'GRID_PHASE', 'GRIDPHASE', 'ZERNPHASE', 'HOLOGRAM1', 'HOLOGRAM2',
    'DIFF_GRATING', 'TILTSURF',
})

# s1-surface-types review C2 (coordinator ruling: invert the list).  In the
# ``.zmx`` loader a surface OUTSIDE the glass span (air on both sides) is left
# out of the automatic window, with only the window warning, when its TYPE is
# known to be INERT between equal media: STANDARD and COORDBRK, plus the
# pure-sag types the review MEASURED as inert in air.
#
# A type goes on this list ONLY with a non-zero-parameter measurement in air
# (no effect, <= 1.8e-15 mm) AND a visible effect of the same parameters in
# glass (>= 1e-4 mm).  The evidence is vendored in
# tests/unit/data/zemax_inert_in_air_measured.json.
#
# Measurement (the s1-surface-types review, OpticStudio 2023 R1): base
# radius 30 mm, every free parameter cell set (two values per type, 1e-3 /
# 1e-4); largest change of four real pupil rays at the image against the
# same system with that surface STANDARD of the same radius, in mm -- (in
# air 20 mm behind an N-BK7 singlet, as the front surface of the glass
# singlet).  ODDCOSIN from a second run with coefficients 1e-7 (1e-3 failed a
# ray in air).  A glass change of 5.022 mm is a ray OpticStudio failed on the
# strongly shaped surface: it shows the parameters changed the surface, but
# it is not a ray-deviation measurement.
# NOT listed (refused in air): XASPHERE / XOSPHERE / XPOLYNOM / OFFAXISCF --
# no coefficient was reached in either run, so nothing shows them inert;
# PERIODIC -- its glass change of 3.3e-6 mm does not show its parameters
# acted.
_ZEMAX_INERT_IN_AIR_MEASURED_MM = {
    'ALTERNAO': (4.441e-16, 8.659),       # alternate odd asphere
    'AZERNSAG': (6.661e-16, 5.022),       # annular Zernike sag
    'CONJUGAT': (4.441e-16, 7.359),       # conjugate (two-foci) sag
    'CUSPLINE': (4.441e-16, 5.678),       # cubic spline sag
    'EVENASPH': (6.661e-16, 5.022),       # even asphere
    'FZERNSAG': (6.661e-16, 5.022),       # Zernike fringe sag
    'GRID_SAG': (4.441e-16, 5.022),       # grid sag
    'IRREGULA': (1.776e-15, 0.07678),     # irregular
    'ODDASPHE': (4.441e-16, 27.50),       # odd asphere
    'ODDCOSIN': (4.441e-16, 5.022),       # odd cosine (1e-7 run)
    'POLYNOMI': (4.441e-16, 87.99),       # polynomial sag
    'QED_TYPE': (1.110e-15, 20.88),       # Q-type asphere
    'QFREEFORM': (1.332e-15, 1.448e-3),   # Q-type freeform
    'RADNURBS': (6.661e-16, 5.677),       # radial NURBS sag
    'SUPERCON': (6.661e-16, 0.01850),     # superconic
    'SZERNSAG': (6.661e-16, 5.022),       # Zernike standard sag
    'TILTSURF': (8.882e-16, 5.674),       # tilted plane
    'XCUSPLIN': (6.661e-16, 5.678),       # extended cubic spline sag
}
_ZEMAX_INERT_IN_AIR_TYPES = frozenset(
    {'STANDARD', 'COORDBRK'} | set(_ZEMAX_INERT_IN_AIR_MEASURED_MM))
# The ONE named exception (coordinator's decision, pending the user's answer
# on what those surfaces do): a user-defined DLL surface (USERSURF; the
# us_gskew surfaces of designs birch / larch) outside the glass span is left out
# with the window warning; its effect is unknown to the loader.
_ZEMAX_AIR_EXCEPTION_TYPES = frozenset({'USERSURF'})


def _undecoded_types_note(surfaces):
    """Review point b: name the surface TYPEs among ``surfaces`` that the
    ``.zmx`` loader does not decode (e.g. a gradient-index GRINSUR1, whose
    medium is in its PARM table, not a GLAS row), for an early error."""
    und = [f"surface {s['surf_num']} TYPE "
           f"{(s.get('type') or 'STANDARD').upper()}"
           for s in surfaces
           if (s.get('type') or 'STANDARD').upper() not in
           _ZEMAX_FULLY_IMPORTED_TYPES]
    if not und:
        return ''
    return (f"; the file carries {'; '.join(und)} -- not decoded by this "
            f"loader"
            + (" (a gradient-index GRINSUR1 keeps its medium in the PARM "
               "table, not a GLAS row)"
               if any('GRINSUR' in u for u in und) else ""))


def _zmx_surface_acts_in_air(s):
    """``.zmx`` window predicate (review C2, inverted list): True for a RAW
    surface with no glass on it whose TYPE is NOT known to be inert between
    equal media -- every type name, known or unknown, except
    ``_ZEMAX_INERT_IN_AIR_TYPES``, DGRATING (its own predicate) and the
    USERSURF exception.  Such a surface extends the automatic window, and the
    type rule then refuses it unless the caller names it in
    ``ignore_surface_types``."""
    if s.get('glass') is not None or s.get('is_mirror'):
        return False    # already admitted by the glass/mirror predicate
    stype = (s.get('type') or 'STANDARD').upper()
    return not (stype in _ZEMAX_INERT_IN_AIR_TYPES or stype == 'DGRATING'
                or stype in _ZEMAX_AIR_EXCEPTION_TYPES)


def _raw_surface_curvature(s):
    """Curvature [1/m] of a RAW surface record, whichever way it stores shape.

    The ``.zmx`` tokenizer keeps ``curvature`` (the file's own ``CURV``); the
    ``PRESCRIPTION DATA`` table parser keeps ``radius`` in metres.  Both
    loaders share the window predicates below, so they need one reader.
    """
    c = s.get('curvature')
    if c is not None:
        try:
            return float(c or 0.0)
        except (TypeError, ValueError):
            return 0.0
    R = s.get('radius')
    try:
        R = float(R)
    except (TypeError, ValueError):
        return 0.0
    return 0.0 if (not np.isfinite(R) or R == 0.0) else 1.0 / R


def _raw_surface_nonzero_parms(s):
    """The non-zero entries of a RAW surface record's PARM table."""
    out = {}
    for k, v in (s.get('aspheric_params') or {}).items():
        try:
            if float(v or 0.0) != 0.0:
                out[k] = v
        except (TypeError, ValueError):
            out[k] = v
    return out


def _raw_surface_is_air_powered(s):
    """True when a RAW surface record acts on the ray with no glass on it.

    Cheap and SILENT, like :func:`_raw_surface_is_dgrating`, because it runs
    inside the lens-window auto-detect.  The loud per-surface diagnostic is the
    unsupported-SURFTYPE warning further down, which these surfaces now reach
    instead of being deleted first.

    Used by ``load_zemax_prescription_data_txt`` (VERIFY-A10 V7).  The
    ``.zmx`` loader used it too until the s1-surface-types review (C2): it
    now uses :func:`_zmx_surface_acts_in_air`, the inverted (inert-type)
    rule; the ``.txt`` loader is left exactly as it was.
    """
    if s.get('glass') is not None or s.get('is_mirror'):
        return False    # already admitted by the glass/mirror predicate
    stype = (s.get('type') or 'STANDARD').upper()
    if stype not in _ZEMAX_AIR_POWERED_TYPES:
        return False
    # An ideal-lens / ABCD / phase row with an entirely empty PARM table is an
    # inert placeholder; only admit one that actually carries parameters (or a
    # curvature), mirroring the DGRATING predicate's "no PARM 1 -> not
    # diffractive, do not widen the window" rule.  The ``.txt`` summary table
    # carries no PARM columns at all (P3-43), so there a PARAXIAL row is
    # admitted on its curvature -- and, failing that, on the STOP flag /
    # excluded-surface warning below, which is the honest floor for a report
    # format that simply does not carry the ideal lens's focal length.
    return (bool(_raw_surface_nonzero_parms(s))
            or _raw_surface_curvature(s) != 0.0)


def _warn_window_excluded_powered(optical_surfaces, lens_surfaces,
                                  s_first, s_last, filepath,
                                  stop_reported=False):
    """Name every optical surface the imported window EXCLUDED that still
    carries curvature, a PARM table, the STOP flag or a surface aperture.

    I2 / VERIFY-A10 V7.  The window is a heuristic and the air-powered
    predicate cannot know every OpticStudio SURFTYPE, so whatever it drops is
    said out loud once -- belt and braces.  Shared verbatim by both Zemax
    loaders so the diagnostic cannot drift between them.  (The excluded STOP
    and apertures are still kept in ``prescription['stop']`` /
    ``['surface_apertures']`` by the ``.zmx`` loader.)
    """
    kept = {ls['surf_num'] for ls in lens_surfaces}
    dropped = []
    for os_ in optical_surfaces:
        if os_['surf_num'] in kept:
            continue
        curv = _raw_surface_curvature(os_)
        parms = _raw_surface_nonzero_parms(os_)
        aps = [r.split()[0] for r in (os_.get('aperture_records') or [])]
        # ``stop_reported``: the caller reports an excluded STOP itself (the
        # .zmx loader's stop block and its own warning), so a surface whose
        # ONLY reason is the STOP flag is not repeated here.
        stop = os_.get('is_stop') and not (
            stop_reported and not (curv != 0.0 or parms or aps))
        if curv != 0.0 or parms or stop or aps:
            dropped.append(
                f"SURF {os_['surf_num']} (TYPE {(os_.get('type') or 'STANDARD')}"
                + (f", CURV {curv:g}" if curv else "")
                + (f", PARM {parms}" if parms else "")
                + (", STOP" if stop else "")
                + (f", aperture {' '.join(aps)}" if aps else "") + ")")
    if dropped:
        warnings.warn(
            f"{filepath}: the imported surface window ({s_first}, {s_last}) "
            f"EXCLUDES {len(dropped)} optical surface(s) that carry "
            f"curvature, a PARM table, the STOP flag or a surface aperture: "
            f"{'; '.join(dropped)}.  They are NOT part of the "
            f"returned prescription, so the imported system is not the one in "
            f"the file.  Pass surface_range=(first, last) to include them, or "
            f"convert them to a supported type in Zemax.",
            UserWarning, stacklevel=3)


def _dgrating_surface_data(s, filepath):
    """Diffractive payload of one Zemax ``DGRATING`` surface, or ``None``.

    Returns the grating description in LumenAiry canonical form -- ``period``
    in metres (always positive), ``order`` the Zemax design diffraction order,
    ``angle_deg`` the azimuth of the grating vector in the SURFACE's own local
    frame: 90 deg for positive lines/um, 270 deg for negative, because Zemax
    rules the lines parallel to local x so the orders fan along local y (the
    enclosing coordinate-break frame is folded in later by
    :func:`_dgrating_frame`).  ``None`` when the surface carries no usable
    ``PARM 1``, in which case it stays a plain flat/conic surface."""
    parms = s.get('aspheric_params', {}) or {}
    lines_per_um = float(parms.get(1, 0.0) or 0.0)
    order = float(parms.get(2, 0.0) or 0.0)
    if lines_per_um == 0.0 or not np.isfinite(lines_per_um):
        warnings.warn(
            f"{filepath}: Zemax surface {s.get('surf_num', '?')} has "
            f"SURFTYPE DGRATING but no usable PARM 1 (grating lines/um; got "
            f"{lines_per_um!r}), so it carries no grating period.  It is "
            f"imported as the plain flat/conic surface it already was, with "
            f"NO diffractive data attached -- set the surface's Lines/uM in "
            f"Zemax if it is meant to diffract.",
            UserWarning, stacklevel=3)
        return None
    return {
        'type': 'grating',
        # signed, exactly as the file carries it (the sign is the grating
        # vector's direction; it is folded into angle_deg below)
        'lines_per_um': lines_per_um,
        'period': _DGRATING_LINE_UNIT / abs(lines_per_um),
        'order': (int(order) if float(order).is_integer() else order),
        # Zemax rules a DGRATING's lines PARALLEL TO LOCAL x, so its grating
        # vector -- and every order -- points along LOCAL +y for positive
        # lines/um (order m: M -> M + m lambda T).  Azimuth 90 deg, not 0:
        # azimuth 0 transposed the whole imported fan (it was Zemax's rotated
        # by -90 deg).  Pinned against ZOS-API landings in
        # tests/unit/test_dgrating_zemax_landing.py.
        'angle_deg': 90.0 if lines_per_um > 0.0 else 270.0,
        'origin': (0.0, 0.0),
    }


def _dgrating_frame(surfaces_raw, surf_num, unit_scale, filepath,
                    warn=True):
    """Transverse frame a surface sits in, accumulated over every ``COORDBRK``
    ahead of it: ``(angle_deg, origin_x_m, origin_y_m)``.

    Only the transverse subgroup is composed -- z-roll (``PARM 5``) plus
    transverse decenter (``PARM 1/2``) -- which is EXACT for that subgroup
    (rigid motions of the transverse plane compose as an ordinary SE(2)
    product, honouring each break's ``PARM 6`` order flag).  That is precisely
    the pattern a crossed DOE uses: design willow rolls +90 deg before its second
    DGRATING and -90 deg after it, which is what makes the second grating fan
    along x while the first (unrolled, lines parallel to x) fans along y.
    Without this the second grating would import with the same azimuth as the
    first and the whole fan would collapse onto one axis.  A +theta roll turns
    the local axes counter-clockwise: after +90 deg, local +y is global -x.

    Tilt-x / tilt-y breaks are NOT representable this way (they take the
    surface out of the transverse plane entirely); they are reported so the
    caller knows the DOE orientation is only approximate.

    Per-surface tilt / decenter records (``SCBD``) whose transverse part was
    APPLIED (``'status': 'applied'``, see :func:`_check_tilt_decenter_records`)
    enter the same product at their place: a before-surface record on this
    surface or an earlier one, an after-surface record on an earlier one."""
    theta = 0.0
    ox = oy = 0.0
    out_of_plane = False

    def _step(theta, ox, oy, dcx, dcy, tz, tilt_first):
        if tilt_first:
            theta += tz
        if dcx or dcy:
            c = np.cos(np.deg2rad(theta))
            sn = np.sin(np.deg2rad(theta))
            ox += c * dcx - sn * dcy
            oy += sn * dcx + c * dcy
        if not tilt_first:
            theta += tz
        return theta, ox, oy

    for s in surfaces_raw:
        if s['surf_num'] > surf_num:
            break
        for r in _applied_records(s, 'before'):
            theta, ox, oy = _step(theta, ox, oy, r['decenter_x_m'],
                                  r['decenter_y_m'], r['tilt_z_deg'],
                                  bool(r['order']))
        if s['surf_num'] == surf_num:
            break
        if s.get('is_coordbrk'):
            p = s.get('aspheric_params', {}) or {}
            dcx = float(p.get(1, 0.0) or 0.0) * unit_scale
            dcy = float(p.get(2, 0.0) or 0.0) * unit_scale
            if float(p.get(3, 0.0) or 0.0) or float(p.get(4, 0.0) or 0.0):
                out_of_plane = True
            tz = float(p.get(5, 0.0) or 0.0)
            tilt_first = bool(int(float(p.get(6, 0.0) or 0.0)))
            theta, ox, oy = _step(theta, ox, oy, dcx, dcy, tz, tilt_first)
        for r in _applied_records(s, 'after'):
            theta, ox, oy = _step(theta, ox, oy, r['decenter_x_m'],
                                  r['decenter_y_m'], r['tilt_z_deg'],
                                  bool(r['order']))
    if out_of_plane and warn:
        warnings.warn(
            f"{filepath}: the DGRATING at surface {surf_num} sits behind a "
            f"COORDBRK with a non-zero tilt-x / tilt-y (PARM 3 / PARM 4).  "
            f"Only the transverse frame (z-roll + decenter) is folded into "
            f"the imported grating's 'angle_deg' / 'origin', so its "
            f"orientation is APPROXIMATE -- check it before using the "
            f"diffracted orders.",
            UserWarning, stacklevel=3)
    return theta, ox, oy


# ---------------------------------------------------------------------------
# Per-surface tilt / decenter (OpticStudio's Tilt/Decenter tab)
# ---------------------------------------------------------------------------
# Any surface may carry its own tilt and decenter.  OpticStudio 2023 R1 writes
# BOTH the before-surface and the after-surface values as ``SCBD`` records
# (finding A-4 of the s1-dgrating review; ``SCAD`` is not what it writes, but
# an ``SCAD`` line is still read, as an after-surface record):
#     SCBD <where> <order> <flag> <decenter x> <decenter y> <tilt x> <tilt y>
#          <tilt z>
# ``where`` is 1 = before the surface, 2 = after it; ``order`` is the
# COORDBRK PARM 6 flag (0 = decenter then tilt, 1 = tilt then decenter);
# decenters are in lens units, tilts in degrees.  The field positions are
# confirmed on an OpticStudio-written file (every field set to a distinct
# value and saved: ``SCBD 1 1 0 0.11 0.22 0.33 0.44 0.55`` and
# ``SCBD 2 0 0 -0.66 -0.77 -0.88 -0.99 -1.11``).  The third flag has not been
# decoded; it was 0 in every saved file.
#
# What is IMPLEMENTED (s1-apertures step 1): the transverse part -- a roll
# about z and a decenter -- of a before- or after-surface record.  It enters
# the DGRATING frame (``_dgrating_frame``: azimuth and origin, the same exact
# SE(2) product a COORDBRK roll / decenter gets) and the lens-axis check
# (``_check_lens_axis``), which refuses a decenter that leaves a lens surface
# off the flat prescription's axis.  A roll leaves a rotationally symmetric
# lens surface unchanged.  Checked against OpticStudio on the review's saved
# variant with a 30 deg roll before the second grating: the loader's kicks,
# traced through the file's relay with the exact ray tracer, land on the
# ZOS-API landings to 1 nm
# (tests/unit/test_zemax_loader_keeps_file_records.py).
#
# What stays REFUSED unless ``ignore_surface_tilt_decenter=True``: a tilt about
# x or y (it takes the surface out of the transverse plane; nothing in the
# flat prescription or the DGRATING frame can carry it), a non-zero third
# flag, a record on a COORDBRK row, an after-surface record that combines a
# roll with a decenter (its composition order has not been confirmed against
# an OpticStudio landing, and for that combination the order matters), and a
# record whose fields are not in the layout above.
#
# The records are NOT put into ``coord_breaks``: the consumers of that list
# (world_surfaces_from_prescription, trace(include_coord_breaks=True), the
# .zmx exporter) each place an entry by its integer ``surf_num`` in their own
# way, and an entry that shares a surface's number is placed before the
# surface by some and after it by others.  Carrying them there is engine
# plumbing (a later step).  They are listed in
# ``prescription['surface_tilt_decenter']`` with what was done to each.
_TILT_DECENTER_RECORDS = ('SCBD', 'SCAD')
_TILT_DECENTER_FIELDS = ('decenter_x', 'decenter_y', 'tilt_x', 'tilt_y',
                         'tilt_z')
_TILT_DECENTER_KEEP = ('surf_num', 'record', 'position', 'order', 'raw',
                       'decenter_x_m', 'decenter_y_m', 'tilt_x_deg',
                       'tilt_y_deg', 'tilt_z_deg')


def _tilt_decenter_record(keyword, tokens, raw, unit_scale):
    """One ``SCBD`` / ``SCAD`` line as a dict, with ``'nonzero'`` saying
    whether it moves the surface and ``'position'`` whether it acts before or
    after the surface.  A record whose layout is not the expected 3 flags + 5
    values keeps the named fields ``None`` and counts as non-zero when ANY
    numeric field is non-zero (the conservative reading)."""
    vals = []
    numeric = True
    for t in tokens[1:]:
        try:
            vals.append(float(t))
        except ValueError:
            numeric = False
            vals.append(t)
    rec = {'record': keyword, 'raw': raw, 'values': vals,
           'position': 'after' if keyword == 'SCAD' else 'unknown',
           'order': None, 'flag': None, 'layout_ok': False}
    if numeric and len(vals) >= 8:
        geo = vals[3:8]
        rec['nonzero'] = any(v != 0.0 for v in geo)
        dx, dy, tx, ty, tz = geo
        rec.update({'decenter_x_m': dx * unit_scale,
                    'decenter_y_m': dy * unit_scale,
                    'tilt_x_deg': tx, 'tilt_y_deg': ty, 'tilt_z_deg': tz})
        if keyword == 'SCBD':
            rec['position'] = {1.0: 'before', 2.0: 'after'}.get(vals[0],
                                                               'unknown')
        rec['order'] = int(vals[1]) if float(vals[1]).is_integer() else None
        rec['flag'] = vals[2]
        rec['layout_ok'] = (rec['position'] != 'unknown'
                            and rec['order'] in (0, 1))
        rec['text'] = (f"decenter x {dx:g}, decenter y {dy:g} (lens units), "
                       f"tilt x {tx:g}, tilt y {ty:g}, tilt z {tz:g} deg")
    else:
        rec['nonzero'] = any(isinstance(v, float) and v != 0.0 for v in vals)
        rec.update({k + ('_m' if k.startswith('decenter') else '_deg'): None
                    for k in _TILT_DECENTER_FIELDS})
        rec['text'] = 'fields not in the expected layout'
    if (keyword == 'SCBD' and numeric and 1 <= len(vals) < 8
            and vals[0] == 3.0):
        # ``SCBD 3 <mode> <surface>``: OpticStudio's COORDINATE RETURN on a
        # COORDBRK row (review N6: written for a coordinate break whose
        # coordinate return is set; its solved values are in the row's PARMs
        # and DISZ, which this loader reads anyway).  Checked on an
        # OpticStudio-saved file: with the record carrying no transform the
        # loaded geometry equals OpticStudio's frames.
        rec['position'] = 'coordinate_return'
        rec['text'] = (f"coordinate return (mode {vals[1]:g}"
                       + (f", to surface {vals[2]:g}" if len(vals) > 2 else '')
                       + "); the solved values are in the PARMs / DISZ")
    return rec


def _tilt_decenter_not_implemented(rec, on_coordbrk):
    """Why a non-zero record cannot be carried, or ``None`` when its
    transverse part (roll about z + decenter) is implemented."""
    if not rec['layout_ok']:
        return 'fields not in the expected layout'
    if on_coordbrk:
        return 'record on a COORDBRK row'
    if rec['tilt_x_deg'] or rec['tilt_y_deg']:
        return 'tilt about x / y is not implemented'
    if rec['flag']:
        return f"third flag {rec['flag']:g} is not decoded"
    if (rec['position'] == 'after' and rec['tilt_z_deg']
            and (rec['decenter_x_m'] or rec['decenter_y_m'])):
        return ('an after-surface record that combines a roll with a '
                'decenter (composition order not confirmed against '
                'OpticStudio)')
    return None


def _record_label(r):
    """``'before surface 12 SCBD'`` / ``'after surface 14 SCBD'``."""
    where = (r['position'] if r['position'] in ('before', 'after')
             else 'coordinate return at' if r['position'] == 'coordinate_return'
             else 'at')
    return f"{where} surface {r['surf_num']} {r['record']}"


def _check_tilt_decenter_records(surfaces_raw, filepath, ignore):
    """Classify every per-surface tilt / decenter record.

    Sets ``'status'`` on each record in ``surfaces_raw`` -- ``'zero'`` (an
    all-zero record, changes nothing), ``'applied'`` (its roll / decenter is
    carried, see the module note), ``'ignored'`` (on request) -- and refuses a
    non-zero record that cannot be carried unless ``ignore``.

    Returns ``(ignored, listed)``: the ignored records (the historical
    ``'ignored_tilt_decenter_records'`` entries, now with ``'position'`` and
    ``'order'``) and every record with its status, for
    ``'surface_tilt_decenter'``."""
    found, bad = [], []
    for s in surfaces_raw:
        for r in s.get('tilt_decenter_records', ()):
            r['surf_num'] = s['surf_num']
            if r['position'] == 'coordinate_return' and s.get('is_coordbrk'):
                # carried by the COORDBRK's own (solved) PARMs and DISZ
                r['status'] = 'coordinate_return'
                continue
            if not r['nonzero']:
                r['status'] = 'zero'
                continue
            found.append(r)
            why = _tilt_decenter_not_implemented(r, s.get('is_coordbrk'))
            if why is not None:
                bad.append((r, why))
            r['status'] = 'ignored' if ignore else 'applied'

    def _desc(rows):
        return '; '.join(
            f"{_record_label(r)} ({r['text']}; line {r['raw']!r}"
            + (f"; {why}" if why else '') + ")" for r, why in rows)

    if bad and not ignore:
        raise NotImplementedError(
            f"{filepath}: the file carries per-surface tilt / decenter that "
            f"load_zemax_zmx cannot carry: {_desc(bad)}.  Only the transverse "
            f"part (a roll about z and a decenter) is implemented.  Imported "
            f"without it, the surface would sit untilted and undecentred, and "
            f"every ray, grating order and landing after it would be wrong "
            f"with no symptom.  Pass ignore_surface_tilt_decenter=True to "
            f"import the file as if ALL its per-surface tilt / decenter "
            f"records were absent (they are then listed in "
            f"prescription['ignored_tilt_decenter_records']).")
    ignored = []
    if found and ignore:
        warnings.warn(
            f"{filepath}: per-surface tilt / decenter IGNORED on request "
            f"(ignore_surface_tilt_decenter=True): "
            f"{_desc([(r, None) for r in found])}.  The prescription places "
            f"these surfaces untilted and undecentred; the records are listed "
            f"in prescription['ignored_tilt_decenter_records'].",
            UserWarning, stacklevel=3)
        ignored = [{k: r[k] for k in _TILT_DECENTER_KEEP} for r in found]
    listed = [dict({k: r[k] for k in _TILT_DECENTER_KEEP},
                   status=r['status'])
              for s in surfaces_raw
              for r in s.get('tilt_decenter_records', ())]
    return ignored, listed


def _applied_records(s, position):
    """The applied per-surface records of raw surface ``s`` at ``position``
    (``'before'`` / ``'after'``), in file order."""
    return [r for r in s.get('tilt_decenter_records', ())
            if r.get('status') == 'applied' and r['position'] == position]


# ---------------------------------------------------------------------------
# Lens surfaces off the flat prescription's axis (review finding A-5)
# ---------------------------------------------------------------------------
# The flat prescription (``surfaces`` / ``thicknesses`` / ``elements``, what
# apply_real_lens and the traced chain read) puts every lens surface centred
# and untilted on ONE axis -- the first lens surface's axis, which is the
# frame of the returned prescription.  A pure transverse decenter between the
# object and the first lens surface, never undone, is an off-axis SOURCE
# (design cedar) and is returned as ``object_offset_m``, not refused.  A COORDBRK decenter or tilt (or a per-surface
# decenter) that is not undone before a lens surface used to vanish from it
# with no warning: on the design file a 0.5 mm decenter on S13 imported the
# whole relay centred.  The check below walks the file's frames in 3-D and
# refuses, unless the caller passes ``ignore_lens_decenter_tilt=True``, a
# lens surface (glass boundary, mirror, powered air surface) whose vertex is
# off the axis or whose axis is tilted -- in the UNFOLDED frame, so a proper
# mirror fold (COORDBRK tilt, MIRROR, COORDBRK tilt, negative DISZ), which the
# flat prescription represents correctly, is not refused: each mirror's
# reflection is undone about its vertex tangent plane.  A mirror's own tilt is
# its fold and is not judged; its vertex position is.  Rolls about z never
# matter for the rotationally symmetric surfaces this loader imports.
# Frames use the library's canonical COORDBRK convention
# (``raytrace.world._apply_coord_break``).
_AXIS_TOL_M = 1e-12        # vertex offset [m]: round-off is ~1e-17 m
_AXIS_TOL_SIN = 1e-12      # sine of the axis tilt: round-off is ~1e-16


def _cb_dict_from_raw(s, unit_scale):
    p = s.get('aspheric_params', {}) or {}
    return {'decenter_x_m': float(p.get(1, 0.0) or 0.0) * unit_scale,
            'decenter_y_m': float(p.get(2, 0.0) or 0.0) * unit_scale,
            'tilt_x_deg': float(p.get(3, 0.0) or 0.0),
            'tilt_y_deg': float(p.get(4, 0.0) or 0.0),
            'tilt_z_deg': float(p.get(5, 0.0) or 0.0),
            'order': int(float(p.get(6, 0.0) or 0.0))}


def _moves_axis(cb):
    """True when a frame step carries a decenter or a tilt about x / y."""
    return any(float(cb.get(k) or 0.0) for k in
               ('decenter_x_m', 'decenter_y_m', 'tilt_x_deg', 'tilt_y_deg'))


def _cb_text(cb):
    return (f"decenter x {cb['decenter_x_m'] * 1e3:g} mm, decenter y "
            f"{cb['decenter_y_m'] * 1e3:g} mm, tilt x {cb['tilt_x_deg']:g}, "
            f"tilt y {cb['tilt_y_deg']:g}, tilt z {cb['tilt_z_deg']:g} deg")


def _raw_is_powered(s, before, after):
    """A surface that acts on a ray (mirror, glass boundary, curvature, an
    air-powered SURFTYPE).  A DGRATING alone is not counted (flat; its frame
    is carried by its own origin / azimuth)."""
    return bool(s.get('is_mirror')
                or (before or 'air').lower() != 'air'
                or (after or 'air').lower() != 'air'
                or _raw_surface_curvature(s) != 0.0
                or _zmx_surface_acts_in_air(s))


def _frame_walk(surfaces_raw, kept, unit_scale, stop_surf_num=None):
    """Walk the file's frames in 3-D.

    Returns ``(anchors, stop_frame)``: one entry per lens surface in the
    window ``kept`` (Zemax surface numbers) with its UNFOLDED vertex
    ``'pu'``, rotation ``'Ru'`` (``Ru[:, 2]`` is the surface axis), whether
    it is a mirror, and the frame STEPS before it (each COORDBRK / applied
    per-surface record that is not the identity: ``{'text', 'kind'
    ('COORDBRK' / 'record'), 'surf_num', 'record', 'moves'`` (a decenter or a
    tilt about x / y), ``'roll'``, ``'after_powered'`` (the last powered
    surface of the FILE before the step, or ``None``)``}``); and the unfolded
    ``(vertex, rotation)`` of the STOP surface (``None`` when there is
    none).  The object (SURF 0) sits at the origin of the walk."""
    from ..raytrace.world import _apply_coord_break

    origin = np.zeros(3)
    R = np.eye(3)
    A = np.eye(3)          # unfolding map p -> A p + b (mirrors undone)
    b = np.zeros(3)
    medium = None
    last_powered = None
    steps = []
    anchors = []
    stop_frame = None

    def _step(kind, sn, cb, text, rec=None):
        moves = _moves_axis(cb)
        roll = bool(float(cb.get('tilt_z_deg') or 0.0))
        if moves or roll:
            steps.append({'text': text, 'kind': kind, 'surf_num': sn,
                          'record': rec, 'moves': moves, 'roll': roll,
                          'after_powered': last_powered})

    for s in surfaces_raw:
        if s.get('is_coordbrk'):
            cb = _cb_dict_from_raw(s, unit_scale)
            origin, R = _apply_coord_break(origin, R, cb)
            _step('COORDBRK', s['surf_num'], cb,
                  f"COORDBRK {s['surf_num']} ({_cb_text(cb)})")
        else:
            for r in _applied_records(s, 'before'):
                cb = dict(r, tilt_x_deg=0.0, tilt_y_deg=0.0)
                origin, R = _apply_coord_break(origin, R, cb)
                _step('record', s['surf_num'], cb,
                      f"{_record_label(r)} ({r['text']})", r)
            before = medium
            after = before if s.get('is_mirror') else s.get('glass')
            medium = after
            if s['surf_num'] == stop_surf_num:
                stop_frame = (A @ origin + b, A @ R)
            powered = _raw_is_powered(s, before, after)
            if (s['surf_num'] in kept and not _raw_surface_is_dgrating(s)
                    and powered):
                anchors.append({'surf_num': s['surf_num'],
                                'is_mirror': bool(s.get('is_mirror')),
                                'pu': A @ origin + b, 'Ru': A @ R,
                                'steps': list(steps)})
            if powered:
                last_powered = s['surf_num']
            if s.get('is_mirror'):
                n = R[:, 2]
                A_s = np.eye(3) - 2.0 * np.outer(n, n)
                b_s = 2.0 * n * float(n @ origin)
                b = A @ b_s + b
                A = A @ A_s
            for r in _applied_records(s, 'after'):
                cb = dict(r, tilt_x_deg=0.0, tilt_y_deg=0.0)
                origin, R = _apply_coord_break(origin, R, cb)
                _step('record', s['surf_num'], cb,
                      f"{_record_label(r)} ({r['text']})", r)
        t = s.get('thickness', 0.0)
        if t is not None and np.isfinite(t):
            origin = origin + float(t) * unit_scale * R[:, 2]
    return anchors, stop_frame


def _off_axis(anchors, o1, R1):
    """Anchors off the axis of the frame ``(o1, R1)``: vertex offset and axis
    tilt expressed in that frame (a mirror's tilt is its fold: not judged)."""
    out = []
    for an in anchors:
        q = R1.T @ (an['pu'] - o1)
        d = R1.T @ an['Ru'][:, 2]
        off = float(np.hypot(q[0], q[1]))
        sin_t = float(np.hypot(d[0], d[1]))
        if off > _AXIS_TOL_M or (not an['is_mirror'] and sin_t > _AXIS_TOL_SIN):
            out.append({
                'surf_num': an['surf_num'],
                'offset_x_m': float(q[0]), 'offset_y_m': float(q[1]),
                'tilt_deg': (None if an['is_mirror'] else float(
                    np.degrees(np.arcsin(min(sin_t, 1.0))))),
                'sources': [st['text'] for st in an['steps'] if st['moves']]})
    return out


def _check_lens_axis(surfaces_raw, kept, unit_scale, filepath, ignore,
                     stop_surf_num=None):
    """Judge the file's lens geometry against the flat prescription.

    Cases (coordinator rulings, s1-apertures step 1):

    * (b) every lens surface coaxial with the FIRST lens surface of the
      window, that axis parallel to the object's, and every displacement in
      front of it lying between the OBJECT and the first powered surface of
      the file (nothing powered in between): an OFF-AXIS SOURCE.  Accepted:
      the prescription returned is centred on the lens, and the object's
      (x, y) in that frame is returned as ``object_offset_m`` (with the
      frame's roll from the object's, ``frame_roll_deg``).
    * (a) a lens surface off the first lens surface's axis (a decenter / tilt
      between powered surfaces, or one undone after some of them) -- also a
      displacement in front of a window that starts AFTER a powered surface
      (loading group by group must not turn a lens-to-lens decenter into a
      "source offset"): REFUSED.
    * (d) the first lens surface's axis tilted from the object's: REFUSED.

    ``ignore=True`` imports the centred flat prescription in the refused
    cases, warns, and lists the surfaces off the OBJECT's axis.

    Returns a dict: ``'ignored'`` (the ignored list), ``'object_offset_m'`` /
    ``'frame_roll_deg'`` (``None`` when refused and ignored), ``'stop_centre'``
    ((x, y) of the STOP in the returned frame, or ``None``), ``'frame_surf'``
    (the Zemax surface whose axis IS that frame; ``None`` when ignored --
    the DGRATING frames then stay in the object's frame), ``'steps'`` (the
    frame steps in front of the first lens surface, which ``object_offset_m``
    / ``frame_roll_deg`` express)."""
    anchors, stop_frame = _frame_walk(surfaces_raw, kept, unit_scale,
                                      stop_surf_num)
    # the reference is the first LENS surface; a mirror's tilt is its fold,
    # so an all-mirror window is judged in the object's frame
    lens = [an for an in anchors if not an['is_mirror']]
    if lens:
        o1, R1 = lens[0]['pu'], lens[0]['Ru']
        front = lens[0]['steps']
    else:
        o1, R1, front = np.zeros(3), np.eye(3), []
    rel = _off_axis(anchors, o1, R1)
    sys_tilt = float(np.hypot(R1[0, 2], R1[1, 2]))
    v = R1.T @ (np.zeros(3) - o1)
    stop_centre = None
    if stop_frame is not None:
        c = R1.T @ (stop_frame[0] - o1)
        stop_centre = tuple(0.0 if abs(x) <= _AXIS_TOL_M else float(x)
                            for x in c[:2])
    obj = tuple(0.0 if abs(x) <= _AXIS_TOL_M else float(x) for x in v[:2])
    late = [st for st in front if st['moves'] and st['after_powered'] is not None]
    if (not rel and sys_tilt <= _AXIS_TOL_SIN
            and not (late and obj != (0.0, 0.0))):
        roll = float(np.degrees(np.arctan2(R1[1, 0], R1[0, 0])))
        if abs(roll) <= 1e-9:
            roll = 0.0
        return {'ignored': [], 'object_offset_m': obj,
                'frame_roll_deg': roll, 'stop_centre': stop_centre,
                'frame_surf': lens[0]['surf_num'] if lens else None,
                'steps': front}

    if rel:
        off = rel
        kind = (("a lens surface sits off the axis of the first lens surface "
                 f"(surface {lens[0]['surf_num']}): a decenter / tilt between "
                 f"powered surfaces, or one undone after some of them")
                if lens else
                "a mirror vertex sits off the object's axis (unfolded)")
    elif sys_tilt > _AXIS_TOL_SIN:
        off = [{'surf_num': lens[0]['surf_num'], 'offset_x_m': float(-v[0]),
                'offset_y_m': float(-v[1]),
                'tilt_deg': float(np.degrees(np.arcsin(min(sys_tilt, 1.0)))),
                'sources': [st['text'] for st in front if st['moves']]}]
        kind = ("the whole lens is tilted from the object's axis (a tilt "
                "between the object and the first lens surface, alone or with "
                "a decenter)")
    else:
        off = [{'surf_num': lens[0]['surf_num'], 'offset_x_m': float(-v[0]),
                'offset_y_m': float(-v[1]), 'tilt_deg': 0.0,
                'sources': [st['text'] for st in late]}]
        kind = (f"the window's first lens surface (surface "
                f"{lens[0]['surf_num']}) sits behind a decenter that FOLLOWS "
                f"powered surface {late[0]['after_powered']} outside the "
                f"window: a lens-to-lens decenter, not an off-axis source "
                f"(that needs nothing powered between the object and the "
                f"displacement)")

    def _one(o):
        tilt = ('' if o['tilt_deg'] is None
                else f", axis tilt {o['tilt_deg']:.6g} deg")
        return (f"surface {o['surf_num']} (vertex offset "
                f"({o['offset_x_m'] * 1e3:+.9f}, {o['offset_y_m'] * 1e3:+.9f})"
                f" mm{tilt})")

    srcs = []
    for o in off:
        for x in o['sources']:
            if x not in srcs:
                srcs.append(x)
    shown = ', '.join(_one(o) for o in off[:6])
    if len(off) > 6:
        shown += (f", and {len(off) - 6} more (surfaces "
                  f"{', '.join(str(o['surf_num']) for o in off[6:])})")
    desc = (shown + '; moved by: '
            + ('; '.join(srcs) if srcs else 'the mirror geometry'))
    if not ignore:
        raise NotImplementedError(
            f"{filepath}: the flat prescription ('surfaces' / 'thicknesses' "
            f"/ 'elements', what apply_real_lens and the traced chain read) "
            f"places every lens surface centred and untilted on one axis, but "
            f"in this file {kind}: {desc}.  Imported, these surfaces would "
            f"sit on the axis and every ray, grating order and landing "
            f"through them would be wrong with no symptom.  (Rolls about z, "
            f"proper mirror folds and a pure decenter of the source between "
            f"the object and the first powered surface -- returned as "
            f"object_offset_m -- are not affected.)  Pass "
            f"ignore_lens_decenter_tilt=True to import the centred flat "
            f"prescription anyway: the offsets from the object's axis are "
            f"then listed in prescription['ignored_lens_decenter_tilt'], and "
            f"the COORDBRK geometry stays in prescription['coord_breaks'] for "
            f"trace(include_coord_breaks=True).")
    ign = _off_axis(anchors, np.zeros(3), np.eye(3))
    warnings.warn(
        f"{filepath}: lens surfaces off the flat prescription's axis, "
        f"IGNORED on request (ignore_lens_decenter_tilt=True): {kind}: "
        f"{desc}.  The flat prescription places them centred and untilted; "
        f"their offsets from the object's axis are listed in "
        f"prescription['ignored_lens_decenter_tilt'].",
        UserWarning, stacklevel=3)
    return {'ignored': ign, 'object_offset_m': None, 'frame_roll_deg': None,
            'stop_centre': stop_centre, 'frame_surf': None, 'steps': []}


def _object_offset_by_config(surfaces_raw, kept, unit_scale, rows):
    """``{config: (x, y) or None}`` recomputed from the captured named
    multi-configuration rows that drive a COORDBRK's PARM (``PRAM <surface>
    <config> <value> 0 <PARM number> ...``: ``index`` = the surface,
    ``fields_provisional[1]`` = the PARM number, ``value`` in lens units /
    degrees).  ``None`` per configuration whose geometry is refused; the
    whole result is ``None`` when no such row exists.  Only PRAM rows on
    COORDBRK rows are applied (THIC and the other operands are not)."""
    cb_surfs = {s['surf_num']: k for k, s in enumerate(surfaces_raw)
                if s.get('is_coordbrk')}
    drive = []
    for r in rows:
        if r.get('layout') != 'named' or r.get('operand') != 'PRAM':
            continue
        prov = r.get('fields_provisional') or []
        if r.get('index') not in cb_surfs or len(prov) < 2:
            continue
        try:
            parm = int(prov[1])
            val = float(r['value'])
        except (TypeError, ValueError):
            continue
        if 1 <= parm <= 6:
            drive.append((int(r['config']), r['index'], parm, val))
    if not drive:
        return None
    out = {}
    for c in sorted({d[0] for d in drive}):
        raw = list(surfaces_raw)
        for _c, sn, parm, val in drive:
            if _c != c:
                continue
            k = cb_surfs[sn]
            s2 = dict(raw[k])
            s2['aspheric_params'] = dict(s2.get('aspheric_params') or {})
            s2['aspheric_params'][parm] = val
            raw[k] = s2
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            try:
                res = _check_lens_axis(raw, kept, unit_scale, '', False)
                out[c] = res['object_offset_m']
            except NotImplementedError:
                out[c] = None
    return out


# ---------------------------------------------------------------------------
# Surface apertures (CLAP / OBSC / SQAP / SQOB / ELAP / ELOB / FLAP / OBDC)
# and the mechanical semi-diameter (MEMA)
# ---------------------------------------------------------------------------
# OpticStudio clips rays at a surface's APERTURE record, not at its DIAM (the
# DIAM is usually the beam footprint Zemax computes).  These records used to
# be dropped with no warning (design larch: CLAP 9.8 mm on the stop surface,
# SQAP 12.71 mm half-widths on S15 / S16, FLAP 12.7 mm on S29 / S30).  They
# now land on per-surface keys whose names say radius / half-width and
# metres, plus ``prescription['surface_apertures']``, which also keeps the
# ones outside the imported window.  Layout (lens units):
#     CLAP <min radius> <max radius> <pickup surface>   circular aperture
#     OBSC <min radius> <max radius> <pickup surface>   circular obscuration
#     SQAP <x half-width> <y half-width> <pickup>       rectangular aperture
#     SQOB <x half-width> <y half-width> <pickup>       rectangular obscur.
#     ELAP <x half-width> <y half-width> <pickup>       elliptical aperture
#     ELOB <x half-width> <y half-width> <pickup>       elliptical obscur.
#     FLAP <first field> <radius> <pickup>              floating aperture
#     OBDC <decenter x> <decenter y>                    aperture decenter
#     MEMA <radius> ...                                 mechanical semi-dia.
# The pickup field is a surface number when non-zero: design larch's S16 SQAP
# carries 15 and the same half-widths as S15 (OpticStudio saves the evaluated
# values).  A record that does not decode this way -- or a user-defined /
# spider aperture -- warns and is listed; nothing is applied by any engine in
# this step.
_APERTURE_RECORDS = {
    'CLAP': ('clear_aperture_min_radius_m', 'clear_aperture_radius_m'),
    'OBSC': ('obscuration_min_radius_m', 'obscuration_radius_m'),
    'SQAP': ('rectangular_aperture_half_width_x_m',
             'rectangular_aperture_half_width_y_m'),
    'SQOB': ('rectangular_obscuration_half_width_x_m',
             'rectangular_obscuration_half_width_y_m'),
    'ELAP': ('elliptical_aperture_half_width_x_m',
             'elliptical_aperture_half_width_y_m'),
    'ELOB': ('elliptical_obscuration_half_width_x_m',
             'elliptical_obscuration_half_width_y_m'),
    'FLAP': (None, 'floating_aperture_radius_m'),
    'OBDC': ('aperture_decenter_x_m', 'aperture_decenter_y_m'),
}
#: Aperture records recognised but not decoded (user-defined apertures /
#: obscurations, spiders): warned and listed.
_APERTURE_UNDECODED = frozenset({'UDAP', 'UDOB', 'SPID', 'SPDR'})
#: Every per-surface key the aperture block can add (metres unless named).
_APERTURE_KEYS = tuple(k for pair in _APERTURE_RECORDS.values()
                       for k in pair if k) + ('aperture_pickup_surf',
                                              'mechanical_radius_m')


def _parse_aperture_record(surf, keyword, tokens, raw):
    """Decode one aperture / MEMA line onto raw surface ``surf`` (lens units;
    scaled to metres when the elements are built).  Undecodable lines are
    kept under ``'aperture_unparsed'``."""
    if keyword == 'MEMA':
        try:
            surf['mechanical_radius'] = float(tokens[1])
        except (IndexError, ValueError):
            surf.setdefault('aperture_unparsed', []).append(raw)
        return
    surf.setdefault('aperture_records', []).append(raw)
    if keyword in _APERTURE_UNDECODED:
        surf.setdefault('aperture_unparsed', []).append(raw)
        return
    names = _APERTURE_RECORDS[keyword]
    try:
        a, b_ = float(tokens[1]), float(tokens[2])
        pick = None
        if keyword != 'OBDC' and len(tokens) > 3:
            pv = float(tokens[3])
            if pv != 0.0:
                if not pv.is_integer():
                    raise ValueError('pickup field is not a surface number')
                pick = int(pv)
    except (IndexError, ValueError):
        surf.setdefault('aperture_unparsed', []).append(raw)
        return
    if keyword == 'FLAP' and a != 0.0:
        # the first field of a floating aperture has not been decoded
        surf.setdefault('aperture_unparsed', []).append(raw)
    ap = surf.setdefault('aperture', {})
    if names[0] is not None:
        ap[names[0]] = a
    ap[names[1]] = b_
    if pick is not None:
        surf['aperture_pickup_surf'] = pick


def _aperture_keys_m(s, unit_scale):
    """Per-surface aperture keys of raw surface ``s``, in metres."""
    out = {k: float(v) * unit_scale
           for k, v in (s.get('aperture') or {}).items()}
    if s.get('aperture_pickup_surf') is not None:
        out['aperture_pickup_surf'] = int(s['aperture_pickup_surf'])
    if s.get('mechanical_radius') is not None:
        out['mechanical_radius_m'] = float(s['mechanical_radius']) * unit_scale
    return out


def _collect_surface_apertures(surfaces_raw, kept, unit_scale, filepath):
    """``prescription['surface_apertures']``: every surface of the FILE with
    an aperture record (in the imported window or not), and the warning for
    the records that could not be decoded."""
    out = []
    unparsed = []
    for s in surfaces_raw:
        recs = s.get('aperture_records') or []
        bad = list(s.get('aperture_unparsed') or [])
        if not recs and not bad:
            continue
        keys = _aperture_keys_m(s, unit_scale)
        keys.pop('mechanical_radius_m', None)
        entry = {'surf_num': s['surf_num'],
                 'in_window': s['surf_num'] in kept,
                 'raw': list(recs), 'unparsed_records': bad}
        entry.update(keys)
        out.append(entry)
        unparsed += [f"surface {s['surf_num']} {r!r}" for r in bad]
    if unparsed:
        warnings.warn(
            f"{filepath}: surface aperture record(s) that could not be "
            f"decoded: {'; '.join(unparsed)}.  They are listed under "
            f"prescription['surface_apertures'][...]['unparsed_records'] and "
            f"are NOT represented by any per-surface key.",
            UserWarning, stacklevel=3)
    return out


# ---------------------------------------------------------------------------
# Multi-configuration rows (MNUM block)
# ---------------------------------------------------------------------------
# Two layouts.  The old one writes ``MCON <operand> ...`` rows.  OpticStudio
# 2022+ writes one column-0 row per operand and configuration, NAMED after the
# operand: ``PRAM 10 2 -4 0 2 0 2 1 ...`` = operand PRAM, surface (or wave /
# field) number 10, configuration 2, value -4 (design larch: PRAM 10 / 12 carry
# the grating orders 0 / -4 and 0 / -2 of configurations 1 / 2, which is what
# its file name says).  Those rows were not captured (review finding A-6: "2
# configurations, 0 MCON operand row(s)"), and a row named after a surface
# keyword (``CONI``) was read as the last surface's conic.


def _named_mce_row(line, tokens):
    """The decoded row when ``line`` is a named multi-configuration row (a
    column-0 line ``<OPERAND> <int> <int> <value> ...``), else ``None``."""
    if not line or line[0].isspace() or len(tokens) < 4:
        return None
    op = tokens[0]
    if not (op.isalnum() and op.isupper()) or op in ('SURF', 'MCON', 'MNUM'):
        return None
    try:
        index, config = int(tokens[1]), int(tokens[2])
    except ValueError:
        return None
    try:
        value = float(tokens[3])
    except ValueError:
        value = tokens[3]
    prov = []
    for tok in tokens[4:]:
        try:
            prov.append(float(tok))
        except ValueError:
            prov.append(tok)
    return {'raw': line.strip(), 'operand': op, 'layout': 'named',
            'index': index, 'config': config, 'value': value,
            'fields_provisional': prov}


def _check_surface_types(lens_surfaces, filepath, ignore):
    """Refuse (default) a surface INSIDE the imported window whose TYPE this
    loader imports without its optical effect; with the type named in
    ``ignore`` import it as its base conic and record what was not read.

    Returns the ``'ignored_surface_types'`` list: ``{'surf_num', 'type',
    'type_args', 'lost', 'unread': {'PARM': n, 'XDAT': n}}`` per ignored
    surface (``unread`` counts the PARM rows with a non-zero value and the
    XDAT rows that were NOT read, so nobody later takes the conic for the
    whole surface), and the ``'library_convention_surface_types'`` list:
    ``{'surf_num', 'type'}`` per QBFS / QCON surface, decoded by this
    library's own convention (warned once per load, never refused)."""
    ign = {str(t).upper() for t in (ignore or ())}
    bad, kept, conv = [], [], []
    for s in lens_surfaces:
        t = (s.get('type') or 'STANDARD').upper()
        if t in _ZEMAX_FULLY_IMPORTED_TYPES:
            continue
        if t in _ZEMAX_LIBRARY_CONVENTION_TYPES:
            conv.append({'surf_num': s['surf_num'], 'type': t})
            continue
        lost = _ZEMAX_DROPPED_EFFECT.get(
            t, 'its PARM / XDAT parameters (a type this loader does not '
               'decode)')
        rec = {'surf_num': s['surf_num'], 'type': t,
               'type_args': s.get('type_args'),
               'lost': lost,
               'unread': {'PARM': len(_raw_surface_nonzero_parms(s)),
                          'XDAT': int(s.get('xdat_rows', 0))}}
        (kept if t in ign else bad).append(rec)

    def _desc(rows):
        return '; '.join(
            f"surface {r['surf_num']} TYPE {r['type']}"
            + (f" ({r['type_args']})" if r['type_args'] else '')
            + f" -- loses {r['lost']}"
            + (f" [{r['unread']['XDAT']} XDAT row(s) unread]"
               if r['unread']['XDAT'] else '')
            for r in rows)

    if bad:
        types = sorted({r['type'] for r in bad})
        raise NotImplementedError(
            f"{filepath}: the imported window holds surface(s) whose optical "
            f"effect load_zemax_zmx cannot import: {_desc(bad)}.  Imported, "
            f"each would be its base conic only, and every ray, field and "
            f"result through it would be wrong with no symptom.  Pass "
            f"ignore_surface_types={types!r} to import them as their base "
            f"conic anyway (then listed with the unread rows in "
            f"prescription['ignored_surface_types']), or narrow the window "
            f"with surface_range.")
    if conv:
        warnings.warn(
            f"{filepath}: "
            + '; '.join(f"surface {r['surf_num']} TYPE {r['type']}"
                        for r in conv)
            + " -- decoded by this library's own convention (Forbes Q-bfs / "
              "Q-con: PARM 0 = normalisation radius, PARM n = a_(n-1), DIAM "
              "as the fallback radius), not an OpticStudio type name "
              "(OpticStudio writes its Q types as QED_TYPE / QFREEFORM) and "
              "not verified against OpticStudio.  Listed in "
              "prescription['library_convention_surface_types'].",
            UserWarning, stacklevel=3)
    return kept, conv


def _as_loaded_surfaces(surfaces):
    """s1-layout R1: the identity of a lens-only surface list -- enough to
    tell "this is still the list the loader returned, starting at the same
    surface": the number of surfaces, and the first and last surface's
    radius [m], conic and the medium behind / in front of it.  Stored as
    ``prescription['as_loaded_surfaces']``; compared by
    :func:`_as_loaded_surfaces_mismatch`."""
    def one(s, glass_key):
        r = s.get('radius')
        return {'radius': float(r) if r is not None else None,
                'conic': float(s.get('conic') or 0.0),
                glass_key: s.get(glass_key)}
    if not surfaces:
        return {'n_surfaces': 0, 'first': None, 'last': None}
    return {'n_surfaces': len(surfaces),
            'first': one(surfaces[0], 'glass_after'),
            'last': one(surfaces[-1], 'glass_before')}


def _as_loaded_surfaces_mismatch(prescription):
    """``None`` when ``prescription['surfaces']`` is still the list recorded
    in ``prescription['as_loaded_surfaces']`` (or no record exists: a
    hand-built / ``.txt`` prescription); else a short description of what
    differs.  Only the FIRST surface is compared (s1-layout L1: the object
    keys describe the object side; a tail cut or a removed middle group
    keeps them valid).  Radii compare to 1e-12 relative (scale_prescription
    scales the record with the surfaces).  Defeated only by a front cut
    whose new first surface matches the old one."""
    rec = prescription.get('as_loaded_surfaces')
    if not isinstance(rec, dict):
        return None
    now = _as_loaded_surfaces(prescription.get('surfaces') or [])

    def same(a, b):
        if a is None or b is None:
            return a is b
        for k, va in a.items():
            vb = b.get(k)
            if k in ('radius', 'conic') and va is not None and vb is not None:
                va, vb = float(va), float(vb)
                if va == vb or (np.isfinite(va) and np.isfinite(vb) and abs(
                        va - vb) <= 1e-12 * max(abs(va), abs(vb))):
                    continue
                return False
            if va != vb:
                return False
        return True

    # s1-layout L1: the object keys describe the OBJECT SIDE only, so only
    # the first surface decides.  A copy that keeps the front of the system
    # (a tail cut, a middle group removed) is still described correctly; the
    # count and the last surface are recorded but never refused on.
    if not same(rec.get('first'), now['first']):
        def desc(e):
            e = e or {}
            r = e.get('radius')
            rs = '%.6g mm' % (float(r) * 1e3) if r is not None else 'none'
            return f"R = {rs}, glass behind it {e.get('glass_after')!r}"
        return (f"the first surface is now {desc(now['first'])}; as loaded "
                f"{desc(rec.get('first'))}")
    return None


def _object_distance(surfaces_raw, first_lens_surf_num):
    """The LEGACY ``object_distance``: the plane the legacy consumers launch
    their source from, as a distance in front of the first lens surface
    (lens units / metres, as ``surfaces_raw`` carries them).  Never ``inf``.

    * object at INFINITY (SURF 0 DISZ INFINITY): exactly what the loader
      returned before s1-apertures -- the sum from the STOP when there is one
      (0 when the stop lies behind the first lens), else from SURF 0, with
      the infinite DISZ contributing 0.  The canonical / HF fits, HFPI and the
      subaperture propagator put their source plane there; 0 means "on the
      first surface", a valid input plane for a collimated field.
    * FINITE object: the sum from the STOP when it lies AT or BEFORE the first
      lens surface (the TX-plane convention), else from SURF 0 (s1-apertures:
      a stop behind the first lens used to give 0 and drop the leading gaps,
      47.80 mm on design larch).

    The true conjugate -- object to first lens vertex, ``inf`` for an object
    at infinity -- is :func:`_object_to_first_vertex`.  ``.zmx`` loader
    only: the ``.txt`` loader keeps its own rule."""
    first = next((i for i, s in enumerate(surfaces_raw)
                  if s['surf_num'] == first_lens_surf_num), None)
    if first is None:
        return 0.0
    stop = next((i for i, s in enumerate(surfaces_raw) if s.get('is_stop')),
                None)
    if not np.isfinite(surfaces_raw[0].get('thickness', 0.0)):
        start = stop if stop is not None else 0          # the old rule
    else:
        start = stop if (stop is not None and stop <= first) else 0
    total = 0.0
    for i in range(start, first):
        t = surfaces_raw[i].get('thickness', 0.0)
        if np.isfinite(t):
            total += t
    return total


def _object_to_first_vertex(surfaces_raw, first_lens_surf_num):
    """The true object conjugate: the sum of every thickness (DISZ, coordinate
    breaks included) from SURF 0 to the first lens surface -- the object to
    first-vertex distance along a straight axis -- and ``inf`` when SURF 0's
    DISZ is INFINITY."""
    first = next((i for i, s in enumerate(surfaces_raw)
                  if s['surf_num'] == first_lens_surf_num), None)
    if first is None:
        return 0.0
    if not np.isfinite(surfaces_raw[0].get('thickness', 0.0)):
        return float('inf')
    return float(sum(surfaces_raw[i].get('thickness', 0.0) or 0.0
                     for i in range(0, first)))


def _element_is_optical_anchor(e):
    """True when an element actually does something to a ray -- a mirror, a
    glass boundary, or a diffractive surface.

    Everything else (flat air-to-air dummy planes, the ``truncate here`` stop
    plane of design willow, reference surfaces) contributes only its axial gap,
    which is exactly how a consumer collapses them by hand.  Used to measure
    a DOE's ``gap_before`` / ``gap_after`` to the neighbouring REAL elements
    so the chain can bookkeep them."""
    if e.get('element_type') == 'mirror':
        return True
    if e.get('diffractive') is not None:
        return True
    gb = (e.get('glass_before') or 'air')
    ga = (e.get('glass_after') or 'air')
    return gb.lower() != 'air' or ga.lower() != 'air'


def _collect_diffractives(elements, thicknesses, surfaces_raw, unit_scale,
                          filepath, frame_surf=None):
    """Top-level ``'diffractives'`` list: every imported DGRATING, in surface
    order, with its transverse frame resolved and its axial gaps to the
    neighbouring optical elements measured.

    GAP CONVENTION -- each axial leg is recorded EXACTLY ONCE, because the
    chain adds ``gap_before + gap_after`` for every DOE entry it is handed:

      * ``gap_before`` is the distance from the previous optical element
        (mirror / glass boundary / another DGRATING), with flat air-to-air
        dummy planes collapsed into it.  It is the TRUE transport distance
        while the intervening legs are free space, which is the only case
        this importer accepts: it is a raw axial thickness, and the chain
        transports it through air, so a DGRATING ruled on a glass substrate
        would be placed at the wrong optical distance.  That layout is
        REFUSED (``NotImplementedError``) rather than imported, per niche C2 --
        earlier revisions of this docstring claimed the distance was true for
        any gaps, and it is not.
      * ``gap_after`` is the TRAILING leg to the next optical element -- and
        is 0.0 when that element is another DGRATING, because that grating's
        own ``gap_before`` already carries the leg.

    Without that second rule the inter-DOE distance is recorded twice (once
    as DOE_k's ``gap_after``, once as DOE_(k+1)'s ``gap_before``) and the
    documented drop-in transports it twice: measured on a
    lens -20mm- DOE -10mm- DOE -7mm- lens layout, 47 mm instead of 37 mm, a
    31.6% chief-ray error at the target.  Design willow's crossed pair sits at
    DISZ 0.0, so it could never expose it.

    ``gap_after`` is also 0.0 for a DGRATING that is the LAST element of the
    imported window -- there is no following anchor, and the remaining
    distance to the image plane is the consumer's ``final_distance``, exactly
    as for a trailing lens surface.

    Mutates each element's own ``'diffractive'`` dict in place (the list holds
    the SAME objects, so the two can never drift apart)."""
    idx = [i for i, e in enumerate(elements)
           if e.get('diffractive') is not None]
    if not idx:
        return []
    anchor = [_element_is_optical_anchor(e) for e in elements]
    n_el = len(elements)

    def _sum_t(j0, j1):
        return float(sum(thicknesses[j] for j in range(j0, j1)
                         if 0 <= j < len(thicknesses)))

    def _span_media(j0, j1):
        """Non-air media the legs in ``[j0, j1)`` traverse, as
        ``[(surf_num, glass_name, thickness), ...]``.

        The leg leaving element ``j`` sits in element ``j``'s ``glass_after``,
        so a gap summed by ``_sum_t`` is a FREE-SPACE distance only while every
        one of those is air (niche C2).
        """
        bad = []
        for j in range(j0, j1):
            if not (0 <= j < len(thicknesses)) or j >= n_el:
                continue
            g = (elements[j].get('glass_after') or 'air')
            if g.lower() != 'air' and abs(float(thicknesses[j])) > 0.0:
                bad.append((elements[j].get('surf_num'), g,
                            float(thicknesses[j])))
        return bad

    out = []
    for i in idx:
        p = i - 1
        while p > 0 and not anchor[p]:
            p -= 1
        q = i + 1
        while q < n_el - 1 and not anchor[q]:
            q += 1
        d = elements[i]['diffractive']
        theta, ox, oy = _dgrating_frame(
            surfaces_raw, elements[i]['surf_num'], unit_scale, filepath)
        if frame_surf is not None:
            # s1-apertures: express the frame in the RETURNED prescription's
            # frame, the first lens surface's axis (it differs from the
            # object's by a source decenter / roll; see object_offset_m)
            t1, x1, y1 = _dgrating_frame(surfaces_raw, frame_surf,
                                         unit_scale, filepath, warn=False)
            c1 = np.cos(np.deg2rad(t1))
            s1 = np.sin(np.deg2rad(t1))
            dx, dy = ox - x1, oy - y1
            theta = theta - t1
            ox, oy = c1 * dx + s1 * dy, -s1 * dx + c1 * dy
        # local azimuth + the enclosing z-roll (a +theta roll turns the local
        # axes counter-clockwise, so local +y lands on global -x at +90 deg),
        # reported in [0, 360)
        d['angle_deg'] = float((d['angle_deg'] + theta) % 360.0)
        d['origin'] = (float(d['origin'][0] + ox), float(d['origin'][1] + oy))
        d['surf_num'] = elements[i]['surf_num']
        d['comment'] = elements[i].get('comment', '')
        d['semi_diameter'] = elements[i].get('semi_diameter')
        d['gap_before'] = _sum_t(max(p, 0), i)
        # The next anchor's own gap_before carries the leg when that anchor is
        # another DGRATING -- see the GAP CONVENTION above.  (``q`` is capped
        # at n_el-1 by the scan, so check that it really is an anchor.)
        _next_is_doe = (q < n_el and anchor[q]
                        and elements[q].get('diffractive') is not None)
        d['gap_after'] = 0.0 if _next_is_doe else _sum_t(i, q)
        # niche C2: FLAG a gap that is not free space.  ``_sum_t`` adds raw
        # axial thicknesses, and the chain transports gap_before + gap_after
        # through AIR, so a leg inside glass -- the grating-ruled-on-a-substrate
        # layout -- would be propagated at the wrong optical distance with no
        # symptom.  For a 3 mm N-BK7 plate that is 1.0 mm of misplaced focus
        # (t - t/n at n = 1.5169).
        #
        # The marker is recorded here and REFUSED at the point of use
        # (``_parse_doe_entry``) rather than at import, because
        # ``load_zemax_zmx`` serves far more than the DOE drop-in -- geometry,
        # surfaces, glasses -- and none of that is wrong for such a file.  Only
        # the gap bookkeeping is, so only the consumer of the gaps refuses.
        _media = []
        for _which, (_j0, _j1) in (('gap_before', (max(p, 0), i)),
                                   ('gap_after', (i, q) if not _next_is_doe
                                    else (i, i))):
            for _s, _g, _t in _span_media(_j0, _j1):
                _media.append({'gap': _which, 'surf_num': _s, 'glass': _g,
                               'thickness': _t})
        if _media:
            d['gap_media'] = _media
            warnings.warn(
                f"{filepath}: DGRATING at Zemax surface "
                f"{elements[i]['surf_num']} has an axial gap that does NOT lie "
                f"in free space -- it traverses "
                + ', '.join(f"{m['thickness'] * 1e3:.4f} mm of {m['glass']!r} "
                            f"(surface {m['surf_num']}, {m['gap']})"
                            for m in _media)
                + ".  gap_before / gap_after are raw axial thicknesses and "
                "propagate_traced_carrier_chain transports them through AIR, "
                "so this grating would be placed at the wrong optical "
                "distance (the error is t - t/n per glass leg).  The rest of "
                "the import is unaffected; the DOE entry itself is REFUSED if "
                "handed to the chain.  Split the run at the substrate and "
                "supply the legs explicitly.",
                RuntimeWarning, stacklevel=2)
        out.append(d)
        warnings.warn(
            f"{filepath}: Zemax surface {d['surf_num']} is a DGRATING.  Its "
            f"GEOMETRY is imported as the flat/conic surface it is, and its "
            f"grating data (period {d['period'] * 1e6:.4f} um, design order "
            f"{d['order']}, azimuth {d['angle_deg']:.1f} deg) is attached at "
            f"prescription['diffractives'] -- but NO diffraction is applied "
            f"by apply_real_lens / apply_real_lens_traced, which propagate "
            f"the surface as flat.  Run the orders explicitly: put "
            f"{{'doe': rx['diffractives'][k]}} in "
            f"propagate_traced_carrier_chain's groups list (its gap_before "
            f"{d['gap_before'] * 1e3:.4f} mm / gap_after "
            f"{d['gap_after'] * 1e3:.4f} mm are then bookkept for you -- "
            f"give the group that FOLLOWS the last DOE entry gap_before=0, "
            f"since gap_after already carries that leg), one "
            f"order per congruence via propagate_traced_carrier_chain_multi.",
            UserWarning, stacklevel=3)
    return out


def load_zemax_zmx(filepath: str,
                   surface_range: Optional[Tuple[int, int]] = None,
                   name: Optional[str] = None, *,
                   ignore_surface_tilt_decenter: bool = False,
                   ignore_lens_decenter_tilt: bool = False,
                   ignore_surface_types: Sequence[str] = ()
                   ) -> Dict[str, Any]:
    """Parse a Zemax ``.zmx`` text file and return a lens prescription dict.

    Reads the surface table from a Zemax sequential lens file and builds a
    prescription dict compatible with :func:`apply_real_lens`.  Handles
    standard spherical surfaces, even-aspheric surfaces (EVENASPH), and
    Forbes Q-type surfaces under the type names QBFS / QCON (v4.15.1+).
    QBFS / QCON are THIS LIBRARY'S OWN convention (PARM 0 = normalisation
    radius, PARM n = a_(n-1), DIAM as the fallback radius), not OpticStudio
    type names -- OpticStudio writes its Q types as QED_TYPE / QFREEFORM,
    which are refused -- and the decode is not verified against
    OpticStudio; such surfaces load with one warning and are listed in
    ``'library_convention_surface_types'``.  Q-type surfaces
    are emitted with the canonical LumenAiry freeform keys
    ``freeform_type``, ``q_bfs_coeffs`` / ``q_con_coeffs`` and
    ``r_max`` -- consult :func:`surface_sag_q_bfs` /
    :func:`surface_sag_q_con` for the consumer side.

    Parameters
    ----------
    filepath : str
        Path to the .zmx file.
    surface_range : tuple of (int, int), optional
        Which Zemax surface numbers to include as lens surfaces, given as
        ``(first, last)`` inclusive.  For example, ``(2, 4)`` extracts
        surfaces 2, 3, and 4 from the Zemax file.  If *None*, all surfaces
        between the first and last glass surfaces are automatically detected.
    name : str, optional
        Human-readable label.  If *None*, derived from the filename.
    ignore_surface_tilt_decenter : bool, default False
        Per-surface tilt / decenter (OpticStudio's Tilt/Decenter tab).
        OpticStudio 2023 writes the before-surface record as ``SCBD 1 ...``
        and the AFTER-surface record as ``SCBD 2 ...`` (an ``SCAD`` line is
        read as an after-surface record too).  The transverse part -- a roll
        about z and a decenter -- is implemented: it is folded into the
        DGRATING azimuth / origin and judged by the lens-axis check (see
        ``ignore_lens_decenter_tilt``).  A record the loader cannot carry (a
        tilt about x / y, an undecoded flag, an after-surface record that
        combines a roll with a decenter, a record on a COORDBRK row, an
        unexpected layout) raises ``NotImplementedError`` naming the surface,
        the position (before / after) and the record.  ``True`` imports the
        file as if ALL non-zero per-surface records were absent (surfaces
        untilted and undecentred, the historical behaviour), warns, and lists
        them under ``'ignored_tilt_decenter_records'``.  All-zero records are
        accepted either way.
    ignore_lens_decenter_tilt : bool, default False
        The flat prescription (``'surfaces'`` / ``'thicknesses'`` /
        ``'elements'``) places every lens surface centred and untilted on one
        axis.  A file whose COORDBRK decenters / tilts (or per-surface
        decenters) put a lens surface off that axis -- not undone before it,
        in the frame unfolded at each mirror -- raises
        ``NotImplementedError`` naming the surfaces, their offsets and the
        records that moved them (review finding A-5: such a geometry used to
        be dropped with no warning).  Refused: a lens surface off the FIRST
        lens surface's axis (a decenter / tilt between powered surfaces, or
        one undone after some of them), and a tilt of the whole lens from the
        object (alone or with a decenter).  NOT refused: rolls about z,
        proper mirror folds, and a pure transverse decenter between the
        object and the first lens surface that is never undone -- an
        off-axis SOURCE: the prescription returned is centred on the lens
        and the offset is returned as ``'object_offset_m'`` (warned once).
        ``True`` imports the centred flat prescription in the refused cases,
        warns, and lists the surfaces off the OBJECT's axis under
        ``'ignored_lens_decenter_tilt'``; the COORDBRK geometry stays in
        ``'coord_breaks'``.  It also accepts a STOP that lies on the source
        side of a source decenter inside the surface window (refused
        otherwise: as a lens-only surface it would be applied centred on the
        lens axis).
    ignore_surface_types : sequence of str, default ()
        A surface INSIDE the imported window whose TYPE this loader imports
        without its optical effect (BINARY_2 / BINARY_1 phase, PARAXIAL /
        PARAX_XY focal lengths, TOROIDAL / BICONICX second radius, the
        QED_TYPE Q-type asphere, GRINSUR1 gradient index, USERSURF, and any
        type not in the fully-imported list STANDARD / EVENASPH / COORDBRK /
        DGRATING or the library-convention QBFS / QCON) raises
        ``NotImplementedError`` naming the surface, the type, what is lost
        and this keyword.  Naming the type here (e.g.
        ``ignore_surface_types=['BINARY_2']``) imports such surfaces as their
        base conic, lists each one, with the PARM / XDAT rows that were NOT
        read, under ``'ignored_surface_types'``, and marks the surface itself
        (element and lens-only surface) with ``'ignored_surface_type'``: the
        TYPE name.  The automatic window (no ``surface_range``) works from a
        list of types known to be INERT between equal media: STANDARD,
        COORDBRK and the pure-sag types measured inert in air against
        OpticStudio (EVENASPH, ODDASPHE, IRREGULA, QED_TYPE, ... -- see
        ``_ZEMAX_INERT_IN_AIR_MEASURED_MM``).  A surface in air on both
        sides, in front of or behind the glass, is left out with only the
        window warning when its type is on that list (DGRATING keeps its own
        handling).  Known limit: an inert-listed sag type in air that carries
        extra PARM / XDAT rows loads with the window warning naming it -- a
        phase hidden in such rows of a hand-edited file cannot be caught by a
        type rule.  EVERY other type name, known or unknown, counts as acting
        in air -- the window extends to it and it is refused as above.  A
        surface with glass on one side is inside the glass span and always
        falls under the rule above.  One exception, made by the coordinator
        pending the user's answer on what those surfaces do: a user-defined
        DLL surface (USERSURF; the us_gskew surfaces of designs birch / larch)
        outside the glass span is left out with the window warning -- its
        effect is unknown to the loader.

    Returns
    -------
    result : dict
        ``'name'`` : str -- human-readable label

        ``'aperture_diameter'`` : float -- clear aperture [m], a DIAMETER:
        2 x the stop surface's DIAM, or 2 x the largest DIAM in the window
        when the window holds no STOP (compatibility key; see ``'stop'``)

        ``'stop'`` : dict or None -- the file's STOP, kept even when the
        surface window excludes it: ``{'surf_num'`` (Zemax surface number),
        ``'declared_surf_num'`` (where the file put the flag; differs when a
        STOP on a COORDBRK was moved to the next optical surface),
        ``'in_window'``, ``'diam_radius_m'`` (the stop surface's DIAM, a
        RADIUS), ``'clear_aperture_radius_m'`` (its CLAP outer radius, or
        ``None``), ``'element_index'`` (into ``'elements'``, ``None`` outside
        the window), ``'lens_index'`` (into ``'surfaces'``; equals
        ``'stop_index'``), ``'on_mirror'``, ``'centre_m'`` (where the stop is
        centred, (x, y) [m]) and ``'centre_frame'`` (``'lens axis of the
        returned prescription'``)``}``.  A stop on the source side of a
        source decenter is centred on the source: design cedar's STOP (SURF 1,
        in front of the COORDBRK that shifts the lens +0.6 mm in y) has
        ``centre_m == (0.0, -0.0006)``.  ``None`` when the file has no STOP.

        ``'object_offset_m'`` : tuple or None -- the object's (x, y) [m]
        relative to the lens axis, in the frame of the returned prescription
        (which is centred on the lens): launch the source there.  ``(0.0,
        0.0)`` for a coaxial file.  Sign by example, measured with ZOS-API:
        design cedar shifts everything after its object by +0.6 mm in y
        (COORDBRK decenter y 0.6 on SURF 2), and its on-axis chief ray
        crosses the first lens surface at y = -0.6 mm, so
        ``object_offset_m == (0.0, -0.0006)``.  ``None`` when a refused
        geometry was imported with ``ignore_lens_decenter_tilt=True``.
        DGRATING ``angle_deg`` / ``origin`` are given in the same frame.
        ONE DISPLACEMENT, TWO DESCRIPTIONS: the COORDBRK (or per-surface
        record) that makes the offset stays in ``'coord_breaks'`` (or
        ``'surface_tilt_decenter'``) and is marked ``'expressed_by':
        ('object_offset_m', ...)`` -- apply ``object_offset_m`` OR that
        coordinate break, never both (both together put the source twice as
        far off: -1.2 mm instead of -0.6 mm at design cedar's first lens).  The
        STOP block's ``centre_m`` of a source-side stop is the same
        displacement again.  Only a displacement with nothing powered
        between the object and it is a source offset; one in front of a
        window that starts after a powered surface is refused (loading group
        by group does not turn a lens-to-lens decenter into a source offset).
        For a multi-configuration file the offset is that of the saved
        configuration (``configurations['current_config']``); the warning
        says so, and ``configurations['object_offset_m_by_config']`` has
        it per configuration.

        ``'frame_roll_deg'`` : float or None -- the roll of the returned
        frame from the object's frame [deg], counter-clockwise positive: the
        returned x axis is the object's x axis turned by this angle about z.
        By example, checked against OpticStudio: a COORDBRK roll +30 deg
        with decenter x +0.2 mm in front of the first lens gives
        ``frame_roll_deg == 30`` and ``object_offset_m == (-0.1732, +0.1)``
        mm (the object at (-0.2, 0) mm in the object frame, turned by -30
        deg into the returned one).  ``0.0`` without a roll; ``None`` when a
        refused geometry was ignored.  A source array's orientation must be
        turned into this frame.

        ``'surface_apertures'`` : list -- every surface of the FILE with a
        surface-aperture record (CLAP / OBSC / SQAP / SQOB / ELAP / ELOB /
        FLAP / OBDC, or an undecoded one), in or out of the window:
        ``{'surf_num', 'in_window', 'raw'`` (the record lines),
        ``'unparsed_records'`` (lines that could not be decoded; warned)``}``
        plus the decoded per-surface keys below.  Empty when there are none.
        Per-surface keys (on ``'elements'`` and on ``'surfaces'``, present
        only when the file carries the record; metres): CLAP ->
        ``clear_aperture_min_radius_m`` / ``clear_aperture_radius_m``; OBSC
        -> ``obscuration_min_radius_m`` / ``obscuration_radius_m``; SQAP ->
        ``rectangular_aperture_half_width_x_m`` / ``..._y_m``; SQOB ->
        ``rectangular_obscuration_half_width_x_m`` / ``..._y_m``; ELAP ->
        ``elliptical_aperture_half_width_x_m`` / ``..._y_m``; ELOB ->
        ``elliptical_obscuration_half_width_x_m`` / ``..._y_m``; FLAP ->
        ``floating_aperture_radius_m``; OBDC -> ``aperture_decenter_x_m`` /
        ``aperture_decenter_y_m``; the pickup field -> ``aperture_pickup_surf``
        (a Zemax surface number); MEMA -> ``mechanical_radius_m``.  No engine
        applies them yet (s1-apertures step 3); ``semi_diameter`` is still the
        DIAM.

        ``'surface_tilt_decenter'`` : list -- every per-surface tilt /
        decenter record of the file, ``{'surf_num', 'record', 'position'
        ('before' / 'after'), 'order', 'raw', 'decenter_x_m', 'decenter_y_m',
        'tilt_x_deg', 'tilt_y_deg', 'tilt_z_deg', 'status'}`` with
        ``'status'`` ``'applied'`` / ``'zero'`` / ``'ignored'``.  NOT in
        ``'coord_breaks'`` (whose consumers place entries by surface number in
        ways that disagree for an entry sharing a surface's number).

        ``'ignored_tilt_decenter_records'`` : list -- per-surface tilt /
        decenter records ignored on request (see
        ``ignore_surface_tilt_decenter``); each ``{'surf_num', 'record'
        ('SCBD' / 'SCAD'), 'position', 'order', 'raw', 'decenter_x_m',
        'decenter_y_m', 'tilt_x_deg', 'tilt_y_deg', 'tilt_z_deg'}``.  Empty
        when there were none.

        ``'ignored_lens_decenter_tilt'`` : list -- lens surfaces off the flat
        axis, imported centred on request (see ``ignore_lens_decenter_tilt``):
        ``{'surf_num', 'offset_x_m', 'offset_y_m'`` (vertex offset in the
        unfolded frame), ``'tilt_deg'`` (axis tilt; ``None`` for a mirror,
        whose tilt is its fold), ``'sources'}``.  Empty when there were none.

        ``'surfaces'`` : list -- refracting surfaces only (for ``apply_real_lens``)

        ``'thicknesses'`` : list -- thicknesses between refracting surfaces [m]

        ``'elements'`` : list -- full element list including mirrors, each with
        ``'element_type'``: ``'surface'`` or ``'mirror'``

        ``'all_thicknesses'`` : list -- thicknesses between all elements [m]

        ``'diffractives'`` : list -- imported ``DGRATING`` surfaces (v5.32,
        niche D4); empty when the file has none.  Each entry is a ready-made
        DOE spec: ``period`` [m, positive], ``order`` (the Zemax design
        diffraction order, PARM 2), ``angle_deg`` (grating-vector azimuth in
        [0, 360) with every enclosing ``COORDBRK`` z-roll folded in; Zemax
        rules the lines parallel to local x, so an unrolled grating with
        positive lines/um has azimuth 90 and fans along y), ``origin`` [m],
        ``lines_per_um`` (signed, as the file carries it), ``surf_num``,
        ``comment``, ``semi_diameter``, plus the axial gaps to the
        neighbouring optical elements, ``gap_before`` / ``gap_after`` [m]
        (flat air-to-air dummy planes collapsed into them).  The same dict is
        also on ``elements[i]['diffractive']``.  Drop them straight into
        :func:`lumenairy.propagate_traced_carrier_chain`'s ``groups`` list as
        ``{'doe': rx['diffractives'][k]}``, in surface order, and the gaps
        BETWEEN the diffractives are bookkept for you: each axial leg is
        recorded exactly once (``gap_after`` is 0 when the next optical
        element is another DGRATING, whose ``gap_before`` carries that leg),
        so the DOE entries transport the .zmx distance and no more.  The one
        gap you still own is the join to the neighbouring LENS groups: a DOE
        entry's ``gap_before`` / ``gap_after`` already covers the leg to the
        previous / next element, so the group after the last DOE must be
        given ``gap_before=0`` -- the library cannot tell your group's
        ``gap_before`` from the DOE's ``gap_after`` and would transport both.

        ``'configurations'`` : dict or None -- ``None`` for a single-config
        file (the overwhelming majority).  Otherwise ``{'n_configs',
        'current_config', 'operands'}``, where each operand row is
        ``{'raw': <the MCON line verbatim>, 'operand': <the token after
        MCON>, 'fields_provisional': [<the remaining tokens, floated where
        possible>]}``.  **Only ``raw`` and ``operand`` are contractual.**
        ``fields_provisional`` is an undecoded positional split: the layout of
        an ``MCON`` row after the operand number is version-dependent and has
        not been confirmed against an OpticStudio-written file (VERIFY-A10 V6
        measured an earlier named decode assigning the same configuration
        number to all three rows of a three-configuration fixture).  Do not
        build on it; read ``raw``.  The OpticStudio 2022+ layout -- one
        column-0 row per operand and configuration, named after the operand
        (``PRAM 10 2 -4 ...``) -- is captured too (review finding A-6), as
        ``{'raw', 'operand', 'layout': 'named', 'index'`` (surface / wave /
        field number), ``'config'``, ``'value'``, ``'fields_provisional'}``;
        ``index`` / ``config`` / ``value`` are checked on the design-larch
        file (its PRAM 10 / 12 rows hold the grating orders of
        configurations 1 and 2).  Only the BASE lens-data-editor state is
        imported either way, and the loader warns when this key is not
        ``None``.  ``'object_offset_m_by_config'``: ``{config: (x, y) or
        None}``, the object offset of every configuration, recomputed from
        the named ``PRAM`` rows that drive a COORDBRK PARM (``index`` = the
        surface, ``fields_provisional[1]`` = the PARM number, ``value`` = the
        PARM value in lens units / degrees; e.g. design cedar's ``PRAM 2 c v 0
        2 ...`` rows set COORDBRK 2's decenter y to 0 / +0.2 / -0.4 / +0.6 mm,
        giving offsets (0, 0) / (0, -0.2) / (0, +0.4) / (0, -0.6) mm, which
        OpticStudio confirms); ``None`` per refused configuration, and the
        key is ``None`` when no such row exists.  Only PRAM rows on COORDBRK
        rows are applied.

        ``'object_distance'`` : float -- the LEGACY launch plane [m]: the
        distance in front of the first lens surface from which the legacy
        consumers (the canonical / HF polynomial fits, HFPI, the subaperture
        propagator) launch their source; ``plot_lens_layout`` reads the
        conjugate keys below when present.  It is NOT the
        object conjugate and is never ``inf``.  For a FINITE object: the
        thicknesses from the STOP when it lies at or before the first lens
        surface (the TX-plane convention; design cedar: 81.43 mm from its STOP
        on SURF 1), else from SURF 0 (designs willow / birch / larch, stop behind
        the first lens: 47.906 / 47.804 / 47.804 mm).  For an object at
        INFINITY: exactly the pre-s1-apertures value -- 0 with the stop
        behind the first lens (the source plane on the first surface), the
        stop-to-lens distance with the stop in front of it.

        ``'object_to_first_vertex_m'`` : float -- the TRUE object conjugate
        [m]: the sum of every thickness from SURF 0 to the first lens
        surface (coordinate breaks included), i.e. the object to first-vertex
        distance along a straight axis; ``inf`` for an object at infinity.
        Examples: design cedar, object 4 mm in front of its STOP -> 85.43 mm
        (``object_distance`` 81.43 mm); an object at INFINITY -> ``inf``
        wherever the stop is (``object_distance`` 0 or the stop distance).
        ``eval_image_plane_wfe`` and ``field_of_view`` take the conjugate
        from this key and ``object_at_infinity`` when they are present.  To
        study another conjugate on a loaded prescription, edit THESE (or
        remove both to fall back to ``object_distance``, as for a
        prescription built by hand); editing ``object_distance`` instead is
        REFUSED by those two functions, never silently ignored.  The two
        keys must agree: to try a finite conjugate on an infinite-object
        file, set ``object_at_infinity`` False AND
        ``object_to_first_vertex_m`` to the distance -- one without the
        other is refused.

        ``'object_at_infinity'`` : bool -- SURF 0's DISZ is INFINITY, for
        every file, wherever the stop is.

        ``object_to_first_vertex_m``, ``object_at_infinity``,
        ``object_distance_as_loaded`` and ``object_offset_m`` describe the
        prescription AS LOADED: a caller who cuts or reorders its surfaces
        (e.g. keeps only the relay after a DOE) must remove or recompute
        them.  The consumers notice when they are not:

        ``'as_loaded_surfaces'`` : dict -- which surface list those keys
        describe: ``{'n_surfaces', 'first': {'radius', 'conic',
        'glass_after'}, 'last': {'radius', 'conic', 'glass_before'}}`` of
        ``'surfaces'`` as returned.  The object keys describe the object side
        only, so the check compares the FIRST surface (radius, conic, the
        medium behind it): a prescription still carrying the object keys
        whose first surface no longer matches (a front cut, a reorder or
        reversal, an element added in front) is stale --
        ``eval_image_plane_wfe`` and ``field_of_view`` refuse, and
        ``plot_lens_layout`` draws no object plane and warns.  A copy that
        keeps the front of the system (a tail cut, a middle group removed)
        is not stale.  The count and the last surface are recorded but not
        checked.  One contrived way defeats it: a front cut whose new first
        surface is made to match the old one (same radius, conic and glass
        behind it); likewise a symmetric system reversed, and an exact copy
        of the first element put in front of it (not flagged: the first
        surface, and the object distance to it, are unchanged).
        ``scale_prescription`` scales its radii with the surfaces'; the
        library's save / load and ``normalize_prescription`` keep it.

        ``'ignored_surface_types'`` : list -- one entry per surface of a type
        named in ``ignore_surface_types``, imported as its base conic:
        ``{'surf_num', 'type', 'type_args', 'lost', 'unread': {'PARM': n,
        'XDAT': n}}`` -- the PARM rows with a value and the XDAT rows that
        were NOT read (the conic is not the whole surface).  Empty otherwise.
        Each such surface also carries ``'ignored_surface_type'`` (the TYPE
        name) on its element and its lens-only surface entry.

        ``'library_convention_surface_types'`` : list -- ``{'surf_num',
        'type'}`` per QBFS / QCON surface in the window: decoded by this
        library's own Forbes Q convention, not an OpticStudio type name and
        not verified against OpticStudio (warned once per load).  Empty
        otherwise.

        ``'object_distance_as_loaded'`` : float -- the ``object_distance``
        returned together with the conjugate keys.  ``eval_image_plane_wfe``
        / ``field_of_view`` compare ``object_distance`` with it exactly and
        refuse when it was changed after loading.  ``scale_prescription``
        scales it (and ``object_to_first_vertex_m``) together with
        ``object_distance``; the library's save / load keeps it.

    Notes
    -----
    The ``'surfaces'`` and ``'thicknesses'`` keys give a lens-only
    prescription that can be passed directly to :func:`apply_real_lens`.
    Mirrors and coordinate breaks are excluded from this.

    The ``'elements'`` key gives the full parsed sequence including mirrors
    (``element_type='mirror'``), which can be used with :func:`apply_mirror`
    for manual propagation through folded systems.

    Coordinate break surfaces (COORDBRK) are skipped entirely -- they
    represent geometric transforms that are not modeled by ASM.

    ``DGRATING`` surfaces import as flat (base-conic) optical surfaces --
    their geometry, not their diffraction: nothing in ``apply_real_lens`` /
    ``apply_real_lens_traced`` splits a field into orders, and the lens-only
    ``'surfaces'`` list is deliberately left free of diffractive keys so those
    ``'surfaces'`` list is deliberately left free of diffractive keys so
    those paths see exactly the flat surface and nothing else.  The
    grating data is not discarded, though: it is attached to
    :class:`UserWarning` naming the per-order route), so the design is
    expressible end to end and the DOE's axial gaps stop being a manual fold.

    Conic constants are read only from dedicated ``CONI`` lines in the .zmx
    file.  The extra fields on the ``CURV`` line (which encode solve
    parameters like pickup scale factors) are ignored.

    Examples
    --------
    >>> rx = load_zemax_zmx('AC254-200-C.zmx')
    >>> E_out = apply_real_lens(E_in, prescription=rx, wavelength=1.3e-6, dx=2.1e-6)

    >>> rx = load_zemax_zmx('my_design.zmx', surface_range=(2, 5))
    """
    # Read file.  I8: BOM-sniffing 'utf-16' FIRST so a big-endian export is
    # decoded by its BOM.  Without that, a UTF-16-BE file decodes under
    # latin-1 with no readable 'SURF' and is reported as "not a Zemax .zmx
    # lens file", pointing at the wrong cause.  Then UTF-16-LE (Zemax's own
    # BOM-less default), UTF-8, latin-1.
    for encoding in ('utf-16', 'utf-16-le', 'utf-8', 'latin-1'):
        try:
            with open(filepath, 'r', encoding=encoding) as f:
                text = f.read()
            if 'SURF' in text:
                break
        except (UnicodeDecodeError, UnicodeError):
            continue
    else:
        # ZX-nit (AUDIT_IO_ZEMAX): latin-1 always decodes, so reaching here
        # means the file WAS readable but carried no ``SURF`` record -- i.e.
        # it is not a Zemax .zmx lens file, which is what the message says.
        raise IOError(
            f"{filepath} does not appear to be a Zemax .zmx lens file "
            f"(no 'SURF' surface records found under any supported "
            f"encoding: utf-16 (BOM) / utf-16-le / utf-8 / latin-1).")

    # Remove BOM if present
    text = text.lstrip('﻿')
    lines = text.split('\n')

    # Determine unit scale factor (convert to meters)
    unit_scale = 1e-3  # default: mm
    for line in lines:
        tokens = line.strip().split()
        if tokens and tokens[0] == 'UNIT':
            unit_str = tokens[1].upper() if len(tokens) > 1 else 'MM'
            # 4.9 fix (audit #4.4): some Zemax exports use the long
            # spelling ``INCH`` / ``INCHES`` instead of the short
            # ``IN``.  Accept both.
            unit_map = {
                'MM': 1e-3, 'CM': 1e-2, 'M': 1.0,
                'IN': 25.4e-3, 'INCH': 25.4e-3, 'INCHES': 25.4e-3,
            }
            # An unrecognised UNIT token silently
            # defaulted to mm -- a potential order-of-magnitude mis-scale
            # with no diagnostic.  Warn before falling back.
            if unit_str not in unit_map:
                warnings.warn(
                    f"Unrecognised UNIT token {unit_str!r} in {filepath}; "
                    f"defaulting to millimeters.  Known tokens: "
                    f"{sorted(unit_map)}.  Verify the export or set the "
                    f"scale manually if this is wrong.",
                    UserWarning,
                    stacklevel=2,
                )
            unit_scale = unit_map.get(unit_str, 1e-3)
            break

    # ------------------------------------------------------------------
    # Parse surfaces
    # ------------------------------------------------------------------
    surfaces_raw = []
    current_surf = None
    # I7 (AUDIT_ADVERSARIAL_EXHAUSTIVE 2026-09-11): Zemax multi-configuration
    # records.  ``MNUM <n_configs> <current>`` heads the block and each
    # ``MCON <op> <config> <surface> <value> ...`` row is one multi-config
    # operand.  Neither was matched at any level, so a zoom / thermal / athermal
    # file imported as the base LDE state with NO ``configurations`` key and no
    # warning -- while ``optimize/multiconfig.py`` + ``examples/08`` make the
    # feature look supported end to end.
    mcon_rows = []
    mnum_header = None

    for line_num, line in enumerate(lines, 1):
        stripped = line.strip()
        tokens = stripped.split()
        if not tokens:
            continue

        keyword = tokens[0]

        # A-6: after ``MNUM``, OpticStudio 2022+ writes one column-0 row per
        # operand and configuration, named after the operand (``PRAM 10 2 -4
        # ...``).  Capture it, and keep it away from the surface dispatch: a
        # row named after a surface keyword (``CONI``) used to overwrite the
        # last surface's conic.
        if mnum_header is not None:
            _named = _named_mce_row(line, tokens)
            if _named is not None:
                mcon_rows.append(_named)
                continue

        # Wrap the per-line keyword dispatch so a malformed or truncated line
        # (e.g. a bare '  CURV' from a partial file copy) raises a clear
        # ValueError naming the file, line number, and offending text instead
        # of a bare IndexError/ValueError from deep inside the token handlers.
        try:
            if keyword == 'SURF':
                if current_surf is not None:
                    surfaces_raw.append(current_surf)
                current_surf = {
                    'surf_num': int(tokens[1]),
                    'type': 'STANDARD',
                    'curvature': 0.0,
                    'conic': 0.0,
                    'thickness': 0.0,
                    'glass': None,
                    'semi_diameter': 0.0,
                    'aspheric_params': {},
                    'is_stop': False,
                    'is_mirror': False,
                    'is_coordbrk': False,
                    'comment': '',
                }

            elif current_surf is not None:
                if keyword == 'TYPE':
                    stype = tokens[1] if len(tokens) > 1 else 'STANDARD'
                    current_surf['type'] = stype
                    if len(tokens) > 2:
                        # e.g. ``TYPE USERSURF us_gskew.dll``
                        current_surf['type_args'] = ' '.join(tokens[2:])
                    if stype == 'COORDBRK':
                        current_surf['is_coordbrk'] = True

                elif keyword == 'XDAT':
                    # extra-data rows (BINARY_2 phase coefficients, ...): not
                    # decoded by this loader; counted so an ignored surface
                    # type can say what was not read.
                    current_surf['xdat_rows'] = (
                        current_surf.get('xdat_rows', 0) + 1)

                elif keyword == 'STOP':
                    current_surf['is_stop'] = True

                elif keyword == 'CURV':
                    # Only read the curvature value (first token after
                    # keyword).  Remaining fields are solve parameters
                    # (pickup source, scale factor, etc.) -- NOT conic
                    # constants.
                    current_surf['curvature'] = float(tokens[1])

                elif keyword == 'CONI':
                    current_surf['conic'] = float(tokens[1])

                elif keyword == 'DISZ':
                    if tokens[1].upper() == 'INFINITY':
                        current_surf['thickness'] = float('inf')
                    else:
                        current_surf['thickness'] = float(tokens[1])

                elif keyword == 'GLAS':
                    glass_name = tokens[1]
                    current_surf['glass'] = glass_name
                    if glass_name.upper() == 'MIRROR':
                        current_surf['is_mirror'] = True

                elif keyword == 'MIRR':
                    # Some files use MIRR flag instead of GLAS MIRROR
                    try:
                        if int(tokens[1]) == 1:  # 1 = reflective
                            current_surf['is_mirror'] = True
                    except (ValueError, IndexError):
                        pass

                elif keyword == 'DIAM':
                    current_surf['semi_diameter'] = float(tokens[1])

                elif keyword == 'PARM':
                    parm_num = int(tokens[1])
                    parm_val = float(tokens[2])
                    # PARM 0 is meaningful on Q-type freeforms (Norm
                    # Radius convention; see Forbes 2007 sect. 5 / Zemax
                    # QBFS QCON docs).  PARM 0 is stored unconditionally
                    # and consumed per-surface (Q-type r_max vs EVENASPH
                    # ignore); a ``parm_num >= 1`` filter would drop the
                    # Q-type normalisation radius.
                    if parm_num == 0 or parm_val != 0.0:
                        current_surf['aspheric_params'][parm_num] = parm_val

                elif keyword == 'COMM':
                    current_surf['comment'] = stripped[5:].strip().strip('"')

                elif keyword in _TILT_DECENTER_RECORDS:
                    current_surf.setdefault('tilt_decenter_records', []).append(
                        _tilt_decenter_record(keyword, tokens, stripped,
                                              unit_scale))

                elif (keyword in _APERTURE_RECORDS or keyword == 'MEMA'
                      or keyword in _APERTURE_UNDECODED):
                    # Surface apertures + mechanical semi-diameter: kept, not
                    # dropped (s1-apertures step 1).  Never raises: a line
                    # that does not decode is listed and warned about.
                    _parse_aperture_record(current_surf, keyword, tokens,
                                           stripped)

            if keyword == 'MNUM':
                # I7: ``MNUM n_configs current_config``.
                mnum_header = tuple(tokens[1:3])
            elif keyword == 'MCON':
                # I7: one multi-config operand row, kept VERBATIM.  The
                # operand vocabulary is large and version-dependent, and the
                # positional layout of the fields after the operand number is
                # not verifiable offline -- VERIFY-A10 (V6) measured the
                # earlier positional decode assigning ``config = 3.0`` to all
                # three rows of a three-configuration fixture, which cannot be
                # right.  So the trailing fields are exposed only under
                # ``fields_provisional``, clearly labelled, and ``raw`` is the
                # contract.  Confirm the layout against an OpticStudio-written
                # multi-config file before promoting them.
                _row = {'raw': stripped, 'operand': (tokens[1]
                                                     if len(tokens) > 1
                                                     else '')}
                _prov = []
                for _tok in tokens[2:]:
                    try:
                        _prov.append(float(_tok))
                    except ValueError:
                        _prov.append(_tok)
                if _prov:
                    _row['fields_provisional'] = _prov
                mcon_rows.append(_row)
        except (IndexError, ValueError) as exc:
            raise ValueError(
                f"Malformed Zemax line {line_num} in {filepath}: "
                f"{stripped!r} ({type(exc).__name__}: {exc}). The file "
                f"may be truncated, corrupt, or hand-edited.") from exc

    # Don't forget the last surface
    if current_surf is not None:
        surfaces_raw.append(current_surf)

    # Per-surface tilt / decenter (SCBD / SCAD): the transverse part is
    # carried; anything else is refused unless the caller opted out (then
    # every non-zero record is listed and ignored).
    ignored_tilt_decenter, tilt_decenter_listed = (
        _check_tilt_decenter_records(
            surfaces_raw, filepath, ignore_surface_tilt_decenter))

    # ------------------------------------------------------------------
    # Filter out coordinate breaks (non-optical surfaces)
    # ------------------------------------------------------------------
    _declared_stop = next((s['surf_num'] for s in surfaces_raw
                           if s['is_stop']), None)
    _reassign_stop_off_coordbrk(surfaces_raw, filepath)
    optical_surfaces = [s for s in surfaces_raw if not s['is_coordbrk']]

    # ------------------------------------------------------------------
    # Determine which surfaces are part of the lens
    # ------------------------------------------------------------------
    # niche C1 item 3: the sub-window the no-STOP aperture fallback is allowed
    # to read (the GLASS/MIRROR span, i.e. the window before DGRATINGs
    # joined it).  ``None`` means "the whole imported window", which is what
    # every non-diffractive file gets.  See the aperture block below.
    _ap_span = None
    if surface_range is not None:
        s_first, s_last = surface_range
        lens_surfaces = [s for s in optical_surfaces
                         if s_first <= s['surf_num'] <= s_last]
        # An EXPLICIT surface_range is the caller's own window, so it is
        # honoured as given -- but a DGRATING it excludes is dropped from
        # 'diffractives' too, which is exactly the "the design the chain
        # sees has never contained the DOE" state.  Say so instead of
        # dropping it silently.
        _cut = [s['surf_num'] for s in optical_surfaces
                if _raw_surface_is_dgrating(s)
                and not (s_first <= s['surf_num'] <= s_last)]
        if _cut:
            warnings.warn(
                f"{filepath}: surface_range=({s_first}, {s_last}) excludes "
                f"DGRATING surface(s) {_cut}, so they are NOT imported and "
                f"prescription['diffractives'] will not contain them.  Widen "
                f"surface_range (or drop it and let the window auto-detect, "
                f"which always spans every diffractive) if the DOE is part "
                f"of the design you are propagating.",
                UserWarning, stacklevel=2)
    else:
        # Auto-detect: find first and last surfaces that DO something to a
        # ray -- glass, a mirror, or a diffractive.
        #
        # A DGRATING is an air-to-air flat, so a glass/mirror-only
        # ``active`` list clips the window to the glass span and DISCARDS
        # any DGRATING outside it -- with no warning, and before
        # ``_collect_diffractives`` ever runs, leaving ``'diffractives'``
        # EMPTY for two perfectly ordinary DOE layouts (a fan-out behind a
        # collimator; a fan-out at the output, behind the last glass).
        # Design willow does not show it because both its DGRATINGs sit
        # between glass surfaces.
        # I2: air-to-air POWERED types (PARAXIAL / ABCD / phase surfaces) join
        # the predicate for exactly the reason DGRATING did -- otherwise they
        # are deleted here, before any warning can fire.
        active = [s for s in optical_surfaces
                  if s['glass'] is not None or s['is_mirror']
                  or _raw_surface_is_dgrating(s)
                  or _zmx_surface_acts_in_air(s)]
        if not active:
            raise ValueError(
                f"No glass/mirror/diffractive/powered surfaces found in "
                f"{filepath} (looked for: a GLAS row, a mirror, a DGRATING "
                f"with PARM 1, or an air-to-air surface of a TYPE not known "
                f"to be inert in air)"
                + _undecoded_types_note(optical_surfaces) + ".")
        s_first = active[0]['surf_num']
        # Only extend the range by +1 when the last active surface is
        # refractive glass (the +1 exists to capture that glass's EXIT
        # surface).  A terminal MIRROR has no exit surface; an unconditional
        # +1 pulled in the next surface (often the image plane or a dummy) as
        # a bogus air-air 'surface' element whose DIAM then polluted the
        # no-STOP aperture fallback and added a spurious element/thickness.
        # An air-to-air DGRATING has no exit surface either, so the test is
        # "does the last active surface carry glass" -- the SAME test as a
        # glass-only one for every non-diffractive file (a mirror is either
        # GLAS MIRROR, caught by is_mirror, or MIRR 1 with no glass).
        if active[-1]['is_mirror'] or active[-1]['glass'] is None:
            s_last = active[-1]['surf_num']
        else:
            s_last = active[-1]['surf_num'] + 1
        lens_surfaces = [s for s in optical_surfaces
                         if s_first <= s['surf_num'] <= s_last]
        # niche C1 item 3: the widening above is what P2 asked for, but it
        # feeds the no-STOP aperture fallback, which is a ``max`` over every
        # surface in the window.  Re-derive the PRE-D4 (glass/mirror) span --
        # identical to ``(s_first, s_last)`` for every non-diffractive file, so
        # nothing else moves -- and let the fallback read only that.  Measured
        # pollution without this: 12.000 -> 13.000 mm on the D4 suite's own
        # ``collimated -> DGRATING -> singlet`` fixture (the DOE's own
        # ``DIAM 6.5``), and 12.000 -> **100.000 mm (8.33x)** as soon as an
        # ordinary dummy reference plane with a large ``DIAM`` sits between the
        # DOE and the glass -- which is verbatim the P3-42 failure
        # three lines above: "pulled in the next surface (often the image plane
        # or a dummy) as a bogus air-air 'surface' element whose DIAM then
        # polluted the no-STOP aperture fallback".
        _gm = [s for s in optical_surfaces
               if s['glass'] is not None or s['is_mirror']]
        if _gm:
            _gm_last = (_gm[-1]['surf_num'] if _gm[-1]['is_mirror']
                        else _gm[-1]['surf_num'] + 1)
            if (_gm[0]['surf_num'], _gm_last) != (s_first, s_last):
                _ap_span = (_gm[0]['surf_num'], _gm_last)

    # I2: whatever the window ended up being (auto-detected or an explicit
    # ``surface_range``), name every optical surface it EXCLUDED that still
    # carries shape or parameters.  The window is a heuristic; a surface it
    # drops silently is the failure mode this finding is about, and the
    # predicate above cannot know every OpticStudio SURFTYPE.
    _warn_window_excluded_powered(optical_surfaces, lens_surfaces,
                                  s_first, s_last, filepath,
                                  stop_reported=True)

    # A single terminal mirror is a legitimate one-element system
    # (elements-only prescription for apply_mirror); the >= 2 requirement
    # applies to refractive selections, which need at least an entry + exit
    # surface.
    if len(lens_surfaces) < 2 and not (
            len(lens_surfaces) == 1 and lens_surfaces[0]['is_mirror']):
        raise ValueError(
            f"Need at least 2 surfaces, got {len(lens_surfaces)} "
            f"in range ({s_first}, {s_last})"
            + _undecoded_types_note(lens_surfaces))

    # ------------------------------------------------------------------
    # Object-space distance
    # ------------------------------------------------------------------
    # Zemax files typically have a chain of non-refractive surfaces
    # (OBJ plane, STOP, coordinate breaks, dummy reference planes, etc.)
    # before the first real lens surface.  These get filtered out of
    # ``lens_surfaces`` here, but their DISZ (z-thickness) values can
    # carry meaningful design geometry -- in particular, the distance
    # from the object/source plane to the first refractive surface.
    #
    # Without preserving that total, a downstream simulation that
    # propagates its own source field through the prescription will
    # implicitly place the source AT the first refractive surface,
    # collapsing the design's obj-space geometry.  For a field source
    # with finite angular spread (Gaussian beam, collimated array), this
    # causes a focal-plane defocus proportional to the dropped distance.
    #
    # Convention for ``object_distance``: the sum of DISZ values from
    # the STOP surface (treated as the TX / source plane) up to but not
    # including the first refractive surface of ``lens_surfaces``.  If
    # no STOP is present -- or, for a FINITE object, it lies AFTER the first
    # lens surface (s1-apertures item f; design larch's stop is S9, its first
    # lens S4) -- sum from SURF 0 onward.  Non-finite DISZ values
    # (``INFINITY``) contribute 0, and for an object at infinity the old rule
    # is kept exactly (review round 2, C1): ``object_distance`` is the LEGACY
    # launch plane and never inf; the true conjugate is the separate
    # ``object_to_first_vertex_m`` (inf for an object at infinity) together
    # with ``object_at_infinity``.
    object_to_first_vertex_m = _object_to_first_vertex(
        surfaces_raw, lens_surfaces[0]['surf_num']) * unit_scale
    obj_distance = _object_distance(
        surfaces_raw, lens_surfaces[0]['surf_num']) * unit_scale

    # ------------------------------------------------------------------
    # Lens surfaces off the flat axis (A-5), surface apertures, STOP block
    # ------------------------------------------------------------------
    _kept = {ls['surf_num'] for ls in lens_surfaces}
    _stop_sn = next((s['surf_num'] for s in surfaces_raw if s['is_stop']),
                    None)
    _axis = _check_lens_axis(surfaces_raw, _kept, unit_scale, filepath,
                             ignore_lens_decenter_tilt, _stop_sn)
    ignored_lens_decenter_tilt = _axis['ignored']
    object_offset_m = _axis['object_offset_m']
    frame_roll_deg = _axis['frame_roll_deg']
    _stop_centre = _axis['stop_centre']
    _frame_surf = _axis['frame_surf']
    # A STOP centred off the lens axis of the returned prescription (design
    # cedar: STOP on SURF 1, in front of the COORDBRK that decenters the lens;
    # or a stop behind a decenter that follows the lens).  Inside the window
    # it would become a lens-only surface with stop_index set, and
    # apply_real_lens would apply it centred on the axis -- refuse that
    # rather than centre it silently.
    if (_stop_sn is not None and _stop_sn in _kept and _stop_centre
            and _stop_centre != (0.0, 0.0)):
        _src_side = _frame_surf is not None and _stop_sn < _frame_surf
        _why = ("it lies in front of the first lens surface, on the source "
                "side of the decenter that separates the source from the "
                "lens, so it is centred on the source"
                if _src_side else
                "it lies behind a decenter / tilt that follows the lens, so "
                "it is centred off the lens axis")
        _msg = (
            f"{filepath}: the STOP on SURF {_stop_sn} is centred at "
            f"({_stop_centre[0] * 1e3:+.6f}, {_stop_centre[1] * 1e3:+.6f}) mm "
            f"from the lens axis of the returned prescription ({_why}), but "
            f"inside the surface window it becomes a lens-only surface with "
            f"stop_index set, and apply_real_lens applies such a stop centred "
            f"on the lens axis.  Start the window at the first lens surface "
            f"(surface_range) so the stop stays in prescription['stop'] with "
            f"its centre"
            + ("; or, if the source decenter will be REMOVED downstream (a "
               "runner that masks the coordinate break and simulates the "
               "source on axis), the stop is then centred on the lens axis "
               "for that simulation: pass ignore_lens_decenter_tilt=True"
               if _src_side else
               "; or pass ignore_lens_decenter_tilt=True to import it "
               "centred anyway")
            + ".  Note that ignore_lens_decenter_tilt=True also switches off "
              "the lens-to-lens decenter / tilt check for the WHOLE window.")
        if not ignore_lens_decenter_tilt:
            raise NotImplementedError(_msg)
        warnings.warn(_msg + "  (IGNORED on request.)", UserWarning,
                      stacklevel=2)
    surface_apertures = _collect_surface_apertures(
        surfaces_raw, _kept, unit_scale, filepath)

    # ------------------------------------------------------------------
    # Build glass sequence: track current medium between surfaces
    # ------------------------------------------------------------------
    medium_between = []
    for s in lens_surfaces:
        if s['is_mirror']:
            medium_between.append(None)
        elif s['glass'] is not None and not s['is_mirror']:
            medium_between.append(s['glass'])
        else:
            medium_between.append(None)

    # ------------------------------------------------------------------
    # Surface types imported without their optical effect (step 2 ruling)
    # ------------------------------------------------------------------
    ignored_surface_types, library_convention_surface_types = (
        _check_surface_types(lens_surfaces, filepath, ignore_surface_types))
    # per-surface marker on each surface imported under the override (review
    # point d): the TYPE name, not a length, so it rides unchanged through
    # scale_prescription and save / load
    _ignored_type_by_surf = {r['surf_num']: r['type']
                             for r in ignored_surface_types}

    # ------------------------------------------------------------------
    # Build the output element list
    # ------------------------------------------------------------------
    elements = []
    for i, s in enumerate(lens_surfaces):
        # Radius from curvature (convert units)
        curv = s['curvature']
        if abs(curv) < 1e-15:
            radius = float('inf')
        else:
            radius = (1.0 / curv) * unit_scale

        # Per-surface clear semi-diameter [m]
        semi_dia_m = s['semi_diameter'] * unit_scale

        # ----- Freeform / aspheric coefficient extraction --------------
        # The PARM block of a surface carries different things on
        # different SURFTYPEs:
        #   * STANDARD     -- no PARM (sphere/conic only).
        #   * EVENASPH     -- PARM 1..N are even-asphere coefficients
        #                     a_4, a_6, ..., a_{2*(N+1)} in lens units.
        #   * QBFS / QCON  -- PARM 1..N are Forbes Q-bfs / Q-con
        #                     orthonormal polynomial coefficients a_m
        #                     (m = parm_num - 1) in lens units of sag.
        #                     PARM 0 is the normalisation radius
        #                     r_max in lens units (Zemax "Norm Radius"
        #                     field on the Q-type surface editor);
        #                     when absent, r_max falls back to DIAM
        #                     (the surface semi-diameter).
        # See ``lumenairy.elements.freeform.surface_sag_q_bfs`` for the
        # canonical coefficient consumer.
        stype_u = (s.get('type') or 'STANDARD').upper()
        q_freeform_type = None
        q_coeffs = None
        q_r_max = None
        asph_coeffs = None
        dg_data = None

        if stype_u == 'DGRATING':
            # Keep the flat/conic geometry EXACTLY as the generic
            # unknown-SURFTYPE branch imports it (a DGRATING's PARM table
            # is not aspheric), and attach the diffractive payload instead
            # of dropping it.  See the module note above
            # _dgrating_surface_data.
            dg_data = _dgrating_surface_data(s, filepath)
        elif stype_u in ('QBFS', 'QCON'):
            q_freeform_type = 'q_bfs' if stype_u == 'QBFS' else 'q_con'
            # Build the coefficient list a_0, a_1, ... a_{N-1} indexed
            # by Forbes order m = parm_num - 1.  Coefficients are in
            # the same sag units as DISZ / DIAM (i.e. lens units like
            # mm), so multiply by ``unit_scale`` to convert to meters.
            q_parms = s.get('aspheric_params', {}) or {}
            if q_parms:
                # Find the maximum coefficient index (>= 1).
                max_m = max(
                    (parm_num for parm_num in q_parms if parm_num >= 1),
                    default=-1)
                if max_m >= 1:
                    # Dense list a_0..a_{max_m-1} (Forbes index =
                    # parm_num - 1).  Missing entries are zero.
                    q_coeffs = [0.0] * max_m
                    for parm_num, parm_val in q_parms.items():
                        if parm_num >= 1:
                            q_coeffs[parm_num - 1] = (
                                float(parm_val) * unit_scale)
            # Normalisation radius.  Zemax convention: PARM 0 carries
            # the Norm Radius in lens units.  Fall back to DIAM (semi-
            # diameter) when PARM 0 is absent OR zero, which is how
            # the Zemax exporter writes a Q-type surface that uses
            # its default ``DIAM`` as the normalisation radius.
            r_max_parm = float(q_parms.get(0, 0.0) or 0.0)
            if r_max_parm > 0:
                q_r_max = r_max_parm * unit_scale
            elif semi_dia_m > 0 and np.isfinite(semi_dia_m):
                q_r_max = float(semi_dia_m)
            else:
                # ZX-nit (AUDIT_IO_ZEMAX): PARM 0 (Norm Radius) and DIAM are
                # both absent/zero.  The 1.0 m placeholder is POSITIVE, so it
                # sails through the downstream ``surface_sag_q_bfs`` /
                # ``q_con`` positive-r_max validation -- a wrong Forbes-Q
                # normalisation would go through silently.  Warn loudly so
                # the user sets the surface's Norm Radius in the .zmx.
                warnings.warn(
                    f"load_zemax_zmx: Q-type surface "
                    f"{s.get('surf_num', '?')} has no normalisation radius "
                    f"(PARM 0) and no usable DIAM; falling back to a 1.0 m "
                    f"placeholder r_max.  The Forbes Q coefficients will be "
                    f"mis-normalised -- set the surface's Norm Radius.",
                    UserWarning, stacklevel=2)
                q_r_max = 1.0
        elif stype_u not in ('STANDARD', 'EVENASPH'):
            # Unknown SURFTYPE.  Without this branch every
            # non-QBFS/QCON type falls into the EVENASPH branch below,
            # which interprets its PARM table as even-asphere
            # coefficients.  For sibling Zemax types the PARM slots
            # mean something entirely different (TOROIDAL PARM 1 =
            # radius of rotation in mm; ODDASPHE PARM n = coefficient
            # of r^n; DGRATING PARM 1 = grating lines/um; PARAXIAL
            # PARM 1 = focal length; ...), so the prescription would
            # silently acquire enormous fake aspheric sag (a TOROIDAL
            # ``PARM 1 100.0`` becomes a_2 = 1e5 1/m -> 0.625 m of sag
            # at r = 2.5 mm).  Import unknown types as the plain base
            # conic (CURV/CONI are still honoured), SKIP the PARM
            # table, and warn loudly per surface.
            _dropped_parms = {
                pn: pv for pn, pv in
                (s.get('aspheric_params') or {}).items() if pn >= 1}
            warnings.warn(
                f"Zemax surface {s['surf_num']} has unsupported SURFTYPE "
                f"'{stype_u}' (decoded: STANDARD, EVENASPH, COORDBRK, "
                f"DGRATING; QBFS / QCON by this library's own convention). "
                f"Importing it as a plain conic "
                f"(curvature + conic only)"
                + (f"; its PARM table {_dropped_parms} was DROPPED, not "
                   f"interpreted as aspheric coefficients"
                   if _dropped_parms else "")
                + ". The imported surface shape is likely WRONG -- "
                  "convert the surface to a supported type in Zemax "
                  "before importing."
                # I8: name the hand-entry route for the two anamorphic types,
                # whose PARM semantics the library DOES have a home for
                # (radius_y / conic_y) but whose file-side convention (radius
                # vs curvature in the PARM slot) is not verifiable offline --
                # so the mapping is deliberately not guessed here.
                + (" For TOROIDAL / BICONICX the library has full "
                   "radius_y / conic_y support (make_biconic, .qos I/O): "
                   "read the X-profile radius and conic off the Zemax "
                   "surface editor and set surfaces[i]['radius_y'] / "
                   "['conic_y'] by hand."
                   if stype_u in ('TOROIDAL', 'BICONICX', 'BICONIC') else ""),
                UserWarning,
                stacklevel=2,
            )
        else:
            # Aspheric coefficients (EVENASPH and silent on STANDARD).
            # Zemax EVENASPH polynomial:
            #     z = base_conic + sum_{n>=1} alpha_n * r^(2n)
            # i.e. PARM 1 = alpha_1 (r^2 term), PARM 2 = alpha_2 (r^4),
            # PARM 3 = alpha_3 (r^6), ...  So the TOTAL POWER of the
            # radial term for PARM n is 2*n (NOT 2 + 2*n).  PARM 1 is
            # usually 0 (the r^2 term is degenerate with curvature), so
            # the first non-trivial coefficient is typically PARM 2 (r^4).
            #
            # Getting this wrong by one even power (power = 2 + 2*parm_num)
            # shifts every coefficient UP one power (r^4 -> r^6, ...) AND
            # -- via the unit_scale**(power-1) rescale -- inflates each
            # value by unit_scale**2 = 1e6, turning a ~few-um asphere into
            # a ~tens-of-um monster on the wrong order.  Measured on the
            # proto-19/20 designs: +2.8 mm image defocus, smeared spots.
            #
            # Library canonical form: dict keyed by TOTAL power {2: a1,
            # 4: a2, 6: a3, ...}; consumed by elements.lenses.surface_sag.
            # NOTE: export_zemax_zmx must mirror this (parm_idx = power//2).
            if s['aspheric_params']:
                asph_coeffs = {}
                for parm_num, parm_val in s['aspheric_params'].items():
                    if parm_num >= 1:
                        power = 2 * parm_num
                        asph_coeffs[power] = (
                            parm_val / (unit_scale ** (power - 1)))

        # Pack the Forbes Q-type freeform keys into a small dict that gets
        # spread onto either the mirror or refractive surface element below.
        q_extra: Dict[str, Any] = {}
        if q_freeform_type is not None:
            q_extra['freeform_type'] = q_freeform_type
            q_extra[f"{q_freeform_type}_coeffs"] = list(q_coeffs or [])
            q_extra['r_max'] = float(q_r_max)
        # The diffractive payload rides on the ELEMENT only
        # -- never on the lens-only ``surfaces`` entries, which feed
        # apply_real_lens / surfaces_from_prescription and must keep meaning
        # "flat optical surface" there (nothing in those paths diffracts).
        if dg_data is not None:
            q_extra['diffractive'] = dg_data
        # s1-apertures: the surface's aperture records + MEMA, in metres
        # (present only when the file carries them).
        q_extra.update(_aperture_keys_m(s, unit_scale))
        if s['surf_num'] in _ignored_type_by_surf:
            q_extra['ignored_surface_type'] = (
                _ignored_type_by_surf[s['surf_num']])

        if s['is_mirror']:
            elements.append({
                'element_type': 'mirror',
                'radius': radius,
                'conic': s['conic'],
                'aspheric_coeffs': asph_coeffs,
                'semi_diameter': semi_dia_m,
                'surf_num': s['surf_num'],
                'comment': s.get('comment', ''),
                'is_stop': bool(s.get('is_stop', False)),
                **q_extra,
            })
        else:
            # Determine glass before and after this surface
            if i == 0:
                glass_before = 'air'
            else:
                glass_before = medium_between[i - 1] or 'air'
            glass_after = medium_between[i] or 'air'

            elements.append({
                'element_type': 'surface',
                'radius': radius,
                'conic': s['conic'],
                'aspheric_coeffs': asph_coeffs,
                'glass_before': glass_before,
                'glass_after': glass_after,
                'semi_diameter': semi_dia_m,
                'surf_num': s['surf_num'],
                'comment': s.get('comment', ''),
                'is_stop': bool(s.get('is_stop', False)),
                **q_extra,
            })

    # ------------------------------------------------------------------
    # Thicknesses between consecutive lens surfaces (convert units)
    # ------------------------------------------------------------------
    # ZX-1 (AUDIT_IO_ZEMAX): a COORDBRK sitting between two lens surfaces
    # carries its axial gap in DISZ; ``lens_surfaces`` has the breaks
    # filtered out, so that gap was silently dropped from the flat
    # ``thicknesses`` / ``all_thicknesses`` (shifting every axial position
    # after the break for apply_real_lens / surfaces_from_prescription /
    # system_abcd / seidel).  Fold each intervening CB's DISZ into the
    # preceding element's gap -- the geometrically-correct collapse for the
    # unfolded (flat) approximation (the tilt/decenter is intentionally
    # ignored here; the folded geometry lives in ``coord_breaks`` and drives
    # ``world_surfaces_from_prescription``).
    thicknesses = []
    for i in range(len(lens_surfaces) - 1):
        t = lens_surfaces[i]['thickness']
        if np.isinf(t):
            t = 0.0
        sn_i = lens_surfaces[i]['surf_num']
        sn_next = lens_surfaces[i + 1]['surf_num']
        for s in surfaces_raw:
            if (s['is_coordbrk']
                    and sn_i < s['surf_num'] < sn_next):
                cb_t = s['thickness']
                if not np.isinf(cb_t):
                    t = t + cb_t
        thicknesses.append(t * unit_scale)

    # ------------------------------------------------------------------
    # Aperture from the stop surface or largest semi-diameter
    # ------------------------------------------------------------------
    stop_surfaces = [s for s in lens_surfaces if s['is_stop']]
    if stop_surfaces:
        aperture = stop_surfaces[0]['semi_diameter'] * 2 * unit_scale
    else:
        # niche C1 item 3: read the largest semi-diameter over the GLASS/MIRROR
        # span only when the DGRATING auto-detect widened the window past it
        # (``_ap_span``), so a diffractive -- or a dummy plane the widening
        # dragged in with it -- cannot become the no-STOP aperture.  Unchanged
        # (``_ap_span is None``) for every file without an out-of-span
        # DGRATING, and unchanged for an explicit ``surface_range``, which is
        # the caller's own window.
        _ap_pool = lens_surfaces
        if _ap_span is not None:
            _sub = [s for s in lens_surfaces
                    if _ap_span[0] <= s['surf_num'] <= _ap_span[1]]
            if _sub:
                _ap_pool = _sub
        aperture = max(s['semi_diameter'] for s in _ap_pool) * 2 * unit_scale
        if _ap_pool is not lens_surfaces:
            _ap_wide = (max(s['semi_diameter'] for s in lens_surfaces)
                        * 2 * unit_scale)
            if _ap_wide != aperture:
                warnings.warn(
                    f"{filepath}: no STOP surface, so aperture_diameter falls "
                    f"back to the largest semi-diameter -- taken over the "
                    f"GLASS/MIRROR span (surfaces "
                    f"{_ap_span[0]}-{_ap_span[1]}, giving "
                    f"{aperture * 1e3:.4f} mm) and NOT over the whole imported "
                    f"window, which the DGRATING auto-detect widened and which "
                    f"would give {_ap_wide * 1e3:.4f} mm.  A diffractive is an "
                    f"air-to-air flat and the dummy planes beside it carry "
                    f"Zemax default DIAMs, so neither is the ray-limiting "
                    f"hardware (audit P3-42, v5.17.1).  If the DOE really is "
                    f"the limiting aperture here, set aperture_diameter "
                    f"explicitly or declare a STOP.",
                    UserWarning, stacklevel=2)
    # A prescription with no STOP and no semi-diameter
    # data yields aperture == 0.0, which silently fully-clips the downstream
    # field with no diagnostic.  Warn so the caller can supply an aperture.
    if aperture == 0.0:
        warnings.warn(
            f"Computed aperture_diameter is 0.0 for {filepath} (no STOP "
            f"surface and no semi-diameter data found); the downstream "
            f"field will be fully clipped.  Set the aperture explicitly.",
            UserWarning,
            stacklevel=2,
        )

    if name is None:
        name = os.path.splitext(os.path.basename(filepath))[0]

    # ------------------------------------------------------------------
    # Build lens-only prescription (refracting surfaces only)
    # ------------------------------------------------------------------
    refr_surfaces = [e for e in elements if e['element_type'] == 'surface']
    prescription_surfaces = []
    for e in refr_surfaces:
        ps_entry = {
            'radius': e['radius'],
            'conic': e['conic'],
            'aspheric_coeffs': e['aspheric_coeffs'],
            'glass_before': e['glass_before'],
            'glass_after': e['glass_after'],
            # ZX-3 (AUDIT_IO_ZEMAX): carry is_stop + semi_diameter (already in
            # metres, like radius) onto the lens-only surfaces.  Without them
            # the F-29 stop-preserving export -- which reads
            # ``prescription['surfaces'][i].get('is_stop')`` -- would fall
            # through to STOP=surface-0 on every LOADED file (relocating
            # the declared stop on re-export), and the tracer would lose it.
            'is_stop': bool(e.get('is_stop', False)),
            'semi_diameter': e.get('semi_diameter'),
        }
        # s1-apertures: the aperture keys ride on the lens-only surfaces too
        # (nothing reads them yet; the engines are a later step).
        for _akey in _APERTURE_KEYS:
            if _akey in e:
                ps_entry[_akey] = e[_akey]
        if 'ignored_surface_type' in e:
            ps_entry['ignored_surface_type'] = e['ignored_surface_type']
        # Forward Forbes Q-type freeform keys so the lens-only prescription
        # consumed by apply_real_lens_traced / surface_sag_freeform sees
        # the coefficients and r_max; without them a Q-bfs / Q-con SURFTYPE
        # degrades silently to base conic.
        if e.get('freeform_type') is not None:
            ps_entry['freeform_type'] = e['freeform_type']
            for _qkey in ('q_bfs_coeffs', 'q_con_coeffs', 'r_max'):
                if _qkey in e:
                    ps_entry[_qkey] = e[_qkey]
        prescription_surfaces.append(ps_entry)

    # Thicknesses for the lens-only prescription (between refracting surfaces)
    refr_indices = [i for i, e in enumerate(elements)
                    if e['element_type'] == 'surface']
    lens_thicknesses = []
    for j in range(len(refr_indices) - 1):
        # Sum thicknesses between consecutive refracting surfaces
        idx_start = refr_indices[j]
        idx_end = refr_indices[j + 1]
        total_t = 0
        for k in range(idx_start, idx_end):
            if k < len(thicknesses):
                total_t += thicknesses[k]
        lens_thicknesses.append(total_t)

    # ------------------------------------------------------------------
    # Warn about unknown glasses
    # ------------------------------------------------------------------
    unknown_glasses = set()
    for e in elements:
        if e['element_type'] == 'surface':
            for g in (e['glass_before'], e['glass_after']):
                if g != 'air' and g not in GLASS_REGISTRY:
                    unknown_glasses.add(g)
    if unknown_glasses:
        # Explicit UserWarning category + stacklevel=2 so the warning points
        # at the caller (the user invoking load_zemax_zmx / similar) rather
        # than at this line.
        warnings.warn(
            f"Glasses not in GLASS_REGISTRY: {unknown_glasses}. "
            f"Add them before calling apply_real_lens. Example:\n"
            f"  GLASS_REGISTRY['GLASS_NAME'] = ('specs', 'CATALOG', 'PAGE')\n"
            f"Browse refractiveindex.info to find the correct path.",
            UserWarning,
            stacklevel=2,
        )

    # ------------------------------------------------------------------
    # Coordinate breaks
    # ------------------------------------------------------------------
    # Extract decenter/tilt parameters from every COORDBRK surface in
    # the raw surface list.  Zemax PARM 1-6 on a COORDBRK surface are:
    #   PARM 1:  Decenter X [lens units, e.g. mm]
    #   PARM 2:  Decenter Y [lens units]
    #   PARM 3:  Tilt X (rotation about x-axis) [degrees]
    #   PARM 4:  Tilt Y (rotation about y-axis) [degrees]
    #   PARM 5:  Tilt Z (rotation about z-axis, a.k.a. roll) [degrees]
    #   PARM 6:  Order  (0 = decenter then tilt, 1 = tilt then decenter)
    #
    # Decenters are converted to meters (multiplied by ``unit_scale``);
    # tilts remain in degrees.  Each COORDBRK's own DISZ axial gap is kept
    # here as ``thickness_m`` (it drives ``world_surfaces_from_prescription``)
    # AND, as of ZX-1, folded into the preceding element's ``thicknesses`` /
    # ``all_thicknesses`` entry above so the flat (unfolded) prescription's
    # axial positions stay correct too.
    #
    # Downstream callers (wave-optics simulations) should iterate this
    # list and apply each break at its z-position in the propagation
    # chain -- see lens_design_study_sim.py's _apply_coord_break for an
    # example implementation.
    coord_breaks = []
    for s in surfaces_raw:
        if not s.get('is_coordbrk'):
            continue
        parms = s.get('aspheric_params', {})
        cb = {
            'surf_num': s['surf_num'],
            'decenter_x_m': float(parms.get(1, 0.0)) * unit_scale,
            'decenter_y_m': float(parms.get(2, 0.0)) * unit_scale,
            'tilt_x_deg':   float(parms.get(3, 0.0)),
            'tilt_y_deg':   float(parms.get(4, 0.0)),
            'tilt_z_deg':   float(parms.get(5, 0.0)),
            'order': int(float(parms.get(6, 0.0)) or 0),
            'thickness_m':  float(s.get('thickness', 0.0) or 0.0) * (
                unit_scale if np.isfinite(s.get('thickness', 0.0))
                else 1.0),
        }
        coord_breaks.append(cb)
    # B1 (s1-apertures review): a frame step in front of the first lens
    # surface is the SAME displacement that object_offset_m / frame_roll_deg
    # return; mark it so a consumer applies one or the other, never both.
    _expressing = {}
    for _st in _axis['steps']:
        _keys = tuple(k for k, on in (('object_offset_m', _st['moves']),
                                      ('frame_roll_deg', _st['roll'])) if on)
        if _st['kind'] == 'COORDBRK':
            _expressing[_st['surf_num']] = _keys
        else:
            _st['record']['expressed_by'] = _keys
    for _cb in coord_breaks:
        if _cb['surf_num'] in _expressing:
            _cb['expressed_by'] = _expressing[_cb['surf_num']]
    for _r in tilt_decenter_listed:
        for _s in surfaces_raw:
            for _rr in _s.get('tilt_decenter_records', ()):
                if (_rr['raw'] == _r['raw'] and _rr['surf_num'] == _r['surf_num']
                        and 'expressed_by' in _rr):
                    _r['expressed_by'] = _rr['expressed_by']

    # ------------------------------------------------------------------
    # Diffractive (DGRATING) surfaces -- niche D4, roadmap P2
    # ------------------------------------------------------------------
    # Empty list when the file has no DGRATING, exactly like ``coord_breaks``
    # above; every other key of the returned dict is untouched by this block,
    # so a prescription without a DGRATING is unchanged.
    diffractives = _collect_diffractives(
        elements, thicknesses, surfaces_raw, unit_scale, filepath,
        frame_surf=_frame_surf)

    # ZX-3: expose the explicit stop index at the top level (index into the
    # lens-only ``surfaces`` list) so consumers that key on 'stop_index'
    # (exporters, tracer stop resolution) see the declared stop instead of
    # defaulting to surface 0.
    _stop_index = next((i for i, ps in enumerate(prescription_surfaces)
                        if ps.get('is_stop')), None)

    # s1-apertures (a): the STOP block, kept even when the window excludes
    # the stop surface.  ``stop_index`` / ``aperture_diameter`` above are
    # unchanged for compatibility.
    stop_block = None
    _stop_raw = next((s for s in surfaces_raw if s['is_stop']), None)
    if _stop_raw is not None:
        _ssn = _stop_raw['surf_num']
        _el_idx = next((k for k, e in enumerate(elements)
                        if e['surf_num'] == _ssn), None)
        _clap = (_stop_raw.get('aperture') or {}).get(
            'clear_aperture_radius_m')
        stop_block = {
            'surf_num': _ssn,
            'declared_surf_num': _declared_stop,
            'in_window': _ssn in _kept,
            'diam_radius_m': float(_stop_raw['semi_diameter']) * unit_scale,
            'clear_aperture_radius_m': (None if _clap is None
                                        else float(_clap) * unit_scale),
            'element_index': _el_idx,
            'lens_index': _stop_index if _ssn in _kept else None,
            'on_mirror': bool(_stop_raw['is_mirror']),
            # where the stop is centred: (x, y) [m] in the frame of the
            # returned prescription (the lens axis); non-zero for a stop on
            # the source side of a source decenter (see object_offset_m)
            'centre_m': _stop_centre,
            'centre_frame': 'lens axis of the returned prescription',
        }
        _stop_out_text = (
            f"the STOP on SURF {_ssn} lies outside the imported surface "
            f"window ({s_first}, {s_last}): stop_index is None and "
            f"aperture_diameter is {aperture * 1e3:.6g} mm (2 x the largest "
            f"DIAM in the window), not the stop's "
            f"{2.0 * stop_block['diam_radius_m'] * 1e3:.6g} mm; it is kept "
            f"in prescription['stop'] (in_window False, centre_m "
            f"({(_stop_centre or (0.0, 0.0))[0] * 1e3:+.6f}, "
            f"{(_stop_centre or (0.0, 0.0))[1] * 1e3:+.6f}) mm)")
        _fold_stop = (_ssn not in _kept and _frame_surf is not None
                      and _ssn < _frame_surf
                      and (object_offset_m not in (None, (0.0, 0.0))
                           or frame_roll_deg not in (None, 0.0)))
        if _ssn not in _kept and not _fold_stop:
            warnings.warn(
                f"{filepath}: the STOP on SURF {_ssn} lies outside the "
                f"imported surface window ({s_first}, {s_last}), so it is not "
                f"part of the returned surfaces: stop_index is None and "
                f"aperture_diameter is {aperture * 1e3:.6g} mm (2 x the "
                f"largest DIAM in the window), not the stop's "
                f"{2.0 * stop_block['diam_radius_m'] * 1e3:.6g} mm.  The stop "
                f"is kept in prescription['stop'] (in_window False): DIAM "
                f"radius {stop_block['diam_radius_m'] * 1e3:.6g} mm"
                + ("" if stop_block['clear_aperture_radius_m'] is None else
                   f", CLAP radius "
                   f"{stop_block['clear_aperture_radius_m'] * 1e3:.6g} mm")
                + ".", UserWarning, stacklevel=2)

    # I7: surface the multi-configuration rows this loader now collects, and
    # say out loud that only the base (LDE) state was imported.  Without
    # that, a zoom / thermal file imports as config 1 with no signal that
    # the other N-1 positions exist.
    configurations = None
    if mcon_rows or mnum_header:
        _n_cfg = None
        if mnum_header:
            try:
                _n_cfg = int(float(mnum_header[0]))
            except (ValueError, IndexError, TypeError):
                _n_cfg = None
        configurations = {
            'n_configs': _n_cfg,
            'current_config': (mnum_header[1]
                               if mnum_header and len(mnum_header) > 1
                               else None),
            'operands': mcon_rows,
            # N1: the object offset per configuration, recomputed from the
            # named PRAM rows that drive a COORDBRK PARM (None when there are
            # none); see the docstring.
            'object_offset_m_by_config': (
                _object_offset_by_config(surfaces_raw, _kept, unit_scale,
                                         mcon_rows)
                if object_offset_m is not None else None),
        }
        _ops = sorted({str(r.get('operand', '')) for r in mcon_rows})
        _n_named = sum(1 for r in mcon_rows if r.get('layout') == 'named')
        warnings.warn(
            f"{filepath}: the file carries Zemax MULTI-CONFIGURATION data "
            f"({_n_cfg if _n_cfg is not None else '?'} configurations, "
            f"{len(mcon_rows)} operand row(s) "
            f"({len(mcon_rows) - _n_named} MCON, {_n_named} named): "
            f"{_ops}).  Only the BASE "
            f"lens-data-editor state was imported -- the other configurations "
            f"are NOT in this prescription.  The raw rows are available under "
            f"prescription['configurations']['operands'] (read the 'raw' "
            f"field -- 'fields_provisional' is an undecoded positional split, "
            f"see the docstring); build the zoom positions explicitly with "
            f"lumenairy.optimize.create_zoom_configs.",
            UserWarning, stacklevel=2)

    # The ONE warning for an off-axis source / a rolled frame (B1, N1, N5 and
    # the source-side stop outside the window).
    if object_offset_m not in (None, (0.0, 0.0)) or frame_roll_deg not in (
            None, 0.0):
        _cbs_expr = [cb['surf_num'] for cb in coord_breaks
                     if cb.get('expressed_by')]
        _recs_expr = [r for r in tilt_decenter_listed
                      if r.get('expressed_by')]
        _moved = '; '.join(st['text'] for st in _axis['steps'])
        _parts = [
            f"{filepath}: the object (source) sits OFF the lens axis: "
            f"object_offset_m = ({object_offset_m[0]:+.9g}, "
            f"{object_offset_m[1]:+.9g}) m, i.e. "
            f"({object_offset_m[0] * 1e3:+.6f}, "
            f"{object_offset_m[1] * 1e3:+.6f}) mm in the frame of the "
            f"returned prescription, which is centred on the lens "
            f"(moved by: {_moved}).  Launch the source at that offset; the "
            f"prescription itself needs no change."]
        if frame_roll_deg not in (None, 0.0):
            _parts.append(
                f"That frame is ROLLED from the object's: frame_roll_deg = "
                f"{frame_roll_deg:+.9g} (the returned x axis is the object's "
                f"x axis turned by {frame_roll_deg:+.6g} deg about z, "
                f"counter-clockwise positive); turn a source array's "
                f"coordinates into it.")
        if _cbs_expr or _recs_expr:
            _parts.append(
                "ONE displacement, two descriptions: "
                + ', '.join([f"COORDBRK {n}" for n in _cbs_expr]
                            + [_record_label(r) for r in _recs_expr])
                + " in prescription"
                + ("['coord_breaks']" if not _recs_expr else
                   "['surface_tilt_decenter']" if not _cbs_expr else
                   "['coord_breaks'] / ['surface_tilt_decenter']")
                + " (marked 'expressed_by') is the same displacement as "
                  "object_offset_m"
                + (" / frame_roll_deg" if frame_roll_deg not in (None, 0.0)
                   else "")
                + " -- apply one or the other, never both (both together "
                  "put the source twice as far off).")
        _byc = (configurations or {}).get('object_offset_m_by_config')
        if _byc:
            _parts.append(
                f"The displacement is a MULTI-CONFIGURATION operand: this "
                f"offset belongs to configuration "
                f"{configurations.get('current_config')} of "
                f"{configurations.get('n_configs')} (the one the file was "
                f"saved in); per configuration see "
                f"prescription['configurations']"
                f"['object_offset_m_by_config'].")
        if stop_block is not None and _fold_stop:
            _parts.append(_stop_out_text[0].upper() + _stop_out_text[1:] + ".")
        warnings.warn('  '.join(_parts), UserWarning, stacklevel=2)

    return {
        'name': name,
        'aperture_diameter': aperture,
        # Lens-only prescription (for apply_real_lens)
        'surfaces': prescription_surfaces,
        'thicknesses': lens_thicknesses,
        'stop_index': _stop_index,
        # I7: ``None`` for a single-configuration file (the overwhelming
        # majority); the MNUM header + raw MCON operand rows otherwise.
        'configurations': configurations,
        # Full element list including mirrors (for manual use)
        'elements': elements,
        'all_thicknesses': thicknesses,
        # Distance from the stop / source plane to the first refractive
        # surface.  Non-zero when the .zmx has dummy surfaces between
        # the object and the first lens; 0 when the first lens is the
        # first surface after the object.  Callers doing wave-optics
        # propagation should apply this as free space between their
        # source (or post-MLA) field and the first lens event.
        'object_distance': obj_distance,
        # List of coordinate breaks (decenters / tilts).  Each entry is
        # a dict with keys ``surf_num``, ``decenter_x_m``,
        # ``decenter_y_m``, ``tilt_x_deg``, ``tilt_y_deg``,
        # ``tilt_z_deg``, ``order``, ``thickness_m``.  Empty list when
        # the prescription has no COORDBRK surfaces.  Sorted in
        # .zmx surface order.  An entry in front of the first lens surface
        # also carries ``expressed_by`` (('object_offset_m', ...)): the SAME
        # displacement object_offset_m / frame_roll_deg return -- apply one
        # or the other, never both.
        'coord_breaks': coord_breaks,
        # List of imported DGRATING (diffractive) surfaces, in .zmx surface
        # order; empty when the file has none.  Each entry is a DOE spec
        # ready to drop into propagate_traced_carrier_chain's ``groups``
        # list as ``{'doe': rx['diffractives'][k]}`` -- see the module note
        # above ``_dgrating_surface_data`` for the Zemax conventions and
        # that function's docstring for the keys.
        'diffractives': diffractives,
        # Per-surface tilt / decenter records (SCBD / SCAD) the caller asked
        # to ignore; empty when there were none (a non-zero one is otherwise
        # refused -- see ``_check_tilt_decenter_records``).
        'ignored_tilt_decenter_records': ignored_tilt_decenter,
        # s1-apertures step 1: what the file says about the stop, the surface
        # apertures and the per-surface tilt / decenter, kept (see the
        # docstring), and the lens surfaces imported centred on request.
        'stop': stop_block,
        'surface_apertures': surface_apertures,
        'surface_tilt_decenter': tilt_decenter_listed,
        'ignored_lens_decenter_tilt': ignored_lens_decenter_tilt,
        # the object's (x, y) [m] relative to the lens axis, in the frame of
        # the returned (centred) prescription; launch the source there
        'object_offset_m': object_offset_m,
        # the roll [deg] of that frame from the object's (counter-clockwise
        # positive: the returned x axis is the object's turned by this angle)
        'frame_roll_deg': frame_roll_deg,
        # SURF 0's DISZ is INFINITY (see object_distance)
        # the TRUE conjugate: object to first lens vertex [m], inf for an
        # object at infinity (object_distance keeps its legacy meaning)
        'object_to_first_vertex_m': object_to_first_vertex_m,
        # the object_distance returned WITH the conjugate keys (exact): the
        # conjugate consumers refuse when object_distance was edited later
        'object_distance_as_loaded': obj_distance,
        # s1-layout R1: WHICH surface list the conjugate / offset keys
        # describe, so a consumer can tell a sliced / reordered copy
        'as_loaded_surfaces': _as_loaded_surfaces(prescription_surfaces),
        # step 2: surfaces of a type the caller chose to ignore
        # (ignore_surface_types), imported as their base conic -- each with
        # the rows that were NOT read
        'ignored_surface_types': ignored_surface_types,
        'library_convention_surface_types': library_convention_surface_types,
        'object_at_infinity': bool(np.isinf(
            surfaces_raw[0].get('thickness', 0.0) or 0.0)) if surfaces_raw
        else False,
    }


# ---------------------------------------------------------------------------
# Zemax Prescription Data text export parser
# ---------------------------------------------------------------------------

def load_zemax_prescription_data_txt(filepath: str,
                                     surface_range: Optional[Tuple[int, int]] = None,
                                     name: Optional[str] = None) -> Dict[str, Any]:
    """
    Parse a Zemax "Prescription Data" text export and return a lens prescription.

    Zemax's *Analyze -> Reports -> Prescription Data* command exports a
    tab-separated text report containing the full surface table plus
    system parameters (wavelength, units, focal length, etc.).  This
    parser reads that format and produces the same output *structure*
    as :func:`load_zemax_zmx`.

    .. warning::
        The two loaders are NOT fully interchangeable: the SURFACE DATA
        SUMMARY table carries no aspheric or freeform coefficients, so
        every surface loaded from a ``.txt`` report has
        ``aspheric_coeffs=None`` and no Q-type freeform keys -- an
        EVENASPH / QBFS / QCON surface silently degrades to its base
        conic (a :class:`UserWarning` is emitted per affected surface).
        For aspheric or freeform designs, load the ``.zmx`` file with
        :func:`load_zemax_zmx` instead.

    The file is typically UTF-16 encoded (both BOM-marked UTF-16 and
    UTF-8 are tried automatically).

    Parameters
    ----------
    filepath : str
        Path to the prescription text file.
    surface_range : tuple of (int, int), optional
        Which Zemax surface numbers to include as lens surfaces,
        inclusive on both ends.  If None, auto-detect the first and last
        surfaces with glass or mirror.
    name : str, optional
        Human-readable label.  If None, derived from the filename.

    Returns
    -------
    prescription : dict
        Dictionary with keys:

        - ``'name'``             : human-readable label
        - ``'aperture_diameter'``: clear aperture [m]
        - ``'surfaces'``         : refracting surfaces only (for apply_real_lens)
        - ``'thicknesses'``      : thicknesses between refracting surfaces [m]
        - ``'elements'``         : full element list including mirrors
        - ``'all_thicknesses'``  : thicknesses between all elements [m]
        - ``'wavelength'``       : primary wavelength [m] (if found in header)
        - ``'units'``            : lens unit string from the header

    Notes
    -----
    Supported column format (tab-separated, one row per surface)::

        Surf  Type   Radius  Thickness  Glass  Clear Diam  Chip Zone  Mech Diam  Conic  Comment

    Surfaces tagged as ``COORDBRK`` are filtered out (they represent
    geometric transforms).  ``MIRROR`` surfaces are tagged as mirror
    elements in the ``'elements'`` list but excluded from the lens-only
    ``'surfaces'`` list.  ``DGRATING`` surfaces are treated as flat
    optical surfaces (their diffractive behavior is not modeled here).
    Note that a Prescription Data report carries no PARM columns, so --
    unlike :func:`load_zemax_zmx`, which since v5.32 imports the grating
    period / design order into ``'diffractives'`` -- this loader has no
    grating data to import and returns no ``'diffractives'`` key.  Load the
    ``.zmx`` if the design's DOE matters.

    Unlike ``.zmx`` files, prescription text reports give the radius
    directly (not as curvature), so there are no pickup-solve parameters
    to worry about.  The "Conic" column is read directly.

    Radii, thicknesses, and diameters are converted from the report's
    native units (Millimeters by default) to meters.

    Examples
    --------
    >>> rx = load_zemax_prescription_data_txt('lens_design-prescription.txt')
    >>> print(f"Found {len(rx['elements'])} elements")
    >>> print(f"Wavelength: {rx.get('wavelength', 0)*1e9:.0f} nm")
    """
    # Try encodings in order: UTF-16 (with BOM, most common), UTF-16-LE,
    # UTF-8, and finally latin-1 as a fallback.
    text = None
    for encoding in ('utf-16', 'utf-16-le', 'utf-8', 'latin-1'):
        try:
            with open(filepath, 'r', encoding=encoding) as f:
                candidate = f.read()
            if 'SURFACE DATA SUMMARY' in candidate:
                text = candidate
                break
        except (UnicodeDecodeError, UnicodeError):
            continue
    if text is None:
        raise IOError(
            f"Could not read {filepath} with any supported encoding "
            f"(tried utf-16, utf-16-le, utf-8, latin-1)."
        )

    text = text.lstrip('﻿')  # strip BOM if present

    # ---------------------------------------------------------------
    # Parse header metadata (wavelength, units, stop radius, etc.)
    # ---------------------------------------------------------------
    wavelength_m = None
    unit_scale = 1e-3        # default: millimeters
    unit_name = 'Millimeters'
    for line in text.split('\n'):
        s = line.strip()
        if not s or ':' not in s:
            continue
        # "Primary Wavelength [µm] :  1.31"
        if 'Primary Wavelength' in s:
            try:
                val = s.split(':', 1)[1].strip().split()[0]
                wavelength_m = float(val) * 1e-6  # µm -> m
            except (ValueError, IndexError):
                pass
        # "Lens Units              :   Millimeters"
        elif 'Lens Units' in s:
            try:
                unit_name = s.split(':', 1)[1].strip()
                unit_map = {
                    'Millimeters': 1e-3,
                    'Centimeters': 1e-2,
                    'Meters': 1.0,
                    'Inches': 25.4e-3,
                }
                # Warn before the silent mm fallback
                # so an unrecognised unit name is not a silent order-of-
                # magnitude mis-scale.
                if unit_name not in unit_map:
                    warnings.warn(
                        f"Unrecognised 'Lens Units' value {unit_name!r} in "
                        f"{filepath}; defaulting to millimeters.  Known "
                        f"values: {sorted(unit_map)}.",
                        UserWarning,
                        stacklevel=2,
                    )
                unit_scale = unit_map.get(unit_name, 1e-3)
            except (ValueError, IndexError):
                pass

    # ---------------------------------------------------------------
    # Locate the SURFACE DATA SUMMARY table
    # ---------------------------------------------------------------
    start = text.find('SURFACE DATA SUMMARY')
    if start < 0:
        raise ValueError(
            f"{filepath} does not contain a 'SURFACE DATA SUMMARY' section."
        )
    # End of table: the next "SURFACE DATA DETAIL" or "EDGE THICKNESS"
    end_markers = ('SURFACE DATA DETAIL', 'EDGE THICKNESS DATA',
                   'MULTI-CONFIGURATION DATA')
    end = len(text)
    for marker in end_markers:
        idx = text.find(marker, start + 1)
        if idx > 0 and idx < end:
            end = idx
    table = text[start:end]

    # Locate the column header row and parse rows after it
    lines = table.split('\n')
    header_idx = None
    for i, line in enumerate(lines):
        if 'Surf' in line and 'Type' in line and 'Radius' in line:
            header_idx = i
            break
    if header_idx is None:
        raise ValueError("Could not find column header row in surface table.")

    # ---------------------------------------------------------------
    # Parse each surface row
    # ---------------------------------------------------------------
    # Columns (tab-separated):
    #   Surf, Type, Radius, Thickness, Glass, Clear Diam, Chip Zone,
    #   Mech Diam, Conic, Comment
    surfaces_raw = []
    last_surf_num = -1

    for raw in lines[header_idx + 1:]:
        line = raw.rstrip()
        if not line.strip():
            continue

        fields = [f.strip() for f in line.split('\t')]
        if len(fields) < 9:
            # Not a surface row (blank separator, continuation, etc.)
            continue

        surf_label = fields[0]
        type_str = fields[1]
        radius_str = fields[2]
        thickness_str = fields[3]
        glass_str = fields[4] if len(fields) > 4 else ''
        clear_diam_str = fields[5] if len(fields) > 5 else ''
        conic_str = fields[8] if len(fields) > 8 else '0'
        comment = fields[9] if len(fields) > 9 else ''

        # Map OBJ / STO / IMA / numeric
        if surf_label == 'OBJ':
            surf_num = 0
        elif surf_label == 'STO':
            surf_num = last_surf_num + 1
        elif surf_label == 'IMA':
            surf_num = last_surf_num + 1
        else:
            try:
                surf_num = int(surf_label)
            except ValueError:
                continue  # skip malformed rows
        last_surf_num = max(last_surf_num, surf_num)

        # Parse numeric fields (handle "Infinity" and "-" placeholders)
        def _parse_float(s, default=0.0, field_name='value'):
            s = s.strip()
            if not s or s == '-':
                return default
            if s.lower() in ('infinity', 'inf'):
                return float('inf')
            try:
                return float(s)
            except ValueError:
                # Warn on a GENUINELY malformed
                # numeric (a non-empty, non-placeholder token that fails
                # float parse) instead of silently substituting the
                # default.  Empty / "-" placeholders and "Infinity" are
                # handled above and stay silent; only a real parse
                # failure -- a corrupt or unexpected-locale prescription
                # report -- reaches here, and swallowing it silently
                # shifted every downstream surface with no diagnostic.
                warnings.warn(
                    f"load_zemax_prescription_data_txt: could not parse "
                    f"{field_name} {s!r} as a number on surface "
                    f"{surf_label!r}; substituting default {default!r}. "
                    f"The .txt prescription report may be malformed or "
                    f"use an unexpected locale / number format.",
                    RuntimeWarning, stacklevel=2)
                return default

        radius = _parse_float(radius_str, float('inf'), 'radius')
        thickness = _parse_float(thickness_str, 0.0, 'thickness')
        # The "Clear Diam" column in the prescription text report is the
        # full diameter, not semi-diameter.  Divide by 2 so the internal
        # representation matches the .zmx parser (which reads DIAM as
        # semi-diameter directly).
        semi_diameter = _parse_float(clear_diam_str, 0.0, 'clear diameter') / 2.0
        conic = _parse_float(conic_str, 0.0, 'conic')

        glass = glass_str if glass_str else None
        is_mirror = glass is not None and glass.upper() == 'MIRROR'
        is_coordbrk = type_str.upper() == 'COORDBRK'
        is_stop = surf_label == 'STO'

        # Convert to meters
        if not np.isinf(radius):
            radius = radius * unit_scale
        thickness = thickness * unit_scale
        semi_diameter = semi_diameter * unit_scale

        surfaces_raw.append({
            'surf_num': surf_num,
            'surf_label': surf_label,
            'type': type_str,
            'radius': radius,
            'conic': conic,
            'thickness': thickness,
            'glass': glass,
            'semi_diameter': semi_diameter,
            'aspheric_params': {},
            'is_stop': is_stop,
            'is_mirror': is_mirror,
            'is_coordbrk': is_coordbrk,
            'comment': comment,
        })

    # ---------------------------------------------------------------
    # Filter out coordinate breaks (non-optical) and pick lens surfaces
    # ---------------------------------------------------------------
    _reassign_stop_off_coordbrk(surfaces_raw, filepath)
    optical_surfaces = [s for s in surfaces_raw if not s['is_coordbrk']]

    if surface_range is not None:
        s_first, s_last = surface_range
        lens_surfaces = [s for s in optical_surfaces
                         if s_first <= s['surf_num'] <= s_last]
    else:
        # I2 / VERIFY-A10 (V7): the same window predicate the ``.zmx`` loader
        # uses.  Admitting glass and mirrors only would delete a
        # ``PARAXIAL`` / ``ABCD`` / phase row outside the glass span -- and
        # its STOP flag -- here, before any diagnostic could fire: exactly
        # the I2 failure, in the twin the fix had not reached.
        active = [s for s in optical_surfaces
                  if s['glass'] is not None or s['is_mirror']
                  or _raw_surface_is_air_powered(s)]
        if not active:
            raise ValueError(
                f"No glass/mirror/powered surfaces found in {filepath} "
                f"(looked for: a glass column, a MIRROR, or an air-to-air "
                f"powered Type {sorted(_ZEMAX_AIR_POWERED_TYPES)} carrying "
                f"curvature)")
        s_first = active[0]['surf_num']
        # Only extend the range by +1 when the last active surface is
        # refractive glass (the +1 captures its exit surface).  A terminal
        # MIRROR has no exit surface -- see the matching rule in
        # load_zemax_zmx.  An air-to-air powered row has no exit surface
        # either, so the test is "does it carry glass", identical to the .zmx
        # twin.
        if active[-1]['is_mirror'] or active[-1]['glass'] is None:
            s_last = active[-1]['surf_num']
        else:
            s_last = active[-1]['surf_num'] + 1
        lens_surfaces = [s for s in optical_surfaces
                         if s_first <= s['surf_num'] <= s_last]

    # I2 / VERIFY-A10 (V7): name every optical surface the window excluded
    # that still carries curvature or the STOP flag -- the same belt-and-
    # braces diagnostic ``load_zemax_zmx`` emits, from the same helper.  The
    # summary table carries no PARM columns at all (P3-43), so on this side
    # the warning is the only signal for a powered row the predicate above
    # cannot see.
    _warn_window_excluded_powered(optical_surfaces, lens_surfaces,
                                  s_first, s_last, filepath)

    # Allow a single terminal mirror (see load_zemax_zmx for rationale).
    if len(lens_surfaces) < 2 and not (
            len(lens_surfaces) == 1 and lens_surfaces[0]['is_mirror']):
        raise ValueError(
            f"Need at least 2 surfaces, got {len(lens_surfaces)} "
            f"in range ({s_first}, {s_last})"
        )

    # The SURFACE DATA SUMMARY table carries no aspheric/freeform coefficients
    # (the SURFACE DATA DETAIL section that would is used only as an end
    # marker), so any non-STANDARD surface type in the selection loses its
    # shape data here.  Warn loudly per surface instead of silently degrading
    # an EVENASPH / QBFS / QCON / TOROIDAL surface to its base conic.
    for s in lens_surfaces:
        _stype = (s.get('type') or 'STANDARD').upper()
        if _stype not in ('STANDARD', 'COORDBRK'):
            warnings.warn(
                f"Surface {s['surf_num']} in {filepath} has Type "
                f"'{_stype}', but the Prescription Data summary table "
                f"carries no aspheric/freeform coefficients -- the "
                f"surface is imported as its BASE CONIC ONLY "
                f"(aspheric_coeffs=None). For aspheric/freeform designs "
                f"load the .zmx file with load_zemax_zmx instead.",
                UserWarning,
                stacklevel=2,
            )

    # Object-space distance (see load_zemax_zmx for rationale).
    # Sum ``thickness`` values from the STOP surface (treated as the
    # source plane) up to but not including the first refractive
    # surface.  If no STOP is present, sum from SURF 0 onward.
    # Unchanged by s1-apertures: the .txt loader's values are read by callers
    # outside the library (its .zmx twin's rule moved; see _object_distance).
    stop_idx_in_raw = None
    for _idx, _s in enumerate(surfaces_raw):
        if _s.get('is_stop'):
            stop_idx_in_raw = _idx
            break
    first_lens_surf_num = lens_surfaces[0]['surf_num']
    first_lens_idx_in_raw = next(
        (_idx for _idx, _s in enumerate(surfaces_raw)
         if _s['surf_num'] == first_lens_surf_num),
        None)
    obj_distance = 0.0
    if first_lens_idx_in_raw is not None:
        _start = stop_idx_in_raw if stop_idx_in_raw is not None else 0
        if _start < first_lens_idx_in_raw:
            for _idx in range(_start, first_lens_idx_in_raw):
                _t = surfaces_raw[_idx].get('thickness', 0.0)
                if np.isfinite(_t):
                    obj_distance += _t
    # Note: .txt-loader thicknesses are already in meters (no unit_scale).

    # Track the glass medium between each consecutive surface pair
    medium_between = []
    for s in lens_surfaces:
        if s['is_mirror']:
            medium_between.append(None)
        elif s['glass'] is not None and not s['is_mirror']:
            medium_between.append(s['glass'])
        else:
            medium_between.append(None)

    # Build the output element list
    elements = []
    for i, s in enumerate(lens_surfaces):
        if s['is_mirror']:
            elements.append({
                'element_type': 'mirror',
                'radius': s['radius'],
                'conic': s['conic'],
                'aspheric_coeffs': None,
                'semi_diameter': s['semi_diameter'],
                'surf_num': s['surf_num'],
                'comment': s.get('comment', ''),
                'is_stop': bool(s.get('is_stop', False)),
            })
        else:
            if i == 0:
                glass_before = 'air'
            else:
                glass_before = medium_between[i - 1] or 'air'
            glass_after = medium_between[i] or 'air'

            elements.append({
                'element_type': 'surface',
                'radius': s['radius'],
                'conic': s['conic'],
                'aspheric_coeffs': None,
                'glass_before': glass_before,
                'glass_after': glass_after,
                'semi_diameter': s['semi_diameter'],
                'surf_num': s['surf_num'],
                'comment': s.get('comment', ''),
                'is_stop': bool(s.get('is_stop', False)),
            })

    # All-element thicknesses (one fewer than elements)
    # S4-1 (AUDIT_V5_24_2): mirror the .zmx twin's COORDBRK-gap folding
    # (see lines 571-584).  A COORDBRK sitting between two lens surfaces
    # carries its axial gap in ``thickness``; ``lens_surfaces`` has the
    # breaks filtered out, so that gap was silently dropped -- shifting
    # every axial position after the break.  Fold each intervening CB's gap
    # into the preceding element's thickness.  Unlike the .zmx twin, .txt
    # thicknesses are ALREADY in metres (converted at parse time, line 972),
    # so add ``cb_t`` directly without a ``unit_scale`` multiply.
    thicknesses = []
    for i in range(len(lens_surfaces) - 1):
        t = lens_surfaces[i]['thickness']
        if np.isinf(t):
            t = 0.0
        sn_i = lens_surfaces[i]['surf_num']
        sn_next = lens_surfaces[i + 1]['surf_num']
        for s in surfaces_raw:
            if (s['is_coordbrk']
                    and sn_i < s['surf_num'] < sn_next):
                cb_t = s['thickness']
                if not np.isinf(cb_t):
                    t = t + cb_t
        thicknesses.append(t)

    # Aperture from the stop surface or largest semi-diameter
    stop_surfaces = [s for s in lens_surfaces if s['is_stop']]
    if stop_surfaces:
        aperture = stop_surfaces[0]['semi_diameter'] * 2
    else:
        aperture = max(s['semi_diameter'] for s in lens_surfaces) * 2
    # Warn on a silent 0.0 aperture (no STOP + no
    # semi-diameter data) so the downstream full-clip is not silent.
    if aperture == 0.0:
        warnings.warn(
            f"Computed aperture_diameter is 0.0 for {filepath} (no STOP "
            f"surface and no semi-diameter data found); the downstream "
            f"field will be fully clipped.  Set the aperture explicitly.",
            UserWarning,
            stacklevel=2,
        )

    if name is None:
        name = os.path.splitext(os.path.basename(filepath))[0]

    # Build the lens-only prescription (refracting surfaces only)
    refr_surfaces = [e for e in elements if e['element_type'] == 'surface']
    prescription_surfaces = [
        {
            'radius': e['radius'],
            'conic': e['conic'],
            'aspheric_coeffs': e['aspheric_coeffs'],
            'glass_before': e['glass_before'],
            'glass_after': e['glass_after'],
            # Mirror the .zmx twin (ZX-3) and carry
            # is_stop + semi_diameter onto the lens-only surfaces.  Without
            # them the stop-preserving export -- which reads
            # ``surfaces[i].get('is_stop')`` -- fell through to STOP=surface-0
            # on every .txt-LOADED file, relocating the declared stop on
            # re-export.
            'is_stop': bool(e.get('is_stop', False)),
            'semi_diameter': e.get('semi_diameter'),
        }
        for e in refr_surfaces
    ]

    # Thicknesses between refracting surfaces only
    refr_indices = [i for i, e in enumerate(elements) if e['element_type'] == 'surface']
    lens_thicknesses = []
    for j in range(len(refr_indices) - 1):
        idx_start = refr_indices[j]
        idx_end = refr_indices[j + 1]
        total_t = sum(thicknesses[k] for k in range(idx_start, idx_end)
                      if k < len(thicknesses))
        lens_thicknesses.append(total_t)

    # Warn about unknown glasses
    unknown_glasses = set()
    for e in elements:
        if e['element_type'] == 'surface':
            for g in (e['glass_before'], e['glass_after']):
                if g != 'air' and g not in GLASS_REGISTRY:
                    unknown_glasses.add(g)
    if unknown_glasses:
        # Explicit UserWarning category + stacklevel=2 so the warning points
        # at the caller rather than at this line.
        warnings.warn(
            f"Glasses not in GLASS_REGISTRY: {unknown_glasses}. "
            f"Add them before calling apply_real_lens. Example:\n"
            f"  GLASS_REGISTRY['GLASS_NAME'] = ('specs', 'CATALOG', 'PAGE')\n"
            f"Browse refractiveindex.info to find the correct path.",
            UserWarning,
            stacklevel=2,
        )

    # Expose the explicit stop index at the top level
    # (index into the lens-only ``surfaces`` list), mirroring the .zmx twin
    # (ZX-3).  Consumers that key on 'stop_index' (exporters, tracer stop
    # resolution) now see the declared stop instead of defaulting to 0.
    _stop_index = next((i for i, ps in enumerate(prescription_surfaces)
                        if ps.get('is_stop')), None)

    return {
        'name': name,
        'aperture_diameter': aperture,
        # Lens-only prescription (for apply_real_lens)
        'surfaces': prescription_surfaces,
        'thicknesses': lens_thicknesses,
        'stop_index': _stop_index,
        # Full element list including mirrors (for manual use)
        'elements': elements,
        'all_thicknesses': thicknesses,
        # Distance from the stop / source plane to the first refractive
        # surface.  See load_zemax_zmx for rationale.
        'object_distance': obj_distance,
        # Metadata from header
        'wavelength': wavelength_m,
        'units': unit_name,
    }


# ============================================================================
# Zemax export
# ============================================================================
#
# These helpers write a lens prescription out in two forms that are
# useful for cross-verifying wave simulations against Zemax
# OpticStudio:
#
#   1. A human-readable LDE-style text table that can be typed (or
#      column-copy-pasted) into the Zemax Lens Data Editor.
#
#   2. A minimal ``.zmx`` sequential file that Zemax can import with
#      File > Open.  The generated file is intentionally minimal: it
#      defines only the surface table, wavelength, aperture and field,
#      using Zemax defaults for everything else.  After loading you may
#      want to verify the APERTURE settings (Clear Semi-Diameter
#      floating vs. fixed) and the STOP location to match your
#      experimental conditions.
#
# Sign convention matches Zemax's default (and our library's): positive
# radius of curvature means the centre of curvature lies to the right
# of the surface vertex.


def _txt_surface_type(surf: Dict[str, Any]) -> Tuple[str, bool]:
    """Resolve the Zemax TYPE label + aspheric flag for one prescription
    surface in the human-readable paste table (v5.18.1).

    Prefers an explicit ``surf['type']``; otherwise infers ``EVENASPH`` from a
    non-empty / non-zero ``aspheric_params`` (or legacy ``aspheric_coeffs``)
    entry.  ``is_aspheric`` is True for any non-STANDARD, non-coordbreak
    surface whose extra shape data the paste table cannot represent.
    """
    explicit = (surf.get('type') or '').upper().strip()

    def _has_nonzero(coeffs) -> bool:
        if not coeffs:
            return False
        vals = coeffs.values() if isinstance(coeffs, dict) else coeffs
        try:
            return any(abs(float(c)) > 0.0 for c in vals)
        except (TypeError, ValueError):
            return False

    has_asph = _has_nonzero(surf.get('aspheric_params')) or \
        _has_nonzero(surf.get('aspheric_coeffs'))
    if explicit:
        tp = explicit
    elif has_asph:
        tp = 'EVENASPH'
    else:
        tp = 'STANDARD'
    is_aspheric = tp not in ('STANDARD', 'COORDBRK') or has_asph
    return tp, is_aspheric


def export_zemax_lens_data(prescription: Dict[str, Any], path: str, *,
                           wavelength: float,
                           stop_surface: Optional[int] = None,
                           aperture_diameter: Optional[float] = None,
                           back_focal_length: Optional[float] = None,
                           description: Optional[str] = None,
                           extra_notes: Optional[str] = None) -> None:
    """Write a human-readable Zemax-LDE-style text table for a lens
    prescription.

    The resulting file is easy to eyeball and can be transcribed into
    Zemax OpticStudio by hand.  For direct import, see
    :func:`export_zemax_zmx`.

    Parameters
    ----------
    prescription : dict
        Prescription dict with keys ``'surfaces'`` and ``'thicknesses'``
        (see :func:`make_singlet`).
    path : str
        Output file path (``.txt`` recommended).
    wavelength : float
        Primary wavelength [m] to record in the file header.  Keyword-
        required (there is no default).
    stop_surface : int, optional
        Zero-based index of the aperture stop within the refracting
        surface list.  Defaults to ``None`` -> resolved by the v5.4.6 F-29
        rule (the surface flagged ``is_stop``, else the top-level
        ``'stop_index'``, else 0).
    aperture_diameter : float, optional
        Clear aperture diameter [m].  Falls back to
        ``prescription.get('aperture_diameter')``.
    back_focal_length : float, optional
        BFL [m] to insert between the last refracting surface and the
        image plane.  If ``None``, ``0.0`` is written (user should set
        by eye in Zemax).
    description : str, optional
        Free-form description written at the top of the file.
    extra_notes : list of str, optional
        Additional lines appended to the header as comments.

    Notes
    -----
    Column units: radii and thicknesses in *millimeters*, diameters in
    *millimeters*, conic dimensionless.  Glass strings are written as
    they appear in the prescription.  Infinite radii are rendered as
    ``Infinity`` (matching Zemax's text convention).
    """
    surfaces = prescription['surfaces']
    thicknesses = prescription['thicknesses']
    # I4: this table has one RADIUS column, so an anamorphic surface would be
    # transcribed into Zemax as a sphere of revolution.  Warn per surface.
    _warn_dropped_anamorphic(surfaces, 'export_zemax_lens_data', path)
    if aperture_diameter is None:
        aperture_diameter = prescription.get('aperture_diameter', 25.4e-3)
    semi_dia_mm = 0.5 * aperture_diameter * 1e3
    bfl_mm = (back_focal_length * 1e3) if back_focal_length else 0.0
    name = prescription.get('name', os.path.splitext(
        os.path.basename(path))[0])

    def _fmt_radius(R):
        return 'Infinity' if (R is None or np.isinf(R)) else f'{R*1e3:.6f}'

    lines = []
    lines.append(f'# Zemax-compatible lens data for: {name}')
    if description:
        lines.append(f'# Description: {description}')
    lines.append('#')
    lines.append('# Test conditions')
    lines.append(f'#   Primary wavelength: {wavelength*1e6:.4f} um')
    lines.append('#   Source: collimated on-axis plane wave')
    lines.append(f'#   Aperture: clear semi-diameter = '
                 f'{semi_dia_mm:.4f} mm (diameter {aperture_diameter*1e3:.4f} mm)')
    # Default stop_surface to the prescription's own stop (stop_index, else
    # per-surface is_stop), not surface 0.
    if stop_surface is None:
        stop_surface = prescription.get('stop_index')
        if stop_surface is None:
            stop_surface = next(
                (i for i, s in enumerate(surfaces) if s.get('is_stop')), 0)
    stop_surface = int(stop_surface)
    lines.append(f'#   Stop surface index: {stop_surface + 1}')
    if extra_notes:
        for note in extra_notes:
            lines.append(f'#   {note}')
    lines.append('#')
    lines.append('# Paste into the Zemax Lens Data Editor (Sequential mode)')
    lines.append('# Columns: SURF | TYPE | RADIUS [mm] | THICKNESS [mm] '
                 '| MATERIAL | SEMI-DIA [mm] | CONIC | COMMENT')
    lines.append('#')
    # Header row for the table
    lines.append(
        '# {0:4s} {1:11s} {2:>16s} {3:>16s} {4:>10s} {5:>10s} {6:>8s}  {7}'
        .format('SURF', 'TYPE', 'RADIUS', 'THICKNESS',
                'MATERIAL', 'SEMI-DIA', 'CONIC', 'COMMENT'))

    # Object surface
    lines.append(
        '  {0:4s} {1:11s} {2:>16s} {3:>16s} {4:>10s} {5:>10s} {6:>8s}  {7}'
        .format('OBJ', 'STANDARD', 'Infinity', 'Infinity',
                '--', '0.000', '0.000', 'Object at infinity'))

    # Refracting surfaces
    _asph_labels: List[str] = []
    for i, surf in enumerate(surfaces):
        label = 'STO' if i == stop_surface else str(i + 1)
        stop_mark = ' * ' if i == stop_surface else '   '
        rad = _fmt_radius(surf.get('radius'))
        # Thickness after this surface: between-element spacing, or
        # BFL after the last surface.
        if i < len(thicknesses):
            t_mm = thicknesses[i] * 1e3
        else:
            t_mm = bfl_mm
        t_str = f'{t_mm:.6f}'
        glass = surf.get('glass_after', '')
        if not glass or glass.lower() in ('air', ''):
            glass = '--'
        conic = surf.get('conic', 0.0) or 0.0
        comment = surf.get('comment', '')
        # Per-surface semi-diameter wins over the global aperture/2.
        # This is what lets aperture overrides (commonly used to widen
        # individual lens housings for an off-axis fan-out simulation)
        # round-trip through the exported file.
        sd_surf = surf.get('semi_diameter')
        sd_mm = float(sd_surf) * 1e3 if sd_surf is not None else semi_dia_mm
        # Reflect the surface's ACTUAL type in the TYPE column rather than
        # hardcoding STANDARD, so an aspheric or freeform surface is not
        # mislabelled.  The paste table's columns cannot carry the aspheric
        # a4/a6/... coefficients themselves, so record such surfaces for a
        # footnote pointing at the lossless .zmx export.
        tp, is_asph = _txt_surface_type(surf)
        if is_asph:
            _asph_labels.append(label)
        lines.append(
            '{mark}{surf:4s} {tp:11s} {rad:>16s} {th:>16s} '
            '{gl:>10s} {sd:>10.4f} {con:>8.4f}  {cm}'
            .format(mark=stop_mark, surf=label, tp=tp,
                    rad=rad, th=t_str, gl=glass, sd=sd_mm,
                    con=float(conic), cm=comment or f'surface {i+1}'))

    # Image plane
    lines.append(
        '   {0:4s} {1:11s} {2:>16s} {3:>16s} {4:>10s} {5:>10.4f} {6:>8.4f}  {7}'
        .format('IMA', 'STANDARD', 'Infinity', '0.000000',
                '--', 0.0, 0.0, 'Image plane'))

    lines.append('#')
    lines.append('# Legend: "*" marks the aperture stop.')
    if _asph_labels:
        lines.append(
            '# NOTE: surface(s) {0} are non-spherical (EVENASPH/freeform); '
            'this paste table shows only the base radius + conic and does '
            'NOT carry their aspheric coefficients (a4, a6, ...).  Use '
            'export_zemax_zmx for a lossless, importable round-trip.'
            .format(', '.join(_asph_labels)))
    lines.append('# To verify OPD in Zemax: Analysis > Wavefront > '
                 'Wavefront Map, or Analysis > Aberrations > Optical '
                 'Path Difference (OPD fan).')
    lines.append('# Remember to set Aperture Type -> "Float By Stop '
                 'Size" and the primary wavelength to match the value '
                 'listed above.')

    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


def _zmx_record_text(value, *, field, path, max_len=255):
    """One-line, quote-free text safe to place after a ``.zmx`` keyword.

    I8 (AUDIT_ADVERSARIAL_EXHAUSTIVE 2026-09-11): ``NAME`` and ``COMM`` were
    written verbatim, so a newline inside a prescription name or comment
    INJECTED arbitrary records into the exported file (measured: a name
    carrying an embedded newline followed by ``SURF 99`` / ``CURV 0.5``
    produced extra ``SURF`` rows in the output, and the file reloaded as a
    different system).  Collapse every newline / control character to a space and
    replace the double quote that the ``CURV`` / ``DIAM`` rows use as a
    field delimiter.
    """
    txt = '' if value is None else str(value)
    cleaned = re.sub(r'[\x00-\x1f\x7f]+', ' ', txt).replace('"', "'")
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip()
    if cleaned != txt.strip():
        warnings.warn(
            f"export_zemax_zmx({os.path.basename(path)!r}): the {field} "
            f"text {txt!r} carries newlines, control characters or quotes "
            f"that would inject records into the .zmx; writing {cleaned!r} "
            f"instead.",
            UserWarning, stacklevel=3)
    return cleaned


def _warn_dropped_qtype(surf_dict, surf_label):
    """Warn LOUDLY when a Forbes Q-type freeform surface
    (``freeform_type`` = ``'q_bfs'`` / ``'q_con'`` with its
    ``q_bfs_coeffs`` / ``q_con_coeffs`` + ``r_max`` keys) is exported by
    a ``.zmx`` writer that has no QBFS/QCON emission path.

    Silently dropping those keys degrades the exported surface to its
    base conic with no diagnostic, so a Zemax cross-check would compare
    against the WRONG surface.
    """
    ftype = surf_dict.get('freeform_type')
    if ftype is None:
        return
    coeff_key = f'{ftype}_coeffs'
    warnings.warn(
        f"Exported surface {surf_label} carries Forbes Q-type freeform "
        f"keys (freeform_type='{ftype}', {coeff_key}="
        f"{surf_dict.get(coeff_key)}, r_max={surf_dict.get('r_max')}) "
        f"that this .zmx writer cannot emit -- the surface is written "
        f"as its BASE CONIC ONLY. The exported file does NOT represent "
        f"the freeform sag; re-enter the Q-type coefficients in Zemax "
        f"manually before comparing results.",
        UserWarning,
        stacklevel=2,
    )


def _warn_dropped_anamorphic(surfaces, fn_name: str, path: str,
                             labels=None) -> None:
    """Warn once per surface whose one-axis (anamorphic) keys cannot be written.

    I4 (AUDIT_ADVERSARIAL_EXHAUSTIVE 2026-09-11): a cylindrical / biconic
    surface carries ``radius_y`` / ``conic_y`` / ``aspheric_coeffs_y`` that the
    CODE V and Zemax writers in this package have no emission path for, so the
    surface would export as a rotationally-symmetric sphere with no diagnostic
    -- a one-axis focusing element silently becoming a two-axis one.  The
    Quadoa writer handles it, which makes the gap an inconsistency rather than
    a format limitation.  Match the loudness of ``_warn_dropped_qtype``.
    """
    for idx, s in enumerate(surfaces or ()):
        if not isinstance(s, dict):
            continue
        label = labels[idx] if labels is not None else idx
        ry = s.get('radius_y')
        ky = s.get('conic_y')
        ay = s.get('aspheric_coeffs_y')
        R = s.get('radius')
        # ``radius_y`` equal to ``radius`` (or both inf) is rotationally
        # symmetric and loses nothing; only a genuine difference matters.
        ry_differs = (ry is not None
                      and not (R is not None and (
                          ry == R or (np.isinf(ry) and np.isinf(R)))))
        if not (ry_differs or (ky is not None and ky != s.get('conic', 0.0))
                or ay):
            continue
        warnings.warn(
            f"{fn_name}({os.path.basename(path)!r}): surface {label} is "
            f"ANAMORPHIC (radius_y={ry!r}, conic_y={ky!r}, "
            f"aspheric_coeffs_y={ay!r}) but this writer emits only the "
            f"rotationally-symmetric x-profile -- the exported surface is a "
            f"SPHERE/CONIC of revolution about radius={R!r} and does NOT "
            f"represent the design.  Export to Quadoa ``.qos`` (which carries "
            f"the y-profile) or re-enter the toroid/biconic by hand.",
            UserWarning, stacklevel=3)


def _export_zemax_zmx_full(prescription, path, wavelength=1.31e-6,
                            stop_surface=None, aperture_diameter=None,
                            back_focal_length=None, name=None,
                            glass_catalogs=('SCHOTT', 'MISC')):
    """3.7.0: cb/mirror-aware .zmx writer.

    Walks ``prescription['elements']`` (full chronological list with
    mirrors) and ``prescription['coord_breaks']``, emitting
    ``TYPE COORDBRK`` surfaces with ``PARM 1..6`` filled in,
    ``GLAS MIRROR`` rows for reflective surfaces, and standard
    refractive surfaces with the appropriate ``GLAS`` and curvature.

    The previous 3.6.1-hotfix-6 mirror-parity sign flip was
    removed.  The canonical thickness convention (since GUI v3.7.4)
    is **Zemax-signed**: thicknesses stored in ``all_thicknesses``
    and ``coord_breaks[i]['thickness_m']`` already carry Zemax sign
    (negative after a mirror).  Applying a parity flip on export
    therefore double-negated thicknesses on mirror legs (mirror DISZ
    came back positive instead of negative; coord-break DISZ after a
    mirror was inverted twice).

    Used by :func:`export_zemax_zmx` when the prescription dict
    carries the element / coord-break keys; the lens-only path
    remains the fallback.
    """
    # Resolve the aperture-stop index from the prescription when not
    # given, rather than defaulting to 0 (the first refractive surface).
    # The public ``export_zemax_zmx`` already passes a resolved value
    # (F-29); doing it here too keeps the internal writer self-consistent
    # for a direct call.
    # ``stop_surface`` is the index AMONG REFRACTIVE surfaces, and
    # ``prescription['surfaces']`` is exactly the refractive subset (no
    # mirrors), so the is_stop / stop_index search over it yields the right
    # refractive index even for folded (mirror-bearing) designs.
    if stop_surface is None:
        stop_surface = prescription.get('stop_index')
        if stop_surface is None:
            stop_surface = next(
                (i for i, s in enumerate(prescription.get('surfaces', []))
                 if s.get('is_stop')), 0)
    stop_surface = int(stop_surface)
    full = prescription['elements']
    cbs = prescription.get('coord_breaks') or []
    all_thicknesses = (prescription.get('all_thicknesses')
                        or prescription.get('thicknesses') or [])
    if aperture_diameter is None:
        aperture_diameter = prescription.get('aperture_diameter', 25.4e-3)
    name = name or prescription.get('name',
        os.path.splitext(os.path.basename(path))[0])
    epd_mm = aperture_diameter * 1e3
    wvl_um = wavelength * 1e6
    semi_dia_mm = 0.5 * aperture_diameter * 1e3

    # Index cb's by surf_num (after which Zemax surface they sit).
    cb_at_surfnum = {}
    for cb in cbs:
        try:
            sn = int(cb.get('surf_num', -1))
        except (TypeError, ValueError):
            continue
        cb_at_surfnum.setdefault(sn, []).append(cb)

    lines = []
    lines.append('VERS 210000 0 123 0 0')
    lines.append('MODE SEQ')
    lines.append(f'NAME {_zmx_record_text(name, field="NAME", path=path)}')
    lines.append('UNIT MM X W X CM MR CPMM')
    lines.append(f'ENPD {epd_mm:.8f}')
    lines.append('ENVD 2.0e+01 1 0')
    lines.append('GFAC 0 0')
    lines.append('GCAT ' + ' '.join(glass_catalogs))
    lines.append('RAIM 0 0 1 1 0 0 0 0 0')
    lines.append('PUSH 0 0 0 0 0 0')
    lines.append('SDMA 0 1 0')
    lines.append('FTYP 0 0 1 1 0 0 0')
    lines.append('ROPD 2')
    lines.append('PICB 1')
    lines.append('XFLN 0')
    lines.append('YFLN 0')
    lines.append('FWGN 1')
    lines.append('VDXN 0')
    lines.append('VDYN 0')
    lines.append('VCXN 0')
    lines.append('VCYN 0')
    lines.append('VANN 0')
    lines.append(f'WAVM 1 {wvl_um:.6f} 1.0')
    lines.append('PWAV 1')

    def _zemax_curv(R):
        return 0.0 if (R is None or np.isinf(R)) else 1.0 / (R * 1e3)

    # SURF 0: object at infinity
    lines.append('SURF 0')
    lines.append('  TYPE STANDARD')
    lines.append('  CURV 0 0 0 0 0 ""')
    lines.append('  DISZ INFINITY')
    lines.append(f'  DIAM {semi_dia_mm:.6f} 0 0 0 1 ""')

    # Walk the elements, interleaving cb's where they belong.
    # The GUI's to_prescription tags each cb with the surf_num it
    # sits at (i.e. the running counter increments AT the cb).
    surf_counter = 0   # we just emitted SURF 0 (object)
    # mirror_count is retained for diagnostics only -- it must NOT drive a
    # thickness sign-flip, because the canonical thicknesses are already
    # Zemax-signed.
    mirror_count = 0

    # Build a flat list of (item_kind, payload, thickness_after_m)
    # in the order the importer's output puts them, then emit SURFs.
    flat = []
    cb_iter = list(cbs)
    cb_idx = 0
    for ei, e in enumerate(full):
        e_surf_num = int(e.get('surf_num', surf_counter + 1))
        # Drain any cb's that target a surf <= e_surf_num.
        while cb_idx < len(cb_iter):
            sn = int(cb_iter[cb_idx].get('surf_num', 0))
            if sn < e_surf_num:
                flat.append(('cb', cb_iter[cb_idx], None))
                cb_idx += 1
            else:
                break
        flat.append(('elem', e, None))
    while cb_idx < len(cb_iter):
        flat.append(('cb', cb_iter[cb_idx], None))
        cb_idx += 1

    # Emit surfaces.  The thickness AFTER an element/cb comes from
    # all_thicknesses indexed by element index; cb's get thickness 0
    # (they don't advance, just transform the frame).
    elem_idx_in_full = 0
    # ZX-4 (AUDIT_IO_ZEMAX): honour ``back_focal_length`` (was a dead
    # parameter -- the last element's gap fell off ``all_thicknesses`` and
    # defaulted to 0.0, giving image distance 0 for every mirror/CB-bearing
    # export).  Apply it exactly once, to the FIRST element whose trailing
    # gap runs past the thickness list (the last optical surface -> image).
    _bfl_applied = False
    # Track the refracting-surface index separately so the STOP
    # marker lands on the requested refracting surface even when
    # coord-breaks and mirrors appear earlier in ``flat``.  The
    # ``stop_surface`` parameter is documented as "zero-based index
    # of the aperture stop **among refracting surfaces**", so comparing
    # the global ``surf_counter`` (which includes coord-breaks and
    # mirrors) would put STOP on the wrong row in a folded design.
    refr_counter = -1
    for kind, payload, _ in flat:
        surf_counter += 1
        if kind == 'cb':
            cb = payload
            # COORDBRK entry.  PARM 1=decX_mm, 2=decY_mm,
            # 3=tiltX_deg, 4=tiltY_deg, 5=tiltZ_deg, 6=order.
            dx_mm = float(cb.get('decenter_x_m', 0.0)) * 1e3
            dy_mm = float(cb.get('decenter_y_m', 0.0)) * 1e3
            tx = float(cb.get('tilt_x_deg', 0.0))
            ty = float(cb.get('tilt_y_deg', 0.0))
            tz = float(cb.get('tilt_z_deg', 0.0))
            order = int(cb.get('order', 0) or 0)
            disz_mm = float(cb.get('thickness_m', 0.0)) * 1e3
            # No mirror-parity flip -- ``thickness_m`` is
            # already Zemax-signed (loader copies raw DISZ * unit_scale
            # without sign manipulation).
            lines.append(f'SURF {surf_counter}')
            lines.append('  TYPE COORDBRK')
            lines.append('  CURV 0.0 0 0.0 0.0 0')
            lines.append(f'  PARM 1 {dx_mm:.10g}')
            lines.append(f'  PARM 2 {dy_mm:.10g}')
            lines.append(f'  PARM 3 {tx:.10g}')
            lines.append(f'  PARM 4 {ty:.10g}')
            lines.append(f'  PARM 5 {tz:.10g}')
            lines.append(f'  PARM 6 {order}')
            lines.append(f'  DISZ {disz_mm:.8f}')
            lines.append('  DIAM 0 0 0 0 1 ""')
            continue

        # Element: refractive or mirror.  Thickness AFTER this elem
        # comes from all_thicknesses[elem_idx_in_full].
        e = payload
        if elem_idx_in_full < len(all_thicknesses):
            t_after_m = all_thicknesses[elem_idx_in_full]
        elif not _bfl_applied and back_focal_length:
            t_after_m = float(back_focal_length)   # ZX-4: trailing gap = BFL
            _bfl_applied = True
        else:
            t_after_m = 0.0
        elem_idx_in_full += 1
        # No mirror-parity flip.  Negating every thickness after a mirror
        # (to convert "physical-positive" back to Zemax-signed) is wrong
        # here: the loader stores raw Zemax-signed DISZ with no conversion
        # and the GUI keeps Zemax-signed canonical, so such a flip destroys
        # mirror DISZ on round-trip.
        disz_mm = t_after_m * 1e3

        e_type = e.get('element_type', 'surface')
        R_m = e.get('radius', float('inf'))
        conic = float(e.get('conic', 0.0) or 0.0)
        sd_m = e.get('semi_diameter')
        sd_mm_e = (float(sd_m) * 1e3
                    if (sd_m is not None and np.isfinite(sd_m))
                    else semi_dia_mm)
        comment = _zmx_record_text(e.get('comment'), field='COMM',
                                   path=path)
        curv_val = _zemax_curv(R_m)
        lines.append(f'SURF {surf_counter}')
        if comment:
            lines.append(f'  COMM {comment}')
        # Forbes Q-type freeform keys have no emission path in this writer --
        # warn LOUDLY instead of silently degrading the surface to its base
        # conic, so the cross-verification workflow (LumenAiry vs OpticStudio)
        # is never run against the wrong surface unawares.
        _warn_dropped_qtype(e, surf_counter)
        # I4: same loudness for an anamorphic (cylindrical / biconic)
        # surface -- this writer emits CURV from ``radius`` only, so a
        # one-axis element would export as a sphere of revolution.
        _warn_dropped_anamorphic([e], 'export_zemax_zmx', path,
                                 labels=[surf_counter])
        if e_type == 'mirror':
            lines.append('  TYPE STANDARD')
            lines.append(f'  CURV {curv_val:.10f} 0 0 0 0 ""')
            if conic != 0.0:
                lines.append(f'  CONI {conic:.6f}')
            lines.append('  GLAS MIRROR 0 0 1.5 50.0 0 0 0 0 0 0')
            lines.append(f'  DISZ {disz_mm:.8f}')
            # Emit even-aspheric coefficients on mirrors too: without the
            # EVENASPH switch + PARM emission here, an aspherized mirror
            # (e.g. an aspherized OAP) degrades to its base conic on
            # export and load->export->load is not identity.  Same PARM
            # mapping as refractives: parm_idx = power // 2 (the
            # power = 2*parm_num convention), coefficient converted
            # 1/m^(power-1) -> 1/mm^(power-1).
            asph_m = e.get('aspheric_coeffs') or {}
            if asph_m:
                for j in range(len(lines) - 1, -1, -1):
                    if lines[j] == '  TYPE STANDARD':
                        lines[j] = '  TYPE EVENASPH'
                        break
                for power in sorted(asph_m.keys()):
                    if power <= 0 or power % 2 != 0:
                        continue
                    parm_idx = power // 2
                    coeff_mm = asph_m[power] * (1e3 ** (1 - power))
                    lines.append(f'  PARM {parm_idx} {coeff_mm:.10e}')
            lines.append(f'  DIAM {sd_mm_e:.6f} 0 0 0 1 ""')
            mirror_count += 1
        else:
            refr_counter += 1
            lines.append('  TYPE STANDARD')
            if refr_counter == stop_surface:
                lines.append('  STOP')
            lines.append(f'  CURV {curv_val:.10f} 0 0 0 0 ""')
            lines.append(f'  DISZ {disz_mm:.8f}')
            if conic != 0.0:
                lines.append(f'  CONI {conic:.6f}')
            glass_after = e.get('glass_after', 'air')
            if glass_after and glass_after.lower() not in ('air', ''):
                lines.append(
                    f'  GLAS {glass_after} 0 0 1.5 50.0 0 0 0 0 0 0')
            asph = e.get('aspheric_coeffs') or {}
            if asph:
                # Replace TYPE STANDARD line above with EVENASPH.
                for j in range(len(lines) - 1, -1, -1):
                    if lines[j] == '  TYPE STANDARD':
                        lines[j] = '  TYPE EVENASPH'
                        break
                for power in sorted(asph.keys()):
                    if power <= 0 or power % 2 != 0:
                        continue
                    # Zemax PARM index: a_4 -> PARM 2, a_6 -> PARM 3,
                    # ... (PARM n = coefficient on r^(2n); inverse of
                    # the v5.16.1 loader mapping power = 2*parm_num).
                    parm_idx = power // 2
                    coeff_mm = asph[power] * (1e3 ** (1 - power))
                    lines.append(f'  PARM {parm_idx} {coeff_mm:.10e}')
            lines.append(f'  DIAM {sd_mm_e:.6f} 0 0 0 1 ""')

    # Image surface
    surf_counter += 1
    lines.append(f'SURF {surf_counter}')
    lines.append('  TYPE STANDARD')
    lines.append('  CURV 0 0 0 0 0 ""')
    lines.append('  DISZ 0.0')
    lines.append(f'  DIAM {semi_dia_mm:.6f} 0 0 0 1 ""')

    lines.append('BLNK ')

    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


def export_zemax_zmx(prescription: Dict[str, Any], path: str, *,
                     wavelength: float,
                     stop_surface: Optional[int] = None,
                     aperture_diameter: Optional[float] = None,
                     back_focal_length: Optional[float] = None,
                     name: Optional[str] = None,
                     glass_catalogs: Optional[Sequence[str]] = None) -> None:
    """Write a minimal Zemax OpticStudio ``.zmx`` sequential file for a
    prescription.

    The produced file contains surface data, one wavelength, and an
    on-axis field.  Other Zemax settings use defaults; you may need to
    tweak glass catalogs or aperture conventions after opening the file.

    3.7.0: when the prescription carries the full ``elements`` list
    (with mirrors) and ``coord_breaks`` list, the writer emits
    matching ``GLAS MIRROR`` and ``TYPE COORDBRK`` entries with the
    correct PARM 1-6 fields so a round-trip ``load_zemax_zmx``
    -> GUI edit -> ``export_zemax_zmx`` preserves fold geometry.  The
    pre-3.7 lens-only path (``surfaces`` + ``thicknesses``) remains
    the fallback when these keys are absent.

    Parameters
    ----------
    prescription : dict
        As for :func:`export_zemax_lens_data`.
    path : str
        Output ``.zmx`` file path.
    wavelength : float
        Wavelength [m] recorded as the primary.
    stop_surface : int
        Zero-based index of the aperture stop among refracting surfaces.
    aperture_diameter : float, optional
        Entrance pupil diameter in meters; falls back to
        ``prescription['aperture_diameter']``.
    back_focal_length : float, optional
        BFL [m] between the last refracting surface and the image plane.
        Defaults to zero (user must adjust).
    name : str, optional
        Lens name recorded in the file header.
    glass_catalogs : sequence of str, optional
        Catalog names emitted on the ``GCAT`` header row (v5.21.5;
        was hardcoded ``SCHOTT MISC``).  Defaults to
        ``('SCHOTT', 'MISC')``.

    Notes
    -----
    Zemax's ``.zmx`` format has evolved over versions; this writer
    targets a format accepted by recent OpticStudio releases for
    sequential systems.  If your version refuses the file, start a new
    session in Zemax and manually enter the rows from
    :func:`export_zemax_lens_data` instead.
    """
    # Default stop_surface to the prescription's own stop (stop_index, else
    # per-surface is_stop), not surface 0, so a load->export->load round trip
    # preserves the aperture stop -- both the full (mirror/coord-break) writer
    # and the simple lens-only writer.
    if stop_surface is None:
        stop_surface = prescription.get('stop_index')
        if stop_surface is None:
            stop_surface = next(
                (i for i, s in enumerate(prescription.get('surfaces', []))
                 if s.get('is_stop')), 0)
    stop_surface = int(stop_surface)
    if glass_catalogs is None:
        glass_catalogs = ('SCHOTT', 'MISC')
    # 3.7.0: prefer the full chronological list when present (it
    # carries mirrors and is aligned with all_thicknesses + the
    # coord_breaks list).  Fall back to the lens-only path otherwise.
    full_elements = prescription.get('elements')
    coord_breaks = prescription.get('coord_breaks') or []
    if full_elements is not None and (coord_breaks
                                       or any(e.get('element_type') == 'mirror'
                                              for e in full_elements)):
        return _export_zemax_zmx_full(
            prescription, path, wavelength=wavelength,
            stop_surface=stop_surface,
            aperture_diameter=aperture_diameter,
            back_focal_length=back_focal_length, name=name,
            glass_catalogs=glass_catalogs)

    surfaces = prescription['surfaces']
    thicknesses = prescription['thicknesses']
    if aperture_diameter is None:
        aperture_diameter = prescription.get('aperture_diameter', 25.4e-3)
    bfl = back_focal_length or 0.0

    name = name or prescription.get('name',
        os.path.splitext(os.path.basename(path))[0])
    # Zemax EPD is in mm
    epd_mm = aperture_diameter * 1e3
    wvl_um = wavelength * 1e6

    lines = []
    lines.append('VERS 210000 0 123 0 0')
    lines.append('MODE SEQ')
    lines.append(f'NAME {_zmx_record_text(name, field="NAME", path=path)}')
    lines.append('UNIT MM X W X CM MR CPMM')
    lines.append(f'ENPD {epd_mm:.8f}')
    lines.append('ENVD 2.0e+01 1 0')
    lines.append('GFAC 0 0')
    lines.append('GCAT ' + ' '.join(glass_catalogs))
    lines.append('RAIM 0 0 1 1 0 0 0 0 0')
    lines.append('PUSH 0 0 0 0 0 0')
    lines.append('SDMA 0 1 0')
    lines.append('FTYP 0 0 1 1 0 0 0')
    lines.append('ROPD 2')
    lines.append('PICB 1')
    lines.append('XFLN 0')
    lines.append('YFLN 0')
    lines.append('FWGN 1')
    lines.append('VDXN 0')
    lines.append('VDYN 0')
    lines.append('VCXN 0')
    lines.append('VCYN 0')
    lines.append('VANN 0')
    lines.append(f'WAVM 1 {wvl_um:.6f} 1.0')
    lines.append('PWAV 1')

    def _zemax_curv(R):
        return 0.0 if (R is None or np.isinf(R)) else 1.0 / (R * 1e3)

    def _zemax_disz(t_m):
        return t_m * 1e3

    semi_dia_mm = 0.5 * aperture_diameter * 1e3

    # SURF 0: object at infinity
    lines.append('SURF 0')
    lines.append('  TYPE STANDARD')
    lines.append('  CURV 0 0 0 0 0 ""')
    lines.append('  DISZ INFINITY')
    lines.append(f'  DIAM {semi_dia_mm:.6f} 0 0 0 1 ""')

    # Refracting surfaces
    for i, surf in enumerate(surfaces):
        idx = i + 1
        R = surf.get('radius')
        conic = surf.get('conic', 0.0) or 0.0
        glass = surf.get('glass_after', '')
        if glass and glass.lower() not in ('air', ''):
            glass_line = f'  GLAS {glass} 0 0 1.5 50.0 0 0 0 0 0 0'
        else:
            glass_line = None

        t_m = thicknesses[i] if i < len(thicknesses) else bfl
        disz_val = _zemax_disz(t_m)
        curv_val = _zemax_curv(R)

        # Per-surface semi-diameter wins over the global aperture/2.
        sd_surf = surf.get('semi_diameter')
        sd_mm = float(sd_surf) * 1e3 if sd_surf is not None else semi_dia_mm

        # Warn loudly instead of silently dropping Forbes Q-type freeform
        # coefficients.
        _warn_dropped_qtype(surf, idx)
        # I4: ditto for radius_y / conic_y / aspheric_coeffs_y.
        _warn_dropped_anamorphic([surf], 'export_zemax_zmx', path,
                                 labels=[idx])

        lines.append(f'SURF {idx}')
        lines.append('  TYPE STANDARD')
        if i == stop_surface:
            lines.append('  STOP')
        lines.append(f'  CURV {curv_val:.10f} 0 0 0 0 ""')
        lines.append(f'  DISZ {disz_val:.8f}')
        if conic != 0.0:
            lines.append(f'  CONI {conic:.6f}')
        if glass_line is not None:
            lines.append(glass_line)
        # Even-aspheric polynomial coefficients (a_4 h^4 + a_6 h^6 + ...).
        # Zemax's even-aspheric uses TYPE EVENASPH and PARM 1..N.  When
        # the prescription has aspheric_coeffs, switch the surface type
        # so the coefficients survive a Zemax round-trip.
        asph = surf.get('aspheric_coeffs') or {}
        if asph:
            # Replace the TYPE STANDARD line above (just emitted).
            for j in range(len(lines) - 1, -1, -1):
                if lines[j] == '  TYPE STANDARD':
                    lines[j] = '  TYPE EVENASPH'
                    break
            for power in sorted(asph.keys()):
                if power <= 0 or power % 2 != 0:
                    continue
                # Zemax PARM index: a_4 -> PARM 2, a_6 -> PARM 3, ...
                # (PARM n = coefficient on r^(2n); inverse of the
                # v5.16.1 loader mapping power = 2*parm_num).
                parm_idx = power // 2
                # Coefficient unit: input is 1/m^(power-1) for our convention,
                # Zemax expects 1/mm^(power-1).  Convert.
                coeff_mm = asph[power] * (1e3 ** (1 - power))
                lines.append(f'  PARM {parm_idx} {coeff_mm:.10e}')
        lines.append(f'  DIAM {sd_mm:.6f} 0 0 0 1 ""')

    # Image surface at BFL after last refracting surface
    last_idx = len(surfaces) + 1
    lines.append(f'SURF {last_idx}')
    lines.append('  TYPE STANDARD')
    lines.append('  CURV 0 0 0 0 0 ""')
    lines.append('  DISZ 0.0')
    lines.append(f'  DIAM {semi_dia_mm:.6f} 0 0 0 1 ""')

    lines.append('BLNK ')

    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


# A-13ish (AUDIT_ADVERSARIAL_CODEBASE 2026-07-25): declare the public
# surface explicitly, matching the convention every ``analysis/`` module
# already follows.  Every name here is re-exported through
#  ``lumenairy.io.prescriptions`` (v5.1.0 split) and the top-level facade.
__all__ = [
    'load_zemax_zmx',
    'load_zemax_prescription_data_txt',
    'export_zemax_lens_data',
    'export_zemax_zmx',
]
