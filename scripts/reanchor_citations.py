"""Re-anchor every CHANGELOG ``path.py:N`` citation that a refactor moved.

A citation is re-anchored by CONTENT, not by arithmetic: the line the number
named at the BASE commit (``--base``, default ``96cb2096``) is located in the
tree as it is now, with a +-2-line context check to break ties.  A citation
whose line left its file entirely is re-pointed at the module it moved to, path
and all.

WHY NOT ARITHMETIC, AND WHY NOT V18 ALONE.  A file that loses one line shifts
every citation below it by one.  ``scripts/check_source_line_citations.py``
(V18) refuses a citation that lands on a TRIVIAL line -- blank, a lone brace, a
docstring delimiter -- so it catches the shifts that happen to land badly and
PASSES the ones that land on some other real line.  Those are the dangerous
ones: they read as authoritative and they pass.  Matching the CONTENT is what
finds them.

MEASURED 2026-09-19 (VERIFY-WAVE5-HYGIENE2 V-D2), which is why this tool moved
out of ``validation/probe_wp_b11c/`` and into ``scripts/``: on
``refactor/wave5-hygiene-2`` V18 read ``ok=107 drift=0 total=107``, rc=0 on
both builds, while FIFTEEN citations in the 5.47.0 block pointed at the wrong
line and one re-anchored range (``mft.py:645-654``) had been shifted ``+34`` by
hand where its content had moved ``+38``.  The tool could not see any of them:
its ``OWNED`` map named four lens / rcwa files and its base commit was frozen at
``96cb2096``, so run on that branch it printed ``0 re-anchored`` -- a green that
meant nothing.  Both of those are now inputs: the base commit is ``--base``,
and a citation no longer has to be on a hand-kept list to be checked -- any
tail that resolves to exactly one module under ``lumenairy/`` is resolved
automatically (``OWNED`` is kept for the cross-file MOVES, which nothing can
infer).  MEASURED on the 5.47.0 block: the hand-kept map saw 19 citations, the
resolver sees all 107.

WHAT A CITATION IS, here.  Three spellings are re-anchored:

* ``path.py:N`` -- the ordinary single-line citation;
* ``path.py:N-M`` -- a RANGE.  Both endpoints are anchored independently by
  content, so a range that straddles an insertion is widened rather than
  slid.  (``mft.py:645-654 -> 649-658`` above is the case that made this
  necessary: an arithmetic shift moved both endpoints by the same amount and
  left the sentence's own reading outside the range.)
* a bare sibling ``:N`` or ``:N-M`` after an owned citation
  (``(`carrier.py:1700`, `:1736`)``) -- attributed to the file of the LAST
  ``path.py:N`` citation before it in the same PARAGRAPH, on its own line or
  on an earlier line of the paragraph (a paragraph ends at a blank line, a
  ``#`` heading or a new list item); a bare range has both endpoints anchored
  like any other range.  The bare form is the repo's own house style for a
  second site in the same module, and it is invisible to every regex that
  requires a ``.py``.

OWNERLESS BARE SIBLINGS ARE REPORTED, NOT PASSED.  Until the defect follow-up
of 2026-12 a bare sibling was attributed only to a file named on the SAME
line, so when a citation list wrapped (``Files: `system.py:57`, `:867-902`,``
then ``` `:160-173`, `:452-459`.```) everything after the wrap was attributed
to nothing and silently not checked; four such ranges had pointed at the
wrong code for two releases.  The owner is now carried through the
paragraph, and a bare sibling with NO ``path.py:N`` before it in its
paragraph is a "NEEDS A HUMAN" note: it cannot be checked, so it must not
read as checked.  A bare sibling that follows a citation of a file outside
``lumenairy/`` (a test, a script) is outside this tool's remit, like that
citation itself, and is skipped as before.

WHAT A CLEAN RUN PROVES.  That every owned citation still names the line
whose CONTENT it named at the base commit -- nothing has MOVED.  It proves
the citation is RIGHT only where a human read it against the code at the
base: the blocks in ``READ_BLOCKS`` and the entries of ``CORRECTED_AT_BASE``
and ``REWRITTEN``.  Elsewhere a re-anchoring is labelled "followed by
content, UNREAD".

IDEMPOTENT, and it has to be.  The tool sources its "before" numbers from
``git show <BASE>:CHANGELOG.md``, never from the working copy, so running it a
second time recomputes the same mapping and finds nothing left to replace.  A
version that read the working copy's numbers would treat the numbers it had
just written as base numbers and shift everything a second time -- which is
exactly the failure this docstring exists to stop someone repeating.

    python scripts/reanchor_citations.py [--check] [--base REV] [--block NAME]

``--check`` reports what it would do and writes nothing (exit 1 if anything is
stale or needs a human, 0 if the citations are already right).  ``--block``
restricts the CITING region to one ``## [version]`` CHANGELOG block, which is
how ``tests/unit/test_v5_3_2_walker_source_line_citation.py`` gates a single
release's block without being held hostage to the rest of the file.
"""
import argparse
import hashlib
import os
import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

#: The default base commit.  ``B11C_BASE`` is honoured for the WP-B11c
#: invocation this tool was written for; ``--base`` overrides both.
DEFAULT_BASE = os.environ.get('B11C_BASE', '96cb2096')

#: token tail -> (the file it names, where its content may have moved to).
#:
#: A citation is matched by the LONGEST tail that ends the token, so
#: ``lumenairy/propagators/carrier.py:12`` and a bare ``carrier.py:12`` both
#: resolve to the same file.  The second element lists modules a split may
#: have moved the content INTO; a citation whose line is absent from its own
#: file is re-pointed at the first of those that holds it, path and all.
OWNED = {
    '_lens_real.py': ('lumenairy/elements/_lens_real.py', []),
    'lenses.py': ('lumenairy/elements/lenses.py',
                  ['lumenairy/elements/_lens_kernels.py']),
    'lenses_maslov.py': ('lumenairy/elements/lenses_maslov.py', []),
    'rcwa/_core.py': ('lumenairy/elements/rcwa/_core.py',
                      ['lumenairy/elements/rcwa/_blas.py']),
    # Added 2026-09-19 (V-D2): the three propagator modules Wave 5 hygiene 2
    # moved lines in.  ``_bluestein.py`` has no citations in the 5.47.0 block
    # today; it is listed because H2-1 edits it and the next block will.
    'mft.py': ('lumenairy/propagators/mft.py', []),
    'carrier.py': ('lumenairy/propagators/carrier.py', []),
    '_bluestein.py': ('lumenairy/propagators/_bluestein.py', []),
}

#: Citations whose line did not MOVE but whose CONTENT this repository
#: deliberately changed, keyed by the coordinate at the base commit.
#:
#: WHY THIS EXISTS.  Every other path through this tool assumes a cited line
#: only ever moves -- it anchors by content and re-points the number.  A
#: release that CHANGES a cited line in place (a default flip is the obvious
#: case) leaves the tool with nothing to anchor, and it says "NEEDS A HUMAN".
#: That is the right report, and this map is the human's answer written down
#: instead of the check being loosened: it names the exact base coordinate,
#: the exact new coordinate, and the release that did it.
#:
#: It CANNOT hide a silent drift, and since WP-C2 round 2 (VERIFY-WP-C2
#: defect D7) it cannot hide a silent REVERT either.  Each entry pins four
#: things: the new coordinate, the human-readable reason, a SHA-256 of the
#: exact line content the release was supposed to produce, and the release
#: the entry was recorded for.  The override fires only when all of these
#: hold, and any refusal is recorded in ``EDITED_IN_PLACE_REFUSALS`` with
#: both lines so the operator sees WHAT it found where it expected.
#:
#: WHAT THE ONE-SIDED GUARD LET THROUGH, measured by VERIFY-WP-C2 on both
#: builds.  Comparing only the text BEFORE the first ``=`` meant the map
#: accepted the default silently REVERTED (``sphere_normal: str =
#: 'generic',`` -- the very thing the entry says the release moved AWAY
#: from), accepted a nonsense value (``'not-a-route'``), and accepted a
#: STALE COPY left behind at the mapped line when the declaration moved
#: elsewhere.  All three re-anchored clean and reported a 5.49.0 reason for
#: a claim that had become false.  It correctly refused an unrelated line
#: and an out-of-range coordinate; those two arms are unchanged.
#:
#: WHY A DIGEST AND NOT THE LITERAL: the point is that the entry pins ONE
#: exact content, and a digest cannot be "nearly" satisfied by a line that
#: happens to start the same way.  The expected text is in the comment
#: beside each entry for the human; the digest is what the tool compares.
#:
#: WHY A VERSION: the release number lived only in the reason STRING, so
#: nothing stopped the map firing for every release afterwards.  An entry is
#: honoured while ``lumenairy.__version__`` has not gone PAST the release it
#: records -- so it works while 5.49.0 is unreleased and at 5.49.0 itself,
#: and refuses from the next version on, which is exactly when a human
#: should look (by then the right base commit is past that release and there
#: is no in-place edit left to answer).
#: WHAT THE CONTENT DIGEST STILL LETS THROUGH, measured by VERIFY-WP-C2
#: round 2 on twelve doctored cases.  Three abuses still fired:
#:
#:   1. the same content RE-INDENTED -- documented and deliberate;
#:      ``content_digest`` strips whitespace so a line moving inside a
#:      ``with`` block is not read as a content change;
#:   2. the exact expected content under a DIFFERENT enclosing ``def`` --
#:      the citation re-anchors to the right TEXT in the wrong function.
#:      CLOSED in round 3: each entry now records the enclosing definition
#:      as a fifth field and the override refuses a line whose nearest
#:      preceding module-level ``def`` / ``class`` is not it;
#:   3. the map's own digest re-recorded to match a REVERTED default.  An
#:      editor with commit access to this file can still bless a false
#:      claim, and no file-content guard can stop them: it is a
#:      code-review property, not a tool property.  It is stated here
#:      rather than defended against -- a reviewer of a diff that touches
#:      one of these digests is reviewing the CLAIM, not the hash.
EDITED_IN_PLACE = {
    # RETIRED at 5.50.0 (the fold): four WP-C2 (5.49.0) entries --
    # ``lumenairy/raytrace/trace.py`` 60 / 61 and
    # ``lumenairy/raytrace/world_trace.py`` 82 / 83 -- answered the in-place
    # default flips ``renormalize: str = 'surface',`` -> ``'exit',`` and
    # ``sphere_normal: str = 'generic',`` -> ``'analytic',`` inside
    # ``def trace(`` / ``def trace_world(`` for the 5.47.0 block's citations
    # read against base ``f4f18851``.  They expired by design once the
    # package went past 5.49.0; the 5.47.0 block's base then moved to
    # ``b80b354c`` (the 5.49.0 release commit), where the flipped defaults
    # ARE the base content and those citations anchor by content with no
    # override.  The record of the flips lives in the CHANGELOG ``[5.49.0]``
    # block and the WP-C2 audit documents; the D7 guard they exercised is
    # still tested, against a synthetic entry the tests inject.
    # RETIRED at 5.50.1: two 5.50.0 entries -- ``lumenairy/elements/rcwa/twod.py``
    # 2035 / 1977 (base ``b80b354c``) -- answered the re-indent of two comment
    # lines into ``def rcwa_jones_2d(`` by the symmetric-point gradient fix:
    # ``# on the two sources rather than assembled (_redheffer_star_rt).`` and
    # ``# no scope signal at all.``  They expired by design at 5.50.1.  The
    # 5.47.0 block now cites those lines where they are (``:2105`` / ``:2027``
    # at 5.50.1) and its base moved to the commit that re-points them, where
    # the citations anchor by content with no override.
    #
    # RETIRED in the 2026-12 defect follow-up: the stage-2 entry
    # ``lumenairy/elements/_lens_real.py`` 2628 (base ``768f04f8``) answered
    # the 2-D displaced remap's launch-point read changing in place, from
    # ``amp_in = (map_coordinates(_F.real, [cy, cx], order=1,`` to
    # ``amp_in = sample_field_spline_index(_fs_in, cy, cx, X0.shape)`` (line
    # 3078 at ``9d8c9b4d``).  The 5.47.0 block's base moved to ``9d8c9b4d``,
    # where the new read IS the base content, so the citation anchors by
    # content with no override.
}

#: Every override this run REFUSED, as dicts carrying both lines.  The CLI
#: prints them; the tests read them.  A refusal is not a crash -- the
#: citation simply falls through to "NEEDS A HUMAN", which is the report the
#: tool is supposed to make -- but a silent fall-through would hide WHY, and
#: "why" is the whole content of this defect.
EDITED_IN_PLACE_REFUSALS = []


#: Citations that were ALREADY WRONG at the base commit a block is checked
#: against: the sentence names one piece of code and the number named
#: another, so anchoring by the base content would keep the citation wrong
#: for ever.  Keyed by ``(path, number at the base)``; ``CORRECTED_BASE`` is
#: the base these keys belong to, and the map is consulted only for that
#: base (at any other base the numbers mean other lines).
#:
#: Each value is ``(number when recorded, content, owner, what the sentence
#: names)``.  ``content`` is the stripped text of the line the sentence
#: describes -- or a tuple of the stripped texts of that line and the lines
#: after it, where one line occurs more than once under the same owner --
#: and ``owner`` is the nearest module-level ``def`` / ``class`` at or above
#: it (``''`` for a module-level line above the first definition).  The tool
#: LOCATES that content under that owner in the current file (the recorded
#: number is for the human), so the corrected citation follows
#: the code as it moves, and a citation whose content is gone, duplicated or
#: under another definition is a "NEEDS A HUMAN" note.  Like
#: ``EDITED_IN_PLACE`` it cannot stop an editor from recording a wrong
#: answer; it makes the answer explicit, reviewable and checked from then on.
#:
#: Recorded in the 2026-12 defect follow-up, after the bare-sibling rule was
#: widened to whole paragraphs: of the 5.47.0 block's citations that rule
#: newly attributed, every one had been wrong since before the 5.50.1 base
#: (for example ``_band_in_halo`` cited as ``:3490`` = ``return E``), and the
#: same reading found the same-line citations below wrong too
#: (``differential.py:629`` for ``_adrt_step``, the K6 file list's
#: ``:867-902`` / ``:412-436``).  A second pass read EVERY remaining citation of
#: the block (173; 53 wrong -- 52 found then, 1 by the review -- including
#: all three copies of the repeated carrier sentences, now one copy each)
#: and reconciled the stricter tool's report against the old base
#: ``768f04f8`` item by item before the base moved.  Retire the map when the block's base moves to a published commit
#: that carries these corrections.
#:
#: The first field of an entry is where its content sits in the CURRENT
#: tree, so it is re-measured whenever the cited modules move (the content,
#: the enclosing definition and the label do not change).  Re-measured after
#: the carrier-chain fixes
#: moved lines of ``carrier.py`` (13 entries) and ``mft.py`` (2 entries), and
#: after the element-model changes moved lines of ``_lens_real.py`` (4),
#: ``raytrace/trace.py`` (1) and ``lens_config.py`` (1), and again after the
#: Maslov element's new keywords moved ``lens_config.py`` (1).
CORRECTED_BASE = '9d8c9b4d'
CORRECTED_AT_BASE = {
    ('lumenairy/elements/_lens_real.py', 2347):
        (2661, 'def _remap2d_affine_seed(XOf, YOf, dstep, u0, v0, Xt, Yt):',
         'def _remap2d_affine_seed', '_remap2d_affine_seed'),
    ('lumenairy/elements/_lens_real.py', 5572):
        (5547, 'def _check_displaced_support(*, surface_model, slant_correction, fresnel,',
         'def _check_displaced_support', '_check_displaced_support'),
    ('lumenairy/elements/_lens_real.py', 1558):
        (1567, 'def _routes_to_displaced_remap_2d(surface_model, displaced_mode,',
         'def _routes_to_displaced_remap_2d', '_routes_to_displaced_remap_2d'),
    ('lumenairy/propagators/hfpi.py', 1688):
        (1772, 'if diffracting_surfaces is None:',
         'def propagate_hfpi_through_prescription', 'the diffractor list, resolved above the estimator decision'),
    ('lumenairy/propagators/hfpi.py', 1713):
        (1800, 'and _zero_leg is None)',
         'def propagate_hfpi_through_prescription', "'auto''s third condition"),
    ('lumenairy/propagators/hfpi.py', 1718):
        (1802, "elif norm_used == 'physical' and _zero_leg is not None:",
         'def propagate_hfpi_through_prescription', "forced 'physical' with a zero-length leg still refuses"),
    ('lumenairy/propagators/system.py', 867):
        (957, "if prop_method == 'fresnel' and not has_tilt:",
         'def propagate_through_system', 'K6: the fresnel leg (start)'),
    ('lumenairy/propagators/system.py', 902):
        (999, 'dy_out=current_dx)',
         'def propagate_through_system', 'K6: the fresnel leg (end)'),
    ('lumenairy/propagators/system.py', 412):
        (415, 'def _warn_system_resample_crop(E, dx_new, dx_target, N_out, kernel_name):',
         'def _warn_system_resample_crop', 'K6: _warn_system_resample_crop (start)'),
    ('lumenairy/propagators/system.py', 436):
        (443, '"""',
         'def _warn_system_resample_crop', 'K6: _warn_system_resample_crop docstring (end)'),
    ('lumenairy/propagators/system.py', 160):
        (164, '"""SY-2 guard for the pitch-CHANGING chain branches.',
         'def _require_square_pitch', 'K6: _require_square_pitch docstring (start)'),
    ('lumenairy/propagators/system.py', 173):
        (177, '"""',
         'def _require_square_pitch', 'K6: _require_square_pitch docstring (end)'),
    ('lumenairy/propagators/system.py', 452):
        (592, "- ``'fresnel'`` : Fresnel diffraction (paraxial), evaluated by",
         'def propagate_through_system', "K6: propagate_through_system docstring, 'fresnel' (start)"),
    ('lumenairy/propagators/system.py', 459):
        (599, "kernel's natural ``lambda*z/(N*dx)`` grid.",
         'def propagate_through_system', "K6: propagate_through_system docstring, 'fresnel' (end)"),
    ('lumenairy/propagators/system.py', 1638):
        (2018, "``method`` selects the free-space kernel used for ``'propagate'``",
         'def propagate_through_system_jax', 'K6: propagate_through_system_jax docstring, method (start)'),
    ('lumenairy/propagators/system.py', 1646):
        (2026, 'than silently returning the ASM answer:',
         'def propagate_through_system_jax', 'K6: propagate_through_system_jax docstring, method (end)'),
    ('lumenairy/propagators/system.py', 1771):
        (2156, ('raise NotImplementedError(', 'f"propagate_through_system_jax: method={method!r} has no "'),
         'def propagate_through_system_jax', 'K6: propagate_through_system_jax refusal (start)'),
    ('lumenairy/propagators/system.py', 1783):
        (2168, 'f"the ASM field is what you want.")',
         'def propagate_through_system_jax', 'K6: propagate_through_system_jax refusal (end)'),
    ('lumenairy/raytrace/ray_fan.py', 584):
        (617, 'ref_y, ref_x, img_y, img_x = _trace_fan_set(',
         'def ray_fan_data', '_trace_fan_set call site 1'),
    ('lumenairy/raytrace/ray_fan.py', 639):
        (690, 'ref_y, ref_x, img_y, img_x = _trace_fan_set(',
         'def ray_fan_data_world', '_trace_fan_set call site 2'),
    ('lumenairy/raytrace/ray_fan.py', 836):
        (901, 'ref_y, ref_x, img_y, img_x = _trace_fan_set(',
         'def opd_fan_data', '_trace_fan_set call site 3'),
    ('lumenairy/raytrace/ray_fan.py', 897):
        (979, 'ref_y, ref_x, img_y, img_x = _trace_fan_set(',
         'def opd_fan_data_world', '_trace_fan_set call site 4'),
    ('lumenairy/raytrace/jax_trace.py', 952):
        (904, 'def clear_jax_prescription_cache() -> None:',
         'def clear_jax_prescription_cache', 'clear_jax_prescription_cache'),
    ('lumenairy/raytrace/jax_trace.py', 1085):
        (1065, 'def _build_jax_leaves(jnp, radii_py, conics_py, thicks_py, asph_pairs, aux):',
         'def _build_jax_leaves', '_build_jax_leaves'),
    ('lumenairy/raytrace/jax_trace.py', 1066):
        (1027, 'hit = _JAX_PRESCRIPTION_CACHE.get(aux)',
         'def _build_jax_prescription', 'the cache lookup after the Python-float work'),
    ('lumenairy/raytrace/intersection.py', 520):
        (522, 'def _normalize_directions(rays) -> None:',
         'def _normalize_directions', '_normalize_directions'),
    ('lumenairy/raytrace/surface.py', 713):
        (747, 'def _surface_normal(x, y, surface, *, analytic_sphere=False):',
         'def _surface_normal', '_surface_normal'),
    ('lumenairy/raytrace/trace.py', 1285):
        (1464, "if pattern == 'vogel':",
         'def make_rings', "make_rings' Vogel generator"),
    ('lumenairy/raytrace/differential.py', 629):
        (826, 'def _adrt_step(x, y, ux, uy, surf, wavelength, apply_transfer, O,',
         'def _adrt_step', '_adrt_step'),
    ('lumenairy/raytrace/differential.py', 477):
        (780, 'def _adrt_aspheric_intersect(x, y, L, M, Nn, tau, c, k, asph_items, O):',
         'def _adrt_aspheric_intersect', '_adrt_aspheric_intersect'),
    ('lumenairy/raytrace/differential.py', 445):
        (748, 'def _adrt_poly_sag(u, asph_items, O):',
         'def _adrt_poly_sag', '_adrt_poly_sag'),
    ('lumenairy/raytrace/differential.py', 463):
        (766, 'def _adrt_conic_sag(u, c, k, O):',
         'def _adrt_conic_sag', '_adrt_conic_sag'),
    ('lumenairy/raytrace/differential.py', 820):
        (1051, "if getattr(s, 'aspheric_coeffs', None):",
         'def _adrt_surfaces_numba_eligible', 'numba kernel excluded for aspheric surfaces'),
    ('lumenairy/raytrace/differential.py', 1124):
        (1437, 'raise NotImplementedError(',
         'def ray_transfer_jacobian_analytic', 'freeform / biconic / field-frame refusal'),
    ('lumenairy/elements/rcwa/_core.py', 5067):
        (6189, '__all__ = [',
         'def _cached_homogeneous_eigenmodes', '__all__'),
    ('lumenairy/elements/rcwa/twod.py', 585):
        (591, 'def _li_tensor_full_l2l1(eps_cell, orders, n_orders_x, xp):',
         'def _li_tensor_full_l2l1', '_li_tensor_full_l2l1'),
    ('lumenairy/analysis/psf_mtf_otf.py', 439):
        (397, "if method == 'mft':",
         'def compute_psf', "compute_psf's 'mft' branch"),
    ('lumenairy/sources/core.py', 2183):
        (2211, "generator: str = 'fft',",
         'def _schell_phase_realizations', "_schell_phase_realizations' generator keyword"),
    ('lumenairy/sources/core.py', 2456):
        (2666, 'generator=generator, n_pseudo_modes=n_pseudo_modes)',
         'def create_gaussian_schell_source', 'create_gaussian_schell_source forwards generator'),
    ('lumenairy/sources/core.py', 2646):
        (2786, 'generator=generator, n_pseudo_modes=n_pseudo_modes)',
         'def create_schell_model_source', 'create_schell_model_source forwards generator'),
    ('lumenairy/analysis/psf_mtf_otf.py', 938):
        (948, 'if isinstance(n_pixels, (int, np.integer)) and p_cum.size != n_pixels:',
         'def _resolve_ee_profile', 'profile length against E.size'),
    ('lumenairy/analysis/psf_mtf_otf.py', 912):
        (955, 'if not (p_cum[0] >= -tol and p_cum[-1] <= 1.0 + tol',
         'def _resolve_ee_profile', 'profile endpoints'),
    ('lumenairy/elements/_lens_real.py', 3490):
        (3493, 'def _band_in_halo(r0: int, r1: int, h0: int):',
         'def _band_in_halo', '_band_in_halo'),
    ('lumenairy/elements/_lens_real.py', 6747):
        (7404, 'for _r0, _r1, *_ in _row_bands(Ny, cr):',
         'def _apply_real_lens_impl', '_band_any_sag reads the bands'),
    ('lumenairy/elements/_lens_real.py', 6768):
        (7425, '_lo, _hi = _band_in_halo(r0, r1, _h0)',
         'def _apply_real_lens_impl', 'the obliquity band'),
    ('lumenairy/elements/_lens_real.py', 7262):
        (7924, ('for r0, r1, _h0, _h1, _lo, _hi in _row_bands(Ny, cr, _hw):', 'if _obl_here or _tf_here:'),
         'def _apply_real_lens_impl', 'the plain chunked screen'),
    ('lumenairy/elements/_lens_real.py', 7409):
        (8071, ('for r0, r1, _h0, _h1, _lo, _hi in _row_bands(Ny, cr, _hw):', 'h_sq_halo = _x_sq[None, :] + _y_sq[_h0:_h1, None]'),
         'def _apply_real_lens_impl', 'the slant / fresnel chunked screen'),
    ('lumenairy/elements/lens_config.py', 1159):
        (1440, 'if strict and entry_point is None:',
         'class LensConfig', 'strict=True without entry_point'),
    ('lumenairy/elements/pmm/twod_jones.py', 1058):
        (1065, 'ops = _tensor_layer_modes(',
         'def _pmm_jones_2d_at', 'first _tensor_layer_modes call'),
    ('lumenairy/elements/pmm/twod_jones.py', 1074):
        (1081, 'modes = _tensor_layer_modes(',
         'def _pmm_jones_2d_at', 'second _tensor_layer_modes call'),
    ('lumenairy/elements/pmm/stack2d.py', 467):
        (500, 'def cascade(self):',
         'class PMM2DStackHybrid', 'cascade property'),
    ('lumenairy/elements/pmm/stack2d.py', 476):
        (525, 'def symmetry(self):',
         'class PMM2DStackHybrid', 'symmetry property'),
    ('lumenairy/elements/pmm/stack2d.py', 91):
        (96, 'def _check_formulation(value):',
         'def _check_formulation', '_check_formulation'),
    ('lumenairy/elements/pmm/stack2d.py', 103):
        (108, 'def _check_cascade(value):',
         'def _check_cascade', '_check_cascade'),
    ('lumenairy/glass.py', 2138):
        (2137, 'return _cached_glass_value(glass_name, wavelength,',
         'def get_glass_index', 'the memoised live catalogue arm'),
    # Outside the gated 5.47.0 block (no test runs them against this base,
    # but a whole-file run must not re-point them back): [5.46.0] Files lists
    # and the [5.48.0] FFT-site list, wrong at the 5.46.0 release itself.
    ('lumenairy/elements/bsdf.py', 130):
        (130, 'def total_integrated_scatter(self) -> float:',
         'class BSDFModel', 'BSDFModel.total_integrated_scatter, base quadrature (start)'),
    ('lumenairy/elements/bsdf.py', 201):
        (233, 'return tis',
         'class BSDFModel', 'BSDFModel.total_integrated_scatter, base quadrature (end)'),
    ('lumenairy/elements/bsdf.py', 503):
        (514, 'def total_integrated_scatter(self) -> float:',
         'class HarveyShackBSDF', 'HarveyShackBSDF.total_integrated_scatter closed form (start)'),
    ('lumenairy/elements/bsdf.py', 528):
        (539, 'return float(np.pi * amp * l_sq * (ratio ** p - 1.0) / p)',
         'class HarveyShackBSDF', 'HarveyShackBSDF.total_integrated_scatter closed form (end)'),
    ('lumenairy/elements/bsdf.py', 113):
        (115, 'def _sample_local(',
         'class BSDFModel', 'BSDFModel._sample_local contract (start)'),
    ('lumenairy/elements/bsdf.py', 127):
        (128, 'f"bundle at once.")',
         'class BSDFModel', 'BSDFModel._sample_local contract (end)'),
    ('lumenairy/elements/bsdf.py', 306):
        (319, 'def _sample_local(self, n_samples, rng):',
         'class LambertianBSDF', 'LambertianBSDF._sample_local (start)'),
    ('lumenairy/elements/bsdf.py', 326):
        (328, 'return np.stack([L, M, N], axis=-1)',
         'class LambertianBSDF', 'LambertianBSDF._sample_local (end)'),
    ('lumenairy/elements/bsdf.py', 407):
        (418, 'def _sample_local(self, n_samples, rng):',
         'class GaussianBSDF', 'GaussianBSDF._sample_local (start)'),
    ('lumenairy/elements/bsdf.py', 426):
        (440, 'return np.stack([L_loc, M_loc, N_loc], axis=-1)',
         'class GaussianBSDF', 'GaussianBSDF._sample_local (end)'),
    ('lumenairy/elements/bsdf.py', 539):
        (550, 'def _sample_local(self, n_samples, rng):',
         'class HarveyShackBSDF', 'HarveyShackBSDF._sample_local (start)'),
    ('lumenairy/elements/bsdf.py', 566):
        (577, 'return np.stack([L_loc, M_loc, N_loc], axis=-1)',
         'class HarveyShackBSDF', 'HarveyShackBSDF._sample_local (end)'),
    ('lumenairy/elements/bsdf.py', 582):
        (593, 'def _rotate_local_to_specular(local: np.ndarray,',
         'def _rotate_local_to_specular', '_rotate_local_to_specular (start)'),
    ('lumenairy/elements/bsdf.py', 615):
        (625, 'return dirs',
         'def _rotate_local_to_specular', '_rotate_local_to_specular (end)'),
    ('lumenairy/user_library.py', 719):
        (719, "_FOLDED_SURFACE_KEYS = ('is_mirror', 'semi_diameter', 'is_stop')",
         'def _deserialize_prescription', 'folded-library helpers (start)'),
    ('lumenairy/user_library.py', 953):
        (926, 'UserWarning, stacklevel=4)',
         'def _warn_lost_coord_break_gap', 'folded-library helpers (end)'),
    ('lumenairy/user_library.py', 955):
        (956, 'def load_lens(name: str) -> Dict[str, Any]:',
         'def load_lens', 'load_lens (start)'),
    ('lumenairy/user_library.py', 989):
        (990, 'return _backfill_folded_surface_keys(rx, name)',
         'def load_lens', 'load_lens (end)'),
    ('lumenairy/propagators/rs.py', 180):
        (209, 'def rs_alias_free_distance(N: int, dx: float, wavelength: float) -> float:',
         'def rs_alias_free_distance', 'rs_alias_free_distance and its alias (start)'),
    ('lumenairy/propagators/rs.py', 236):
        (265, '_rs_alias_free_distance = rs_alias_free_distance',
         'def rs_alias_free_distance', 'rs_alias_free_distance and its alias (end)'),
    ('lumenairy/propagators/rs.py', 5):
        (5, 'v5.1.0 Agent C split: extracted from ``propagation.py``.  Contains the',
         '', 'module docstring (start)'),
    ('lumenairy/propagators/rs.py', 9):
        (13, 'choose ``z``, ``N`` or ``dx`` for an RS step, so it is not an internal.',
         '', 'module docstring (end)'),
    ('lumenairy/propagators/rs.py', 331):
        (430, "* ``'auto'`` (default, v5.46; audit K9) -- ``'transfer'`` when",
         'def rayleigh_sommerfeld_propagate', "kernel='auto' docstring naming the distance"),
    ('lumenairy/propagators/rs.py', 541):
        (735, 'z_alias = max(rs_alias_free_distance(Nx, dx, wavelength),',
         'def rayleigh_sommerfeld_propagate', 'internal caller (start)'),
    ('lumenairy/propagators/rs.py', 548):
        (745, "kernel_used = 'transfer' if z < z_alias else 'spatial'",
         'def rayleigh_sommerfeld_propagate', 'internal caller (end)'),
    ('lumenairy/propagators/carrier.py', 1787):
        (1909, 'out = _ifft2(_fft2(E) * H)',
         'def _exact_envelope_tf_step', 'an _fft2(...) * H site'),
    # Second pass of the 2026-12 follow-up: every remaining citation of the
    # 5.47.0 block read against its sentence (173; 119 right, 53 wrong --
    # the mft.py warning call found by the review, entry at the end -- and
    # one left as is).  The wrong ones, among them all three copies of the
    # repeated carrier paragraphs:
    ('lumenairy/propagators/rs.py', 679):
        (683, "if kernel not in ('auto', 'transfer', 'spatial', 'spatial-integrated'):",
         'def rayleigh_sommerfeld_propagate', 'audit 1.20'),
    ('lumenairy/propagators/rs.py', 812):
        (816, "'RS' if kernel_used == 'spatial' else 'RS_INT')",
         'def rayleigh_sommerfeld_propagate', 'audit 1.22'),
    ('lumenairy/propagators/hfpi.py', 2056):
        (2008, ('warnings.warn(', '"propagate_hfpi_through_prescription: the returned amplitudes "'),
         'def propagate_hfpi_through_prescription', 'audit 1.29'),
    ('lumenairy/propagators/mft.py', 1283):
        (1330, '_warn_fresnel_chirp_sampling(Ny_in, Nx_in, dy_in, dx_in, wavelength, z,',
         'def fresnel_propagate_mft', 'audit 1.31'),
    ('lumenairy/propagators/system.py', 1039):
        (1053, "method=('chirpz'",
         'def propagate_through_system', 'audit 1.33'),
    ('lumenairy/elements/_lens_real.py', 3549):
        (3391, '# K6: the band-limited (chirp-Z) interpolant has unit MTF at',
         'def _propagate_through_glass', 'audit 1.34'),
    ('lumenairy/elements/_lens_real.py', 3485):
        (3391, '# K6: the band-limited (chirp-Z) interpolant has unit MTF at',
         'def _propagate_through_glass', 'audit 1.37'),
    ('lumenairy/elements/_lens_real.py', 3556):
        (3424, ('E.shape, dx, dy)))', "elif wave_propagator == 'fresnel':"),
         'def _propagate_through_glass', 'audit 1.37'),
    ('lumenairy/propagators/system.py', 1835):
        (2018, "``method`` selects the free-space kernel used for ``'propagate'``",
         'def propagate_through_system_jax', 'audit 1.41'),
    ('lumenairy/propagators/system.py', 1843):
        (2026, 'than silently returning the ASM answer:',
         'def propagate_through_system_jax', 'audit 1.41'),
    ('lumenairy/propagators/system.py', 995):
        (1000, '_warn_system_fresnel_window(',
         'def propagate_through_system', 'audit 1.43'),
    ('lumenairy/propagators/carrier.py', 2242):
        (2949, 'def _collins_transport(env, R_in, z, wavelength, dx, dy, *,',
         'def _collins_transport', 'audit 1.45'),
    ('lumenairy/propagators/carrier.py', 1824):
        (2239, 'def _collins_envelope_abcd(R_in, z, R_ref):',
         'def _collins_envelope_abcd', 'audit 1.48'),
    ('lumenairy/propagators/carrier.py', 1886):
        (2323, 'def _collins_axis_chirp(n, d, wavelength, R, offset=0.0, dtype=None,',
         'def _collins_axis_chirp', 'audit 1.51'),
    ('lumenairy/propagators/carrier.py', 2740):
        (3944, 'def _collins_focus_readout(env, R, z, wavelength, dx, dy, *,',
         'def _collins_focus_readout', 'audit 1.54'),
    ('lumenairy/propagators/carrier.py', 2106):
        (2650, 'd_out = max(abs(A) * float(d), 2.0 * r_out / int(N))',
         'def _collins_leg_output_axis', 'audit 1.57'),
    ('lumenairy/propagators/carrier.py', 1976):
        (2455, 'def _collins_sampling_stats(A, B, C, D, dx, dy, r_x, r_y, th_x, th_y,',
         'def _collins_sampling_stats', 'audit 2.2'),
    ('lumenairy/propagators/carrier.py', 2012):
        (2519, 'def _check_collins_sampling(fn, action, st, stacklevel=None,',
         'def _check_collins_sampling', 'audit 2.3'),
    ('lumenairy/propagators/carrier.py', 1709):
        (2049, '_COLLINS_TAIL_FRAC = 1e-6',
         'def _carrier_step_fast', 'audit 2.8'),
    ('lumenairy/propagators/carrier.py', 2566):
        (3502, 'QUADRATURE SELECTION, AND WHY IT IS NOT A TUNED THRESHOLD.  The Collins',
         'def _collins_carrier_leg', 'audit 2.10'),
    ('lumenairy/propagators/carrier.py', 2182):
        (2895, 'def _collins_exact_kernel_correction(spectrum, z_eff, wavelength, dx, dy,',
         'def _collins_exact_kernel_correction', 'audit 2.13'),
    ('lumenairy/propagators/carrier.py', 2144):
        (2657, 'def _collins_kernel_wrap_ratio(z_eff, theta, span):',
         'def _collins_kernel_wrap_ratio', 'audit 2.16'),
    ('lumenairy/elements/rcwa/twod.py', 2800, '(`rcwa_efficiency_2d`)'):
        (1275, 'return _redheffer_star_rt(',
         'def rcwa_efficiency_2d', 'audit 2.40'),
    ('lumenairy/elements/rcwa/twod.py', 2800, 'in-plane and full-'):
        (2803, 'r, t = _redheffer_star_rt(',
         'def rcwa_efficiency_2d_shapes', 'audit 2.43'),
    ('lumenairy/elements/rcwa/twod.py', 1402):
        (1405, 'r, t = _redheffer_star_rt(',
         'class PreparedRCWA2D', 'audit 2.41'),
    ('lumenairy/elements/rcwa/twod.py', 2101):
        (2108, 'rr, tt = _redheffer_star_rt(',
         'def rcwa_jones_2d', 'audit 2.42'),
    ('lumenairy/elements/rcwa/_core.py', 3019):
        (2789, "# This last star is deliberately ASSEMBLED, unlike the single-layer twin's",
         'def _symmetric_cascade_rt', 'audit 2.47'),
    ('lumenairy/elements/rcwa/twod.py', 588):
        (591, 'def _li_tensor_full_l2l1(eps_cell, orders, n_orders_x, xp):',
         'def _li_tensor_full_l2l1', 'audit 2.51'),
    ('lumenairy/elements/rcwa/twod.py', 2023):
        (2032, 'ezzi = xp.linalg.inv(eh[(2, 2)])',
         'def rcwa_jones_2d', 'audit 2.52'),
    ('lumenairy/elements/rcwa/twod.py', 2027):
        (2030, 'eh = _li_convolutions_2d_tensor_full(eps_t, orders, n_orders_x,',
         'def rcwa_jones_2d', 'audit 2.54'),
    ('lumenairy/analysis/zernike.py', 242):
        (250, 'def _zernike_polynomial_core(n, m, rho, theta, inside, powers):',
         'def _zernike_polynomial_core', 'audit 3.17'),
    ('lumenairy/analysis/zernike.py', 441):
        (449, 'def _zernike_basis_matrix_build(',
         'def _zernike_basis_matrix_build', 'audit 3.18'),
    ('lumenairy/propagators/carrier.py', 1484):
        (1490, 'WHERE THE COLLINS ONE-STEP READOUT APPLIES.  The freedom has a',
         'def propagate_carrier_referenced', 'audit 3.56'),
    ('lumenairy/propagators/hfpi.py', 1957):
        (1957, ('if z_output is not None:', '# The index of the closing leg.  ``surfaces_from_prescription``'),
         'def propagate_hfpi_through_prescription', 'the closing hop to z_output (start)'),
    ('lumenairy/propagators/hfpi.py', 1954):
        (1971, 'n_medium=n_out_medium)',
         'def propagate_hfpi_through_prescription', 'the closing hop to z_output (end; the en-dash range read 1957-1954)'),
    ('lumenairy/elements/rcwa/_blas.py', 135):
        (90, 'def _warn_blas_uncontrollable() -> None:',
         'def _warn_blas_uncontrollable', 'the inert-BLAS-cap warning (start)'),
    ('lumenairy/elements/rcwa/_blas.py', 263):
        (112, 'stacklevel=3)',
         'def _warn_blas_uncontrollable', 'the inert-BLAS-cap warning (end)'),
    ('lumenairy/elements/bsdf.py', 753):
        (717, 'def sample_scatter_rays(',
         'def sample_scatter_rays', 'sample_scatter_rays (start)'),
    ('lumenairy/elements/bsdf.py', 771):
        (811, 'alive=alive, opd=opd)',
         'def sample_scatter_rays', 'sample_scatter_rays (end)'),
    # Third pass: live pointers a content re-anchor had renumbered without reading.
    ('lumenairy/__init__.py', 682):
        (958, '_install_atexit_restore()',
         '', "the bootstrap's _install_atexit_restore() call"),
    ('lumenairy/ui/main_window.py', 1552):
        (1724, "if entry['glass'] in ('S-LAH64', 'N-SF11'):",
         'class MainWindow', 'the S-LAH64 entry of the glass table'),
    ('lumenairy/optimize/merit_terms.py', 524):
        (643, 'E = np.where(mask, E, np.zeros((), dtype=cdtype))',
         'class MatchIdealSystemMerit', 'the 0+0j site, now np.zeros((), dtype)'),
    ('lumenairy/propagators/mft.py', 969):
        (1001, '_warn_mft_output_window(',
         'def resample_field', 'the faithful-zone warning call, not the branch head'),
}

def _owner_at(hay, i):
    """The nearest module-level ``def`` / ``class`` line at or above 0-based
    ``i``, reduced to ``def NAME`` / ``class NAME``."""
    o = next((ln for ln in reversed(hay[:i + 1])
              if ln.startswith(('def ', 'class '))), '')
    return o.split('(')[0].split(':')[0].strip()


def _corrected_at_base(path, base_num, base, line=''):
    """``(new_num, how)`` for a citation the base had wrong, ``(None, why)``
    when its recorded content cannot be found uniquely, or ``None`` when the
    citation has no entry (or the map belongs to another base).

    A key may carry a third element, a phrase of the citing CHANGELOG line:
    where one ``(path, number)`` is cited by two sentences that mean two
    different lines (two call sites once at the same stale number), the
    entry whose phrase occurs in ``line`` wins over a plain 2-tuple key."""
    if not str(base).startswith(CORRECTED_BASE[:7]):
        return None
    entry = next((v for k, v in CORRECTED_AT_BASE.items()
                  if len(k) == 3 and k[:2] == (path, base_num)
                  and k[2] in line), None)
    if entry is None:
        entry = CORRECTED_AT_BASE.get((path, base_num))
    if entry is None:
        return None
    _recorded, content, owner, label = entry
    hits = _locate_pinned(path, content, owner)
    if len(hits) != 1:
        return None, (f'corrected citation ({label}) found {len(hits)} '
                      f'times under {owner!r}, not once')
    return hits[0], f'corrected at base ({label})'


def content_digest(text):
    """SHA-256 of one source line, leading/trailing whitespace stripped.

    Stripped so a re-indent (a line moving inside a ``with`` block, say) is
    not read as a content change; everything else, including the value after
    the ``=``, is inside the digest.
    """
    return hashlib.sha256(text.strip().encode('utf-8')).hexdigest()


def _source_version():
    """``lumenairy.__version__`` read from the source, without importing it.

    The script runs from ``scripts/`` and must not depend on the package
    being importable (or on WHICH copy would be imported).
    """
    txt = (REPO / 'lumenairy' / '__init__.py').read_text(encoding='utf-8')
    m = re.search(r"^__version__\s*=\s*['\"]([^'\"]+)", txt, re.M)
    return m.group(1) if m else '0'


def _version_tuple(v):
    out = []
    for part in str(v).split('.'):
        digits = ''.join(c for c in part if c.isdigit())
        out.append(int(digits) if digits else 0)
    return tuple(out + [0] * (3 - len(out)))[:3]


def _edited_in_place(path, base_num, base):
    """``(new_num, how)`` for a cited line this repo edited in place, or
    ``(None, None)``.

    Two-sided on purpose, and since D7 two-sided on the CONTENT as well as
    on the shape: the override fires only when the current line still begins
    with the same leading token as the base line did AND hashes to the exact
    content this entry says the release produced AND sits under the
    enclosing definition the entry records (VERIFY-WP-C2 round 2, VR2-D7)
    AND the library has not moved past the release the entry records.
    Anything else is recorded in
    ``EDITED_IN_PLACE_REFUSALS``, with the base line and the line actually
    found, and reported as needing a human.
    """
    entry = EDITED_IN_PLACE.get((path, base_num))
    if entry is None:
        return None, None
    new_num, reason, want_digest, recorded_for, want_owner = entry
    want, _ctx = base_line(path, base_num, base)
    hay = lines(path)
    if want is None or not (1 <= new_num <= len(hay)):
        return None, None
    got = hay[new_num - 1]
    lead = want.strip().split('=')[0].strip()
    if not lead or not got.strip().startswith(lead):
        return None, None

    def _refuse(why):
        EDITED_IN_PLACE_REFUSALS.append({
            'path': path, 'base_num': base_num, 'new_num': new_num,
            'reason': reason, 'why': why,
            'base_line': want.strip(), 'found_line': got.strip(),
            'expected_digest': want_digest,
            'found_digest': content_digest(got),
            'recorded_for': recorded_for,
            'expected_owner': want_owner,
            'source_version': _source_version(),
        })
        return None, None

    if content_digest(got) != want_digest:
        return _refuse(
            'the line at the mapped coordinate is not the content this '
            'entry records the release as producing')
    # VERIFY-WP-C2 round 2 (2026-09-20), defect VR2-D7: the content digest
    # ALONE accepts the same line under a DIFFERENT enclosing definition --
    # ``sphere_normal: str = 'analytic',`` is a plausible parameter of more
    # than one function, and re-anchoring to the right text in the wrong
    # function is exactly the claim this map exists to prevent.  Require
    # the nearest preceding module-level ``def`` / ``class`` to be the one
    # this entry recorded.
    owner = next((ln for ln in reversed(hay[:new_num - 1])
                  if ln.startswith(('def ', 'class '))), '')
    if not owner.startswith(want_owner):
        return _refuse(
            'the line at the mapped coordinate is the expected content but '
            'belongs to %r, not %r'
            % (owner.strip()[:60], want_owner))
    if _version_tuple(_source_version()) > _version_tuple(recorded_for):
        return _refuse(
            f'this entry was recorded for {recorded_for} and the package '
            f'is already at {_source_version()}, so the in-place edit it '
            f'answers is behind the base a re-anchor should now use')
    return new_num, f'edited in place ({reason})'


#: ``path.py:N`` or ``path.py:N-M``.
TOKEN_RE = re.compile(r'[A-Za-z0-9_/.]*\.py:\d+(?:-\d+)?')
#: a bare ``:N`` or ``:N-M`` sibling, e.g. ``(`carrier.py:1700`, `:1736`)``.
BARE_RE = re.compile(r'`:(\d+(?:-\d+)?)`')

_cache = {}


def lines(path, rev=None):
    key = (path, rev)
    if key not in _cache:
        if rev:
            out = subprocess.run(['git', 'show', f'{rev}:{path}'], cwd=REPO,
                                 capture_output=True, text=True,
                                 encoding='utf-8').stdout
        else:
            out = (REPO / path).read_text(encoding='utf-8')
        _cache[key] = out.splitlines()
    return _cache[key]


def _context_agrees(hay, i, ctx):
    """True when the +-2 lines around 0-based ``i`` in ``hay`` are ``ctx``'s.

    ``ctx`` is ``base_line``'s five-entry window, ``None`` where the base
    file had no line; a position off either end of ``hay`` reads as
    ``None`` too, so a line at the top of both files still agrees.
    """
    return all((hay[i + d] if 0 <= i + d < len(hay) else None) == ctx[2 + d]
               for d in (-2, -1, 1, 2))


def locate(want, ctx, hay, prefer=None):
    """1-based line of ``want`` in ``hay``, ties broken by +-2 lines of ctx.

    ``prefer`` is the citation's own number: when the base content is STILL at
    that number the citation is already right, so identity wins over any tie
    break.  Without that rule a line the refactor did not touch but which has a
    twin elsewhere in the file (``kxg = kx0 + m_orders * (wl / period_x)`` at
    ``rcwa/_core.py:1578`` and ``:1667``) reads as ambiguous and the tool asks
    for a human where there is nothing to do.

    IDENTITY NEEDS ITS CONTEXT WHEN THE LINE IS NOT UNIQUE.  Text equal to
    the base line at the old number proves nothing by itself when the same
    text occurs elsewhere in the file: a BLANK line is the extreme case.  A
    citation of a blank line (the gap before a docstring paragraph) whose
    paragraph moved found another, unrelated blank line at its old number
    and was reported ``unchanged`` -- the identity read as a match and the
    real, moved line was never looked for.  So with more than one candidate
    the old number wins only when its +-2 neighbours are the base
    neighbours too (a neighbour that lies off either end of the file must
    lie off the end in both); otherwise the context arm below decides,
    exactly as it does for a line that moved.  A unique line, and a twin
    whose neighbours did not change, keep the identity rule above.
    """
    cands = [i for i, ln in enumerate(hay) if ln == want]
    if not cands:
        return None, 'absent'
    if prefer is not None and (prefer - 1) in cands and (
            len(cands) == 1 or _context_agrees(hay, prefer - 1, ctx)):
        return prefer, 'unchanged'
    if len(cands) == 1:
        return cands[0] + 1, 'unique'
    scored = sorted(
        ((sum(1 for d in (-2, -1, 1, 2)
              if 0 <= i + d < len(hay) and hay[i + d] == ctx[2 + d]), i)
         for i in cands), reverse=True)
    if len(scored) > 1 and scored[0][0] == scored[1][0]:
        return None, f'ambiguous ({len(cands)} matches, no context winner)'
    return scored[0][1] + 1, f'context ({scored[0][0]}/4)'


#: a ``def`` / ``class`` statement, for the signature-change fallback below.
_DEF_RE = re.compile(r'^\s*(?:async\s+)?(def|class)\s+([A-Za-z_]\w*)')


def locate_def(want, hay, prefer=None):
    """Fallback for a citation whose line is a DEFINITION whose text changed.

    A citation names a function; a refactor that adds a parameter to it changes
    the line's text and the exact-content match goes ``absent``.  The
    definition is still the same definition, so it is re-anchored on the
    ``def NAME`` / ``class NAME`` prefix instead.  MEASURED 2026-09-19: this is
    the only reason ``carrier.py:1626`` (``_collins_axis_chirp``, which gained
    ``bld=np``) and ``carrier.py:1906``
    (``_collins_exact_kernel_correction``, which gained ``(xp, is_jax, bld)``)
    could not be anchored by content -- H2-2 changed both signatures.

    Its identity rule needs no context check of the kind ``locate`` has: a
    definition line is never blank, and this arm runs only after the exact
    text was already absent.  With more than one ``def NAME`` in a module
    the old number still wins when it is one of them -- a definition of the
    same name, never an unrelated line -- and anything else is reported
    ``ambiguous`` below.
    """
    m = _DEF_RE.match(want)
    if not m:
        return None, 'absent'
    kind, name = m.group(1), m.group(2)
    pat = re.compile(rf'^\s*(?:async\s+)?{kind}\s+{re.escape(name)}\b')
    cands = [i for i, ln in enumerate(hay) if pat.match(ln)]
    if not cands:
        return None, 'absent'
    if prefer is not None and (prefer - 1) in cands:
        return prefer, 'unchanged'
    if len(cands) > 1:
        return None, f'ambiguous ({len(cands)} definitions of {name!r})'
    return cands[0] + 1, f'signature changed ({kind} {name})'


def _tail_matches(tail, key):
    """True when citation tail ``tail`` names the same file as ``key``,
    compared on PATH-COMPONENT boundaries: ``propagators/carrier.py`` and
    ``carrier.py`` match ``carrier.py``; ``jax_trace.py`` does NOT match
    ``trace.py``, nor ``operators.py`` ``rs.py`` (a raw string suffix did,
    which attributed citations of one module to another)."""
    t = tail.replace('\\', '/')
    k = key.replace('\\', '/')
    return t == k or t.endswith('/' + k)


def owner_of(tail):
    """The ``OWNED`` key a citation tail belongs to, or None.

    Decided by the TAIL first: it must name exactly one shipped module
    (:func:`tail_status`); a tail whose stated directory is wrong, missing
    or ambiguous resolves to nothing, whatever keys are registered -- a
    registered bare basename no longer rescues it.  Among the ``OWNED`` keys
    that name that same module (the hand-kept map is the only place a
    cross-file MOVE can be declared), the longest wins; otherwise the tail
    is registered on its own.  Matching is on path-component boundaries
    only, so the result depends on the tail and the file tree, never on the
    order citations are met in.
    """
    kind, path = tail_status(tail)
    if kind != 'owned':
        return None
    best = None
    for k in OWNED:
        if (_tail_matches(tail, k) and OWNED[k][0] == path
                and (best is None or len(k) > len(best))):
            best = k
    if best is not None:
        return best
    return _auto_owner(tail)


_AUTO = {}
_STATUS = {}


def tail_status(tail):
    """``(kind, path)`` for a citation tail: kind 'owned' (exactly one file
    under ``lumenairy/`` has that path tail; ``path`` is it), 'outside'
    (no shipped module, but the file exists elsewhere in the repository --
    a test, a script: outside this tool's remit), 'ambiguous' (two or more
    shipped modules) or 'missing' (no such file anywhere).  The last two are
    reported as needing a human by :func:`reanchor`; they used to resolve to
    nothing silently, or, by string suffix, to the wrong module."""
    t = tail.replace('\\', '/')
    if t in _STATUS:
        return _STATUS[t]
    base = t.rsplit('/', 1)[-1]
    if not base.endswith('.py'):
        _STATUS[t] = ('outside', None)
        return _STATUS[t]

    def under(root):
        return sorted(p for p in root.rglob(base)
                      if p.is_file() and '__pycache__' not in p.parts
                      and _tail_matches(p.relative_to(REPO).as_posix(), t))

    hits = under(REPO / 'lumenairy')
    if len(hits) == 1:
        res = ('owned', hits[0].relative_to(REPO).as_posix())
    elif len(hits) > 1:
        res = ('ambiguous', None)
    elif any(under(REPO / d) for d in ('tests', 'scripts', 'validation',
                                       'benchmarks', 'examples', 'docs')):
        res = ('outside', None)
    else:
        res = ('missing', None)
    _STATUS[t] = res
    return res


def _auto_owner(tail):
    """Register a tail that resolves to exactly one shipped module.

    Returns the ``OWNED`` key it registered (the tail itself), or None.
    """
    if tail in _AUTO:
        return _AUTO[tail]
    kind, path = tail_status(tail)
    if kind != 'owned':
        _AUTO[tail] = None
        return None
    OWNED[tail] = (path, [])
    _AUTO[tail] = tail
    return tail


def base_line(path, base_num, base):
    """``(want, ctx)`` -- the base commit's content at ``path:base_num``."""
    src = lines(path, base)
    if not (1 <= base_num <= len(src)):
        return None, None
    ctx = [src[base_num - 1 + d] if 0 <= base_num - 1 + d < len(src) else None
           for d in (-2, -1, 0, 1, 2)]
    return src[base_num - 1], ctx


def anchor_one(path, base_num, base, target=None):
    """``(new_num, how)`` for one base line number, sought in ``target``.

    ``target`` defaults to ``path``; a split names the module the content moved
    INTO.  The "before" text always comes from ``path`` at ``base`` -- reading
    it from the destination instead is the bug that let a 5.2.0-era
    ``elements/lenses.py:322-810`` citation "re-anchor" onto whatever happened
    to sit at those same numbers in ``_lens_kernels.py``.
    """
    want, ctx = base_line(path, base_num, base)
    if want is None:
        return None, 'beyond the base file'
    hay = lines(target or path)
    prefer = base_num if target in (None, path) else None
    new, how = locate(want, ctx, hay, prefer=prefer)
    if new is None and how == 'absent':
        new, how = locate_def(want, hay, prefer=prefer)
    return new, how


def _block_span(text, block):
    """``(start, end)`` character offsets of one ``## [version]`` block."""
    heads = [m.start() for m in re.finditer(r'(?m)^## \[', text)]
    for i, s in enumerate(heads):
        head = text[s:text.find('\n', s)]
        if block in head:
            return s, (heads[i + 1] if i + 1 < len(heads) else len(text))
    raise SystemExit(f"no CHANGELOG block matching {block!r}")


#: every citation spelling this tool owns, in one alternation, so a line's
#: citations are read (and rewritten) left to right in one pass.
#: A bare sibling may be a RANGE (``, `:2882-2895`.``): accepting only ``:N``
#: here once left such a range unread, so it kept its base numbers while its
#: partner on the same line was re-anchored.
CITE_RE = re.compile(r'[A-Za-z0-9_/.]*\.py:\d+(?:-\d+)?|`:\d+(?:-\d+)?`')


def skeleton(line):
    """The citing SENTENCE with every citation number blanked.

    Two CHANGELOG lines have the same skeleton exactly when they are the same
    prose citing the same files -- whatever numbers they carry.  That is what
    lets this tool find the line a citation lives on TODAY even when someone
    has already re-anchored it BY HAND to a different (possibly wrong) number,
    which the previous ``txt.replace(base_token, ...)`` spelling could not:
    the base token was simply absent and the replacement was a silent no-op.
    MEASURED 2026-09-19: that is precisely how ``mft.py:611-620`` became
    ``645-654`` (``+34``) where its content had moved ``+38``, and why running
    the tool afterwards reported nothing wrong.
    """
    return CITE_RE.sub(lambda m: re.sub(r'\d+', '#', m.group(0)), line)


def _locate_pinned(path, content, owner):
    """1-based lines of ``content`` (a stripped line, or a tuple of
    consecutive stripped lines) under the module-level definition ``owner``
    (``''``: above the first definition) in the current ``path``."""
    texts = (content,) if isinstance(content, str) else tuple(content)
    hay = lines(path)
    return [i + 1 for i in range(len(hay))
            if all(i + j < len(hay) and hay[i + j].strip() == t
                   for j, t in enumerate(texts))
            and _owner_at(hay, i) == owner]


#: Citing sentences the 2026-12 follow-up REWROTE or REMOVED, keyed by the
#: exact stripped line at ``CORRECTED_BASE``.  Value: ``(current line
#: stripped, or None when the line was removed; reason; pins)``.  ``pins``
#: lists, in order, one ``(path, content, owner)`` per citation ENDPOINT on
#: the current line (as ``CORRECTED_AT_BASE``'s content and owner): the tool
#: finds that line, locates every pinned content and compares it with the
#: number written there, so a rewritten citation is checked as strictly as
#: any other.  Used only against ``CORRECTED_BASE``; every key must occur
#: once in that base's text and every current line once in the working copy
#: (``tests/unit/test_reanchor_paragraph_citations.py``).
REWRITTEN = {
    '(`lumenairy/propagators/carrier.py:2266` `_collins_transport`).  In this':
        (None,
         'a repeated copy of the line above (the 5.47.0 fold left three copies of this carrier passage, each with its own stale numbers)',
         ()),
    '(`lumenairy/propagators/carrier.py:2225` `_collins_transport`).  In this':
        (None,
         'a repeated copy of the line above (the 5.47.0 fold left three copies of this carrier passage, each with its own stale numbers)',
         ()),
    'the chosen output carrier" (`carrier.py:1848`):':
        (None,
         'a repeated copy of the line above (the 5.47.0 fold left three copies of this carrier passage, each with its own stale numbers)',
         ()),
    'the chosen output carrier" (`carrier.py:1807`):':
        (None,
         'a repeated copy of the line above (the 5.47.0 fold left three copies of this carrier passage, each with its own stale numbers)',
         ()),
    "(`_radial_carrier_phase`'s per-axis factor, `carrier.py:1910`), the separable":
        (None,
         'a repeated copy of the line above (the 5.47.0 fold left three copies of this carrier passage, each with its own stale numbers)',
         ()),
    "(`_radial_carrier_phase`'s per-axis factor, `carrier.py:1869`), the separable":
        (None,
         'a repeated copy of the line above (the 5.47.0 fold left three copies of this carrier passage, each with its own stale numbers)',
         ()),
    "target plane directly on the caller's `(dx_out, N_out)` (`carrier.py:2759`),":
        (None,
         'a repeated copy of the line above (the 5.47.0 fold left three copies of this carrier passage, each with its own stale numbers)',
         ()),
    "target plane directly on the caller's `(dx_out, N_out)` (`carrier.py:2926`),":
        (None,
         'a repeated copy of the line above (the 5.47.0 fold left three copies of this carrier passage, each with its own stale numbers)',
         ()),
    'follow `A` to zero (`carrier.py:2130`); and where referencing to the':
        (None,
         'a repeated copy of the line above (the 5.47.0 fold left three copies of this carrier passage, each with its own stale numbers)',
         ()),
    'follow `A` to zero (`carrier.py:2089`); and where referencing to the':
        (None,
         'a repeated copy of the line above (the 5.47.0 fold left three copies of this carrier passage, each with its own stale numbers)',
         ()),
    'against a geometric margin (`carrier.py:2000`, `:2036`).  Three conditions, each':
        (None,
         'a repeated copy of the line above (the 5.47.0 fold left three copies of this carrier passage, each with its own stale numbers)',
         ()),
    'against a geometric margin (`carrier.py:1959`, `:1995`).  Three conditions, each':
        (None,
         'a repeated copy of the line above (the 5.47.0 fold left three copies of this carrier passage, each with its own stale numbers)',
         ()),
    'The tolerance is the one number `_COLLINS_TAIL_FRAC = 1e-6` (`carrier.py:1691`),':
        (None,
         'a repeated copy of the line above (the 5.47.0 fold left three copies of this carrier passage, each with its own stale numbers)',
         ()),
    '**Quadrature selection, and why it is not a threshold** (`carrier.py:2587`).  The':
        (None,
         'a repeated copy of the line above (the 5.47.0 fold left three copies of this carrier passage, each with its own stale numbers)',
         ()),
    '**Quadrature selection, and why it is not a threshold** (`carrier.py:2544`).  The':
        (None,
         'a repeated copy of the line above (the 5.47.0 fold left three copies of this carrier passage, each with its own stale numbers)',
         ()),
    'kernel ratio on the input grid (`carrier.py:2206`), which is an exact operator':
        (None,
         'a repeated copy of the line above (the 5.47.0 fold left three copies of this carrier passage, each with its own stale numbers)',
         ()),
    'kernel ratio on the input grid (`carrier.py:2165`), which is an exact operator':
        (None,
         'a repeated copy of the line above (the 5.47.0 fold left three copies of this carrier passage, each with its own stale numbers)',
         ()),
    "(`carrier.py:2168`); an explicit `gap_kernel='exact'` there is REFUSED rather":
        (None,
         'a repeated copy of the line above (the 5.47.0 fold left three copies of this carrier passage, each with its own stale numbers)',
         ()),
    "(`carrier.py:2127`); an explicit `gap_kernel='exact'` there is REFUSED rather":
        (None,
         'a repeated copy of the line above (the 5.47.0 fold left three copies of this carrier passage, each with its own stale numbers)',
         ()),
    '`_warn_thin_grating_validity`), `:196` (the call).':
        ('`_warn_thin_grating_validity`), `lumenairy/elements/thin_grating.py:196` (the call).',
         'the bare `:196` had no file on its line (the file was named without a number)',
         (('lumenairy/elements/thin_grating.py', '_warn_thin_grating_validity(', 'def thin_grating_efficiency_1d'),)),
    '`strip_x_modes` states at `:83-86` and for the same reason (for `|p| = 1` the two agree':
        ('`strip_x_modes` states at `eme/eme_2d.py:83-86` and for the same reason (for `|p| = 1` the two agree',
         'the bare `:83-86` had no file in its paragraph',
         (('lumenairy/elements/eme/eme_2d.py', '# np.conj(ph), NOT 1/ph: for |ph| = 1 they agree analytically but 1/ph', 'def strip_x_modes'), ('lumenairy/elements/eme/eme_2d.py', 'D[i, (i - 1) % Nx] += (np.conj(ph) if i == 0 else 1.0) / h ** 2', 'def strip_x_modes'))),
    '`:1209`".':
        ('`sources/core.py` at the time; since removed".',
         'the v4.15 stacklevel shim this named no longer exists, so no number can be right',
         ()),
    'module-level `create_led_source` factory shim at `:1209`); all':
        ('module-level `create_led_source` factory shim, since removed); all',
         'the v4.15 stacklevel shim this named no longer exists, so no number can be right',
         ()),
    'in the thin-lens / lensmaker formulae at `:265` and `:327`.':
        ('in the thin-lens / lensmaker formulae at `optimize/multiconfig.py:382` and `:451`.',
         'the bare numbers had no file in their paragraph; the formulae now sit in beam_expander_prescription and keplerian_telescope',
         (('lumenairy/optimize/multiconfig.py', 'R_obj = f_objective * (n - 1) * 2', 'def beam_expander_prescription'), ('lumenairy/optimize/multiconfig.py', 'R_obj = f_objective * (n - 1) * 2', 'def keplerian_telescope'))),
    'audit \u2014 `lenses_maslov.py:521` (in `sample_E_bilinear`) and':
        ('audit \u2014 `lenses_maslov.py` (in `sample_E_bilinear`, whose read now goes',
         'the cited literal was in a read the one-resampler change removed',
         ()),
    '(`asm.py:928/931/1400`, `carrier.py:1787/10390`, `fresnel.py:217` are all `_fft2(...) * H`),':
        ('(`asm.py:928`, `:931`, `:1400`, `carrier.py:1909`, `fresnel.py:224` are all `_fft2(...) * H`, and `carrier.py:11709` is `_fft2(_e) * ramp`),',
         'one citation per number (the tool reads one number per token), and the ramp site said separately: it multiplies by `ramp`, not `H`',
         (('lumenairy/propagators/asm.py', 'E_out = _ifft2(_fft2(E_in) * H).copy()', 'def angular_spectrum_propagate'), ('lumenairy/propagators/asm.py', '_ifft2(_fft2(np.fft.ifftshift(E_in)) * H))', 'def angular_spectrum_propagate'), ('lumenairy/propagators/asm.py', 'E_prop = np.fft.fftshift(_ifft2(_fft2(np.fft.ifftshift(E_demod)) * H))', 'def angular_spectrum_propagate_tilted'), ('lumenairy/propagators/carrier.py', 'out = _ifft2(_fft2(E) * H)', 'def _exact_envelope_tf_step'), ('lumenairy/propagators/fresnel.py', 'out = _ifft2(_fft2(np.ascontiguousarray(E_in, dtype=np.complex128)) * H)', 'def fresnel_tf_propagate'), ('lumenairy/propagators/carrier.py', 'out = _ifft2(_fft2(_e) * ramp)', 'def _shift_envelope'))),
    'removal v5.32 (`optimize/driver.py:577`, `optimize/merit_terms.py:579`)':
        ('removal v5.32 (`optimize/driver.py`, `optimize/merit_terms.py`; both flags were removed in v5.30)',
         'the deprecated flags these named were removed in v5.30',
         ()),
    '`main_window.py:2196` etc).  The Designer ships co-versioned':
        ('`main_window.py` at the time; since removed).  The Designer ships co-versioned',
         'the version markers this named are gone',
         ()),
}

#: Lines whose numbers are NOT live pointers into the code: they record a
#: citation's refresh or drift between releases (``X -> Y``), name CHANGELOG
#: lines, or name a reference that no longer exists, as such.  Their numbers
#: are the point of the sentence, so the tool never checks or renumbers a
#: narrative line (a content re-anchor once turned a recorded
#: ``merit_terms.py:536 -> :638`` into ``:569 -> :671``); they are reported
#: as classified.  Keyed by the exact stripped base line.  Because a narrative
#: line skips EVERY citation on it, a new entry deserves the same scrutiny as
#: a correction entry: read the whole line and confirm that none of its
#: citations is a live pointer before registering it.
NARRATIVE = {
    '* **CHANGELOG sentinel line citation refresh** `:3015` -> `:3032`':
        'narrates a citation drift between releases; the numbers are the point',
    '* CHANGELOG sentinel line citation refresh `:2974` -> `:3015`':
        'narrates a citation drift between releases; the numbers are the point',
    "site drifted `:2974` -> `:3015` after Agent B's":
        'narrates a citation drift between releases; the numbers are the point',
    "drifted `:2958` -> `:2974` after Agent A's Bug 1 SUM->AVG line":
        'narrates a citation drift between releases; the numbers are the point',
    'refreshed to `:2974` (the v4.15 line-citation pin':
        'narrates a citation drift between releases; the numbers are the point',
    '(`:295-299`) still said "weighting applied post-hoc" but':
        'names CHANGELOG lines (the v5.4.0 zernike_dock paragraph), not code',
    '- **CHANGELOG line-citation refresh** \u2014 `optimize/merit_terms.py:536` ->':
        'records a past citation refresh (X -> Y); the numbers are history',
    '`optimize/merit_terms.py:638` (`MatchIdealSystem._make_source` `ap>0`':
        'records a past citation refresh (X -> Y); the numbers are history',
    '`optimize/merit_terms.py:536` (`MatchIdealSystem._make_source`':
        'records a past citation refresh (X -> Y); the numbers are history',
    'drift, then `core.py:987 -> merit_terms.py:524` in v5.1.0).  Now use the `np.zeros((), dtype=...)` pattern.  **Structural pin (new meta-pin):**':
        'records a past citation refresh (X -> Y); the numbers are history',
    '`optimize/core.py:3032` -> `optimize/wrapper_merits.py:955`':
        'records a past citation refresh (X -> Y); the numbers are history',
    '(`_ZERO_APERTURE_MASK` branch); `optimize/core.py:987` ->':
        'records a past citation refresh (X -> Y); the numbers are history',
    'from :524); `optimize/core.py:2044-2054` ->':
        'records a past citation refresh (X -> Y); the numbers are history',
    '`optimize/context.py:74-84` (sentinel class block).':
        'records a past citation refresh (X -> Y); the numbers are history',
    '`optimize/core.py:2790-2795` \u2192 `:2905` (branch) + `:2034`':
        'records a past citation refresh (X -> Y); the numbers are history',
    '`V[a]` convention).  Dead `operators.py:556-577` reference':
        'names a reference that no longer exists, as such (operators.py is gone)',
}

#: Files SPLIT by a release: a citation in that release's block or an older
#: one names the file as it stood then, and a number past the end of today's
#: file names lines that moved into other modules.  Such endpoints are
#: reported as historical, not as "NEEDS A HUMAN".  path -> last version.
HISTORICAL_SPLITS = {
    # the monolithic optimizer module, split into driver / merits / ... at 5.1.0
    'lumenairy/optimize/core.py': '5.1.0',
    # the lens kernels moved into _lens_kernels.py at 5.2.0
    'lumenairy/elements/lenses.py': '5.2.0',
}

#: Blocks whose citations a human has READ against the code (2026-12 defect
#: follow-up: every citation of 5.47.0).  Everywhere else this tool can only
#: say that a citation still names the line it named at the base -- that the
#: line has not MOVED -- not that it is the right line; a re-anchoring there
#: is reported as "followed by content, unread" (the 2026-12 reading of a
#: sample of older citations found about half pointing at unrelated lines).
READ_BLOCKS = ('[5.47.0]',)
UNREAD_LABEL = 'followed by content, UNREAD: not read against the code'

#: What the last ``reanchor`` run classified instead of noting:
#: ``(kind, text)`` with kind 'historical', 'narrative' or 'removed'.
CLASSIFIED = []


def _version_of_heading(line):
    m = re.match(r'^## \[(\d+(?:\.\d+)*)\]', line)
    return _version_tuple(m.group(1)) if m else None


def _check_pinned_line(line, pins, label):
    """``(new_line, changed, notes)`` for a REWRITTEN line's citations."""
    toks = list(CITE_RE.finditer(line))
    ends_per_tok = []
    for cm in toks:
        t = cm.group(0)
        nums = t[2:-1] if t.startswith('`') else t.rsplit(':', 1)[1]
        ends_per_tok.append([int(x) for x in nums.split('-')])
    n_ends = sum(len(e) for e in ends_per_tok)
    if n_ends != len(pins):
        return line, [], [f'rewritten line has {n_ends} citation endpoints '
                          f'but {len(pins)} pins -- NEEDS A HUMAN: '
                          f'{label[:70]!r}']
    out, pos, k, changed, notes = [], 0, 0, [], []
    for cm, ends in zip(toks, ends_per_tok):
        out.append(line[pos:cm.start()])
        pos = cm.end()
        new = []
        for e in ends:
            path, content, owner = pins[k]
            k += 1
            hits = _locate_pinned(path, content, owner)
            if len(hits) != 1:
                notes.append(f'{cm.group(0)}: pinned content of a rewritten '
                             f'line found {len(hits)} times under {owner!r} '
                             f'in {path} -- NEEDS A HUMAN')
                hits = [e]
            new.append(hits[0])
        t = cm.group(0)
        head = t[:2] if t.startswith('`') else t.rsplit(':', 1)[0] + ':'
        rep = head + '-'.join(map(str, new)) + ('`' if t.startswith('`') else '')
        if rep != t:
            changed.append(f'{t} -> {rep}  [rewritten line, pinned]')
        out.append(rep)
    out.append(line[pos:])
    return ''.join(out), changed, notes


def _new_number(tok, path, elsewhere, base, line=''):
    """``(replacement_token, how)`` for one citation, or ``(None, why)``."""
    if tok.startswith('`'):                       # bare sibling ``:N`` / ``:N-M``
        tail, ends = None, [int(p) for p in tok[2:-1].split('-')]
    else:
        tail, nums = tok.rsplit(':', 1)
        ends = [int(p) for p in nums.split('-')]
    fixed = [_corrected_at_base(path, n, base, line) for n in ends]
    if any(f is not None for f in fixed):
        # A citation the base itself had wrong: its corrected target is the
        # ONLY acceptable answer, never the base content it used to name.
        if all(f is not None and f[0] is not None for f in fixed):
            nums = '-'.join(str(f[0]) for f in fixed)
            return (f'`:{nums}`' if tail is None else f'{tail}:{nums}'), \
                fixed[0][1]
        bad = next(i for i, f in enumerate(fixed)
                   if f is None or f[0] is None)
        why = ('no correction recorded for this endpoint while the other '
               'has one' if fixed[bad] is None else fixed[bad][1])
        return None, f'endpoint {ends[bad]}: {why}'
    got = [anchor_one(path, n, base) for n in ends]
    if all(g[0] is not None for g in got):
        nums = '-'.join(str(g[0]) for g in got)
        return (f'`:{nums}`' if tail is None else f'{tail}:{nums}'), got[0][1]
    for dest in elsewhere:
        alt = [anchor_one(path, n, base, target=dest) for n in ends]
        if all(a[0] is not None for a in alt):
            nums = '-'.join(str(a[0]) for a in alt)
            return (f'`:{nums}`' if tail is None else f'{dest}:{nums}'), \
                f'moved, {alt[0][1]}'
    edited = [_edited_in_place(path, n, base) for n in ends]
    if all(e[0] is not None for e in edited):
        nums = '-'.join(str(e[0]) for e in edited)
        return (f'`:{nums}`' if tail is None else f'{tail}:{nums}'),             edited[0][1]
    bad = next(i for i, g in enumerate(got) if g[0] is None)
    return None, f'endpoint {ends[bad]} {got[bad][1]}'


#: a line that opens a new paragraph for bare-sibling attribution: blank, a
#: heading, or a list item (``*``, ``-``, ``+`` or ``1.``).
_PARA_RE = re.compile(r'^\s*(?:$|#|[*+-]\s|\d+[.)]\s)')


#: a citation range written with an EN DASH (``hfpi.py:1957\u20131971``):
#: the patterns read only its first number, so the second was never checked.
_EN_DASH_RANGE = re.compile('(\\.py:\\d+|`:\\d+)\u2013(\\d+)')


def _norm_dash(line):
    """A citation range's en dash read as a hyphen (citation tokens only)."""
    return _EN_DASH_RANGE.sub(r'\1-\2', line)


def _starts_paragraph(line):
    """True when ``line`` ends the previous paragraph's citation context."""
    return bool(_PARA_RE.match(line))


def attribute_owners(text_lines):
    """Per line: ``(toks, owners, ownerless)`` for every line of ``text_lines``.

    ``toks`` are the line's citations (``CITE_RE``), ``owners`` the ``OWNED``
    key each one is attributed to (None for a file outside the remit), and
    ``ownerless`` the bare siblings that have NO ``path.py:N`` before them in
    their paragraph.  A ``path.py:N`` owns itself; a bare ``:N`` / ``:N-M``
    belongs to the last ``path.py:N`` before it in the same paragraph, on its
    own line or an earlier one (see the module docstring).
    """
    out = []
    # ``seen``: a ``path.py:N`` was read in this paragraph at all; ``last``:
    # its OWNED key (None for a file outside the remit).
    seen, last = False, None
    for line in text_lines:
        if _starts_paragraph(line):
            seen, last = False, None
        toks = CITE_RE.findall(line)
        owners, ownerless = [], []
        for t in toks:
            if not t.startswith('`'):
                seen, last = True, owner_of(t.rsplit(':', 1)[0])
            elif not seen:
                ownerless.append(t)
            owners.append(last)
        out.append((toks, owners, ownerless))
    return out


def reanchor(base=DEFAULT_BASE, block=None, current_text=None, base_text=None):
    """Return ``(new_changelog_text, changed, notes)``.

    Pure: writes nothing.  ``changed`` is the list of re-anchorings the current
    file still needs; an empty ``changed`` with an empty ``notes`` IS the
    CONTENT check -- every owned citation names the line whose content the base
    commit's citation named.  That is the statement V18 does not make: V18 asks
    whether the cited line is non-trivial, this asks whether it is the RIGHT
    line.  ``current_text`` replaces the working copy's CHANGELOG and
    ``base_text`` the base's (for tests, and for checking another revision's
    text against the same base); the cited FILES are still read through
    :func:`lines`.

    REPEATED SENTENCES.  A block can hold the same citing sentence more than
    once (the 5.47.0 block carries three copies of several carrier paragraphs,
    each with its own numbers).  Their skeletons are equal, so the line a base
    sentence lives on today is not unique, and this tool used to skip every
    such line without a word -- 29 citing lines of the 5.47.0 block were
    never checked.  With ``block`` given, the current text is searched only
    inside the same block, and the k-th base occurrence of a skeleton is
    matched with the k-th current occurrence (the block's order is the
    sentences' identity).  When the two counts differ the pairing is not
    known, and that is a "NEEDS A HUMAN" note, not a silent skip.
    """
    cl = REPO / 'CHANGELOG.md'
    txt = (cl.read_text(encoding='utf-8') if current_text is None
           else current_text)
    before = (subprocess.run(['git', 'show', f'{base}:CHANGELOG.md'], cwd=REPO,
                             capture_output=True, text=True,
                             encoding='utf-8').stdout
              if base_text is None else base_text)
    if not before:
        raise SystemExit(f"git show {base}:CHANGELOG.md produced nothing")
    lo, hi = (0, len(before)) if block is None else _block_span(before, block)
    base_lines = [_norm_dash(ln) for ln in before[lo:hi].splitlines()]
    cur_lines = [_norm_dash(ln) for ln in txt.splitlines()]
    if block is None:
        c_first, c_last = 0, len(cur_lines)
    else:
        c_lo, c_hi = _block_span(txt, block)
        c_first = txt.count('\n', 0, c_lo)
        c_last = c_first + len(txt[c_lo:c_hi].splitlines())
    index = {}
    for i in range(c_first, c_last):
        index.setdefault(skeleton(cur_lines[i]), []).append(i)
    base_count = {}
    for bl in base_lines:
        if CITE_RE.search(bl):
            sk = skeleton(bl)
            base_count[sk] = base_count.get(sk, 0) + 1
    occurrence = {}
    used = set()
    changed, notes = [], []
    del CLASSIFIED[:]
    pinned = str(base).startswith(CORRECTED_BASE[:7])
    rewritten = REWRITTEN if pinned else {}
    narrative = NARRATIVE if pinned else {}
    # A rewritten or removed base line takes no part in the skeleton pairing.
    for bl in base_lines:
        if (bl.strip() in rewritten or bl.strip() in narrative) \
                and CITE_RE.search(bl):
            base_count[skeleton(bl)] -= 1
    version = None
    blockname = block
    for bline, (toks, owners, ownerless) in zip(base_lines,
                                                attribute_owners(base_lines)):
        version = _version_of_heading(bline) or version
        if bline.startswith('## ['):
            blockname = bline[3:].split(']')[0] + ']'
        key = bline.strip()
        if key in rewritten:
            cur_text, _why, pins = rewritten[key]
            if cur_text is None:
                CLASSIFIED.append(('removed', key))
                continue
            # matched by skeleton, so a wrong NUMBER on the rewritten line
            # is reported as a change rather than as a missing line
            cur_sk = skeleton(cur_text)
            hits = [i for i in range(c_first, c_last)
                    if skeleton(cur_lines[i].strip()) == cur_sk
                    and i not in used]
            if len(hits) != 1:
                notes.append(f'a registered rewrite was found {len(hits)} '
                             f'times in the current text -- NEEDS A HUMAN: '
                             f'{cur_text[:70]!r}')
                continue
            used.add(hits[0])
            ind = cur_lines[hits[0]][:len(cur_lines[hits[0]])
                                     - len(cur_lines[hits[0]].lstrip())]
            new_line, ch, nt = _check_pinned_line(
                cur_lines[hits[0]].strip(), pins, cur_text)
            cur_lines[hits[0]] = ind + new_line
            changed.extend(ch)
            notes.extend(nt)
            continue
        if key in narrative:
            # history, not a pointer: never checked, never renumbered
            CLASSIFIED.append(('narrative', key))
            continue
        for t, o in zip(toks, owners):
            if o is None and not t.startswith('`'):
                kind = tail_status(t.rsplit(':', 1)[0])[0]
                if kind in ('missing', 'ambiguous'):
                    notes.append(
                        f'{t}: the file is {"named by more than one shipped module" if kind == "ambiguous" else "not in the repository"}'
                        f', so it cannot be checked -- NEEDS A HUMAN: '
                        f'{bline.strip()[:70]!r}')
        for t in ownerless:
            notes.append(f'{t}: a bare citation with no file named before '
                         f'it in its paragraph, so it cannot be checked '
                         f'-- NEEDS A HUMAN (name the file): '
                         f'{bline.strip()[:70]!r}')
        if not toks:
            continue
        # Every citing line advances its skeleton's occurrence count, owned
        # or not, so the k-th pairing below matches base_count's counting.
        sk = skeleton(bline)
        k = occurrence.get(sk, 0)
        occurrence[sk] = k + 1
        if not any(o for o in owners):
            continue
        cands = index.get(sk, [])
        if not cands:
            notes.append(f'the citing sentence moved or was rewritten, so '
                         f'its citations cannot be checked -- NEEDS A '
                         f'HUMAN: {bline.strip()[:70]!r}')
            continue
        if len(cands) != base_count.get(sk, 0):
            if k == 0:
                notes.append(f'the citing sentence occurs {base_count[sk]} '
                             f'time(s) at the base and {len(cands)} now, so '
                             f'which copy is which is not known and none is '
                             f'checked -- NEEDS A HUMAN: '
                             f'{bline.strip()[:70]!r}')
            continue
        tgt = cands[k]
        if tgt in used:
            continue
        used.add(tgt)
        out, pos = [], 0
        line = cur_lines[tgt]
        for cm, tok, owner in zip(CITE_RE.finditer(line), toks, owners):
            out.append(line[pos:cm.start()])
            pos = cm.end()
            if owner is None:
                out.append(cm.group(0))
                continue
            path, elsewhere = OWNED[owner]
            rep, how = _new_number(tok, path, elsewhere, base, bline)
            split = HISTORICAL_SPLITS.get(path)
            if (rep is None and 'beyond the base file' in how and pinned
                    and split and version is not None
                    and version <= _version_tuple(split)):
                CLASSIFIED.append(('historical', f'{tok} ({path}, '
                                   f'split at {split})'))
                out.append(cm.group(0))
                continue
            if rep is None:
                notes.append(f'{tok}: {how} -- NEEDS A HUMAN')
                out.append(cm.group(0))
                continue
            if rep != cm.group(0):
                unread = (blockname not in READ_BLOCKS
                          and not how.startswith('corrected at base'))
                changed.append(f'{cm.group(0)} -> {rep}  [{how}'
                               + (f', was {tok} at {base[:8]}'
                                  if tok != cm.group(0) else '')
                               + (f'; {UNREAD_LABEL}' if unread else '')
                               + ']')
            out.append(rep)
        out.append(line[pos:])
        cur_lines[tgt] = ''.join(out)
    end = '\n' if txt.endswith('\n') else ''
    return '\n'.join(cur_lines) + end, changed, notes


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--check', action='store_true',
                    help='report only; write nothing')
    ap.add_argument('--base', default=DEFAULT_BASE,
                    help=f'commit whose CHANGELOG line numbers are the '
                         f'"before" (default {DEFAULT_BASE})')
    ap.add_argument('--block', default=None,
                    help="restrict to one '## [version]' block, e.g. '[5.47.0]'")
    args = ap.parse_args(argv)
    cl = REPO / 'CHANGELOG.md'
    # Preserve the working tree's OWN line endings.  On a core.autocrlf=true
    # checkout CHANGELOG.md is CRLF, and a blanket newline='\n' write rewrote
    # every line of it -- invisible to ``git diff`` (which normalises) and
    # visible to every byte-level tool that reads the working copy.
    raw = cl.read_bytes()
    eol = '\r\n' if raw.count(b'\r\n') * 2 > raw.count(b'\n') else '\n'
    txt, changed, notes = reanchor(base=args.base, block=args.block)
    if not args.check:
        cl.write_bytes(txt.replace('\n', eol).encode('utf-8'))
    for c in changed:
        print('  ' + c)
    n_unread = sum(1 for c in changed if UNREAD_LABEL in c)
    print(f'{len(changed)} re-anchored'
          + (f' ({n_unread} of them {UNREAD_LABEL})' if n_unread else '')
          + ('  (--check: nothing written)' if args.check else ''))
    for n in notes:
        print('  !! ' + n)
    if CLASSIFIED:
        kinds = sorted({k for k, _ in CLASSIFIED})
        print('  classified, not checked: ' + ', '.join(
            f'{sum(1 for k, _ in CLASSIFIED if k == kd)} {kd}' for kd in kinds))
    # D7: an EDITED_IN_PLACE entry that REFUSED is the single most
    # important thing this tool can say -- it means a cited line is at its
    # coordinate but is no longer the content the release claims -- so it
    # is printed with BOTH lines rather than folded into a bare
    # "NEEDS A HUMAN".
    for r in EDITED_IN_PLACE_REFUSALS:
        print(f"  !! EDITED_IN_PLACE refused {r['path']}:{r['base_num']} "
              f"-> :{r['new_num']}  ({r['reason']})")
        print(f"       because {r['why']}")
        print(f"       base line  : {r['base_line']}")
        print(f"       found line : {r['found_line']}")
    if args.check:
        return 1 if (changed or notes or EDITED_IN_PLACE_REFUSALS) else 0
    return 1 if (notes or EDITED_IN_PLACE_REFUSALS) else 0


if __name__ == '__main__':
    raise SystemExit(main())
