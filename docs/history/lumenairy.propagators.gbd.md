<!-- lumenairy-history-doc
module: lumenairy/propagators/gbd.py
ast_sha256: bb7f79da8bdbb855b92e95d8e0cc11426afd213df251a8ad259c845cfcd45c2f
token_sha256: 23fdcfd56b4787e2325bb0c418af7cd25229a282c140807eb731b1ded8249bc6
pre_relocation_lines: 3845
recorded_by: WP-A17 SWEEP-4 (audit AUDIT_ADVERSARIAL_EXHAUSTIVE_2026_09_11, finding P2-4 / sec. 14 V6)
checker: tests/unit/test_audit2609_a17_history_relocation.py
re_recorded: 2026-09-13 -- WP-B7 (audit AUDIT_ADVERSARIAL_EXHAUSTIVE_2026_09_11, WP-A4 sec. 6 items 3-8 + VERIFY-B1 F1/F2): the Y4 fused basis evaluation and hoisted Newton factor, the aberration_tensor mode/waist caches, the S6 gate's k1-slope statistic and mean-plus-spread chart sizing, the JAX screen's chief-ray displacement term, and the S9 FFT kernel clip
re_recorded: 2026-09-14 -- Wave-5 item D (CI run 34914295323): DIGEST-SCHEME change, not a code change -- token_fingerprint now feeds an f-string to the digest as ONE STRING record holding its exact source text instead of the running tokenizer's FSTRING_START/FSTRING_MIDDLE/FSTRING_END run, so the recorded value is a property of the file rather than of the interpreter that read it; PEP 701 made CPython 3.12 tokenize f-strings differently from 3.11, these digests were recorded on 3.12+, and all five py3.11 CI shards read a different token_sha256 for byte-identical sources (110 of 123 documents, measured).  The module source is unchanged and ast_sha256 is unchanged.
re_recorded: 2026-09-14 -- Wave 5 item D (handoff 4.6, the interpreter crash): the dense reconstruction's chunk sizing reads DENSE_MEM_BUDGET_ACCOUNTING.  The shipped 16 B per cell-column under-counts the loop's live working set by 4.5-6.0x (measured 72.0-96.8 B/cell-col by tracemalloc over a 64/128/192/256 ladder; a 512 MB budget peaked at 3073 MB), so mem_budget_mb was not a bound.  The honest constant is added beside it and the switch DEFAULTS TO 'legacy', which is byte-identical: correcting the constant moves the chunk boundary and therefore the summation order.  The flip is a decision reserved for the maintainer.
re_recorded: 2026-09-15 -- WP-B12b: the per-surface beamlet image leg consumes the shared exit-vertex projection (reference='exit_vertex') and the in-line conic-sag copy is deleted
re_recorded: 2026-09-19 -- merge of the WP-B12b chain into wave5/audit-leftovers: the shared exit-vertex projection lands beside WP-B14's DENSE_MEM_BUDGET_ACCOUNTING code and item E's D3 scope note in one tree; the GBD branch was cut before WP-B14, so its recorded AST lacked that code (both sides' re_recorded lines kept)
re_recorded: 2026-09-19 -- VERIFY-WP-B12b D-5/D-4 round 2: the local branch of apply_prescription_persurface_to_beamlets now refuses an immersed exit medium (through the shared fga._require_non_immersed_exit, one tolerance definition) and a mirror-terminated prescription (_require_forward_going_local_exit, with _last_optical_surface); two new module-level helpers and two guard statements at the local branch.  No served prescription changes: shipped fields are byte-identical archive-to-archive.
re_recorded: 2026-09-19 -- VERIFY-WP-B12b D-5/D-4 round 2: the local branch of apply_prescription_persurface_to_beamlets refuses an immersed exit medium (through the shared fga._require_non_immersed_exit, one tolerance definition) and a mirror-terminated prescription (_require_forward_going_local_exit, with _last_optical_surface).  The mirror refusal's message quotes the round-2 re-measurement (validation/probe_wp_b12b_round2/probe_r5_mirror.py) rather than a single quadrature-dependent ratio.  No served prescription changes: shipped fields are byte-identical archive-to-archive.
re_recorded: 2026-09-20 -- WP-C5 item 2 (ledger 1.8): DENSE_MEM_BUDGET_ACCOUNTING defaults to 'measured'; _DENSE_FIXED_CELL_BYTES = 48.0 and _dense_budget_floor_bytes(Ny, Nx) are added beside the two chunk constants (both derived by fitting the loop's tracemalloc peak against the chunk, fixed 48.551 B/cell and c 96.000 B/cell-col, worst deviation 5.8e-07 at N = 512); the dense path validates the mode instead of falling through to 'legacy', and warns with the floor and both mitigations where the budget cannot be met at all.  'legacy' stays byte-identical to 5.48.x (24 of 24 explicit-mode digests identical archive-to-archive on both builds)
re_recorded: 2026-10-03 -- 5.50.0 removal: gbd_asm_gouy_phase, gbd_field_to_asm and asm_field_to_gbd (no-op converters deprecated in 5.46, audit S5; horizon 5.48 slipped once to 5.50) are deleted with the now-unused warn_deprecated_alias import; match_global_phase was never deprecated and is unchanged; converge_gbd_sampling's comment and docstring no longer describe the pre-S5 Gouy convention.  converge_gbd_sampling and match_global_phase outputs byte-identical before/after on both builds
re_recorded: 2026-12-05 -- inherited drift: GBD Husimi launch-direction fix (fix/fastpath-field-curvature 2c24bd48) changed the module without re-recording; no code change in this commit
re_recorded: 2026-12-05 -- Husimi launch direction from wrapping-safe phase increments (_local_wavevector) instead of Im(grad E / E)
re_recorded: 2026-12-05 -- refactor 1b, conventions audit: field-kind guard on the two focus readouts (#4), odd-N refusal in the tangent-facet remap and one pixel-centre convention in the fga estimators (#11), dy honoured by the GBD sampling helpers (#16)
re_recorded: 2026-12-05 -- refactor 1c: public entry point(s) record a numerics fingerprint with their internal resolutions (review F11); values unchanged
re_recorded: 2026-12-05 -- merge of the integration head (numerics record 1c, config-block order, stationary-phase launch slope span and beam fit disc, GPU ring on host) into refactor 1b
re_recorded: 2026-12-13 -- refactor stage 2, one local-direction estimator: every local direction / wavevector / curvature reading off a sampled field goes through lumenairy._math.local_direction (angle form, each axis on its own pitch); the biased central-difference forms and the y-with-x-pitch and half-pixel-offset copies are replaced; see the CHANGELOG entry and validation/refactor/direction_estimator_table.py
re_recorded: 2026-12-14 -- the mean input tilt reads the local-momentum mean of the one direction estimator (kind='momentum'): the angle-form mean over-read beam pairs across interference nulls (83x on a 1e-3 imbalanced pair)
re_recorded: 2026-12-28 -- the GBD entries refuse non-finite inputs and arguments; the crossing-beam guard refuses or warns on several congruences, names measured remedies (elements, not routers) and raises a GuardRefusal
-->

# Version history -- `lumenairy/propagators/gbd.py`

This file holds the version-history narrative that used to live in
`lumenairy/propagators/gbd.py` -- the "vX.Y (audit Z): pre-fix this did A, which was
wrong because B, now it does C" blocks, the comments that corrected earlier
comments, and the per-release chronologies that had accumulated on constants
whose CURRENT value is what the source now states.  Each block is reproduced
**verbatim** under the source line it came from in the pre-relocation file, so
`git log -S` on any phrase here still lands on the commit that wrote it.

What did NOT move: the measured derivations of this module's live
constants and defaults (`docs/TESTING_STANDARDS.md` S5) -- the beamlet-count /
waist sizing tables, the `sample_step` convergence recommender's own
measurements, the analytic-vs-FD Jacobian agreement figures, and the
truncation-free `'auto'` selection argument.  The live deprecation statements
(`output_grid`, `wavelength` on the recommender) stayed as statements about
what a caller should pass now.


Nothing the interpreter executes changed in the move.  The header above records
the SHA-256 of (a) the module's AST with every docstring removed and source
positions ignored, and (b) its `tokenize` stream reduced to NAME/OP/NUMBER/
STRING with comments and docstrings dropped -- both taken from the file as it
stood BEFORE the relocation.  `tests/unit/test_audit2609_a17_history_relocation.py`
re-computes both from the live file on every run, so an edit that changes
behaviour while claiming to be history-only fails there.

Where the rationale is load-bearing for what the code does NOW, the source keeps
a condensed why-comment plus a pointer to this file; those are noted per block
below as *Left in the source*.

## Contents

| original line | site | what the block records |
|---|---|---|
| L192-200 | the ``output_grid`` / ``output_shape`` banner | "Pre-v5.2 the sub-propagators below interpreted ``output_grid`` as ``(Ny, Nx)``" and which release renamed what |
| L463-470 | the beamlet launch grid | "switch from cell-centred ... to pixel-centred" and "prior to this fix a coherent self-roundtrip walked the beamlet centres half a pixel" |
| L962-968 | the axial-phase sign in the beamlet transfer | "Pre-4.9 ``abs(t)`` accidentally took the complex conjugate of the axial phase on back-propagation" |
| L1030-1035 | the thin-lens kick on a beamlet bundle | "Pre-4.10.2 subtracted x/f directly from L" |
| L1361-1366 | the per-beamlet tilt ramp | "Pre-4.10 omitted this ramp" and what that cost |
| L1375-1388 | the fused-exponential reduction | "v4.13.1 perf: fuse the two ``xp.exp`` calls into one ... where pre-v4.13.1 evaluated ... separately" |
| L1419-1429 | the reconstruction phase argument | "The pre-fix ``-0.5*Q`` rendered the complex CONJUGATE of the propagated wavefront curvature" |
| L3195-3215 | the Collins amplitude factor | two stacked defect narratives -- "v5.17.x (P2-30) BEHAVIOUR CHANGE: pre-fix this applied ``Q_new / Q_old``" and "The pre-fix un-conjugated form carried the Gouy / Collins phase with the wrong sign" |
| L3755-3771 | the whole-system-ABCD axial OPL | a two-release narrative -- "Pre-4.11.1 ``axial_opl=`` was never populated" and "4.11.2: the v4.11.1 implementation here was dead-on-arrival" |

---

### L192-200 -- the ``output_grid`` / ``output_shape`` banner -- "Pre-v5.2 the sub-propagators below interpreted ``output_grid`` as ``(Ny, Nx)``" and which release renamed what

*Left in the source:* the two live contracts, which one is canonical, the failure a shape-reading sub-propagator produces, and the deprecation of the legacy kwarg

```text
# v5.2 (AUDIT_V4_13_1 Part 2 P1-A closure): output-grid kwarg semantics
# disambiguation.  Pre-v5.2 the sub-propagators below interpreted
# ``output_grid`` as ``(Ny, Nx)`` (shape only) while the dispatcher's
# ``propagate(output_grid=...)`` contract advertises ``(N_out, dx_out)``.
# The mismatch silently produced wrong-shape output arrays when the
# dispatcher forwarded the kwarg.  v5.2 keeps the dispatcher contract
# as canonical and renames the sub-propagator kwarg to ``output_shape``
# for the shape-only meaning.  The legacy ``output_grid`` kwarg on
# the sub-propagators is preserved with a ``DeprecationWarning``.
```

### L463-470 -- the beamlet launch grid -- "switch from cell-centred ... to pixel-centred" and "prior to this fix a coherent self-roundtrip walked the beamlet centres half a pixel"

*Left in the source:* which convention this grid uses, which siblings share it, and the phase error a cell-centred grid produces

```text
    # v4.12.1 (B1-10): switch from cell-centred `(arange(N) - N/2 + 0.5)*dx`
    # to pixel-centred `(arange(N) - N/2)*dx`, matching the library-wide
    # convention (ASM, Fresnel, RS, sources, ``apply_fresnel_curvature``).
    # ``reconstruct_field_from_beamlets`` (line ~264) already uses the
    # pixel-centred grid, so prior to this fix a coherent self-roundtrip
    # walked the beamlet centres half a pixel relative to the
    # reconstruction grid -- producing a `k_0 * dx / 2 * off-axis` phase
    # error that grew with NA and field angle.
```

### L962-968 -- the axial-phase sign in the beamlet transfer -- "Pre-4.9 ``abs(t)`` accidentally took the complex conjugate of the axial phase on back-propagation"

*Left in the source:* the rule and the failure it prevents, present tense

```text
    # 4.9 fix (audit #2.2): use raw ``t`` (signed) instead of
    # ``abs(t)``.  Under the exp(-iωt) time convention forward
    # propagation by distance z imparts exp(+i·k·z) -- correct for
    # both signs of z.  Pre-4.9 ``abs(t)`` accidentally took the
    # complex conjugate of the axial phase on back-propagation,
    # giving wrong sign on the propagated wavefront.  Forward
    # propagation was unaffected (because abs(positive) == positive).
```

### L1030-1035 -- the thin-lens kick on a beamlet bundle -- "Pre-4.10.2 subtracted x/f directly from L"

*Left in the source:* the rule -- the kick acts on paraxial SLOPES -- and the measured per-surface error of the direction-cosine form

```text
    # 4.10.2: the thin-lens kick acts on PARAXIAL SLOPES u = L/N, not on
    # direction cosines.  Pre-4.10.2 subtracted x/f directly from L,
    # which is only correct in the small-angle limit (N -> 1).  For
    # moderately non-paraxial bundles (N ~ 0.95-0.99) this introduces
    # a few-percent error per surface; for wide-angle fans the error
    # compounds.  Convert to slope, apply the kick, re-normalise.
```

### L1361-1366 -- the per-beamlet tilt ramp -- "Pre-4.10 omitted this ramp" and what that cost

*Left in the source:* what the ramp is for and when it is a no-op

```text
    # correctly off-chief-ray.  Pre-4.10 omitted this ramp; the
    # focal spot still focused correctly (the chief-ray phase is the
    # same), but off-chief-ray interference patterns and PSF wings
    # were degraded.  When the beamlets bundle was assembled with
    # ``directions = (0, 0)`` (the default for axial-input decompositions)
    # the ramp is zero so this fix is a no-op for that path.
```

### L1375-1388 -- the fused-exponential reduction -- "v4.13.1 perf: fuse the two ``xp.exp`` calls into one ... where pre-v4.13.1 evaluated ... separately"

*Left in the source:* what the fused form is, why it is exact to ulp, and why the einsum reduction replaces the intermediate

```text
    # v4.13.1 perf: fuse the two ``xp.exp`` calls into one (only on the
    # has_dirs branch, where pre-v4.13.1 evaluated ``exp(-i*k*Q*rho2/2)``
    # and ``exp(i*k*tilt)`` separately and multiplied them).  ``exp(A) *
    # exp(B) == exp(A + B)`` analytically; in complex128 the round-off
    # difference is ulp-level (<1e-15 relative) -- well within the
    # propagator accuracy budget.  This roughly halves the per-chunk
    # transcendental cost (exp dominates the inner-loop runtime on
    # moderate grids).  Also switches the per-chunk reduction from
    # ``out + sum(a_b * phase, axis=-1)`` to ``out += einsum('mnk,k->mn',
    # phase, a_b)`` -- the ``a_b * phase`` intermediate is the
    # largest 3-D buffer the loop allocates (chunk * Ny * Nx complex),
    # so dropping it shrinks the working set noticeably for the
    # default chunk_beamlets=4096 and saves one big allocation per
    # chunk on numpy.
```

### L1419-1429 -- the reconstruction phase argument -- "The pre-fix ``-0.5*Q`` rendered the complex CONJUGATE of the propagated wavefront curvature"

*Left in the source:* the convention chain, the trap, and why no intensity/focus test catches it

```text
            # Fused phase argument.  v5.4.6 (audit F-1): the stored Q uses
            # the engineering 1/q parameterisation (q_code = conj(q_physics));
            # the reconstructed FIELD must be expressed in the library's
            # exp(-i omega t) / forward exp(+ikz) convention, i.e. the
            # transverse curvature is exp(+i k rho^2 / (2 q_physics)) =
            # exp(+0.5j k conj(Q) rho^2).  The pre-fix ``-0.5*Q`` rendered the
            # complex CONJUGATE of the propagated wavefront curvature (the
            # |E| envelope and waist are sign-blind, so intensity/focus tests
            # never caught it).  conj(Q) has the same Im part, so the Gaussian
            # decay and the on-axis-waist (Re(Q)=0) reconstruction are
            # unchanged; only the off-waist phase sign is corrected.
```

### L3195-3215 -- the Collins amplitude factor -- two stacked defect narratives -- "v5.17.x (P2-30) BEHAVIOUR CHANGE: pre-fix this applied ``Q_new / Q_old``" and "The pre-fix un-conjugated form carried the Gouy / Collins phase with the wrong sign"

*Left in the source:* the factor, and both ways of getting it wrong stated as hazards with their measured consequences

```text
    # v5.17.x (P2-30) BEHAVIOUR CHANGE: pre-fix this applied
    # ``Q_new / Q_old`` = ``q_in / q_out`` = (C*q_in + D)/(A + B*Q_in),
    # i.e. the Collins factor times a spurious ``(C*q_in + D)``.  For any
    # focusing system (C != 0) that factor has non-unit modulus, so the
    # single-ABCD path disagreed with the sequential per-leg path
    # (``propagate_beamlets_freespace`` + ``apply_thin_lens_to_beamlets``
    # compose exactly to exp(ikL)/(A + B*Q_in), verified to 1e-15) in
    # both amplitude and piston phase -- e.g. a t1=20mm -> f=50mm ->
    # t2=30mm system came out |C*q_in+D| = 0.60x low in field amplitude
    # (0.36x in intensity) with a wrong piston, defeating the v4.11.1
    # axial_opl coherent-superposition fix.  Free-space-only ABCD (C=0,
    # D=1) is unchanged.  ``Q`` here is the module's engineering 1/q
    # parameterisation (Q = 1/q_code, q_code = conj(q_physics)); ABCD
    # elements are real so the Collins factor commutes with that
    # convention.
    # S5 (audit): the Collins amplitude is ``1/(A + B/q_phys)``; with the
    # module's engineering ``Q = 1/q_code = 1/conj(q_phys)`` and REAL ABCD
    # elements that is ``conj(1/(A + B Q))``.  The pre-fix un-conjugated form
    # carried the Gouy / Collins phase with the wrong sign -- near-global (and
    # therefore nearly invisible) at a lens exit plane, but not at
    # ``output_plane_distance != 0`` nor in any coherent combination.
```

### L3755-3771 -- the whole-system-ABCD axial OPL -- a two-release narrative -- "Pre-4.11.1 ``axial_opl=`` was never populated" and "4.11.2: the v4.11.1 implementation here was dead-on-arrival"

*Left in the source:* what the axial OPL is, which plane it reaches, what a missing one costs, and the dataclass-vs-dict trap the bare `except` hides

```text
    # 4.11.1 (H-AS-1): compute the axial OPL = sum_k n_k * t_k across
    # every glass/air segment of the prescription, out to the EXIT VERTEX
    # (this whole-system-ABCD path reconstructs THERE -- it does NOT add a
    # BFL / image-plane leg; that leg belongs to the per_surface=True
    # z_image path).  Pre-4.11.1 ``axial_opl=`` was never populated so the
    # per-beamlet
    # complex envelope lacked the system's axial phase reference and
    # multi-prescription reconstructions had the wrong piston relative
    # to ASM / Fresnel cross-checks.
    #
    # 4.11.2: the v4.11.1 implementation here was dead-on-arrival:
    # ``surfaces_from_prescription`` returns ``List[Surface]`` (Surface
    # is a @dataclass, not a dict), so ``_s.get('thickness', 0.0)``
    # raised AttributeError on the first iteration -- silently swallowed
    # by the surrounding bare ``except Exception`` and ``axial_opl``
    # always defaulted to None.  Switched to attribute access on the
    # Surface dataclass.  Caught by AUDIT_ROUND3_2026_05_16.md (CRIT-8).
```

## Removed in 5.50.0 -- the three GBD <-> ASM converters (deprecated 5.46, audit S5)

*Not a relocation block: a record of code that was DELETED.*  The functions
`gbd_asm_gouy_phase`, `gbd_field_to_asm` and `asm_field_to_gbd` existed to
compensate a global phase between a GBD free-space field and the
angular-spectrum field of the same beam.  Audit S5 (5.46.0) showed that phase
was the beamlet Gouy phase applied with the wrong sign by
`propagate_beamlets_freespace` (`Q_new/Q_old` where the engineering-`Q`
convention needs `conj(Q_new/Q_old)`), fixed it, and turned the three functions
into warned no-ops (`0.0` and the identity) with `version_removed='5.48'`.  The
5.48.0 release slipped the horizon once to 5.50 through
`_deprecation.REMOVAL_SCHEDULE = {'5.48': '5.50'}`; 5.50.0 deleted the three
functions, their re-exports from `lumenairy.propagators` and `lumenairy`, the
now-unused `warn_deprecated_alias` import, and the registry entry.

`match_global_phase` was NOT part of the deprecation (the 5.48.0 slip text
misnamed it in place of `gbd_asm_gouy_phase`).  It is the replacement the 5.46
notes point to and stays public and unchanged, including its internal use in
`converge_gbd_sampling`.  That internal call is load-bearing for a supplied
`reference=` (MEASURED 2026-10-03 on a 64x64 Gaussian test field: with a 1 rad
global offset on the reference, the overlap-1.0 score is 2.75e-02 with the
reconciliation and 0.95 without it; against the ASM oracle the residual global
phase is 3.0e-07 rad and the scores agree to 4 digits).
`converge_gbd_sampling`'s comment and docstring were reworded in the same change
because they still described the pre-S5 width-dependent Gouy "convention".

*Left in the source:* a present-tense comment at the old site stating that a
GBD free-space field matches ASM in absolute phase and that
`match_global_phase` is the global-phase primitive.

The signatures and deprecation notes as they stood in 5.49.0 (excerpted: bodies and the rest of each docstring omitted):

```text
def gbd_asm_gouy_phase(z: float, wavelength: float, dx: float,
                       waist_factor: float = 1.0) -> float:
    """DEPRECATED, returns ``0.0``: there is no GBD-vs-ASM Gouy offset.

    .. deprecated:: 5.46
       The offset this function returned was a BUG in
       :func:`propagate_beamlets_freespace`, not a convention.  It is fixed
       (audit S5); this function, :func:`gbd_field_to_asm` and
       :func:`asm_field_to_gbd` are now no-ops and will be removed.  Delete
       the call -- a GBD free-space field already matches
       :func:`~lumenairy.propagators.asm.angular_spectrum_propagate` in
       absolute phase.  For the general, propagator-agnostic case use
       :func:`match_global_phase`.

def gbd_field_to_asm(E: np.ndarray, *, z: float, wavelength: float, dx: float,
                     waist_factor: float = 1.0) -> np.ndarray:
    """DEPRECATED no-op: returns ``E`` unchanged.

    .. deprecated:: 5.46
       GBD and ASM free-space fields already agree in absolute phase -- audit
       S5 fixed the conjugated Gouy / Collins amplitude that made them
       differ, so this conversion is the identity.  Delete the call.

def asm_field_to_gbd(E: np.ndarray, *, z: float, wavelength: float, dx: float,
                     waist_factor: float = 1.0) -> np.ndarray:
    """DEPRECATED no-op: returns ``E`` unchanged.

    .. deprecated:: 5.46
       The inverse of :func:`gbd_field_to_asm`, and equally unnecessary since
       audit S5 -- the two "conventions" are one convention.
```
