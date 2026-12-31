<!-- lumenairy-history-doc
module: lumenairy/elements/lenses_maslov.py
ast_sha256: 00bddc187c3b0f5e34114691cb48284f5bd0edfe3f56fcd4dad0d6af344bfce5
token_sha256: a2a4706badc5fce7a8d128118170986511c6b686b6c6d81f7e7047218e75e4d6
pre_relocation_lines: 4484
recorded_by: WP-A17 SWEEP-4 (audit AUDIT_ADVERSARIAL_EXHAUSTIVE_2026_09_11, finding P2-4 / sec. 14 V6)
checker: tests/unit/test_audit2609_a17_history_relocation.py
re_recorded: 2026-09-12 -- ruff isort combine-as-imports (pyproject.toml, WP-A16 recommendation): aliased import statements from the same module merged into one; the set of bound names is unchanged
re_recorded: 2026-09-13 -- WP-B1 (audit S6): the two asymptotic evaluators' saddle now carries the input field's fitted local wavevector in its gradient and Hessian, with a flatness gate, a fit-residual fallback and an A/B seam
re_recorded: 2026-09-13 -- WP-B1 follow-up: input_wavevector_saddle= becomes a per-call keyword now that lens_config.KWARG_ONLY classifies it; the module seam stays as its process default
re_recorded: 2026-09-13 -- VERIFY-B1: the S6 fallback also gates on the entrance-coordinate fit the k1 term is contracted against (_S1_FIT_RESIDUAL_MAX), and the k1-residual ladder in the source is re-measured
re_recorded: 2026-09-13 -- WP-B7 (audit AUDIT_ADVERSARIAL_EXHAUSTIVE_2026_09_11, WP-A4 sec. 6 items 3-8 + VERIFY-B1 F1/F2): the Y4 fused basis evaluation and hoisted Newton factor, the aberration_tensor mode/waist caches, the S6 gate's k1-slope statistic and mean-plus-spread chart sizing, the JAX screen's chief-ray displacement term, and the S9 FFT kernel clip
re_recorded: 2026-09-13 -- WP-B7: the S6 gate's k1-slope statistic and its initialiser, and the mean-plus-spread pupil-chart sizing
re_recorded: 2026-09-14 -- WP-B11b section 5b, applied by the orchestrator after VERIFY-B7 landed: the eleven warnings are attributed to the caller's frame through _lens_kernels.caller_stacklevel, and _warn_if_aperture_exceeds_grid is taken from the _lens_kernels leaf (the back-edge to lenses carries four names instead of five)
re_recorded: 2026-09-14 -- Wave-5 item D (CI run 34914295323): DIGEST-SCHEME change, not a code change -- token_fingerprint now feeds an f-string to the digest as ONE STRING record holding its exact source text instead of the running tokenizer's FSTRING_START/FSTRING_MIDDLE/FSTRING_END run, so the recorded value is a property of the file rather than of the interpreter that read it; PEP 701 made CPython 3.12 tokenize f-strings differently from 3.11, these digests were recorded on 3.12+, and all five py3.11 CI shards read a different token_sha256 for byte-identical sources (110 of 123 documents, measured).  The module source is unchanged and ast_sha256 is unchanged.
re_recorded: 2026-09-14 -- WP-B11c: _fit_normaliser and _multi_indices_total_degree move to the _lens_kernels leaf and lenses_maslov reads all four of the back-edge's names there, closing the last module-level 2-cycle in the lens family; lenses re-exports both.  Bit-identical (45/45 archive-to-archive hashes, both builds).
re_recorded: 2026-09-15 -- 5.47.0 CI hardening: the input-NA sizing arithmetic extracted into _measured_input_na (one implementation) so the chart-sizing gate compares the driver's own float
re_recorded: 2026-09-15 -- merge of verify/wp-b11c into wave5/audit-leftovers: the WP-B11c moves and the Wave-5 item D digest-scheme change land in one tree (both sides' re_recorded lines kept)
re_recorded: 2026-09-20 -- WP-C2 round 2 (VERIFY-WP-C2 D4): this module's exported internally-tracing entry point(s) take the tracer's own sphere_normal= / renormalize= keywords (default None, which stamps nothing) and forward them verbatim to the trace call, so the pre-WP-C2 arithmetic is one keyword away; 742/742 arrays byte-identical archive to archive on both builds
re_recorded: 2026-12-05 -- refactor 1a: numerics fingerprint instrumentation (records_numerics decorator on public entry points, guard/substitution/resolution notes, FFT backend counters)
re_recorded: 2026-12-05 -- normalize_output default 'power' -> 'none' on apply_real_lens_maslov and apply_real_lens_maslov_vector (conventions audit item 9): no power rescaling unless requested
re_recorded: 2026-12-05 -- record the applied normalize_output, the unscaled power ratio and the scale on every call (scalar incl. the roi= fallback, and the vector wrapper)
re_recorded: 2026-12-06 -- passivity guard on_power_gain (default 'error'): refuse an unscaled output power above 1 + 1e-2 of the input; vector wrapper judges the pair
re_recorded: 2026-12-06 -- numba kernels take cache= from _numba_cache.kernel_cache(): no on-disk cache when no machine-local folder is usable, never the source tree
re_recorded: 2026-12-06 -- merge of refactor/option-c 848d87f8 (numba cache) into refactor/s1-maslov-norm (normalisation records + passivity guard): both sides' re_recorded lines kept
re_recorded: 2026-12-06 -- aperture-spill guard on_aperture_spill (refuse > 1 % of the input power outside the clear aperture, warn > 0.01 %, always recorded); fold_split records the composite power ratio; refused calls record what happened
re_recorded: 2026-12-06 -- Maslov applies the element's entrance clear aperture (power-area-weighted mask on the field the integral samples, removed fraction recorded, entrance_aperture='ignore' for the old behaviour); stops the mask cannot represent keep the spill guard (refuse above 5e-5, measured)
re_recorded: 2026-12-06 -- decentred entrance stop refused outright (the shared ray trace clips semi-diameters about the axis, so it cannot be applied); later-surface stops judged about their own centre and the axis; spill-guard advice corrected
re_recorded: 2026-12-13 -- complex-field interpolation routed through the one resampler (lumenairy._math.field_resample)
re_recorded: 2026-12-13 -- 2-D displaced remap keeps bilinear by default under its own switch; continued extensions are linear
re_recorded: 2026-12-14 -- resampler round 2: per-call on_resample, output references for the resample-back, stop applied after the remap's interpolation
re_recorded: 2026-12-14 -- stage 2 round 2: resample-back gate inline again with the output reference; Maslov upsample covers the fine grid and reads against the output sphere
re_recorded: 2026-12-14 -- stage 2 round 3: resample guard judged on the predicted power deficit for the actual targets; references decided from geometry or the caller, never the field; Maslov input read through the resampler; on_resample at the remaining entry points
re_recorded: 2026-12-14 -- stage 2 round 3: the input read continues the grid by the linear extension and passes the entrance stop to the resampler as keep
re_recorded: 2026-12-14 -- stage 2 round 4: the GPU integrators read the input only through the element's input reader; the bilinear fallbacks are removed
re_recorded: 2026-12-13 -- refactor stage 2, one local-direction estimator: every local direction / wavevector / curvature reading off a sampled field goes through lumenairy._math.local_direction (angle form, each axis on its own pitch); the biased central-difference forms and the y-with-x-pitch and half-pixel-offset copies are replaced; see the CHANGELOG entry and validation/refactor/direction_estimator_table.py
re_recorded: 2026-12-14 -- merge of refactor/stage2 (one local-direction estimator) into the resampler package: both sides' changes kept, both sides' re_recorded lines kept
re_recorded: 2026-12-14 -- stage 2 round 5: the reads of one prepared field that split one logical read are judged together, once per call (one_logical_read)
re_recorded: 2026-12-28 -- non-finite inputs refused at the entry before the trace; chart, stationary-phase and quadrature-count readings recorded (record-only defaults); one input spectrum per call
re_recorded: 2026-12-29 -- pupil chart sized from the kernel when the caller does not size it (four Fresnel widths, automatic count); auto raises the quadrature over the stationary-phase bar up to n_v2_auto_cap; an unconverged saddle is refused; predicted window and band readings
re_recorded: 2026-12-29 -- kernel chart not capped at the grid; kept-saddle warning names the raise and its work
re_recorded: 2026-12-29 -- Maslov element: the stationary-phase reading taken in row-sorted chunks, the kept 'auto' saddle and the device evaluators judged by their saddle share, a stated count kept by 'auto', the chart reading warning by default at a stated count, and the raise notice
re_recorded: 2026-12-29 -- Maslov element: the chart reading records by default at every count (on stated-count calls it missed three fold-split calls over 6e-3)
re_recorded: 2026-12-30 -- Maslov element: the output sampling is chosen from the inputs before the transport (output_subsample='auto'), a refused automatic choice is recomputed on the full grid, and every quadrature over the long-work budget announces its work
re_recorded: 2026-12-30 -- the automatic output sampling's prediction reads the input's content above the coarse band and works in blocks; the chart reading warns by default at a stated count; a configured call records on its own record
re_recorded: 2026-12-30 -- the output-sampling prediction reads zero where a coarse node's input lies outside the sampled field
re_recorded: 2026-12-30 -- the chart reading's bar is set from the stated-count calls; the long-work notice gives the predicted changes when every pixel is kept
re_recorded: 2026-12-30 -- a configured call re-enters the element bound below its record wrapper at import
-->

# Version history -- `lumenairy/elements/lenses_maslov.py`

This file holds the version-history narrative that used to live in
`lumenairy/elements/lenses_maslov.py` -- the "vX.Y (audit Z): pre-fix this did A, which was
wrong because B, now it does C" blocks, the comments that corrected earlier
comments, and the per-release chronologies that had accumulated on constants
whose CURRENT value is what the source now states.  Each block is reproduced
**verbatim** under the source line it came from in the pre-relocation file, so
`git log -S` on any phrase here still lands on the commit that wrote it.

What did NOT move: the measured derivations of the live constants
(`docs/TESTING_STANDARDS.md` S5) -- the `local_quadrature` window geometry's
three-part argument with its 9.1 / 40 % / 8.09e-02 measurements, the
`_GRAM_COND_MAX` conditioning numbers (`rank(A) = 65` of 70, `cond(G) =
6.18e+18`, the 0.869-wave null-space spread), the E-H1 lattice measurement
behind `affine_transform`, and the auto-`poly_order` / auto-`n_v2` ladders.
The public docstring's live migration statements (`fold_split`,
`output_plane_distance`, `normalize_output`, the anamorphic support note) also
stayed.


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
| L1138-1144 | `_tukey_window` docstring | that this window was "formerly written out THREE times" and which two call sites carried the copies |
| L1163-1177 | `_solve_fit` docstring, the Conditioning gate | a docstring retracting its own earlier v5.21 justification ("``A`` is well-conditioned ... so squaring the condition number in ``G`` is safe") |
| L1691-1698 | the mirror-in-surfaces guard | "Pre-fix a hand-built prescription ... would slip past" -- the hazard written as a release note |
| L1920-1926 | the ``stop_index`` validation | "where a negative index used to read as 'non-entrance stop' and a float would have raised a bare TypeError" -- the WP-A2 fix as a note about what the code used to do |
| L2740-2756 | the coarse->fine PHASE upsample | "pre-3.5.6 used line-by-line np.unwrap then cubic zoom" and "3.5.6 fix: ..." -- the change written as a two-release narrative |
| L4183-4188 | the out-of-box sample handling in the v2 integrand | "the pre-fix ``np.clip`` folded every out-of-box sample onto the box edge" |

---

### L1138-1144 -- `_tukey_window` docstring -- that this window was "formerly written out THREE times" and which two call sites carried the copies

*Left in the source:* that this is the one definition, the two formula constants it reproduces, and the bit-identity claim

```text
    This is the ONE definition of the Maslov quadrature window, which was
    formerly written out THREE times -- the ``tukey(n)`` helper in
    :func:`_integrate_quadrature` (which built its own ``linspace(-1, 1, n)``)
    and the ``_tuk(u)`` closure in :func:`_integrate_levin`.  It reproduces both
    former formulas operation-for-operation (``1.0 - alpha`` taper start, the
    ``0.5*(1 + cos(pi*(|u| - (1 - alpha))/alpha))`` roll-off), so every routed
    call is bit-identical."""
```

### L1163-1177 -- `_solve_fit` docstring, the Conditioning gate -- a docstring retracting its own earlier v5.21 justification ("``A`` is well-conditioned ... so squaring the condition number in ``G`` is safe")

*Left in the source:* the settled statement -- when squaring the condition number is safe, when it is not, and why the fallback ladder cannot see the failure

```text
    v5.21 (M-P5 follow-up): normal-equations Cholesky (``G = A^T A``; solve
    ``G coef = A^T RHS``) instead of the ``gelsd`` full-SVD ``lstsq``, which is
    O(M^3) with tiny ``M`` (70 at poly_order=4) rather than O(n_rays M^2).  A
    caller sweeping the SAME optic can precompute ``gram_factor`` and pass it
    in (only the cheap ``A^T RHS`` GEMM + back-substitution then re-run per
    field).  Returns ``coef`` (M, k).

    Conditioning gate
    -----------------
    The v5.21 justification -- "``A`` is a normalized tensor-Chebyshev
    Vandermonde, well-conditioned and ~1.5x oversampled, so squaring the
    condition number in ``G`` is safe" -- does NOT hold on every chart, and the
    ``LinAlgError`` fallback ladder below cannot see the failure: a numerically
    positive-semidefinite but RANK-DEFICIENT ``G`` factors happily and returns
    an arbitrary member of the solution set.
```

### L1691-1698 -- the mirror-in-surfaces guard -- "Pre-fix a hand-built prescription ... would slip past" -- the hazard written as a release note

*Left in the source:* the hazard itself, present tense: which prescriptions slip past the shared fold check and what the Maslov leg would do with them

```text
    # v4.13.0 (audit L4a): port the explicit mirror-in-surfaces guard
    # from ``apply_real_lens_traced``.  Pre-fix a hand-built prescription
    # with ``surfaces[i]['is_mirror']=True`` (or ``glass_after='MIRROR'``)
    # would slip past the shared ``_check_no_silent_fold_drop`` (which
    # only inspects ``prescription['elements']``), and the Maslov leg
    # would silently treat the mirror as a refractor with the wrong
    # sign.  Fail loudly with the same mirror-specific message as
    # ``apply_real_lens_traced``.
```

### L1920-1926 -- the ``stop_index`` validation -- "where a negative index used to read as 'non-entrance stop' and a float would have raised a bare TypeError" -- the WP-A2 fix as a note about what the code used to do

*Left in the source:* the live rule and what normalising buys

```text
    # WP-A2: validate the key the way ``apply_real_lens`` now does -- an
    # out-of-range or non-integer ``stop_index`` RAISES with a Section 2
    # prefix rather than being int()-ed into a silent warning path (where a
    # negative index used to read as "non-entrance stop" and a float would
    # have raised a bare TypeError).  Normalising also makes
    # ``stop_index=-1`` on a 2-surface lens mean surface 1, as Python
    # indexing does, instead of tripping the non-entrance warning.
```

### L2740-2756 -- the coarse->fine PHASE upsample -- "pre-3.5.6 used line-by-line np.unwrap then cubic zoom" and "3.5.6 fix: ..." -- the change written as a two-release narrative

*Left in the source:* what the upsample does, the seam failure it avoids, and the < pi validity condition it inherits

```text
        # Phase upsampling: pre-3.5.6 used line-by-line np.unwrap then
        # cubic zoom of the unwrapped phase.  Line-by-line unwrap is
        # fragile near caustics / focal saddles where the phase wraps
        # along both axes; the resulting cubic-interpolated phase had
        # ~4% RMS errors from line-mismatched seams.
        #
        # 3.5.6 fix: interpolate the COMPLEX exp(i*phase) directly via
        # cubic zoom of its real and imaginary parts, then take
        # ``angle()``.  This avoids any 2-D phase-unwrap step
        # (and therefore any unwrap-induced seams) at the cost of
        # only being well-behaved when the local phase variation
        # between adjacent coarse pixels is < pi -- which is the same
        # condition the original line-unwrap silently relied on.
        # For Maslov outputs that satisfy that bound (typical
        # refractive systems with output_subsample <= 8), the new
        # path agrees with the OLD output to ~0.3% RMS while
        # eliminating the caustic-seam artifact.
```

### L4183-4188 -- the out-of-box sample handling in the v2 integrand -- "the pre-fix ``np.clip`` folded every out-of-box sample onto the box edge"

*Left in the source:* the hazard in the present tense and the rule that follows from it

```text
    # S2/P2 (audit): the pre-fix ``np.clip`` folded every out-of-box sample
    # onto the box edge and still counted it at the full unclipped cell area,
    # over-counting by up to 3 decades on a weakly-curved chart.  Samples
    # outside the fitted chart carry no information (the Chebyshev recurrences
    # are not even accurate there), so DROP them: clip to keep the polynomial
    # evaluation in its accurate range, and zero the contribution.
```
