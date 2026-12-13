<!-- lumenairy-history-doc
module: lumenairy/raytrace/paraxial.py
ast_sha256: 9466b40deeb3656c548ce627fda786ec4c0a70861df4db9befe95fa396c3aeb6
token_sha256: 064fed3d88959b7c07adc0b96a969fa7017ca9443270ee1ad1674fc85f72cb00
pre_relocation_lines: 306
recorded_by: WP-A17 SWEEP-3 (audit AUDIT_ADVERSARIAL_EXHAUSTIVE_2026_09_11, finding P2-4 / sec. 14 V6)
checker: tests/unit/test_audit2609_a17_history_relocation.py
re_recorded: 2026-12-06 -- s1-apertures review round 2 (C1): field_of_view takes the object conjugate from a loaded .zmx's object_at_infinity / object_to_first_vertex_m (new _object_conjugate helper), falling back to object_distance; an infinite conjugate takes the infinite branch
re_recorded: 2026-12-07 -- s1-apertures round 3 (coordinator ruling, no silent ignore): the object-conjugate helper refuses a loaded prescription whose object_distance no longer equals object_distance_as_loaded (exact comparison); edit object_to_first_vertex_m / object_at_infinity or remove them
re_recorded: 2026-12-07 -- s1-apertures review round 3 (R3-B1): the object-conjugate helper refuses disagreeing conjugate keys (object_at_infinity True with a finite object_to_first_vertex_m, or False with inf) instead of a hidden precedence; docstring says to set both
re_recorded: 2026-12-07 -- s1-apertures (coordinator nit after round 3): the object-conjugate helper refuses a nan object_to_first_vertex_m as a corrupted key, whatever object_at_infinity says
re_recorded: 2026-12-07 -- s1-surface-types (coordinator ruling): the object-conjugate helper refuses object_to_first_vertex_m = -inf as not a valid distance, like nan; a finite negative distance (virtual object) stays legal
re_recorded: 2026-12-07 -- s1-surface-types (coordinator ruling): field_of_view refuses a virtual object (negative finite conjugate) and a loaded object_to_first_vertex_m of 0 with object_at_infinity False, instead of the object-at-infinity answer; legacy object_distance 0 / absent stays object-at-infinity
re_recorded: 2026-12-07 -- s1-layout R1: the loader records which surface list its object keys describe (as_loaded_surfaces); consumers refuse / warn on a stale copy; scale_prescription scales the record
-->


# Version history -- `lumenairy/raytrace/paraxial.py`

This file holds the version-history narrative that used to live in
`lumenairy/raytrace/paraxial.py`.  Each block is reproduced **verbatim** under the source line it
came from in the pre-relocation file.

Three blocks.  All three are convention corrections, and in each case the
WRONG form is still reachable -- one of them survives deliberately as a
warned fallback -- so the argument stayed in the source.

Nothing the interpreter executes changed in the move.  The header above records
the SHA-256 of (a) the module's AST with every docstring removed and source
positions ignored, and (b) its `tokenize` stream reduced to NAME/OP/NUMBER/
STRING with comments and docstrings dropped -- both taken from the file as it
stood BEFORE the relocation.

## Contents

| original line | site | what the block records |
|---|---|---|
| L74-85 | `field_of_view` | the "used to return" / "The old expression" framing |
| L162-164 | `hyperfocal-style helper` | the release/audit tag and "docstring formula corrected to match the code" |
| L223-227 | `f-number helper` | the "Pre-fix this function returned the SIGNED ratio" framing |

---

### L74-85 -- `field_of_view` -- the "used to return" / "The old expression" framing

*Left in the source:* the whole convention argument, the imaging relation, and the reason the aperture form is kept as a warned fallback.

```text
    branch used to return ``arctan((aperture/2) / object_distance)`` --
    the object-space APERTURE half-angle, which is independent of the
    sensor and is therefore not a field of view at all (it is the
    marginal-ray cone, i.e. the numerical aperture).  It is now computed
    from the transverse magnification,
    ``m = -image_distance / object_distance`` via the Newtonian /
    Gaussian imaging relation, giving
    ``h_obj_max = sensor_half_height / |m|`` and
    ``theta_max = arctan(h_obj_max / object_distance)``.  The old
    expression survives only as the explicitly-warned fallback when the
    caller supplies no sensor size, because removing it outright would
    break callers that relied on the (mislabelled) return value.
```

### L162-164 -- `hyperfocal-style helper` -- the release/audit tag and "docstring formula corrected to match the code"

*Left in the source:* the correct formula and the specific wrong form it must not drift back to.

```text
    .. v5.4.6 (audit F-25): docstring formula corrected to match the
        code ``H = (D/2) * (h/efl)``; the prior ``h*D/(4*(f/#)*f)`` form
        carried a spurious extra division by ``2*(f/#)``.
```

### L223-227 -- `f-number helper` -- the "Pre-fix this function returned the SIGNED ratio" framing

*Left in the source:* the convention and the three siblings it must agree with.

```text
    ``abs(EFL) / D``.  Pre-fix this function returned the SIGNED ratio,
    so a diverging prescription read ``f/-9.97`` while all three
    siblings that compute the same quantity -- ``raytrace.layout``
    (``abs(efl) / ap``), ``optimize.merit_terms.MaxFNumberMerit``
    (``abs(ctx.efl) / ap``) and ``seidel.compute_pupils`` -- reported
```

