<!-- lumenairy-history-doc
module: lumenairy/analysis/opd.py
ast_sha256: f49a7d906012e86d225d992c50998fa8db44e0b791ca7217a81f2bfbea5900a5
token_sha256: 387ce9e9a7bac941cae89b54433135b10d3e8c1b302bab1309066e0b68b0219d
pre_relocation_lines: 1257
recorded_by: WP-A17 SWEEP-1 (audit AUDIT_ADVERSARIAL_EXHAUSTIVE_2026_09_11, finding P2-4 / sec. 14 V6)
checker: tests/unit/test_audit2609_a17_history_relocation.py
re_recorded: 2026-09-14 -- Wave-5 item D (CI run 34914295323): DIGEST-SCHEME change, not a code change -- token_fingerprint now feeds an f-string to the digest as ONE STRING record holding its exact source text instead of the running tokenizer's FSTRING_START/FSTRING_MIDDLE/FSTRING_END run, so the recorded value is a property of the file rather than of the interpreter that read it; PEP 701 made CPython 3.12 tokenize f-strings differently from 3.11, these digests were recorded on 3.12+, and all five py3.11 CI shards read a different token_sha256 for byte-identical sources (110 of 123 documents, measured).  The module source is unchanged and ast_sha256 is unchanged.
re_recorded: 2026-12-17 -- OPD maps: a relative amplitude floor keeps transform noise out of the unwrap, with diagnostics; a warning when the floor hangs on one isolated sample; non-finite samples set aside in 2-D and 1-D (counted and warned); the floor reference read by rows; a non-finite gap in a 1-D cut bridged by the local slope
-->

# Version history -- `lumenairy/analysis/opd.py`

This file holds the version-history narrative that used to live in
`lumenairy/analysis/opd.py`.  Each block is reproduced **verbatim** under the
source line it came from in the pre-relocation file.

Exactly one block moved, and it is a single sentence: a comment correcting an
earlier COMMENT, recording that `opd_profile`'s docstring used to claim the
cut sits at exactly `y = 0` / `x = 0`.  The S11-6e argument that explains the
live behaviour -- the index is the floor `N // 2` while the returned `coord`
axis is centred with the float `N / 2`, so an odd-`N` cut sits at `-d / 2`,
which is not a bug because a centred odd grid has no sample at zero -- stayed
in full.

Everything else the loose classifier flags in this module is measurement that
bounds live behaviour and was not touched: the AN-2 interior-zero unwrap
hazard, the piston-anchor measurements on decentred pupils (+1.0000 and
+2.0000 waves), and the residue-versus-sampling split with its measured
0.0000-waves residue for a radially symmetric aliased wavefront.

Nothing the interpreter executes changed in the move.  The header above
records the SHA-256 of (a) the module's AST with every docstring removed and
source positions ignored, and (b) its `tokenize` stream reduced to
NAME/OP/NUMBER/STRING with comments and docstrings dropped -- both taken from
the file as it stood BEFORE the relocation.
`tests/unit/test_audit2609_a17_history_relocation.py` re-computes both from
the live file on every run.

## Contents

| original line | site | what the block records |
|---|---|---|
| L971-973 | `opd_profile` -- `axis` | a comment correcting an earlier COMMENT: that the docstring used to claim the cut is at exactly `y = 0` / `x = 0` |

---

### L971-973 -- `opd_profile` -- `axis` -- a comment correcting an earlier COMMENT: that the docstring used to claim the cut is at exactly `y = 0` / `x = 0`

*Left in the source:* the whole S11-6e argument, which explains where the cut actually sits and why that is correct

```text
        nearest samples.  The docstring (which used to claim the cut is
        at exactly ``y = 0`` / ``x = 0``) is what was wrong; the code and
        the returned ``coord`` are unchanged.
```
