# LumenAiry Migration Guide

This guide collects user-facing breaking changes and non-obvious
default-shifts across LumenAiry versions.  The CHANGELOG is the
per-release record; this guide is the **actionable** version-spanning
migration recipe -- "I bumped from v4.X to v4.Y, what do I change?".

## Versions covered

v4.13 through v5.51.  Sections are in version order; the newest, 5.51.0, is at
the end of this file.  The 5.46.0 section is the largest single batch of
behaviour changes the library has shipped, 5.47.0 is the wave that implemented
what it deferred, 5.48.0 finished that audit's handoff (two answers move from
wrong to right, several silent wrong answers become refusals), and 5.49.0 is the
release that turns the settings those waves shipped switchable into the defaults
their measurements supported.  5.50.0 executes the removals that 5.46.0
deprecated.  5.51.0 changes the `RCWAStack` formulation default and adds
refusals to `PMMStack`.

Only behavior shifts that **require user code changes** or **change
numerical answers** are listed.  Pure additions (new functions, new
optional-dependency extras, performance improvements) do not appear
here -- consult the CHANGELOG for the full per-release record.

---

## 4.13.0 -- `rcwa.py` -> `thin_grating.py` rename

The thin-grating subpackage was renamed to better reflect its scope
(the module never implemented full Rigorous Coupled-Wave Analysis;
it implemented a phase-only thin-grating model).

**Affected imports:**

```python
# Old (pre-4.13.0):
from lumenairy.elements.rcwa import apply_thin_grating, GratingProfile

# New (4.13.0+):
from lumenairy.elements.thin_grating import apply_thin_grating, GratingProfile
```

Behavior preserved bit-for-bit; only the import path moved.

## 4.13.0 -- `wavelength` now required on codegen helpers

Several prescription-builder helpers (`make_singlet`, `make_doublet`,
`make_zemax_singlet`, etc.) previously inferred wavelength from
ambient context; v4.13.0 requires an explicit `wavelength=` kwarg.
The context-inferred path was a frequent source of silent
substitution bugs when a user later switched the ambient context
without re-checking the prescription.

**Recipe:**

```python
# Old (pre-4.13.0):
pres = la.make_singlet(R1=50e-3, R2=-50e-3, glass='N-BK7', thickness=5e-3)

# New (4.13.0+):
pres = la.make_singlet(R1=50e-3, R2=-50e-3, glass='N-BK7',
                       thickness=5e-3, wavelength=587.6e-9)
```

## 4.15.1 -- Schell-model factories return ensemble, not MCF

The Schell-model partial-coherence factories
(`create_gaussian_schell_source`, `create_schell_model_source`,
`create_annular_incoherent_source` + their `Source.*` classmethod
wrappers) changed their default return shape from a Mutual Coherence
Function (MCF) object to a `(n_realizations, Ny, Nx)` ensemble
array.

v4.15.1 emitted a `DeprecationWarning` on the default-path call;
v4.16.1 retired the warning (the new default has had 4 releases of
exposure).

**Recipe -- if your code depended on the MCF return shape:**

The MCF return path was never landed beyond the v4.15.0 prototype;
v5.0 will introduce an `MCF` object with a `coherence_at(...)`
method.  In the interim, use the ensemble path + the new
`propagate_ensemble(...)` helper (added in v4.16.1):

```python
ensemble = la.create_gaussian_schell_source(
    Ny=256, Nx=256, dx=5e-6, n_realizations=64,
    w0=50e-6, sigma_g=15e-6, wavelength=633e-9,
)
I_partial = la.propagate_ensemble(
    ensemble, dx=5e-6, wavelength=633e-9,
    propagator='asm', z=0.10,
)
```

The Wolf `I_partial = <|E_k|^2>_k` formula is the canonical Schell-
model partial-coherence intensity (Goodman, *Statistical Optics*,
Sec 5.5).

## 4.16.1 -- `MultiWavelengthMerit` semantics: SUM -> AVG

`MultiWavelengthMerit.evaluate` changed from **summing** the
sub-merit value across wavelengths to **averaging** it (dividing by
`len(self.wavelengths)`).  The pre-v4.16.1 behavior contradicted
both the class docstring and the two sibling wrapper classes
(`MultiFieldMerit`, `ToleranceAwareMerit`), which already averaged.

**This change silently shifts numerical answers** for existing
3-wavelength configs by a factor of `len(wavelengths)`.  v4.16.2
adds a one-cycle `FutureWarning` on first call to alert users; the
underlying semantics change happened in v4.16.1.

**Recipe -- if your `design_optimize` recipe was tuned against
pre-v4.16.1 merit values:**

Re-scale `weight` by `len(wavelengths)`:

```python
# Old recipe (pre-4.16.1) that gave good results:
merit = la.MultiWavelengthMerit(
    sub_merit=spot_size_merit,
    wavelengths=[450e-9, 550e-9, 650e-9],
    weight=1.0,
)
# Equivalent v4.16.1+ recipe (preserves numerical answer):
merit = la.MultiWavelengthMerit(
    sub_merit=spot_size_merit,
    wavelengths=[450e-9, 550e-9, 650e-9],
    weight=3.0,   # was 1.0; multiply by len(wavelengths)
)
```

Alternatively: re-tune `weight` against the new AVG semantics.  The
new behavior is independent of wavelength count, so the same
`weight` value generalizes cleanly across configs with different
wavelength sets.

## 4.16.1 -- `refractiveindex` moved to optional `[glass]` extras

`refractiveindex>=1.0` was demoted from a hard runtime dependency
to an optional extras group.  Minimal installs no longer pull it,
and the library transparently falls back to bundled Sellmeier
coefficients (and v4.16.2+ formula-3 evaluator) for the ~46 glasses
with bundled fits.

**Recipe -- if your code uses Hikari E-/J-, Sumita K-, or formula-3
CDGM glasses:**

```bash
pip install lumenairy[glass]
```

The 46+ glasses with bundled Sellmeier coefficients (Schott N-,
Ohara S-, CDGM Sellmeier-2 entries, and v4.16.2+ formula-3 entries
as they're ingested) work on a minimal install without the
extras.

## 4.16.2 -- Default-config knobs (API-only; v5.1 rollout)

Three new library-wide setter functions land alongside the existing
`set_default_complex_dtype`:

* `set_default_real_dtype(np.float32 | np.float64)` -- real-array
  precision.  v4.16.3 wires this knob through `propagate_ensemble`'s
  no-input-dtype real-accumulator fallback (the canonical
  `in_dtype is None` path); full library-wide rollout follows in v5.0.
* `set_default_wave_propagator(name)` -- default `wave_propagator`
  for `propagate_through_system` / `apply_real_lens` / etc.
  **API ONLY in v4.16.2 through v5.0.x**: stored but not yet read by any
  library code.  Setter emits a one-shot `UserWarning` (v4.16.3+).
* `set_default_dy(value)` -- default anamorphic grid spacing.
  **API ONLY in v4.16.2 through v5.0.x**: same status as
  `set_default_wave_propagator`.

> **v4.16.2 / v4.16.3 / v5.0 / v5.0.1 limitation note.**  Two of the three new knobs
> (`set_default_wave_propagator`, `set_default_dy`) store the default
> but have **zero downstream consumers** in `lumenairy/` at v4.16.2
> ship.  Entry points like `apply_real_lens` continue to hardcode
> `wave_propagator='asm'` and accept `wave_propagator=...` / `dy=...`
> as per-call keyword arguments.  The library-wide resolver rollout
> that makes these setters actually steer the default at every entry
> point is staged for v5.1 alongside the file-split work.  Until
> then, the setters store the value the getter reads back, but
> downstream propagator dispatch is unaffected.  v4.16.3+ surfaces
> this honestly via a one-shot `UserWarning` from each setter.

**Recipe -- precision knob (the one with real consumers):**

```python
import numpy as np
import lumenairy as la

# Old (per-call dtype every entry point):
field = la.apply_real_lens(field, prescription=pres, wavelength=wl,
                            dx=dx, wave_propagator='fresnel')

# New (one-shot at app initialization).  `set_default_complex_dtype`
# is honored library-wide; `set_default_real_dtype` is honored at the
# `propagate_ensemble` no-input-dtype real fallback site (v4.16.3+):
la.set_default_complex_dtype(np.complex64)
la.set_default_real_dtype(np.float32)

# Per-call `wave_propagator=` still required until v5.0 (the setter
# is API-only at v4.16.2 / v4.16.3 / v5.0 / v5.0.1; see limitation note above):
field = la.apply_real_lens(field, prescription=pres, wavelength=wl,
                            dx=dx, wave_propagator='fresnel')
field = la.apply_real_lens_traced(field, ..., wave_propagator='fresnel')
```

The full library-wide resolver rollout (replacing hardcoded `'asm'`
/ `np.float64` / `dx` defaults at every entry point) is staged for
v5.0 alongside the file-split work.

---

## 5.0.0 -- Major structural release

v5.0 is the coordinated breaking-change release.  Each item below
documents what changed, why, and how to migrate user code.

### 5.0.0 -- Python 3.9 dropped (`requires-python = ">=3.10"`)

Python 3.9 reached end-of-life on 2025-10.  v5.0 bumps the floor to
3.10.  Users still on 3.9 see a `pip` install-time error and must
upgrade their interpreter.

No code change required if you're already on 3.10+.

### 5.0.0 -- `lumenairy/system.py` -> `lumenairy/propagators/system.py`

The sequential-propagation entry points (`propagate_through_system`,
`propagate_through_system_jax`, the JAX cache primitives) functionally
ARE a propagator -- they walk elements applying per-element
propagators.  v5.0 moves them under `lumenairy/propagators/` so the
package layout matches the conceptual role.

**Public-namespace users see no change.**  `import lumenairy as la`
and `la.propagate_through_system(...)` continue to work bit-for-bit.

**If you imported the private path directly:**

```python
# Old (pre-5.0):
from lumenairy.system import propagate_through_system
from lumenairy.system import _PROPAGATE_SYSTEM_JAX_CACHE  # private

# New (5.0+):
from lumenairy import propagate_through_system   # (preferred)
# or
from lumenairy.propagators.system import propagate_through_system
```

### 5.0.0 -- Back-compat shim removal

The following shims that had been carried 3-9 releases past their
deprecation cycle are removed in v5.0:

* `lumenairy.analysis.analysis` -- v4.7 rename shim.  **Removed.**
  Migrate: `from lumenairy.analysis.analysis import X` ->
  `from lumenairy.analysis import X` (or `lumenairy.analysis.core`).
  Old path now raises `ModuleNotFoundError`.
* `lumenairy.ao` -- v4.3 shim.  **Removed.**  Migrate:
  `from lumenairy.ao import DeformableMirror` ->
  `from lumenairy.analysis.ao import DeformableMirror` (or the
  top-level re-exports such as `lumenairy.DeformableMirror`).
  Old path now raises `ModuleNotFoundError`.
* `lumenairy.io.hdf5` -- shim.  **Removed.**  Migrate:
  `from lumenairy.io.hdf5 import save_field_h5` ->
  `from lumenairy.io.storage import save_field_h5` (or
  `from lumenairy import save_field_h5`).  Old path now raises
  `ModuleNotFoundError`.
* `propagate_through_system_jax` legacy aperture schema.
  **Removed.**  Pre-v4.12 aperture element params used
  `radius` / `half_width_x` / `inner_radius`; v4.12 deprecated
  them in favour of the canonical NumPy schema
  (`diameter` / `width_x` / `inner_diameter`).  v5.0 removes the
  legacy keys; they now raise `ValueError` with the migration
  recipe inline.  Migration: double the value and rename
  (`radius=r` -> `diameter=2*r`, `inner_radius=ri` ->
  `inner_diameter=2*ri`, etc.).
* `apply_detector(..., cosmic_ray_rate=...)` -- v4.9
  deprecated kwarg.  **Removed.**  The legacy `cosmic_ray_rate`
  did not scale with detector area or exposure time.  Migrate:
  `cosmic_ray_rate=R` -> `cosmic_ray_rate_per_m2_per_s=R/A/T`
  where `A = (n_pixels * pixel_pitch)^2` is the detector area
  and `T` is the exposure time.  Typical sea-level reference
  value ~1 /m^2/s.  Old kwarg now raises `TypeError`
  (unexpected keyword argument).

**Shims preserved as legitimate public API surface** (not removed
despite ROADMAP suggestion -- they're useful re-exports, not
deprecation shims):
* `lumenairy.elements.lenses.apply_*_lens` re-exports.  These
  provide a coherent one-stop import surface for lens-related
  functions; the underlying split into `_lens_thin.py` /
  `_lens_real.py` / `_lens_traced.py` is an internal
  organisational choice, not a user-facing API surface change.

**Deprecated Zemax-loader aliases NOT removed in v5.0** (removal
realigned to v6.0; AUDIT_V5_24_2 S4-17): the v4.7 aliases
`load_zmx_prescription` (-> `load_zemax_zmx`) and
`load_zemax_prescription_txt` (-> `load_zemax_prescription_data_txt`)
were tagged `version_removed='5.0'` but were omitted from the v5.0
shim purge above and have shipped ever since.  Rather than break
callers 24 releases late, the removal target is moved to **v6.0** and
the emitted `DeprecationWarning` now reads "will be removed in v6.0".
Migrate at your convenience: call the canonical
`load_zemax_zmx(...)` / `load_zemax_prescription_data_txt(...)`.

---

## Items deferred from v5.0.0 to v5.1+

The ROADMAP originally scoped the following items into v5.0
alongside the breaking changes.  v5.0 ships the breaking changes
in isolation to keep the migration surface tight; the items below
follow in v5.1.x patch releases as time and review cycles allow.

* **6 large-file splits** (`raytrace/core.py`,
  `propagators/propagation.py`, `propagators/asymptotic.py`,
  `optimize/core.py`, `io/prescriptions.py`, `analysis/core.py`).
  No public API change -- mechanical reorganisation visible only
  to `git blame`.  Deferred so v5.0's diff stays reviewable.
* **Library-wide default-config knob resolver rollout.**  The 3
  v4.16.2 knobs (`set_default_wave_propagator`, `set_default_dy`,
  `set_default_real_dtype`) remain API-only at v5.0 ship.  The
  v4.16.3 one-shot `UserWarning` ("API-only; consumer wiring
  lands in v5.0") is **kept in place** for v5.0 and removed in
  v5.1 when the resolver rollout actually lands.
* **MCF `coherence_at(...)` object** -- the explicit-MCF
  alternative to the v4.16.1 `propagate_ensemble` path.
  Deferred to v5.1.  Current users continue with the ensemble
  helper.
* **Off-axis conic in surface frame** -- coordinate-frame
  transformation for tilted/displaced aspheres.  Deferred to
  v5.1.  Current `decenter` / `tilt` keys continue to apply in
  field frame as in v4.x.  **Landed in v5.2 as an opt-in
  `surface_frame=True` kwarg on `apply_real_lens` -- see the
  v5.2 section below.**
* **26 formula-3 glass coefficients** -- per-glass vendor-source
  ingestion of Hikari E-/J-, Sumita K-, 4 CDGM polynomial
  glasses.  `POLYNOMIAL_COEFFICIENTS = {}` remains empty at v5.0;
  the evaluator infrastructure shipped in v4.16.2 is unchanged.
  Per-glass ingestion is a v5.1 work item.
* **5 new examples** (multi-config / zoom, tolerancing,
  coronagraph workflow, AO closed-loop, ghost / stray-light).
  Deferred to v5.1.
* **57 audit-fix test-file consolidation.**  Mechanical merge of
  the `test_audit_fixes_v<X>_<Y>_*.py` files into topical
  homes.  No behaviour change.  Deferred to v5.1.

---

## 5.2.0 -- Off-axis conic in surface frame (`apply_real_lens`)

v5.2 closes the ROADMAP item "Off-axis conic in surface frame
(not just decenter+tilt)" deferred from v5.0.  The fix lands as
a **non-breaking opt-in kwarg** on
`lumenairy.elements._lens_real.apply_real_lens` (and the public
`lumenairy.apply_real_lens` re-export):

```python
E_out = la.apply_real_lens(
    E_in, prescription=prescription, wavelength=wl, dx=dx,
    surface_frame=True,            # v5.2 opt-in
)
```

The default `surface_frame=False` preserves v5.1 behavior
**bit-for-bit** -- existing callers see no numerical change.

> **Superseded in part by v5.46 (audit L2 / L19).**  From v5.2 to v5.45 the
> `surface_frame=True` branch discarded the rotated surface's field-frame
> height, so it deleted the tilt entirely (a tilted flat face deviated the beam
> by 0.000 mrad).  v5.46 fixes that and unifies the `tilt` reading across both
> branches, so the numbers below move.  See
> [5.46.0 -- adversarial audit remediation](#5460----adversarial-audit-remediation-2026-09-11).

### What changed

The per-surface `"decenter"` / `"tilt"` keys have always been
honored by `apply_real_lens`, but in v3.x -> v5.1 they were
applied as a **field-frame** coordinate shift plus a linear sag
ramp:

```
Xs = X - decenter_x
Ys = Y - decenter_y
sag(Xs, Ys) += tilt_x * Xs + tilt_y * Ys     # linear ramp
```

This is the textbook small-tilt / small-decenter alignment-
tolerance approximation but is **not** what Optiland and Zemax
do for a genuinely tilted / displaced asphere: those tools treat
the surface's sag as a rigid body and rotate / translate the
whole surface relative to the field's frame.  For a parabola
tilted by 5 mrad the difference is a fundamentally different
phase pattern -- a rotated parabola, not a parabola plus a
linear ramp.

The new `surface_frame=True` branch evaluates each surface's
sag in its own rigid-body-transformed local frame.  The field's
`(x, y)` grid is mapped to surface-frame coordinates via the
inverse rigid-body transform:

```
(x_s, y_s, z_s) = R^T @ (x_f - dcx, y_f - dcy, 0)
               where R = Rx(tilt_x) @ Ry(tilt_y)
```

The sag is then evaluated at `(x_s, y_s)` and contributes the
same `-k0 * (n2 - n1) * sag(x_s, y_s)` phase as the field-frame
branch -- only the coordinate at which sag is evaluated changes.
The full rotation matrix is used (no small-angle linearisation),
so arbitrary tilts are handled correctly.

### When to use each branch

* **Default `surface_frame=False`** -- use for small-tilt /
  small-decenter alignment-tolerance studies where the linear
  sag ramp is the textbook physics, and for backward
  compatibility with v5.1 and earlier results.

* **`surface_frame=True`** -- use for off-axis aspheres
  (OAP-style mirrors expressed as a refractive surface,
  decentered parabolic correctors, etc.) and any system where
  the surface's coordinate frame meaningfully differs from the
  field's grid frame.  Cross-checks against Optiland / Zemax
  results on the same prescription require this branch.

### Recipe -- no code change required (default preserved)

If your v5.1 code does not pass the new kwarg, nothing changes:

```python
# v5.1 -- still works in v5.2, bit-for-bit identical
E_out = la.apply_real_lens(
    E_in, prescription=presc, wavelength=wl, dx=dx)
```

### Recipe -- opt in to surface-frame physics

```python
# v5.2 -- evaluate sag in each surface's rigid-body frame
E_out = la.apply_real_lens(
    E_in, prescription=presc, wavelength=wl, dx=dx,
    surface_frame=True)
```

### Caveats and scope

* The opt-in lives on `apply_real_lens` only.
  `apply_real_lens_traced` already honors surface-frame
  transforms via its raytrace phase leg (Optiland-equivalent
  coord-break handling in `lumenairy.raytrace.world` /
  `intersection.py`), so no parallel kwarg is needed there.
  `apply_real_lens_maslov` predates this work and continues to
  use the field-frame approximation.

* The surface-frame branch evaluates sag at the surface-frame
  footprint of the field-plane normal, dropping `z_s`.  This is
  the same thin-element approximation the field-frame branch
  makes; full per-pixel intersection requires
  `apply_real_lens_traced`.

* `"form_error"` maps are still treated in the field frame
  (i.e. the measured figure error is applied to the same
  `(x_s, y_s)` grid as the sag).  A future enhancement could
  resample the form-error map under the rigid-body transform.

---

## 5.2.0 -- `output_grid` -> `output_shape` rename on GBD / HFPI / HF sub-propagators (AUDIT_V4_13_1 Part 2 P1-A)

The `output_grid` kwarg on the prescription-aware sub-propagators
collided with the dispatcher's `propagate(output_grid=...)` contract:

* Dispatcher: `output_grid = (N_out, dx_out)`  (grid spec)
* Sub-propagators: `output_grid = (Ny, Nx)`    (shape only)

v5.2 keeps the dispatcher contract as canonical and renames the
sub-propagator kwarg to `output_shape` for the shape-only meaning.
The legacy `output_grid` spelling on the sub-propagators still works
but emits a `DeprecationWarning` directing the caller to either the
new `output_shape=(Ny, Nx)` kwarg or the dispatcher path
`propagate(output_grid=(N_out, dx_out))`.

**Affected sub-propagators (5):**

* `lumenairy.propagators.gbd.propagate_gbd_freespace`
* `lumenairy.propagators.gbd.propagate_gbd_thin_lens`
* `lumenairy.propagators.gbd.propagate_gbd_through_prescription`
* `lumenairy.propagators.hfpi.propagate_hfpi_freespace_aperture`
* `lumenairy.propagators.hfpi.propagate_hfpi_through_prescription`
* `lumenairy.propagators.hf.propagate_huygens_fresnel_through_prescription`

**Recipe (legacy -> v5.2+):**

```python
# Old (pre-5.2, deprecated in v5.2):
out = la.propagate_gbd_freespace(
    E, dx=dx, z=z, wavelength=wl, output_grid=(Ny, Nx))

# New (v5.2+):
out = la.propagate_gbd_freespace(
    E, dx=dx, z=z, wavelength=wl, output_shape=(Ny, Nx))

# Or via the dispatcher (canonical (N_out, dx_out) form):
out = la.propagate(
    E, method='gbd', z=z, wavelength=wl, dx=dx,
    output_grid=(N_out, dx_out))
```

> **Known dispatcher-forwarding caveat (v5.2).**  The dispatcher
> forwards its `output_grid=(N_out, dx_out)` value directly to the
> sub-propagator's `output_grid=` legacy kwarg, which will emit a
> `DeprecationWarning` and then mis-interpret the tuple as
> `(Ny=N_out, Nx=dx_out)`.  Calling the dispatcher with
> `output_grid=(N, dx_out)` was already wrong physics pre-v5.2; the
> v5.2 rename surfaces the issue as a warning but does not yet fix
> the dispatcher's forwarding.  Until the dispatcher closure ships
> (v5.2.1 candidate), call the sub-propagators directly with
> `output_shape=(Ny, Nx)` for shape-only resampling.

---

## 5.2.0 -- `prescription_subdomain(method='maslov')` raises on grid mismatch (AUDIT_V4_13_1 Part 2 P1-C)

Pre-v5.2 `lumenairy.propagators.mhs.prescription_subdomain` with the
default `method='maslov'` silently returned the propagation on the
INPUT grid, ignoring the output Huygens surface's declared grid.
v5.2 raises `ValueError` at subdomain construction time when the
input and output grids differ, instead of silently dropping the
request.

**Recipe -- if you relied on the silent same-grid behaviour:** no
change needed (the input == output case still works).

**Recipe -- if you legitimately need a different output grid through
a `maslov` stage:**

```python
# Old (pre-5.2 -- silently returned input-grid output):
sub = la.prescription_subdomain(in_surf, out_surf, presc,
                                 wavelength=wl, method='maslov')

# v5.2 -- pick a method that natively supports output-grid
# resampling, or stage an explicit asm resampling step:
sub_gbd = la.prescription_subdomain(in_surf, out_surf, presc,
                                     wavelength=wl, method='gbd')

# OR: maslov on same-grid, then an asm resampling subdomain:
sub_maslov = la.prescription_subdomain(in_surf, in_surf, presc,
                                        wavelength=wl, method='maslov')
sub_resample = la.asm_subdomain(in_surf, out_surf, z=0.0,
                                 wavelength=wl)
```

---

## 5.2.0 -- `propagate_subaperture_asymptotic` UserWarning on non-unit magnification (AUDIT_V4_13_1 Part 2 P1-F)

Pre-v5.2 the partition-of-unity windows in
`lumenairy.propagators.subaperture.combine_patch_fields` were
centred on `patch_grid.centres`, which are SOURCE-plane positions.
This is only correct for unit-magnification, no-tilt geometries; a
system with magnification `|A| != 1` maps each source patch to an
image-plane footprint at `|A| * (cx, cy)` with corresponding scaled
half-widths, and the legacy code window tiles the wrong location.

v5.2 surfaces the limitation as a `UserWarning` when the system's
paraxial ABCD `|A - 1| > 0.05`, plus exposes two new optional kwargs
on `combine_patch_fields` -- `image_centres` and `image_half_widths`
-- so callers with knowledge of the system magnification + tilt can
supply the image-plane partition coordinates explicitly.

**Recipe -- if you ran subaperture decomposition on a magnifying
system before v5.2:** the result was unreliable at off-axis patches.
Either suppress the warning if you accept the limitation, or supply
image-plane centres:

```python
# Compute image-plane centres / half-widths from the system ABCD:
abcd = la.system_abcd_prescription(presc, wavelength)
M = abcd[0] if isinstance(abcd, tuple) else abcd
mag = abs(float(M[0, 0]))
img_centres = pg.centres * mag
img_half_widths = pg.half_widths * mag

# Build the per-patch fields the usual way (legacy
# propagate_subaperture_asymptotic doesn't yet route image_centres
# through; for v5.2 you must call combine_patch_fields directly):
out = la.combine_patch_fields(
    patch_fields, pg,
    output_grid_x=ox, output_grid_y=oy,
    image_centres=img_centres,
    image_half_widths=img_half_widths,
)
```

The full fix -- automatically computing the image-plane mapping
inside `propagate_subaperture_asymptotic` so the warning never
fires for legitimate magnifying systems -- is tracked as a v5.2.1
candidate per ROADMAP.

---

## 5.3.2 -- maintainers: CHANGELOG ship-time stamping is now a
pre-tag step

This is NOT a user-facing migration -- it's a maintainer-side
release-process note.  Library callers see no behaviour change.

Pre-v5.3.2, each CHANGELOG entry self-cited build-time empirical
numbers (test counts, file counts, line counts) that were always
at-write-time, never at-ship-time.  v5.3 surfaced this drift class
via the V17 walker
(`tests/unit/test_v5_3_walker_changelog_self_citation.py`).  v5.3.2
ships the FIX side: `scripts/stamp_changelog.py` stamps the topmost
CHANGELOG block with current empirical values just before tag commit.

**Maintainer recipe at tag time:**

```
1. Write the CHANGELOG entry with at-write-time placeholders.
2. ``git add CHANGELOG.md`` along with the other release files.
3. ``python scripts/stamp_changelog.py --quick --apply``
4. ``git add CHANGELOG.md`` again.
5. ``git commit ... && git tag ... && git push ...``
```

The script is dry-run by default; `--apply` is required to actually
rewrite `CHANGELOG.md`.  Full release-process documentation lives in
[`docs/release-process.md`](docs/release-process.md).

## 5.3.2 -- opt-in telemetry logging

v5.3.2 adds **opt-in** per-iteration telemetry logging to three
long-running paths the audit cited as lacking progress visibility:

* `apply_real_lens_traced` -- per-Newton-iteration markers
  (`apply_real_lens_traced: newton iter k/N residual_max=... m
  remaining=.../...`)
* `design_optimize` -- per-scipy-iteration markers
  (`design_optimize: iter k/N merit=... efl=...mm`)
* `monte_carlo_tolerancing` (+ its `_jax` twin) -- per-trial markers
  (`monte_carlo_tolerancing: trial k/N strehl_peak=...`)

This is **purely additive**.  No `warnings.warn` call was converted
to `logger.warning`; the deprecation / sampling-violation warning
surface is part of the public API contract and is unchanged.  No
default behaviour shifts.  No numerical answer changes.

**Default behaviour: SILENT.**  The library's `'lumenairy'` root
logger gets a `NullHandler` at import time, so a fresh program that
calls `apply_real_lens_traced` / `design_optimize` /
`monte_carlo_tolerancing` will see NO new log output -- the same as
in v5.3.1 and earlier.

**Opt-in recipe:** attach a handler to the `'lumenairy'` logger (or
a sub-logger) and set the level to `INFO`:

```python
import logging
import lumenairy as la

# Easiest: route lumenairy INFO records to stderr via the root
# logger's basicConfig.
logging.basicConfig(level=logging.INFO)

# Now any apply_real_lens_traced / design_optimize / MC call emits
# per-iteration progress as INFO records:
result = la.design_optimize(...)
# INFO:lumenairy.optimize.driver:design_optimize: entry method=L-BFGS-B ...
# INFO:lumenairy.optimize.driver:design_optimize: iter 1/100 merit=... efl=...mm
# INFO:lumenairy.optimize.driver:design_optimize: iter 2/100 merit=... efl=...mm
# ...
```

For larger Monte Carlo runs where per-trial output is noisy,
silence the per-trial logs by raising just the lumenairy logger to
`WARNING`:

```python
logging.getLogger('lumenairy').setLevel(logging.WARNING)
```

The entry-summary log on each of the three paths uses `INFO`, so
raising to `WARNING` silences both entry and per-iteration logs --
which is the right behaviour for n_trials > 100 cases the audit
specifically called out.

**No code changes required** to keep pre-v5.3.2 behaviour -- without
a user-attached handler, the `NullHandler` absorbs the records and
nothing prints.


---

## 5.30.0 -- Deprecation-shim removals (W5 wave)

Ten deprecation shims are **removed** in v5.30.  Eight had already blown
through a stated removal version while continuing to ship
(`version_removed='5.0'` at v5.29 — 29 minor releases late — or `'5.27'`
for the v5.25 kwarg renames); the horizons were re-scheduled to v5.32 and
then executed here rather than slipping a third time.

Every *modern* call path is unchanged, bit-for-bit: 73 captured arrays are
byte-identical to the pre-removal commit, and a 42-entry SHA-256 subset is
frozen into `tests/unit/test_niche_audit_w5_shim_removals.py`.

**Errors you may hit, and the fix**

| Old form | New form |
| --- | --- |
| `create_gaussian_beam(..., sigma=s)` | `create_gaussian_beam(..., w0=s*sqrt(2))` |
| `create_gaussian_schell_source(..., seed=k)` (and the other two Schell factories, `Source.gaussian_schell`, `Source.schell_model`) | `..., rng=k` — exactly equivalent |
| `Source.gaussian(w0, N, dx, wavelength)` | `Source.gaussian(*, N, dx, wavelength, w0)` |
| `Source.plane_wave(N, dx, wavelength)` | `Source.plane_wave(*, N, dx, wavelength)` |
| `Source.point_source(N, dx, wavelength)` | `Source.point_source(*, N, dx, wavelength)` |
| `Source.top_hat(diameter, N, dx, wavelength)` | `Source.top_hat(*, N, dx, wavelength, diameter)` |
| `Source.fiber_mode(mfd, N, dx, wavelength)` | `Source.fiber_mode(*, N, dx, wavelength, mode_field_diameter)` |
| `create_led_source(N, dx, diameter, divergence_angle, wavelength, ...)` | `create_led_source(N, dx, wavelength, *, diameter=..., divergence_angle=...)` |
| `create_gaussian_schell_source(..., return_kind=_RETURN_KIND_UNSET)` | omit `return_kind`, or pass `'ensemble'` / `'mcf'` |
| `makedammann2d(..., _legacy_units='auto')` | drop the kwarg (`'SI'` is the default) or pass `_legacy_units='um'` |
| `recommend_gbd_sampling(E, dx, wavelength=lam)` | `recommend_gbd_sampling(E, dx)` |
| `propagate_huygens_fresnel_with_opl_callable(..., wavelength=lam)` | drop the kwarg (`opl_fn` returns WAVES) |
| `design_optimize(..., wave_traced=True)` | `register_wave_propagator('real_lens_traced', fn)` + `wave_propagator='real_lens_traced'` |
| `MatchIdealSystemMerit(..., use_traced_lens=True, ray_subsample=n)` | an explicit `{'type': 'real_lens_traced', 'prescription': ..., 'ray_subsample': n}` entry in `real_elements` |
| `MatchIdealSystemMerit(..., focus_search=True, focus_search_range=r, focus_search_n=n)` | an explicit `{'type': 'propagate', 'z': dz}` offset in `ideal_elements` |

### `sigma` -> `w0` is a value conversion, not just a rename

`w0` is the **1/e² intensity radius** (the beam waist); the removed `sigma`
was the field *standard deviation*.  They relate as `w0 = sigma*sqrt(2)`:

```python
# Old (removed in 5.30):
E, x, y = la.create_gaussian_beam(N, dx, wavelength, sigma=50e-6)

# New -- same beam:
E, x, y = la.create_gaussian_beam(N, dx, wavelength,
                                  w0=50e-6 * np.sqrt(2))
```

Going the other way is exact: `w0=w` reproduces the old `sigma=w/sqrt(2)`
field bit-for-bit, because `w0/sqrt(2)` is literally the division the
factory performs.

### `_legacy_units='auto'` is gone because it was wrong, not just old

The v4.14.2 heuristic multiplied any `periodx` / `periody` / `waveln`
above 1 mm by `1e-6`, on the theory that such a value "must" be legacy
micrometres.  That is exactly backwards for a physical THz / MMW design:
an SI 8 mm period at 1.1 mm wavelength came back with 5e-10 m cells — a
factor 1e-6 wrong, and for five releases the only diagnostic was a
`DeprecationWarning`, which Python hides outside `__main__`.  v5.30 raises
`ValueError` instead.  If your inputs really are micrometres, say so with
`_legacy_units='um'`; mixed-unit calls must be normalised by the caller,
because no magnitude heuristic can tell which is which.

### The traced real-lens path is still available

`wave_traced` / `use_traced_lens` selected `apply_real_lens_traced` through
a boolean that also changed the meaning of `ray_subsample`.  R-17
grep-verified zero callers repo-wide, so CI never exercised those branches.
The propagator itself is untouched — register it explicitly:

```python
from lumenairy.optimize.driver import register_wave_propagator
from lumenairy import apply_real_lens_traced

def _traced(E0, pres, *, wavelength, dx, N, wp_kwargs, opts):
    return apply_real_lens_traced(
        E0, prescription=pres, wavelength=wavelength, dx=dx,
        ray_subsample=opts.get('ray_subsample', 4), n_workers=1,
        **wp_kwargs)

register_wave_propagator('real_lens_traced', _traced)
design_optimize(..., wave_propagator='real_lens_traced')
```

### Not removed

`propagate()`'s **return-contract transition** (P5) is a default *flip*, not a
shim removal — and it **executed in v5.30**: `propagate()` now returns a
`PropagationResult` by default.  Pass `return_result=False` for the legacy
shapes; that escape hatch is permanent and is not scheduled for removal.
`...with_opl_callable(chunk_output=)`, `rcwa_efficiency_1d_jax`,
`load_zmx_prescription` / `load_zemax_prescription_txt`, the
`output_grid` -> `output_shape` sub-propagator renames, `MultiFieldMerit`
scalar `field_angles` and `PMM2DStack` all keep working: none is at or past
its stated horizon.

---

## 5.46.0 -- adversarial audit remediation (2026-09-11)

The 2026-09-11 adversarial audit
([`docs/audits/AUDIT_ADVERSARIAL_EXHAUSTIVE_2026_09_11.md`](docs/audits/AUDIT_ADVERSARIAL_EXHAUSTIVE_2026_09_11.md))
went through the library function by function with independent oracles.  The
remediation changes **numbers** in more places than any previous release, and
almost all of those changes are corrections: the old number was wrong.  This
section is the actionable list, grouped by area.  Each note names the audit
finding ID, what the call returned before, what it returns now, and the way
back where one exists.

Two general rules apply throughout:

* an option documented as *recommended* that the audit measured as broken has
  been fixed in place rather than removed, so the call site does not change --
  only the answer does;
* where the pre-fix behaviour is reproducible, the escape hatch is named in the
  note.  Where it is not (the answer was simply wrong), the note says so.

The per-finding detail, measurements and repro scripts live in
[`docs/audits/AUDIT_ADVERSARIAL_EXHAUSTIVE_2026_09_11/`](docs/audits/AUDIT_ADVERSARIAL_EXHAUSTIVE_2026_09_11/);
the resolution table is
`docs/audits/AUDIT_ADVERSARIAL_EXHAUSTIVE_2026_09_11/RESOLUTION_STATUS.md`.
For the `apply_real_lens` family specifically, the living contract is
[`docs/subsystems/real_lens.md`](docs/subsystems/real_lens.md).

### Analytic lens -- `apply_real_lens`

* **`seidel_correction=True` (L1).**  The Seidel fan read the ray OPL at the
  last surface's SAG instead of at the exit vertex, injecting ~90 um*rho^2 of
  spurious defocus (the focus of a 115 mm doublet moved to 62 mm).  The fan now
  goes through the shared `at_exit_vertex()` transfer, is launched across the
  full clear aperture (+-0.999*r_pupil, was +-0.9) and the fitted screen is
  CLAMPED at the last radius the fan lands at rather than extrapolated.
  Measured on an 8 mm cemented doublet: exit OPD rms **173.6 -> 1.05 nm
  (165x)**; correction rms 34 221 -> ~1 118 nm.  *No way back and none wanted* --
  the flag's old output was the defect.  Note the scope limit in
  [`docs/subsystems/real_lens.md`](docs/subsystems/real_lens.md): on a fast
  element whose exit field does not fill the pupil the screen is normalised to,
  the wavefront still improves (267x on an f/2 biconvex) but the focal peak
  drops ~37 %.
* **`slant_correction=True` (L12).**  The screen used normal-referenced cosines
  and was 2.94x WORSE than the paraxial screen it is meant to improve, with the
  wrong sign of the O(theta^2) term.  It now implements the axial-translation
  identity `n2 cos(theta_i - theta_t) - n1`.  Against the exact one-facet
  eikonal on a single N-BK7 face: **940x better than paraxial** (0.0041 vs
  3.83 nm rms).  **The flag's numbers move for every caller**, and on some
  fixtures the old form scored *closer* by cancellation (the f/5 hammer fixture
  at dx = 6 um: old 14.7 um from truth, new 38.2 um) -- that cancellation was
  never a property you could rely on.  `slant_correction=False` (the default) is
  bit-identical to before.
* **`slant_correction=True` + `seidel_correction=True` is now refused (L20)**:
  both replace the same coefficient and stacking them double-counts.
* **`fresnel=True` (L13) -- power convention.**  The per-interface factor was
  `abs(t)**2`; it is now the POWER transmittance
  `T = (n2 cos theta_t)/(n1 cos theta_i) abs(t)**2`, which is the convention
  CONVENTIONS section 7 now states.  An element that starts AND ends in air at
  normal incidence is UNCHANGED (the `n2/n1` factors telescope) -- which is why
  every plate fixture passed before.  Anything that ends in glass, any bare
  cemented interface, and the `cos theta_t / cos theta_i` half at finite NA all
  move: a single AIR -> N-BK7 face **0.632344 -> 0.958057 (+51 %)**, a bare
  cemented N-BK7 -> N-SF11 interface 0.846390 -> 0.993599.  The shipped
  per-interface loss is now the ~4.2 % the docstring always claimed.
* **`surface_frame=True` (L2, L19).**  The rigid-body branch evaluated the sag at
  the rotated transverse footprint and DISCARDED the rotated surface's
  field-frame height, so a tilted flat face deviated the beam by exactly
  0.000 mrad.  It now imprints the rotated height and reads the `tilt` key the
  way every other consumer does.  Measured: tilted flat N-BK7 face **0.000 ->
  2.537 mrad** against a 2.538 mrad thin-prism oracle; field-frame height error
  on R = 50 mm at 5 mrad **10.011 um (8.15 waves) -> 10.3 nm (0.0084 waves)**.
  Flipping `surface_frame` no longer re-points the element.  **No stored `tilt`
  value needs migrating** -- the key's meaning is unchanged (`tilt = (t0, t1)`
  IS the sag ramp `t0*x + t1*y`); it is the surface-frame branch that was
  reading it wrongly.  See the updated row in CONVENTIONS section 7.  (The
  branch is no longer sold as the "more accurate" one: measured against the
  exact rigid-body height it is marginally *worse* than the default field-frame
  ramp -- 1.03e-08 vs 9.10e-09 m at 5 mrad, both under 0.13 waves.  Use it when
  "rigid body" is the geometry you have, not for accuracy.)
* **`surface_model='displaced'` (L3, L7).**  The remaps discarded the input
  field's phase (they resampled `abs(E)`) and referenced the exit leg through
  air.  A phase-carrying input now transports correctly; a real non-negative
  input with `conjugate=None` reduces to the old amplitude sample exactly.
* **`absorption=True` (L19).**  Attenuation was applied over the AXIAL gap
  thickness instead of along the local ray column; apodisation error
  1.52e-2 -> 4.2e-4 (36x).
* **An out-of-range `stop_index` now RAISES (L14).**  It used to remove ALL
  aperture clipping silently.  `stop_index=-1` now means the LAST surface, as
  Python indexing does.  The same validation is applied by
  `apply_real_lens_traced` and `apply_real_lens_maslov`, so the family
  diagnoses a malformed key identically.  If you relied on an out-of-range value
  to disable clipping, remove the `aperture_diameter` key instead.
* **`screen_obliquity` with `carrier='auto'` or an ndarray carrier (L4)** no
  longer double-counts `n1`.
* **Two `displaced` caches returned stale results (L5, L6)** -- keyed on a
  callable's identity and on a glass NAME.  Results change only where they were
  wrong.

### Traced lens and the caustic siblings -- `apply_real_lens_traced`

* **`caustic='multibranch'` / `'uniform'` (S1) evaluated on the last surface's
  SAG.**  Both now read the exit-vertex plane.  Against an independent
  vector-Snell trace on a plano-convex with `R2 = -25 mm`: transverse error
  **476.8 um -> 1.7e-12 um**, OPD **3 501 waves -> 4.4e-12 waves**.  Every
  physics fixture for this layer used a plano-rear singlet (`sag == 0`), which
  is why the pre-fix code passed 8/8.  `output_plane_distance = 0.0` -- the
  DEFAULT -- was affected as much as a through-focus plane.
* **`caustic='wave'` is new** (the ray-to-wave hand-off): single-valued traced
  field at the exit vertex, then one band-limited ASM leg.  At `d = 0` it is
  bit-identical to the ordinary traced call.  It is NOT the default for
  `output_plane_distance != 0` (that would move every pinned multibranch
  number), but it is the recommended mode for new work at any plane where the
  ray map is multi-valued.
* **A surface `form_error` is now honoured (T5).**  The traced model silently
  cancelled it out of the answer; `apply_real_lens_traced` on a prescription
  carrying `form_error` now returns a DIFFERENT (correct) field.  Code that
  relied on the traced model ignoring `form_error` should drop the key.
  `caustic='multibranch'` / `'uniform'` REFUSE a `form_error` prescription --
  they are a pure ray construction with no analytic leg to re-apply the screen
  onto.
* **Vignetting is now in the answer (VERIFY-A3 OI-11).**  A prescription that
  vignettes rays with a per-surface `semi_diameter` / `clear_aperture` now
  returns LESS power -- the vignetting used to be fitted over.  Nothing moves
  when no ray dies, nor when the dead rays are outside the clear aperture.  The
  CuPy branch (`use_gpu=True`, polynomial only) keeps the historical
  extrapolating behaviour, because the rejection kernel is NumPy.
* **The exit-NA undersample guard now measures the EXIT medium (VERIFY-A3
  OI-3).**  `n_exit == 1` on every air-ending prescription, where the test, the
  message and the reported fraction are BIT-IDENTICAL to before.  A prescription
  ending in glass (a cemented interface left open, an immersed sensor, a
  sub-assembly handed to another element) will now see the undersample
  `RuntimeWarning` fire where it did not, and will be asked for a grid `n_exit`
  times finer.  That is the physically required sampling; pass
  `on_undersample='silent'` to acknowledge it deliberately.
* **`newton_fit='spline'` + a vignetted ray, `fast_analytic_phase=True`,
  `carrier=<ndarray>` and `caustic='multibranch'` at an axial focus (T2, T3, T4,
  T12)** each returned an identically-zero field, raised, or sampled by nearest
  neighbour.  All four now work; none has an escape hatch to the broken
  behaviour.
* **`_reverse_prescription` did not negate the aspheric / freeform / tilt /
  `sag_callable` departures and mis-paired the thicknesses (T6)**, so any
  reversed-element call on a non-spherical prescription moves.
* **`on_noncollimated='delegate'` could swap models in silence (T16)**; it now
  says so.
* **Angular segmentation may return FEWER segments (VERIFY-A3 OI-4)** for a
  field whose spectrum has structure outside its own 0.995-power support.  At
  the default `min_segment_power=1e-3` the extra bins were dropped as empty
  anyway.

* **Decentred fits, `beam_centre` off axis (WP-A26, full-run follow-up).**  The
  polynomial order the off-centre ray fit is given (`_DECENTRED_FIT_POLY_ORDER`)
  is 16, was 10.  The 10 had been calibrated against a ray set the tracer was
  truncating at `|h| = |R|` on conic surfaces; WP-A1 stopped that truncation
  (correctly: the resurrected rays agree with an exact conic trace to 2e-19 m),
  the fit's data domain grew 2.4x on a fast conic, and at order 10 the decentred
  exit wavefront read **44.5 / 31.6 urad** of slope error against the analytic
  Fermat sphere at 0.5 / 1.0 beam radii of decentre.  At 16 it reads
  **2.37 / 1.68 urad** (2.16 / 1.96 before the truncation stopped).  Concentric
  calls are byte-identical; a decentred call pays ~1.56x at the fit.  *Way back:*
  `decentred_fit_poly_order=10`; a caller's value above the constant is honoured
  as before.

### Maslov / GBD / FGA and the asymptotic family

* **`apply_real_lens_maslov(normalize_output='none')` (S4)** now returns a
  physically-scaled field: its absolute amplitude changes by
  `1/(i lambda |det ds1/dv2|^(1/2))` relative to v5.45 (Van Vleck amplitude and
  the `k/(2 pi i)` prefactor).  The default `normalize_output='power'` is
  unaffected except for the small real shape change from the corrected density
  (0.44 % of the `abs(E)` profile on a benign converging chart, 0.30 % at
  NA 0.13, unbounded on an aberrated one).
* **`integration_method='auto'` no longer selects `local_quadrature` (S2).**  It
  falls back to `stationary_phase` and warns.  Pass
  `integration_method='local_quadrature'` explicitly to keep the old routing
  (the integrator itself is now correct -- principal axes, a window, and the
  window divided back out); pass `'quadrature'` with an explicit `n_v2` for an
  exit-plane field, or `output_plane_distance=` to move the observation plane to
  where the asymptotics belong.
* **The Maslov chart is built on the exit VERTEX plane (S3)** -- 31 waves of
  defocus on an f/19 singlet before.  `fold_split`'s free-space legs honour `dy`
  (S11).
* **`apply_real_lens_maslov` validates `stop_index` (WP-A2 hand-off)**: an
  out-of-range value now raises where it previously warned and continued.
* **`apply_real_lens_maslov_vector` applies ONE joint normalisation** to the
  Jones pair instead of normalising `E_x` and `E_y` independently (which forced
  the output polarization ratio back to the post-Fresnel input ratio).
* **GBD: the beamlet Gouy / Collins phase was conjugated (S5).**
  `gbd_asm_gouy_phase`, `gbd_field_to_asm` and `asm_field_to_gbd` are now no-ops
  (`0.0` and the identity), emit a `DeprecationWarning` and are scheduled for
  removal in v5.48.  **Migration: delete the call** -- a GBD free-space field
  already matches `angular_spectrum_propagate` in absolute phase.  For a general
  propagator-agnostic reconciliation use `match_global_phase`, unchanged.
* **`_lens_jax` (both JAX lens entry points) now REQUIRE
  `jax.config.update('jax_enable_x64', True)` (S7)** and refuse loudly without
  it.  With x64 off the pre-fix code returned complex64 for a complex128 input
  and its phase screen differed from the float64 one by 1.71e-05 waves rms /
  8.17e-05 waves p-v.  The NumPy `apply_real_lens_traced` /
  `apply_real_lens_maslov` are unaffected.
* **Every `L` entry of `aberration_tensor` and every pixel of
  `propagate_modal_asymptotic` changes scale by `1/(lambda^2 |det J|)` in
  `abs(.)^2` (Y2)** -- the Van Vleck--Maslov normalisation.  Measured factors on
  the two shipped fixtures: 8.362145e+16 (R1 = 60 mm, ap 12 mm) and
  1.486604e+17 (R1 = 500 mm, ap 4 mm), which reproduce the previously-pinned
  `abs(L_00)^2` values to 6 significant figures when divided back out.
  `AberrationTensorResult.van_vleck_weight` (new, `None` by default) exposes the
  applied factor, so a caller that needs the v5.45 scale can divide it back out.
* **The asymptotic family's v2-linear phase stays inside the integrand (Y1)**;
  `extract_linear_phase`'s default changed.
* **`LGAberrationMerit` / `make_lg_aberration_merit_jax` are now a
  dimensionless coupling** `abs(L)^2 / abs(L_ref(0,0))^2` referenced to the
  aberration-free twin of the same optic, on both backends (VERIFY-A4).  **Any
  absolute threshold, weight calibration, logged value or stopping tolerance
  tuned against the old merit must be re-derived**: the (0, 0) contribution
  moves from `-4.79e+14` (v5.46-pre) / `+0.9968` (v5.45) to a Strehl deficit in
  approximately `[-3e-03, 1]`.  A composite merit's RELATIVE channel weights are
  unchanged in meaning -- every channel is divided by the same per-field-point
  constant -- so an optimiser converges to the same design; only the printed
  numbers and any absolute stopping tolerance change.  `LGAberrationMerit`
  gained `strehl_branch` (default `'sigma'`).
  `lumenairy.aberration_free_reference_fit` is the new public helper that builds
  the reference.

### Propagator kernels

* **Richards--Wolf `E_z` had the wrong SIGN (K16).**  Any code that consumed
  `E_z` from `richards_wolf_focus` coherently -- a three-component
  superposition, a Stokes / spin calculation, an optical-force integral -- was
  wrong by the sign of that component and now is not.  Intensity-only consumers
  (`debye_wolf_psf`, `abs(E)^2` maps) are bit-identical.  The `pupil` coordinate
  convention is now documented (K10) and is in CONVENTIONS section 7: it is the
  physical exit-pupil coordinate, not the projected ray direction.
* **`rayleigh_sommerfeld_propagate` gained
  `kernel={'auto','transfer','spatial'}`, default `'auto'` (K9).**  The
  historical point-sampled Green's function CREATED energy whenever
  `z < 2 N dx^2 / lambda` (measured `P_out/P_in` = 21.44 at N = 64 / dx = 2 um).
  `'auto'` selects the exact frequency-domain RS-I transfer function below that
  threshold and the historical build at and above it, so **every call at or
  above the threshold is bit-identical to v5.45**; only the regime the audit
  measured as broken is re-routed.  `'spatial'` now RAISES inside its alias
  regime rather than returning the wrong field.  Reached by
  `propagate(method='rs')`, `propagate(method='hf')` and
  `propagate_huygens_fresnel`.  `rs_alias_free_distance(N, dx, wavelength)` is
  now public API for sizing a grid.
* **HFPI amplitudes change by orders of magnitude (K13, K18, and the cascaded
  case V1).**  The estimator is now the Huygens--Fresnel integral with the
  source-area normalisation; cascaded amplitudes were additionally low by
  `n_paths * z_to_aperture`.  Phase structure (fringe positions, interference
  contrast) is unaffected.  **Pass `normalisation='legacy'` to restore the raw
  path sum**; it MUST match the value passed to the accumulator, and the
  library's entry points thread one value to both.
  `apply_aperture_diffraction` and `apply_vector_aperture_diffraction` gained
  the same `normalisation` kwarg (`'physical'` default).  Code that
  re-normalised HFPI against an ASM reference should drop that step.
* **`rng=None` now draws fresh entropy on the HFPI family (K19)** instead of
  reusing a fixed stream.  **Pass an explicit `rng=` for reproducible runs**;
  every determinism test in the suite already did.
* **`wavelength` is keyword-required on `hfpi` / `vectorial_hfpi` (K12).**  Add
  `wavelength=` to any direct call.
* **`apply_vector_aperture_diffraction(vector_projection=...)` defaults to
  `True` (K17)** and the operation it names changed: the "vectorial" propagator
  previously measured identical to two scalar HFPI runs at twice the cost
  (`max abs(Ex_vec - Ex_scalar)` 1.9e-23, 45-degree `max abs(Ey/Ex - 1)` <=
  1.1e-16, i.e. zero depolarisation).  With the projection on, `abs(Ez)^2` =
  1.40e-2, cross-pol 9.3e-5, 45-degree 0.143, and `abs(E)^2` is conserved to
  `1 - 1.1e-15` against the old opt-in's 0.841.  **`vector_projection=False`
  reproduces the pre-v5.46 behaviour exactly.**  Pass `return_ez=True` for the
  longitudinal component; the historical 2-tuple return is unchanged by default.
* **`propagate(method='hf')` returns an ndarray like every other method (K20).**
* **`...with_opl_callable(chunk_output=)` is un-deprecated and functional
  again (K22)** -- it had been deprecated to a no-op, which is why the HF OPL
  quadrature took 119 minutes at `N_in = 256`.
* **Single-precision SAS (K3)** lost its ASM-Fresnel correction to
  cancellation; the rewrite also moves the complex128 default path.
* **`backend.scipy.jv(v, x)` computed `scipy.special.jv(x, v)` (K2)** -- the
  arguments were swapped.
* **The HF / MHS resample renormalisation fabricated energy across a crop
  (K11)**, and a 0.5 % pitch change was a silent no-op on `hf` (K21).
  `propagate_through_system` now warns when a Fresnel / SAS leg's resample-back
  CROPS the field (K6).

### Traced-carrier chain

* **The focal-peak readout no longer collapses when the reference carrier is a
  few percent off the beam (C1).**  The standoff resolver now carries a beam
  term.  The default standoff is UNCHANGED for every field whose envelope is
  flat (the beam term is exactly 0.0 there, verified over the resolver's own
  6 NA x 10 extent calibration matrix -- 60 cells, 0 with a non-zero beam term,
  and the resolved leg bit-identical).  On a field whose envelope carries
  residual curvature the leg is LONGER and the answer more accurate; **if a
  caller needs the old number, pass `standoff=` explicitly**.  The new
  containment guard REFUSES configurations that previously returned a
  silently-wrong spot; `on_focus_containment='warn'` downgrades it.
* **`aggregate` now sums at the members' own dtype.**  An all-complex64 fan is
  accumulated in complex64 where it used to be widened to complex128, so
  `aggregate(...).field.envelope.dtype` follows the inputs and the coherent sum
  carries float32 accumulation error (measured 7.6e-08 relL2 against the
  complex128 sum of the same 16 fields, inside the `sqrt(K)*eps32` = 4.8e-07
  random-walk bound).  That is the point of the change: 4.29 GB saved per grid
  at N = 16384.  Widen the inputs if you need the old accumulation.
* **A tilted complex64 chain stays complex64 (C3)** -- it used to promote to
  complex128 through a whole-grid chief-ray ramp.
* **`carrier_referenced_fit_radius` fits about the beam, not the grid origin
  (C2).**
* **`CarrierField` attribute assignment now emits a `DeprecationWarning`
  (C5).**  The class is scheduled to become `frozen=True` in **v5.48**.
  Assigning to a built field bypasses every `__post_init__` invariant --
  envelope shape vs the grid, complexity, wavelength, provenance
  canonicalisation.  The assignment still takes effect today, so no caller
  breaks; migrate to `with_provenance` / `re_reference` /
  `dataclasses.replace` / a fresh `CarrierField`, and for in-place accumulation
  to `np.add(acc.envelope, other, out=acc.envelope)` -- the same arithmetic bit
  for bit, with no rebind.

* **`focus_readout` / `output_grid` windows wider than one Bluestein period
  (WP-A25, full-run follow-up).**  A caller who waives the replica refusal
  (`on_replica='ignore'`) can now pass `replica_fill='zero'`: the samples the
  transform cannot measure come back zero instead of as periodic replicas of
  the core, which win every argmax / peak / encircled-energy reduction once the
  window is wider than TWO periods (the P2 design battery's unclipped doublet
  read FWHM 20.50 um / EE(2 waists) 0.495 against an analytic 17.41 um / 0.997
  that way; blanked, 18.50 um / 0.997).  The default `'repeat'` is unchanged, so
  no existing call moves; each chain stage dict carries a
  'readout_faithful_samples' entry saying how much of the window is
  measurement, and the refusal message states the
  two regimes instead of promising a safe peak.

### Analysis metrics

* **`wave_opd_2d` slipped whole waves on any aberrated pupil (A1)** -- the
  unwrap had no anchor.  It now anchors its piston at the pupil centre and
  reports when no unwrap can succeed.  **A pupil that does not straddle the grid
  origin is anchored on its rim instead, so a stored absolute `opd_map` piston
  from a strongly curved pupil may move by a whole number of waves** (measured
  +1.0000 and +2.0000 waves on a 1.2-waves-rms coma pupil decentred by
  (+60, -40) and (+110, +90) um, against 0.0000 centred).  The piston it stored
  was arbitrary.  Shape, PV, RMS, Zernike coefficients above piston and every
  nearly-flat map are unaffected.  `unwrap_phase_2d` is the new public masked
  2-D unwrap kernel.
* **Strehl used a PARAXIAL reference (A2).**  The denominator is now an exact
  spherical reference.  **Any recorded Strehl from an f/# faster than ~f/10 was
  inflated by `1/S_ref` and will now read LOWER -- correctly**; a Strehl above 1
  for a diffraction-limited pupil is no longer produced (f/2: reference 1.4292;
  f/2.5: 1.0988; f/50 unchanged to 1e-6 relative).  The "Strehl can exceed 1 in
  some edge cases" note described this defect, not a methodology consequence.
* **`shack_hartmann`'s `wavefront` was exactly HALF (A3)** and is now right.  It
  gains `reconstruction={'southwell','itoh'}` (`'southwell'` is the new
  default).  **A lenslet whose slopes are the NaN out-of-bounds sentinel now
  returns NaN in `wavefront` too**, instead of being integrated through as if it
  had measured zero slope -- the NaN pattern of `wavefront` matches `slopes_x`
  exactly.  Callers that reduce the map should mask (`np.nanmax`,
  `np.isfinite`).
* **`eval_image_plane_wfe` accepts `object_distance = float('inf')` (or
  `None`) (A4)**, which is the correct way to ask for an infinite conjugate --
  a large finite number cancels catastrophically in float64 (at 1e6 m the chief
  ray sat 589 um off axis and PV read 213.5 waves against the true 3.59).  A new
  `field_max_rad` kwarg (or `prescription['field_max_rad']`) carries the
  off-axis field at infinity, where a field point is a DIRECTION rather than a
  height; a non-zero `field` at infinity without it is refused, and a
  `field_max_rad` at or beyond 90 degrees is refused on the ANGLE.  **`field`
  keeps its object-position sense at BOTH conjugates**: `field = (0, +1)` is an
  object above the axis either way, so the chief travels towards `-y` and the
  direction cosines are `L = -sin(Hx * field_max_rad)`,
  `M = -sin(Hy * field_max_rad)` -- the NEGATIVE of `raytrace.ray_fan`'s
  `field_angle`, which is a ray-direction angle.  PV and RMS are sign-blind, so
  only a per-ray comparison sees the difference.  A finite `object_distance`
  that has lost the surface sag to cancellation now warns (gated on the
  mechanism: the intersection error exceeding a tenth of a wave).
* **`gerchberg_saxton`'s reported error was off by `N_pix` (A5)**, and
  `gerchberg_saxton_jax` now follows the x64 flag as `jax.numpy`'s own default
  float type does.  **A caller who wants the historical single precision under
  x64 passes `dtype=np.float32` explicitly.**
* **`plot_stokes` used the x extent for both axes (A5 / A7)**, and two
  half-pixel conventions disagreed.

### Thin elements, DOEs and materials

* **Three bundled Sellmeier rows held a DIFFERENT GLASS (E1)** and were the only
  dispatch path for those names.  Indices from those names change.  A VALUE
  cross-check over every bundled dispersion row now runs, so the class cannot
  recur.
* **A catalogue lookup outside the page's data range now RAISES instead of
  returning NaN (E2)** -- `get_glass_index('SILICON', 633e-9)` returned `nan`
  and `get_glass_index_complex` returned `nan + 0j`, with only a validity
  *warning*.  **A caller that relied on the NaN as an in-band "no data" signal
  must catch `ValueError`** (or test the range first); in-range lookups are
  bit-identical (SILICON 3.5003 at 1.31 um, 3.4757 at 1.55 um, 3.4150 at 10 um)
  and every other catalogue glass is unaffected.  Separately,
  `get_glass_index_complex` now honours the documented `kappa = 0` fallback
  instead of raising for exactly the common bulk materials.
* **`generate_turbulence_screen` delivered 2x the requested phase variance
  (E3).**  The spurious `sqrt(2)` is gone: every screen from this entry point is
  now smaller by exactly `sqrt(2)` on the same seed (`new * sqrt(2) == old` to
  5.5e-16 relative).  Runs tuned by eye against the old screen were running
  1.5x stronger turbulence than requested at small separations (effective
  `r0 = r0 / 2**(3/5)` = `r0/1.516`).  **To reproduce the old numbers exactly,
  ask for `r0_old_equivalent = r0 * 2**(-3/5)`.**  `subharmonics=N` (the Lane
  low-frequency correction) is new and is now forwarded by
  `propagate_through_system`'s `'turbulence'` element as
  `{'type': 'turbulence', ..., 'subharmonics': 3}`; the default 0 keeps a chain
  without the key bit-identical.
* **`apply_grin_lens` was 36 % wrong at the quarter pitch its own Notes
  recommend (E5).**  The screen applied the short-rod power `n0 g^2 d`; the
  rod's exact paraxial ABCD has `C = -n0 g sin(g d)`, so the two differ by
  `sin(gd)/(gd)` -- 0.9851 at `g d = 0.30`, **0.6366 at the quarter pitch
  pi/2**.  **`thin_form=True` reproduces the previous screen bit-identically**
  and warns above `g d = 0.2`, naming the measured factor.  On the exact path,
  `g d` beyond the quarter pitch warns that a single screen carries the rod's
  power only.
* **`make_bsdf` is strict about unknown keys (E6).**  ANY key the chosen `kind`
  does not consume is now a `ValueError`, so a surface `bsdf` spec that carried
  a free-text annotation (`'comment'`, `'source'`, `'notes'`) alongside its
  parameters used to be accepted and is now rejected.  Move such keys out of the
  spec dict -- the alternative, a silently-ignored key, is the defect this
  closes.  `A` / `B` / `C` are now accepted as aliases for `b0` / `l` / `s`, and
  supplying both spellings of one parameter raises.
* **BSDF sampling draws different random numbers for a given seed (E6)** --
  `sample()` on all three models and `sample_scatter_rays` use a vectorised
  batched path and an exact inverse CDF (113x lambertian / 327x gaussian /
  377x harvey_shack).  The sampled DISTRIBUTIONS are unchanged; the per-ray
  ordering is not.  A user subclass that implements only the ABC's abstract
  `sample` keeps working through the per-ray fallback.  Harvey-Shack TIS
  under-read by up to 32 % and is now right.
* **The `'air'` short-circuit now consults the registry (E7)** so an ambient
  model is implementable -- **by the canonical LOWER-CASE key only**.
  `get_glass_index('AIR')` and `'Air'` honour `GLASS_REGISTRY['air']`, but a
  callable stored under a mixed-case key (`GLASS_REGISTRY['Air'] = ...`) is
  still silently ignored and the lookup returns 1.0.  Register ambient models at
  `'air'`.  **No default changes**: `'air'` ships unregistered, `list_glasses()`
  is unchanged (77 names), and `'vacuum'` / `'__MIRROR__'` still raise.
* **`apply_aperture(edge='gray')`** is new: an area-weighted aperture edge.
  `create_periodic_phase_mask` no longer assumes a square cell without checking
  (E7).

### Polarization, coatings, sources, algebra, memory

* **`polarization='te'` applied the TM coefficient to a TE beam (Z1)**, and
  every unrecognised spelling did the same silently.  The accepted set is now
  `{'s','te','p','tm','avg'}`, case-insensitive, and **anything else raises**.
  Callers that meant `'p'` should say so; callers that meant `'te'` were getting
  the wrong physics and now get the right one.  `'s'`, `'p'` and `'avg'` are
  bit-identical (the TMM itself is untouched: the audit's Airy / Rouard oracles
  still agree to <= 6.7e-16 on R and <= 7.8e-16 on T).
* **Gaussian-Schell / Schell ensembles are no longer bit-identical for a given
  `rng` seed (Z2)**: they realised the grid-PERIODISED coherence kernel, so
  opposite edges of the grid came out ~99 % coherent (measured
  `max abs(mu - Gaussian)` 0.9949 -> 0.0081 at `sigma_g/L` = 0.313).  **The
  escape hatch `pad_sigma=0.0` reproduces the pre-fix path bit-for-bit.**  The
  factories warn when the grid is too short for the requested coherence length.
* **`FreeSpace(d)`'s default propagator is now `'asm'` (Z3)**, so the delivered
  grid agrees with the ABCD the operator reports.  **Pass `method='auto'` to
  restore the dispatcher-selected kernel and its resampling.**
  `algebra.from_prescription` keeps `method='auto'` (measured pitch-preserving
  on singlet / meniscus / doublet at N = 256, dx = 8 um).  `FreeSpace` now also
  reports when the pitch-preserving default has CLIPPED the beam at the window
  edge.  The PITCH CONTRACT is documented on `Operator.abcd`: a ray matrix
  describes `(height, angle)`, not sampling -- read the delivered pitch off the
  returned Source / tuple, never off `abs(A)`, unless every `FreeSpace` in the
  chain is pitch-preserving.
* **`estimate_lens_memory(lens_model=...)` is case-SENSITIVE and validates
  (Z3)**: a differently-cased or misspelled value was reserving the wrong budget
  and now raises.  `'traced'` (the default) and `'real'` are bit-identical.
  `parallel_amp` is inert for `lens_model='real'`, and the `'real'` estimate
  itself was under-predicting `apply_real_lens`'s peak by up to 2.8x.
* **`lumenairy.algebra.from_prescription` the MODULE no longer shadows the
  function of the same name (Z4).**  `Operator.from_prescription` remains the
  canonical spelling; the free function stays submodule-only.
* **Deprecation warnings name the CALLER, not lumenairy (Z4)**, so a
  `DeprecationWarning` filtered by module now behaves.

### Rigorous grating solvers (PMM / RCWA / BOR)

* **`PMMStack`'s default `min_feature` is now `period * 1e-3` (was
  `period * 1e-5`) (G2)**, above the measured sliver hazard band instead of at
  its bottom (0 of 11 degree-scattering rungs against 6 at the old default).
  **A caller who relied on the old value -- to keep a deliberate sub-nm
  cross-layer offset, or to reproduce a number measured before this release --
  gets it back with `min_feature=period*1e-5`.**  The snap moves walls by at
  most `min_feature/2`, so a stack WITH colliding cross-layer walls can now see
  its solved geometry differ from the requested one by up to 5e-4 of a period; a
  stack WITHOUT them is byte-identical (no pair inside the threshold ->
  identical grid -> identical answer).  The snap has always been
  cross-layer-pairs-only: a close pair a single layer owns (an intentional thin
  liner) is never thinned.  The union grid now WARNS when it snaps such a pair.
* **The differentiable `PMMStack.solve` twin ran NO guards (G1)** -- it returned
  before every one of them, so a gain superstrate that raises on the NumPy path
  returned silently-wrong answers on the JAX path.  All the concrete guards now
  run there too.
* **`PMM2DStackHybrid(formulation='li')` no longer depends on which axis you
  drew the grating along (G5).**  The per-slot Li operators were never routed,
  so a y-patterned layer got the y-axis inverse-rule operator on the Ex slot and
  Laurent on Ey -- both slots anti-Li.  One physical grating gave two different
  answers depending on the axis it was drawn along (T00 at `n_orders` 9:
  0.0334736588 vs 0.0322424723, a 5.3 % spread; now identical to 3.4e-14), and a
  one-layer stack disagreed with `pmm_efficiency_2d_cell`, which is documented
  as the same physics.  Numbers move for every `'li'` stack solve -- onto the
  correct answer.  Both `symmetry='auto'` and `symmetry=False` carried the
  defect; both are fixed.
* **`pmm_jones_2d` gained `formulation='auto'` (G6)** -- `'fff_nv'` on a
  separable in-plane cell, `'laurent'` otherwise, `'laurent'` on the JAX path --
  and `return_jones_transmission=True` (G13), the transmission Jones a
  transmissive metasurface QWP is actually designed against.  The DEFAULT stays
  `'laurent'`, so nothing moves unless you opt in; `'auto'` is the recommended
  setting for new code.  The docstring's accuracy ordering is the REFLECTION
  ordering -- on the TRANSMISSION retardance `'li'` is the most accurate of the
  three at `n_orders >= 9` (0.03 degrees against 0.17-0.34 for `'fff_nv'`).
* **A prepared 2-D sweep now folds, truncates and warns like the direct entry
  (G8).**  A sweep built at the defaults takes the even-parity fold, so its
  numbers move by ~1e-13 -- onto `pmm_efficiency_2d`'s default answer.  **Pass
  `symmetry=False` to `prepare_pmm_2d*` / `*_vs_wavelength` for the previous
  bits.**  A lossless sweep in an ill-conditioned `(degree, n_orders)` corner
  will now emit the closure warning it always should have.
* **The staggered 2-D family gained `max_pencil_dof` (default 12 000) and a
  REDUNDANCY warning.**  An unguarded ~1000x cost cliff (measured 498 s CPU /
  8.4 GB for a solve that needs 0.22 s through `pmm_efficiency_2d_cell`) now
  refuses on the pencil dimension, and a redundant SEGMENT grid warns naming the
  smallest uniform lattice that holds every wall on either axis -- the number
  you can actually follow, which for a shared-grid stack is the lcm over the
  layers' joint wall set.  `max_pencil_dof=` on any layer acknowledges and
  silences it.  It warns rather than refusing because splitting a region into
  more segments is a legal h-refinement.
* **The RCWA Rayleigh / Wood-anomaly nudge is now a symmetric bracket and it
  warns (H2).**  `rcwa_efficiency_1d`, `rcwa_jones_1d`,
  `rcwa_jones_1d_segments`, `rcwa_efficiency_2d`, `rcwa_efficiency_2d_shapes`,
  `PreparedRCWA2D.solve` (built by `prepare_rcwa_2d`; before v5.46.0 the warning
  named a class that does not exist, so grepping a captured pre-5.46 log for the
  real name finds nothing), `rcwa_jones_2d` and `RCWAStack.solve` return DIFFERENT
  numbers at an exact Wood anomaly than before (closer to the exact-wavelength
  answer) and warn there.  **Off-anomaly solves are bit-identical and
  unwarned.**  The effective wavelength actually solved is reported (`wl_eff`).
  `RCWAStack.solve(retain_internal=True)` keeps the one-sided nudge -- the
  retained per-layer partial S-matrices are not linear in the field, so
  averaging them is not defined -- and says so in its warning.  Under
  `jax.jit` the same anomaly used to return all-NaN; the grazing mode is now
  regularised in place and stays evanescent.
* **`rcwa_jones_2d(formulation='fff_nv')` manufactured form birefringence on a
  symmetric cell (H3).**  It now symmetrizes and emits a validated-scope warning
  on a curved cell; `allow_nonseparable_nv=True` acknowledges it.  **A cell that
  is not transpose-symmetric returns different numbers than before** -- measured
  `max abs(dJ)` 8.3e-04 at `n_orders` 4 falling to 1.2e-04 at 12, inside the
  truncation error, with both forms converging to the same limit.  A user
  pinning `fff_nv` Jones values will see the move.
* **`guided_modes` returned an EMPTY list for every weakly-guiding fiber (H1)**
  and now returns the modes; a SHORT result is no longer silent either.
* **`PMMStack.internal_field(pol=...)` takes the family's `'te'`/`'tm'`/`'s'`/
  `'p'` spellings (G4)**, and `set_source(angle=A, theta=T)` with `A != T` is no
  longer silent.  `PMMStack.prepare().solve()` refuses instead of silently
  dropping propagating orders.
* **`pmm_2d_order_drift` is new (G7)**: the per-order convergence signal that
  lossless energy closure cannot give you (closure improved monotonically while
  T00 swung 35 % between neighbouring truncations).  `energy_tol=` is accepted
  on the scalar 2-D entries.

### I/O, prescriptions and the optimiser

* **CODE V `DIM M` means MILLIMETRES, and `C` / `I` are recognised (I1).**
  Files written by lumenairy BEFORE this release with the default `units='M'`
  carry `DIM M` with SI-metre numbers.  The writer now stamps a format marker
  (`! LUMENAIRY-SEQ-FORMAT 2`) next to its generator banner, and
  `load_codev_seq` uses the pairing *banner present + marker absent + a `DIM M`
  line* to identify such a file exactly: it is read with the legacy metre scale
  (so its values are unchanged) and raises a `UserWarning` saying so.
  **Re-export it once to get a file CODE V can read, or pass the new
  `dim_units=` kwarg (`'M'`/`'C'`/`'I'`/`'SI'`) to force a reading.**  Files
  from CODE V itself, and files written from this release on, are unaffected.  A
  pre-release file written with `units='MM'` or `units='IN'` needs **no**
  migration and gets no warning: those tokens meant millimetres and inches then
  and still do.
* **HDF5 `compression` and `chunk_size` default to `'auto'` (I7).**  New files
  written by the four storage functions are larger by ~5.6 % for complex fields
  and are not gzip-filtered; existing files are unaffected and still read.
  Measured 24x faster writes / 3.3x faster reads at 4096^2, because gzip on
  incompressible complex data buys nothing.  **Pass
  `compression='gzip', compression_opts=4` to restore the old default.**
  `append_plane` on a `.zarr` store now warns that `compression` /
  `compression_opts` are dropped (the Zarr path has no compression parameter at
  all) instead of ignoring the request silently.
* **`THORLABS_CATALOG['LA1509-C']` was a 200 mm lens under a 100 mm part number
  (I6).**  Every catalogue row is now checked against its own part number.
* **CODE V mirrors, conics and aspheres are parsed instead of dropped (I3);**
  powered air-to-air surfaces survive the Zemax window auto-detect (I2);
  cylindrical / biconic surfaces no longer export as spheres in silence (I4);
  `scale_prescription` is self-similar for Forbes-Q, diffractives and the
  stored BFL (I7).
* **`design_optimize(method='newton')` now says that it drops bounds (I8)**, and
  `design_optimize_multi_objective` refuses an infeasible run instead of
  returning one.  `create_zoom_configs` no longer writes glass thicknesses or
  truncates silently.
* **`MinEdgeThicknessMerit` and `edge_thickness`** are new.

### Designer UI and the lens library

* **The point-source object distance comes from the element geometry (U3).**
  A design whose source form said e.g. 1000 mm while the first lens sat at
  200 mm previously under-filled the entrance pupil by 5x; it now fills it
  correctly.  The form field is honoured only when no optic has been placed yet,
  and its tooltip says so.  **To reproduce the old numbers, move the first
  element to the distance the form field named.**  An infinite object distance
  is exported as "at infinity".
* **`SystemModel.to_prescription()` exports the system the layout shows (U1,
  U2)** -- mirrors carry `is_mirror`, every surface carries its own
  `semi_diameter`, and the stop flag survives.  A per-surface `semi_diameter` is
  no longer clipped by the `elements` matcher, on either the NumPy or the JAX
  resolver.
* **A folded library entry saved before the U1/U2 fix now loads with a DIFFERENT
  (correct) EFL/BFL/aperture set** and says so once per entry with a
  `UserWarning`.  `load_lens` back-fills `is_mirror` / `semi_diameter` /
  `is_stop` from the entry's own `elements` list by position, and only when the
  two lists are provably consistent (same length, at least one mirror, no
  surface already carrying `is_mirror`, and every radius matching bit for bit).
  Measured on a concave fold mirror (R = -200 mm, semi-diameter 25 mm) followed
  by an N-BK7 singlet: -15.2 % EFL and +16.7 % BFL before, bit-identical to the
  layout after.  **Re-saving the design from the designer produces a
  prescription that needs no repair and silences the warning.**  Unfolded
  entries, modern entries and `.zmx`-shaped prescriptions are bit-identical to
  before.
* **A wave-optics run no longer disables pyFFTW / SciPy FFT for the whole
  process (U4)**, and `lumenairy.ui` no longer imports matplotlib at module
  scope.

### Packaging, configuration and public API

* **`threadpoolctl` is a new HARD dependency.**  `pip install lumenairy` now
  pulls it (pure Python, ~30 KB; environments with scikit-learn already have it
  as a transitive dependency).  Nothing breaks without it -- the library
  degrades exactly as before -- but the BLAS caps it advertises
  (`set_blas_threads`, `rcwa_blas_threads`, `@_with_blas_limit`) only take
  effect with it installed.  Measured on a 24-thread Windows OpenBLAS box: a
  1-D TM RCWA solve at `n_orders=81` takes 18.2 s unpinned against 0.13 s at one
  thread (140x).
* **`lumenairy.override(**knobs)` is the supported way to set a process
  global.**  Every registered knob is restored in reverse order on every exit
  path -- normal return, `break` or exception -- with a roll-back if a setter
  raises partway through entry, and an unknown name raises BEFORE the first
  setter runs.  17 knobs are registered today (12 in `fft_infra`, plus
  `max_ram`, `cache_budget`, `storage_backend`, `library_path`,
  `blas_threads`).  The bare `set_*` / `get_*` pairs still work and are
  unchanged; `lumenairy_context` is unchanged.  See CONVENTIONS section 10.1.

  ```python
  import lumenairy as la

  with la.override(fft_threads=1, pyfftw_planner='FFTW_ESTIMATE'):
      ...  # restored on every exit path, including an exception
  ```
* **15 names were promoted to the package root** (`lumenairy.__all__` 708 ->
  723): `unwrap_phase_2d`, `clear_meshgrid_cache`, `meshgrid_cache_bytes`,
  `zernike_basis_cache_bytes`, `MinEdgeThicknessMerit`, `edge_thickness`,
  `pmm_2d_order_drift`, `exit_vertex_transfer`, `EXIT_VERTEX_GRAZING_TOL`,
  `resolve_exit_index`, `vertex_plane_transfer_t`, `exit_vertex_transfer_jax`,
  `seed_entrance_eikonal`, `aberration_free_reference_fit`, `override`.  Plus
  `rs_alias_free_distance`, renamed from the private `_rs_alias_free_distance`
  (which is kept as an alias for existing importers).
* **`raytrace` gained one shared exit-vertex transfer** (audit section 15.1):
  `TraceResult.at_exit_vertex()`, `exit_vertex_transfer(bundle, n)`,
  `exit_vertex_transfer_jax(state, n)`, `vertex_plane_transfer_t`.  **Replace
  every hand-written `t = -z/N; opd += n*t; x, y += (L, M)*t; z = 0` block with
  it.**  `raytrace.trace()` leaves every ray at its intersection with the LAST
  surface, i.e. at `z = sag(rho)`, not on the exit-vertex plane; the audit found
  six hand-written corrections and five consumers that had forgotten it.  The
  helper differs from those copies in its grazing policy: a grazing ray
  (`abs(N) <= EXIT_VERTEX_GRAZING_TOL = 1e-30`, finite) dies with
  `RAY_MISSED_SURFACE` rather than being teleported.
* **`opd_fan_data` now subtracts a reference sphere (R1)** and off-axis fans no
  longer carry a launch-plane tilt (R2, through the new
  `opd_seed='plane'|'eikonal'` and the functional `seed_entrance_eikonal`).
  **Any hard-coded axis limit or threshold calibrated on the old OPD-fan numbers
  -- 3.1x too large and of the wrong sign -- needs re-checking.**
  `seidel_coefficients` now includes the conic and aspheric terms (R3); conic
  surfaces no longer falsely report `RAY_MISSED_SURFACE` (R4); the
  diffraction-order kick carries the medium index (R5); and `rays_from_field`
  no longer aliases at half the grid Nyquist (R6).
* **The test suite's own contract was corrected**, which matters only to
  contributors: the unit lane is ~3.63 h (the "fast (< 30 s) API-contract tests"
  claim was wrong by ~440x), the slow lane is re-marked at the > 2 min/file bar,
  `.test_durations` has a staleness gate, `ruff` is blocking and lints
  `lumenairy/ui/`, and CPython 3.14 is in the CI matrix.
* **Three configuration objects for the `apply_real_lens` family --
  `LensGeometry`, `LensNumerics`, `LensResources` -- and a `LensConfig` that
  holds all three.  NO MIGRATION IS REQUIRED: this is purely additive.**  The
  five entry points still take every keyword they took before, with the same
  defaults and the same answers; the objects are a second way to spell the same
  call, for the case the audit named -- a study that sweeps one axis while
  holding a dozen settings fixed, where the settings were previously a dozen
  loose keywords copied between five call sites.

  ```python
  import lumenairy as la

  numerics = la.LensNumerics(ray_subsample=2, newton_poly_order=8,
                             newton_fit='spline')
  resources = la.LensResources(n_workers=4, parallel_amp=False)

  E_out = la.apply_real_lens_traced(
      E_in, prescription=rx, wavelength=633e-9, dx=dx,
      numerics=numerics, resources=resources)
  ```

  which is bit-identical to passing `ray_subsample=2, newton_poly_order=8,
  newton_fit='spline', n_workers=4, parallel_amp=False` as loose keywords.  The
  objects are frozen dataclasses (hashable by value, comparable, `repr`-able),
  `LensConfig.from_kwargs(...)` / `.to_kwargs()` round-trip, and
  `.narrowed_to(fn_name)` drops the fields a given entry point does not accept
  so one config can drive all five.  Mixing an object with the loose keyword it
  also sets raises rather than silently picking one.  Full field tables, the
  role each object plays and the validation rules are in
  [`docs/lens_configuration.md`](docs/lens_configuration.md).
* **Version-history narrative moved out of the source into `docs/history/`
  (contributors only; no behaviour change).**  Several modules carried
  thousands of lines of `vN.M (audit X): pre-fix this did A, which was wrong
  because B, now it does C` commentary.  Those blocks now live in
  `docs/history/<module>.md`, reproduced verbatim under the source line they
  came from, so `git log -S` on any phrase still lands on the commit that wrote
  it.  Nothing the interpreter executes changed: each document's header records
  the SHA-256 of the module's AST (docstrings and positions removed) and of its
  token stream (comments and docstrings dropped), both taken from the
  pre-relocation file, and `tests/unit/test_audit2609_a17_history_relocation.py`
  recomputes them on every run.

  **The rule that follows from that pin: a commit that intentionally changes
  code in a module with a history document re-records that document's
  fingerprints in the same commit, and says why.**  Use
  `python scripts/record_history_fingerprints.py <module> --reason "..."`;
  `--check` reports drift without writing.  The `--reason` is mandatory on a
  write and is appended to the header as a `re_recorded:` line, so the header
  carries every baseline move and its justification.  Never hand-edit a hash.
  `CONTRIBUTING.md` has the same rule with the commands.
* **Three documentation and diagnostic corrections** worth knowing if you grep
  logs or read tooltips:
  * `scripts/check_doc_identifiers.py` is now committed beside
    `check_source_line_citations.py` and gated by
    `tests/unit/test_audit2609_a21_doc_identifiers.py`.  It resolves every
    backticked identifier in `README.md`, `ROADMAP.md`, `Migration-Guide.md`
    and `CONVENTIONS.md` against the installed package and exits non-zero on
    one that does not exist -- so a name in these documents is a name you can
    import.  It needs no network and takes ~4.5 s.
  * The staggered-PMM 2-D shared-grid advisory is caught by a **message**
    filter, not a module one:
    `-W "error:.*eps_cell is a SEGMENT grid:UserWarning"`, or the same string
    as a pytest filterwarnings entry.  A `module=` filter cannot work here at any
    *correct* `stacklevel`, and that is not a bug to fix: Python matches
    `module` against the frame `stacklevel` selects, and the whole point of a
    non-1 stacklevel is to point at YOUR code -- so a warning attributed
    correctly is by construction not attributed to the library module that
    raised it.  The exact spelling, the measurement table behind it and both
    entry points are documented beside the warning in
    `lumenairy/elements/pmm/twod_staggered.py`.
  * The `fast_analytic_phase` tooltip in the designer UI claimed "< 10 nm OPL
    error".  The measured figure is **~7 nm rms per mm of glass**, so on a
    10 mm element it is ~70 nm, not 10.  The tooltip and
    [`docs/subsystems/real_lens.md`](docs/subsystems/real_lens.md) section 4
    now both state the per-mm form.  Nothing computational changed -- only the
    claim about it.

---

---

---

## 5.47.0 -- adversarial audit remediation, Wave 4 (2026-09-14)

Wave 4 implements the performance and feature designs 5.46.0 deferred with a written plan
(the `WP-B*` reports under
[`docs/audits/AUDIT_ADVERSARIAL_EXHAUSTIVE_2026_09_11/fixes/`](docs/audits/AUDIT_ADVERSARIAL_EXHAUSTIVE_2026_09_11/fixes/))
and closes the two findings 5.46.0 left partially fixed; thirteen work packages, each with an
independent verifier.  Almost everything is opt-in behind a
new keyword whose default reproduces 5.46.0 byte for byte.  The exceptions are listed first,
each with the finding ID, what changed, and the way back where one exists.

### Defaults that move

**Maslov lens, non-collimated input (S6; `apply_real_lens_maslov`).**  For a non-collimated
input with `integration_method` of `'stationary_phase'`, `'local_quadrature'`, or `'auto'`
where it resolves to `'stationary_phase'`, the returned field changes: the asymptotic saddle
now expands about the input field's local wavevector instead of the OPD-only stationary
point.  That is the fix.  Way back: `input_wavevector_saddle=False` on the call (the module
seam `lumenairy.elements.lenses_maslov._S6_INPUT_WAVEVECTOR_SADDLE` sets a process default).
`collimated_input=True` also pins the old saddle but re-sizes the pupil chart as well, so it
is not a way back to the old numbers.  `'quadrature'` and `'levin'` have no saddle and are
byte-identical.  Collimated inputs are unchanged everywhere.

**Analytic lens, displaced remap (L9; `apply_real_lens` with `surface_model='displaced'` on a
decentred, tilted or `sag_callable` element -- the default routing for such elements).**  The
returned field changes for three reasons, in decreasing size: the default launch lattice
moved from 181 to 257 rays a side (observables move about 1e-4 relative on a smooth input;
up to 0.38 of the peak on an input that was already aliasing at 181, where the cure is
`conjugate=`, not a lattice); the exit field is rebuilt by inverting the launch-to-exit map
instead of triangulating it (differences O(h^2) in the launch pitch; the pupil rim now lands
on the aperture rather than on the hull, so a truncated pupil gains back about 1 % of
transmitted power); and the carried envelope is cut at the grid's largest centred window,
which makes the answer mirror-symmetric at the cost of one input rim row and column.  Way
back for the lattice only: `displaced_n_side=181` (also `LensNumerics.displaced_n_side`).
The inversion and the window have no way back; the old answer was asymmetric by construction.
`apply_real_lens_traced`, `apply_real_lens_maslov`, the pointwise obliquity screen, the
meridional LUT path, the 1-D symmetric remap and every `'thin'` / `'tangent_facet'` /
`'tangent_facet_remap'` call are unchanged.

**RCWA, out-of-plane `fff_nv` (H3; `rcwa_jones_2d(formulation='fff_nv')` on a full 3x3 tensor
cell).**  The operator is now symmetrised over the two Li-2003 factorisation orders, as the
in-plane operator already was.  Numbers change by up to the spurious form birefringence a
single order manufactured (2e-4 to 5e-3 of the Jones scale on the audit's cells).  No way
back; the old answer broke the cell's own mirror symmetry.  In-plane cells are unchanged.

**The Fresnel leg of `propagate_through_system` (K6; `method='fresnel'` and per-element
`{'method': 'fresnel'}`).**  The leg now evaluates the Fresnel integral directly onto the chain
grid through the matrix Fourier transform instead of propagating onto the single-FFT natural grid
and cubic-interpolating back (which cropped the field outside `N dx`, paid the interpolator's MTF,
and on a non-square sample count scaled the y axis by the x ratio).  Against an explicit
double-sum oracle the leg reads 5e-16 to 5e-14 where it read 1e-4 to 4e-1.  Size of the move:
7e-15 where the natural grid already equalled the chain grid, about 1e-4 on a contained field,
about 1e-1 on a grid-filling one, 2.5e-1 on a non-square input.  A pinned `'fresnel'` chain result
must be re-baselined; there is no way back (the old answer was the cropped, interpolated one).
The leg's K6 crop warning is replaced by a window-loss warning of the same class that fires only
above the chirp-sampling bound `z = N dx^2 / lambda` (below it the matrix Fourier transform's own
faithful-zone warning covers the replica case); its under-sampled-chirp warning and its `z <= 0`
refusal are now prefixed by `fresnel_propagate_mft`.  The `'sas'` chain leg and the analytic lens's
in-glass `'sas'` / `'fresnel'` gap legs keep their resample-back and gate its method on window
against period: they move only where the requested window fits inside one chirp-Z reconstruction
period (in practice where the pitch coarsens), gaining a unit MTF there, and are byte-identical
everywhere else.

**Analytic lens, the 1-D symmetric displaced remap (L9 follow-up; `apply_real_lens` with
`surface_model='displaced'`, `displaced_mode='remap'` on a rotationally symmetric element).**  The
remap read the input at the entrance height through an interpolator that returns zero outside the
grid, so on a converging element the +x rim came back as a crescent of exact zeros while its -x
mirror carried the full envelope (paired mirror error 3-5 % of the field, worst pixel 0.65 of the
peak against an exact zero) -- pre-existing, on a CENTRED input, not only a decentred one.  The
read now uses the same centred window the 2-D remap uses; the answer is mirror-symmetric to 1e-16
at the price of the outermost input ring on both sides.  No way back.  The lattice-smoothing warning
now quotes the pitch the trace actually uses (the fan is thrown 3 % wider than the aperture) and
names a `displaced_n_side` that clears its own bar.

**Maslov propagator, non-collimated inputs (three Wave-4 corrections in `apply_real_lens_maslov` and its
JAX sibling).**  The pupil chart is sized from the input's MEAN launch direction plus its angular spread
instead of the second angular moment about zero, so a tilted input no longer inflates the chart threefold:
tilted inputs return a different (better) field -- at twice the lens NA fidelity against the exact integrator
goes from 0.000 to 0.91 -- and collimated, converging, diverging, speckled-about-zero and hard-apertured
inputs are byte-identical; to reproduce a 5.46 number on a tilted input pass the old sizing explicitly,
`input_na = 3 * sqrt(<v^2>)` of that field's own angular spectrum.  The S6 fallback additionally scores the
fitted wavevector's SLOPE error (`_K1_DERIV_RESIDUAL_MAX = 1.2`, derived on two charts) beside its value, so a
hard-edged or heavily speckled input above the bar now falls back to the OPD-only saddle with a warning that
names `integration_method='quadrature'` as the remedy, where it used to return an answer whose fidelity was
0.000; `input_wavevector_saddle=True` forces the previous behaviour.  `apply_real_lens_maslov_jax` carries the chief-ray displacement of a non-collimated input (its thin
screen landed a tilted input 2.7 % short; now 0.2 %), byte-identical on a collimated input;
`input_wavevector_saddle=False` restores the old screen.

**Universal dispatcher, a single-valued field at a caustic (WP-B7b; `apply_real_lens_universal(method='auto')`
at an `output_plane_distance` inside the caustic zone, when the field is single-valued AND the prescription is
inside the sag-screen aberration envelope).**  Those calls now route to `apply_real_lens` + exact angular
spectrum (`'phase_screen'`) instead of `apply_real_lens_fga`, because FGA converges to the WRONG field at a real
singlet focus: against a brute-force Rayleigh-Sommerfeld oracle on an exact conic raytrace its fidelity is
0.13-0.15 under fifteen sampling settings where the screen reaches 0.999, and the screen is closer at every NA
from 0.048 to 0.26 (rms spot error 7.2 um -> 0.02 um on the measured fixture; wall clock 7.3 s -> 0.7 s).  A
MULTI-VALUED field still routes to FGA, and so does an over-budget prescription (the H2 gate's own dual-oracle
measurement forbids the screen there; whether that condition should stay is escalated with the fixture that
decides it).  `apply_real_lens_auto` is not affected.  Way back: `method='fga'` (`caustic_pad_dof` only
narrows the zone; inside it the route is unchanged, so it is not a way back).  VERIFY-B7b traced the
FGA deficit itself to a reference-plane defect in the FGA transfer (the differential base-ray state is left
on the last surface while the image leg is added from the exit-vertex plane, a spurious phase of k times
the last surface's sag); with that repaired FGA scores 0.9998 at the same caustic, so this route is a
mitigation and the repair is the next work package.

**FGA on an even-aspheric prescription (WP-B7b; `apply_real_lens_fga`, `apply_real_lens_fga_vector`,
`apply_real_lens_universal(method='fga')` at `coarse_stride=1` with `exact_jacobian` at its `None` default or
`True`).**  The analytic-Jacobian predicate is now the analytic primitive's own domain, so an aspheric departure
takes the exact single-ray Jacobian instead of the finite-difference 9-ray bundle (the differential transfer
loses a 2.4e-9 relative FD truncation; trace count 9N -> N), and a field-decentred / tilted / sag-callable conic
FALLS BACK to FD where it raised `NotImplementedError`.  All-conic prescriptions are byte-identical.  Way back on
an asphere: `exact_jacobian=False`.

### Values that move in the last bits (no signature change)

* The single-layer RCWA entry points (`rcwa_efficiency_1d`, `rcwa_jones_1d`,
  `rcwa_jones_1d_segments`, `rcwa_efficiency_2d`, `rcwa_jones_2d`, `rcwa_efficiency_2d_shapes`,
  `PreparedRCWA2D.solve`) compute the two transmitted / reflected amplitude products through a
  closed form with one star inverse instead of two.  Worst measured movement 1.7e-15 absolute
  / 3.1e-15 relative; a test pinning one of them to more than about 13 significant figures
  needs its value re-recorded.  `RCWAStack`, `berreman_jones_1d`, EME and BOR are
  byte-identical.
* Zernike radial polynomials with `n >= 22` (`j >= 253`, beyond every shipped table) are
  evaluated by the Kintner recurrence instead of the alternating factorial sum, whose own
  error had reached 1.5e-9 at `n = 22` and 3e-3 at `n = 40`.  Every `n < 22` value is
  bit-identical.
* `jacobian='auto'` in the GBD propagator with an ASPHERIC prescription now receives the exact
  analytic ray-transfer Jacobian instead of the finite-difference fallback (the two agree to
  about 1e-8 relative; the analytic side is exact).  FGA's predicate followed in WP-B7b -- see
  "Defaults that move" above, since there it also changes a raise into a fallback.

### Calls that now refuse instead of answering

* `compute_psf(method='fft', N_psf=<less than the pupil size>)` raises.  It returned an
  `N_pupil x N_pupil` array while reporting the `N_psf` pitch (and mis-scaled `normalize='power'`
  by `(N_pupil/N_psf)^2`).  Ask for `N_psf >= N_pupil`, or use `method='mft'`, which samples
  exactly `N_psf` points.
* The Schell factories with `generator='modes'` refuse a zero, negative, NaN or infinite
  `coherence_length` (the `'fft'` generator's behaviour is unchanged).
* `apply_real_lens(wave_propagator='fresnel')` refuses an anamorphic pitch (`dy != dx`) and a non-square
  grid, as its `'sas'` sibling already did: the in-glass gap leg's resample-back reads one input pitch, so
  it scaled the y axis by the x ratio (a 40 % field error and a power ratio of exactly `dy/dx`), silently.
  Use `wave_propagator='asm'` (or `'rayleigh_sommerfeld'`) on such grids.
* `PMM2DStackHybrid.formulation`, `.cascade`, `.symmetry` and `.truncation` refuse an out-of-vocabulary
  assignment after construction (they were validated only in the constructor; `st.formulation = 'fff_nv'`
  silently behaved as `'laurent'` and `st.truncation = 'circle'` quietly solved the rectangular box).  `LensConfig.to_kwargs(strict=True)` is a new opt-in that raises where a requested field would
  be dropped; the default keeps dropping silently.
* `create_gaussian_beam(geometry_dtype=np.float32)` with a NumPy-scalar centre now actually runs
  its geometry in single precision (it silently promoted back to float64 before), so that opt-in
  call returns different values: within 1.2e-7 of the peak on axis and 3.2e-7 off axis of the
  float64 answer.

### Warning text

* The HFPI prescription walk's legacy-normalisation warning was rewritten (it now names the
  condition that failed).  A caller filtering on the 5.46 wording should match on
  `NOT photometric`.
* `scalable_angular_spectrum_propagate` (and so `apply_real_lens(wave_propagator='sas')` on an
  in-glass gap) emits a `RuntimeWarning` below its NEW near-field bound `z >= N dx^2 / lambda_medium`,
  where its Fresnel-sum step aliases the quadratic chirp exactly as `fresnel_propagate` does (the
  `'fresnel'` leg has warned there since the K1 guard).  Values are unchanged to the last bit; a
  caller who relied on the silence was getting an aliased answer (measured 6x to 85x the true power
  at 0.2 to 0.05 of the bound) and should move to `wave_propagator='asm'`, or filter
  `RuntimeWarning` from `lumenairy.propagators.sas`.
* `apply_real_lens_traced_uniform` (`caustic='uniform'`) emits a `RuntimeWarning` when the fold's `zeta` is
  extrapolated more than `_ZETA_EXTRAPOLATION_MAX = 8.0` times past the two-branch band it was fitted on
  (the returned field is unchanged; measured, the dark tail's energy is within 5 % below ~5x and +12.5 % /
  +22.8 % at 9.8x / 454x).  The two-branch band width and the extrapolation ratio join the
  diagnostics.  At such a fold
  `amplitude_model='ray_density'` is the better member; at a well-resolved fold with a wide band the uniform
  completion remains the best of the four.
* Every warning raised inside the lens family (`apply_real_lens`, `apply_real_lens_traced`,
  `prepare_real_lens_traced`, the Maslov, GBD, thin, image-map and multibranch bodies) is now
  attributed to the CALLER's frame -- the first frame outside `lumenairy` -- instead of a fixed
  depth that was one frame short on every configured (`config=`) call.  `warnings.filterwarnings(...,
  module=...)` keys on the attributed module, so a filter written against
  `lumenairy.elements._lens_real` or `..._lens_traced` no longer matches; filter on the category and
  message, or on the calling module.

### Opt-in additions, default byte-identical

Propagators: `propagate_hfpi_through_prescription(z_output=, normalisation='auto')` (K13),
`sampler='sobol'` (K22), `rayleigh_sommerfeld_propagate(kernel='spatial-integrated')` (K9; four
to five decades worse on a sampled smooth field, so only for cell-constant inputs),
`resample_field(method='chirpz')` (K6; its docstring now states that the unit MTF holds when
`N_out dx_out == N_in dx_in`).
Carrier chain: `propagate_traced_carrier_chain(transport='collins', on_collins_sampling=)` (and the
`propagate_traced_carrier_chain_multi` and `propagate_carrier_referenced` entry points; `dx_out` / `carrier_out` on the single step) --
the Collins / ABCD-Fresnel integral evaluated by a chirp-Z onto a freely chosen output pitch, so a
focus readout needs no standoff plane and no replica handling; it selects the transfer-function
quadrature wherever that one is sampled, so on ordinary legs it is the shipped arithmetic
bit for bit (each stage's diagnostics record which form ran).  `gap_kernel='exact'` is refused, not
downgraded, on a Collins leg whose exact-kernel refinement cannot be represented.
Analysis: `compute_psf(method='mft', dx_psf=)`, `encircled_energy_profile` and the `profile=`
keyword on the curve and radius functions, `create_gaussian_beam(geometry_dtype=)`, the
Schell factories' `generator='modes'` / `n_pseudo_modes=`.
Lenses: `input_wavevector_saddle=` (Maslov), `displaced_n_side=` / `LensNumerics.displaced_n_side`
(analytic), `fit_basis='zernike'` / `LensNumerics.fit_basis` (traced; a change of basis inside one
polynomial span cannot move the fitted map, so this buys conditioning only -- the concentric branch's
Gram goes from numerically singular to the identity, the decentred branch's advantage decays 0.95
decades per degree and is gone by the shipped order 16).
Ray tracing: `trace(sphere_normal='analytic')` (1.13x, within 4 ULP of a 60-digit oracle),
`trace(renormalize='exit')`, `make_rings(pattern='vogel')` / `ray_pattern='vogel'` /
`through_focus_rms(pattern=)`, the built `JaxPrescription` cache
(`lumenairy.raytrace.jax_trace.clear_jax_prescription_cache`).
PMM: the 2-D tensor operator cache (bit-identical; one assembly per geometry).
Asymptotic family: `_solve_envelope_stationary_batch(scale_relative_stop=)` (off by default: it moves the
field by 9e-11); the batched kernels evaluate one Chebyshev basis per sweep (1.7-2.4x, byte-identical);
`aberration_tensor` builds only the modes it reads and memoises its waist probe (1.6x, byte-identical); the
GBD FFT reconstruction clips its kernel to the beamlets' support (37.7x -> 6.1x the output grid in memory,
agreement 1e-15 with the windowed sum).
Hygiene: `LensConfig.to_kwargs(strict=True)`; `propagate_hfpi_freespace_aperture(sampling='stratified' | 'uniform',
sampler=)`, default uniform byte-identical; `glass.glass_registry_generation()`; `get_glass_index` memoised over
the whole catalogue resolution (24x on a catalogue name, bit-identical); one branch-band leaf for the four modal
engines and one row-band schedule for the chunked lens surfaces (bit-identical, kernel census unmoved);
`lumenairy.LensPhysics` (the nine `apply_real_lens` model-term switches: `fresnel`, `slant_correction`,
`absorption`, `seidel_correction`, `seidel_poly_order`, `surface_frame`, `displaced_mode`,
`displaced_obliquity`, `screen_obliquity`) with `apply_real_lens(physics=)` and `LensConfig.physics`, purely
additive and byte-identical to the keywords (`from_kwargs` / `to_kwargs` / `narrowed_to` reach it; a physics
request handed to a sibling entry point through `config=` raises and names `apply_real_lens` as the owner);
`PMM2DStackHybrid.truncation` as a validated property; `doe.create_fresnel_zone_plate`'s outside-the-aperture
fill written in the transmission's own dtype (bit-identical on every measured arm).

Measured and NOT shipped: the Gegenbauer nodal basis for the PMM wall corner (a Galerkin
no-op on the fixed polynomial space; the wall-corner cure is the hp mesh), Levinson solves for
the RCWA Toeplitz inverses (12 to 20 times slower and two decades less accurate than the
shipped inverse), the chessboard FFT-shift identity (bit-identical only on power-of-two
grids).

## 5.48.0 -- adversarial audit remediation, Wave 5 (2026-09-20)

Wave 5 finishes the 2026-09-11 audit's handoff: the open work items, the hygiene the
earlier waves deferred, and the follow-ups their verifications raised (the `WP-B12`,
`WP-B13`, `WP-B11c` and hygiene-2 reports under
[`docs/audits/AUDIT_ADVERSARIAL_EXHAUSTIVE_2026_09_11/fixes/`](docs/audits/AUDIT_ADVERSARIAL_EXHAUSTIVE_2026_09_11/fixes/)).
5.48.1 is this release plus one test repair; nothing below changes between the two.
No numerical DEFAULT moves in this release (the defaults that measured better are the
subject of 5.49.0).  Two ANSWERS move, both from wrong to right and both without a way
back; several calls that used to serve a wrong field silently now refuse; one warning
threshold moves; the deprecation horizon slips.  Everything else is opt-in or byte-identical.

### Answers that move (no signature change, no way back)

**Frozen-Gaussian swarm, curved last surface (`apply_real_lens_fga`, `apply_real_lens_fga_vector`,
`apply_real_lens_universal(method='fga')`, and `apply_real_lens_auto` when it dispatches to FGA).**
The image-side free-space leg was added to the beamlet state as if that state sat on the last
surface's VERTEX plane, while the ray-transfer primitives return it ON the surface (`z = sag(rho)`).
Every beamlet therefore carried a spurious optical path of `n_exit * sag(rho) * sec(theta)` and a
spurious transverse offset of `sag(rho) * u` -- a defocus-plus-spherical term growing with the
square of the pupil radius: 7.79 waves at the rim of an N-SF11 R = +/-1.6 mm biconvex at 633 nm,
5.36 waves on a bent N-LAK22 singlet, 1.06 waves on a weakly curved meniscus, exactly zero on a flat
last surface.  The four FGA sites now project to the exit-vertex plane through one shared
implementation (exact for conic, even-aspheric, biconic, freeform and field-frame surfaces, and
through a mirror).  Against a brute-force Rayleigh-Sommerfeld oracle the fields go from fidelity
0.07-0.53 to 0.9995-0.9998.  **Every FGA field on a prescription whose last surface is curved
changes**, and so does the caustic-zone estimate on such a prescription (its near edge moves by
about the last surface's sag, 0.4-0.5 % of the focal distance) and therefore any routing decision
that sat at the edge of that zone.  There is no keyword that restores the old fields; they are
reachable only from the parent commit.  A prescription whose last surface is FLAT is unaffected,
bit for bit.  Callers who pinned FGA output digests on a curved-last-surface prescription must
re-record them.  The primitives `ray_transfer_jacobian` and `ray_transfer_jacobian_analytic` gain
`reference='surface' | 'exit_vertex'`; their default `'surface'` is unchanged.

**Gaussian beamlet decomposition, per-surface branch, non-conic or mirror last surface
(`apply_real_lens_gbd`, `apply_prescription_persurface_to_beamlets`,
`propagate_gbd_through_prescription(per_surface=True)`, `apply_real_lens_universal(method='gbd')`).**
The per-surface image leg carried its own in-line CONIC sag correction, which is wrong on an even
asphere, a biconic, a freeform, a field-frame decentred or tilted surface, and a mirror.  It now
uses the same shared exit-vertex projection as the FGA entry above, with the Jacobian projected
together with the state (`J_v = P J`) rather than composed with a plain free-space step.  **Every
field on a prescription whose last surface is one of those classes changes**, from wrong to right,
with no way back.  A CONIC last surface moves only in the fifth decimal (5.5e-5 relative in the
beamlet `Q`, 6.9e-6 in amplitude, 8.9e-6 rad of phase; base-ray positions and optical paths are
bit-identical) because of the Jacobian projection.  A FLAT last surface and the
`world_output_plane` branch are bit-identical.  Callers who pinned per-surface GBD digests on an
aspheric, biconic, freeform, field-frame or mirror last surface must re-record them.

### Calls that now refuse instead of answering

**Uniform caustic completion on a blown-up multibranch field (`apply_real_lens_traced_uniform`,
`apply_real_lens_traced(caustic='uniform')`).**  The completion accepted a multibranch
reconstruction carrying 93x to 6097x the launched power (an axial-focus ring collapsing onto a
handful of pixel centres) and reported `fell_back=False` with a good-looking fit residual.  It now
refuses when the bracketed multibranch power ratio leaves the band whose upper edge is the
multibranch's own gain tripwire (`_MB_POWER_RATIO_MAX = _ENERGY_BLOWUP_FACTOR = 2.0`, derived on
five optics and 51 fold planes against the direct oracle: accepted planes read 0.82-1.25, the
smallest broken one 5.85).  Every refused field has already emitted the multibranch's own
`RuntimeWarning`.  The LOSS side is reported, not refused (a multibranch field that loses energy is
this module's normal input).  The diagnostics carry `'multibranch_power_ratio'`,
`'multibranch_power_ratio_bracketed'`, `'multibranch_power_ratio_band'` and `'power_ratio_decision'` on
every return path; the multibranch's own diagnostics gain `'n_branch_max'`, `'launched_power'` and
`'launched_power_triangles'`.  Falling back is not a remedy (the fallback target is the same field)
and there is no keyword that serves the refused field.

**FGA image leg into a non-unit exit index (the four FGA sites, including the caustic-zone
estimate).**  The image leg is index-free, so an exit medium with `n != 1` was served wrong by
`|n - 1| * z_image * sec` of optical path.  It is now refused with a named error when
`|n - 1| > 1e-3 * lambda / max(|z_image|, lambda)` (a one-milliwave budget over the leg).  No
prescription served today reaches it: `get_glass_index('air', lambda)` is exactly 1.0 on this
registry.  A caller who registers a purge gas or an index-matching fluid as the exit medium (real
air at STP, `n - 1 = 2.77e-4`, is refused at any image distance beyond 10 um) needs the open
follow-up "carry `n_exit` in the FGA image leg", not a looser tolerance.

**GBD per-surface local branch, immersed exit or mirror-terminated prescription.**  Both classes
were served wrong with no warning (a mirror-terminated system returned positions at `z = +f`
while the light is at `z = -f`; spot RMS four decades wide).  Both now refuse with a named error.
No shipped prescription is affected (every GBD fixture exits into air through a transmissive
surface; fields are byte-identical archive-to-archive).  A caller who really terminates in a
medium must add it as an explicit last element or use a propagator that carries the exit index; a
caller with a mirror-terminated system must propagate to the mirror and continue the reverse leg
themselves.  `world_output_plane` serves a FLAT terminating mirror through an explicit `(p0, R_out)`
plane and raises `NotImplementedError` on a curved fold mirror; the refusal message says which.

**Writes to eight moved names on `lumenairy.elements.lenses`.**  WP-B11c moved
`CUPY_AVAILABLE`, `_is_cupy_array`, `_ensure_cupy_loaded`, `_load_numba`,
`_get_aspheric_sag_accum_numba`, `_ensure_numexpr_loaded`, `_collect_semi_diameters` and
`_warn_if_aperture_exceeds_grid` to `lumenairy.elements._lens_kernels`; a pytest monkeypatch or
`del` on the old module silently reached nothing (or removed the re-export for the rest of the
process).  Setting or deleting any of the eight on `lenses` now raises `AttributeError` naming
`_lens_kernels` as the address that works.  Reading is untouched: same object, same `import *`
surface, same `dir()`.  This affects test code that patches, not library callers.

**`_collins_transport` under a JAX trace.**  The transport now runs on the field's own backend
(NumPy, JAX, CuPy; the NumPy path is byte-identical).  Two of its decisions MEASURE the envelope,
which a tracer cannot supply, so under `jax.jit` / `jax.grad` it refuses unless the caller has taken
both decisions (`gap_kernel='fresnel'`, `on_collins_sampling='ignore'`); the message names both.
An eager JAX or CuPy array measures normally.

### Values that move in the last bits (no signature change)

**Dead rays in the exit-vertex projection.**  A ray that never reached the last surface is now
frozen by the projection instead of being pushed along an undefined direction; every row that
DID reach the surface is byte-identical (30 of 30 cells, both builds).  Only callers reading the
positions of dead rays out of a Jacobian result see a change.

### Warning text

**The chirp phase-budget warning on the matrix-Fourier-transform propagators
(`fresnel_propagate_mft`, `fraunhofer_propagate_mft`, `angular_spectrum_propagate_mft` on the
chirp-Z routes).**  It fired at `alpha * N_max^2 > 1e15`, where the routes are already 25 % wrong.
The error is linear in the budget (`rel ~ eps * budget`, measured over 11 decades), so the
threshold is now read off that law at six significant figures: `1e-6 / eps = 4.5036e9`.  No
answer moves; a caller between the two thresholds now hears about an error they were already
paying.  At the natural MFT grids the budget is of order 1e4, so shipped callers stay silent.

**Deprecation warnings** for the three GBD aliases now read "will be removed in v5.50
(rescheduled from v5.48)" -- see the next section.

### Deprecation horizon: 5.48 -> 5.50

`lumenairy._deprecation.NEXT_REMOVAL_VERSION` moves from `'5.48'` to `'5.50'` and
`REMOVAL_SCHEDULE` gains `{'5.48': '5.50'}`.  Nothing is removed in this release.  The three GBD
aliases `gbd_asm_gouy_phase`, `gbd_field_to_asm` and `asm_field_to_gbd` (deprecated in 5.46) keep
working until 5.50 (corrected in 5.50.0: this sentence first named `match_global_phase` in place
of `gbd_asm_gouy_phase`; `match_global_phase` was never deprecated and is the replacement), and the `CarrierField` attribute-assignment freeze resolves to 5.50 through the
same registry.  Code that reads a removal version through `resolve_removal_version` gets the live
horizon; code that pinned the literal `'5.48'` must update.

### Opt-in additions, default byte-identical

MFT: `method='direct'` on the three MFT entry points and on `_bluestein_2d` /
`_bluestein_centred_2d` selects the dense matrix-Fourier route (two matrix products,
`O(M N^2 + M^2 N)`, not the `O(N^2 M^2)` the old Notes quoted); in 5.48 the default `'auto'` is
the pre-5.48 dispatch exactly (179 of 179 fixtures byte-identical), and 5.49.0 changes what
`'auto'` selects.  Collins transport on JAX and CuPy backends (NumPy 84 of 84 byte-identical; the
trace-time refusal is listed above).  The near-focus exact-kernel measurement lands as a table
and tests with no default moved (5.49.0 acts on it).  `ray_transfer_jacobian(reference=)` and
`ray_transfer_jacobian_analytic(reference=)`, default `'surface'` unchanged.

Lens-traced Newton pool: a broken worker pool (a worker dies while the executor's feeder thread is
mid-write, so every pending future fails with the standard library's broken-process-pool error) falls back to serial instead of
hanging the process on an untimed join, and the answer is bit-identical to the pooled one; the persistent pool is no longer rebuilt on almost
every dispatch; teardown, census and shutdown follow-ups closed.  No field moves.

Structure: WP-B11c moved the RCWA BLAS-thread cap into `lumenairy/elements/rcwa/_blas.py` (the
public names re-export from `rcwa/_core.py` as the same objects; a test that substitutes one of
the cap's mutable names must patch `rcwa._blas`) and the lens sag kernels with their CuPy / numba
/ numexpr plumbing from `lenses.py` into `_lens_kernels.py` (see the write refusal above; the
S4-20 `exp(-1j*k0*opd)` convention marker moved with them).  Every existing import spelling
resolves to the same object.  Public answers unchanged.

Documentation: `set_fft_double_buffer`'s registered doc no longer claims "values are byte-identical
either way" without qualification.  The transform's VALUES are; the object handed back is a live
workspace view in one mode and a private copy in the other, which a downstream NumPy expression's
temporary elision can distinguish on some builds.  The Maslov vector-normalisation ULP bar and the
C8 inverse-support bound are re-derived at run time; two published claims about the 5.47.0
known-red fixes are corrected against their own re-measurement.

---

## 5.49.0 -- the default flips (2026-09-20)

Eight settings the 2026-09-11 audit measured and left switchable become the
defaults their measurements supported (the maintainer decisions of 2026-09-20,
recorded in `docs/audits/AUDIT_ADVERSARIAL_EXHAUSTIVE_2026_09_11/MAINTAINER_DECISIONS_2026_09.md`).
Each subsection below is one work package: what moved, who is affected, and the
one-keyword way back where one exists.

### `method='auto'` selects the direct-matrix MFT route at a small output grid

#### What changed

The matrix-Fourier-transform propagators evaluate their transform as one sum by
one of three routes.  Until 5.49.0 the default, `method='auto'`, always took a
chirp-Z (Bluestein) reduction; the dense matrix-Fourier route shipped in 5.48
as an opt-in `method='direct'`.  `'auto'` now DECIDES FROM THE SHAPES: it takes
the dense route where that route was measured never slower on either build --
which takes TWO conditions, a grid-ratio one and a work one, both spelled out
below -- and the chirp-Z reduction everywhere else.

**Affected entry points, and what to pass at each**

Every one of these moves at a captured shape and is byte-identical above the
boundary, and every one of them has a ONE-KEYWORD way back.  Which SPELLING
reproduces the pre-5.49.0 bytes depends on which chirp-Z arm that caller was
on, so it is listed per entry point rather than guessed -- it was measured
archive-to-archive against 5.48.1 on Windows py3.14 and WSL py3.12, which
agree row for row.

| entry point | what its own `method=` names | the way back | spelling |
|---|---|---|---|
| `fresnel_propagate_mft` | the MFT route | `method=` | `'bluestein'` (or `'separable'`) |
| `fraunhofer_propagate_mft` | the MFT route | `method=` | `'bluestein'` (or `'separable'`) |
| `angular_spectrum_propagate_mft` | the MFT route | `method=` | `'bluestein'` (or `'separable'`) |
| `asm_propagate` | -- (it has none) | `method=`, forwarded through `**method_kwargs` | `'bluestein'` (or `'separable'`) -- it is the propagator's own keyword, arriving through the forwarder |
| `compute_psf(method='mft')` | the SAMPLER (`'fft'` / `'mft'`) | **`mft_method=`** | `'bluestein'` |
| `resample_field(method='chirpz')` | the RESAMPLER (`'spline'` / `'chirpz'`) | **`mft_method=`** | `'bluestein'`.  A `ValueError` with `method='spline'`, which reaches no transform |
| `propagate(method='asm', output_grid=...)` | the propagator FAMILY | **`mft_method=`** | `'bluestein'` |
| `propagate(method='fresnel', output_grid=...)` | the propagator FAMILY | **`mft_method=`** | `'bluestein'` |
| `carrier_referenced_focus_readout` | -- | **`mft_method=`** | `'bluestein'` |
| `carrier_referenced_exact_focus_readout` | -- | **`mft_method=`** | `'separable'` |
| `re_reference` (`CarrierField` verb) | -- | **`mft_method=`** | `'separable'` |
| `propagate_traced_carrier_chain` / `..._multi` | -- | **`mft_method=`** | `'bluestein'`, or `'separable'` with `transport='collins'` |
| `propagate_carrier_referenced(transport='collins')` | the TRANSPORT | **`mft_method=`** | not needed today -- the Collins leg's output lattice keeps the input's `N`, so both ratios are exactly 1 and the rule cannot fire; the keyword is exposed so that stays true by construction rather than by luck.  It is a `ValueError` on `transport='sziklas'`, which reaches no transform at all |
| `propagate_through_system` (fresnel leg) | the propagator family | not needed | -- `N_out` is pinned to the chain's own sample count, so the ratio is exactly 1 |

`mft_method=` was added in 5.49.0 precisely because `method=` is already spent
on something else at those entry points; it is the same vocabulary the MFT
propagators' `method=` accepts (`'auto'`, `'bluestein'`, `'separable'`,
`'direct'`) and its default, `None`, names nothing at all -- the keyword is
left off the inner call, so the library's own default governs.

Two things this table deliberately does NOT say.  `propagate`'s own `method=`
does **not** reach the MFT route: it names the propagator family
(`'asm'` / `'fresnel'` / ...), which is why `mft_method=` exists there.  And
`_MFT_DIRECT_MAX_RATIO = _MFT_DIRECT_NEVER` is a private, PROCESS-WIDE switch
described at the end of this section -- it is not the way back, and a caller
who wants the old bytes for one call inside a program that also wants the new
ones must use the keyword.

#### The rule, in one sentence

`method='auto'` takes the dense route when BOTH output-over-input grid ratios,
`N_out_y / Ny_in` and `N_out_x / Nx_in`, sit at or under
`lumenairy.propagators._bluestein._MFT_DIRECT_MAX_RATIO` (**1/32**) **and** the
dense route would spend at least
`lumenairy.propagators._bluestein._MFT_DIRECT_MIN_WORK_PER_KERNEL_ENTRY`
(**16**) multiply-adds per transcendental kernel entry.

The second condition is there because a ratio cannot see a THIN input.  The
dense route builds `My*Ny + Mx*Nx` complex exponentials and then spends
`min(My*Ny*Nx + My*Nx*Mx, Ny*Nx*Mx + My*Ny*Mx)` multiply-adds using them;
`2048x2048 -> 64x64` spends 1056 of them per exponential and
`2048x64 -> 64x2` spends 4.0, and both sit at ratio exactly `(1/32, 1/32)`.  At
the thin one the dense route was measured 1.1x to 13x SLOWER than the chirp-Z
fallback on both builds, and larger in memory besides, so it is refused.

Both conditions are pure functions of the four grid sizes and those two
constants -- `_auto_selects_direct(Ny_in, Nx_in, N_out_y, N_out_x)` -- so the
route a call takes is predictable from its arguments, identical on every build
and every backend, and unchanged by the clock, the environment, the thread
count or the array's contents.

#### Does this affect me?

Compute `max(N_out_y/Ny_in, N_out_x/Nx_in)` for your call.  If it is greater
than 1/32, nothing moves and you can stop here.  If it is at or under 1/32,
compute the work ratio as well:

```python
entries = N_out_y*Ny_in + N_out_x*Nx_in
flops   = min(N_out_y*Ny_in*Nx_in + N_out_y*Nx_in*N_out_x,
              Ny_in*Nx_in*N_out_x + N_out_y*Ny_in*N_out_x)
work_per_entry = flops / entries          # >= 16 -> the dense route
```

| your call | what you get | bytes vs 5.48.1 |
|---|---|---|
| max ratio `> 1/32` | the chirp-Z route, exactly as before | **identical** |
| max ratio `<= 1/32`, `work_per_entry < 16` | the chirp-Z route, exactly as before | **identical** |
| max ratio `<= 1/32`, `work_per_entry >= 16` | the dense matrix-Fourier route | move in the last bits |

For a SQUARE `N -> M` grid the work ratio is just `(N + M)/2`, so any square
call with `N >= 32` clears the second condition and only the ratio decides.

Every focal-zoom grid these propagators are written for -- an output grid the
same size as the input, or a zoomed window of comparable size -- is in the first
row and does not move.  The moving row is the strongly-decimating case on a grid
that is not extremely thin: reading a 64 x 64 window out of a 4096 x 4096 fine
grid, or resampling a field down by more than 32x.

#### Recipe -- keep the previous route, byte for byte

Per call, with a keyword.  On the three MFT propagators it is `method=`:

```python
# Old (<= 5.48.1), and new if you want the same bytes:
E = la.fresnel_propagate_mft(E_in, z, wl, dx, dx_out, N_out,
                             method='bluestein')     # the 2-D chirp-Z route
# ... or 'separable', if you were on the two-pass chirp-Z arm
```

Everywhere else `method=` already names something else, so the keyword is
`mft_method=` -- same vocabulary, different name, and the table above says
which spelling reproduces your previous bytes:

```python
psf, dx = la.compute_psf(pupil, wl, f, dx_pupil, N_psf=8,
                         method='mft',               # the SAMPLER
                         mft_method='bluestein')     # the MFT ROUTE

E, dx  = la.resample_field(E_in, dx_in, dx_out, N_out=8,
                           method='chirpz', mft_method='bluestein')

res    = la.propagate(E_in, z=z, wavelength=wl, dx=dx, method='asm',
                      output_grid=(8, dx_out), mft_method='bluestein')

F      = la.carrier_referenced_exact_focus_readout(
             E_full, R, z, wl, dx, dx_out=dx_out, N_out=8,
             mft_method='separable')                 # it was on the two-pass arm
```

`mft_method=None` is the default and names nothing: the keyword is left off the
inner call, so the library's own default governs.  Passing `mft_method='auto'`
is not the same statement -- it pins that name -- although the two give the
same bytes today.  Passing it where no matrix Fourier transform is reached
(`compute_psf(method='fft')`, `propagate` without an output grid,
`propagate_carrier_referenced(transport='sziklas')`) is a `ValueError` rather
than a silent no-op.

Proved archive to archive against 5.48.1 on Windows py3.14 and WSL py3.12: 138
of 138 fixtures identical on the `'bluestein'` arm and 138 of 138 on the
`'separable'` arm for the three propagators, and at every entry point in the
table above the captured shape MOVES without the keyword and is reproduced
EXACTLY with it -- 11 of 11 on each build.

**The process-wide switch, which is not the way back.**  There is also a
private module constant.  It is documented because it is useful when an entire
program wants the old dispatch, and it is NOT the recommended remedy: it is
private, it is process-wide, and it cannot serve a program that wants the old
bytes at one call and the new ones at another.

```python
from lumenairy.propagators import _bluestein as _bl
_bl._MFT_DIRECT_MAX_RATIO = _bl._MFT_DIRECT_NEVER    # 0.0 -- never select it
```

138 of 138 fixtures identical with it set.  `_MFT_DIRECT_ALWAYS`
(`float('inf')`) is the other end: every shape takes the dense route,
overriding BOTH conditions.

#### Recipe -- take the new default, and what it buys

Change nothing.  At the shapes the rule captures you get, MEASURED on both
builds:

* **less memory, by a lot, and the ORDERING is build-free.**  tracemalloc
  peak at `N = 1024, M = 32`: 1.85 MB, against 34.7 MB for the separable
  chirp-Z route and 159.6 MB for the 2-D one.  Across a 42-shape square ladder
  the dense route is the smallest at 42 of 42 shapes on both builds, by 6.4x to
  334.9x; across a 51-shape ladder that includes thin inputs it is the smallest
  at 30 of 30 shapes the rule CAPTURES, by 1.6x to 73.6x.  Which route is
  cheapest is identical on both builds at every shape -- that follows from the
  padding law, not from a run.  The READINGS are not identical across builds
  (they differ at every shape, by up to a factor of 10 at `N = 64, M = 16`), so
  do not pin a tracemalloc number.
* **less time.**  Worst dense-over-fallback ratio at `M/N <= 1/32`, over three
  independent rounds: 0.477 on Windows py3.14 and 0.954 on WSL py3.12 -- never
  slower on either, which is the criterion the boundary was set from.  The thin
  shapes where that was NOT true are what the second condition refuses; over the
  51-shape round-2 ladder the worst captured reading is 0.921 (Windows) and
  0.636 (WSL).
* **a closer answer.**  Against a reference whose phase is reduced exactly, at a
  phase budget of 1e3, the dense route is **about 30x** nearer the exact sum at
  fixtures where its phase is genuinely rounded (28.2x to 34.3x on Windows,
  27.9x to 34.0x on WSL), and 202x to 408x at fixtures where `alpha` happens to
  make `alpha*n*k` exactly representable, where the dense route's phase carries
  no error at all by construction.  The mechanism is the reason the gap grows
  exactly where the rule fires: the chirp-Z route's phase argument reaches
  `alpha * max(N, M)^2` while the dense route's reaches only
  `alpha * (N-1) * (M-1)`.
* **a route that needs no FFT.**  It is two matrix products, so it runs wherever
  the backend's matrix product does.  On a box whose cuFFT is unusable, CuPy calls at these
  shapes now succeed where 5.48.1 raised `ImportError: cufft`.

#### One warning you may now hear that you did not

The chirp phase-budget guard (`RuntimeWarning: Bluestein chirp phase argument
~...`) is now evaluated by `'auto'` BEFORE it picks a route, so a caller past
the budget still hears about it on a shape the new rule sends to the dense
route; the message says which route it took.  This is a diagnostic the default
flip would otherwise have removed.  A caller who passes `method='direct'`
explicitly is still silent -- that is the unchanged 5.48 behaviour.

The threshold itself has not moved.  If you were silent before, you are silent
now: at the natural MFT grids `alpha = zoom/N`, so the budget is of order
`zoom*N ~ 1e4`, five decades under the `4.5e9` threshold.

#### Caveats

* The three routes agree to round-off, **not** bit for bit -- they are different
  association orders over the same sum.  A test that pins MFT bytes across this
  boundary on a small output grid must pass the keyword.
* The dense route's two matrix products go through BLAS, so its last bits move
  with the BLAS kernel and the thread count.  Do not pin them; compare against a
  reference with a derived bar.
* The ratio constant is the largest ladder ratio at which the dense route was
  measured never slower on BOTH builds, on a ladder of SQUARE shapes.  Its
  margin is thin at one shape (WSL `N = 1024, M = 32`, where the dense route is
  faster by 5 to 18 %) and wide everywhere else.  1/64 is the ratio with a
  two-fold margin at every shape, if a deployment wants more headroom; 1/16 is
  not safe on one of the two instruments the boundary was measured with (on WSL
  at `N = 1024, M = 64` it reads 1.4x slower with the shipped instrument and
  0.99 with an independent one), so 1/32 is the conservative value either way.
* The work constant, 16, is the largest value the round-2 ladder's boundary
  readings admit, clearing the slower region by 1.34x on that ladder (largest
  work ratio measured slower 11.95); an independent ladder reads that boundary
  at 7.99, so 16 carries 2.00x of margin rather than being the tightest value.
  Both instruments agree that no shape at or above 16 was measured slower on
  either build.  It is a ONE-SIDED SCREEN, not a crossover: the readings are not
  monotone in it, so it also refuses some thin shapes that would have been fine
  (11 of the 34 on the round-2 ladder).  If you are on one of those and want the
  dense route's memory and accuracy anyway, name it: `method='direct'` on the
  three propagators, or `mft_method='direct'` elsewhere.

Full measurements, with the box's load recorded:
`docs/audits/AUDIT_ADVERSARIAL_EXHAUSTIVE_2026_09_11/fixes/WP-C4_MFT_DIRECT_DEFAULT_REPORT.md`.

### `apply_aperture(edge='gray')` is the default

A circular aperture on a square grid is a staircase.  `apply_aperture`'s `edge`
keyword chooses how that rim is rendered: `'hard'` sets each pixel wholly inside
or wholly outside (the transmitted area is quantised to whole pixels), `'gray'`
gives each boundary pixel its `edge_samples**2`-supersampled open-area fraction.
**The default moved from `'hard'` to `'gray'` in 5.49.0.**

#### Why

It buys a convergence RATE, not a constant.  Against the closed-form on-axis
field behind a circular aperture (lambda = 633 nm, a = 100 um, window 512 um),
on both of the library's spatial kernels, the hard rim's error is **first order
at best and its step orders are erratic**, while the grey rim is second order
and is 21.1x (RS) and 8.3x (HF) more accurate at N = 1024.  On the reference
optic the hard arm's last refinement actually RISES 54 % from N = 512 to
N = 1024 on the Rayleigh-Sommerfeld spatial kernel and 53 % on the
Huygens-Fresnel OPL quadrature.

A rise like that is **common, not exceptional** (VERIFY-C1 ROUND2 R5, measured
2026-09-20 on three optics, identical on both builds).  What is not a library
property is the DIRECTION at any given N: whether the staircase error rises at
a particular refinement depends on where the rim falls on the lattice there.
On a second optic (lambda = 1064 nm, a = 62.5 um, window 400 um, z = 4.0 /
2.5 mm) the hard arm falls at every step and still gains only 9.5x (RS) and
9.3x (HF) over the three halvings, against the grey arm's 56.1x and 44.9x, mean
orders 1.08 / 1.07 against 1.94 / 1.83.  On a THIRD (lambda = 532 nm,
a = 150 um, window 900 um, z = 30 / 15 mm) it rises on the same last refinement
by a FACTOR of 9.3 (RS: 7.6432e-05 -> 7.1042e-04) and 9.1 (HF: 1.2930e-04 ->
1.1785e-03) -- far harder than the reference optic's 54 % -- while still gaining
only 8.9x and 9.1x against the grey arm's 51.1x and 65.2x.  So two of the three
optics rise, and the individual hard step orders on that third one run from
**-3.216 to +3.608**: "first order at best" is a statement about the ladder
AVERAGE (1.05 / 1.06 there), not about any one step.  It is the RATE gap --
grey mean order 1.83-2.01 against hard 1.05-1.08, ladder gains 45-65x against
8.9-9.5x, over 532-1064 nm and Fresnel numbers 0.9-1.4 -- that you can count on
at any (lambda, a, window, z).  The full ladders are in the CHANGELOG entry and in
`docs/audits/AUDIT_ADVERSARIAL_EXHAUSTIVE_2026_09_11/fixes/WP-C1_GRAY_EDGE_REPORT.md`.
The extra work is confined to the boundary pixels: 0.076x of one full-grid pass
at N = 256 and 0.018x at N = 1024.

#### What moves

Everything that renders a sharp-edged stop and does not name `edge=`.  Relative
L2 of the move on a propagated field: **7.678e-03 at N = 256, 2.930e-03 at 512,
1.237e-03 at 1024** (worst pixel 3.660e-03 / 1.251e-03 / 5.434e-04).

| entry point | exposes `edge=`? | the way back |
|---|---|---|
| `apply_aperture` | yes | `edge='hard'` |
| `apply_lyot_stop` | no | `apply_aperture(..., shape='annular', edge='hard')` |
| `lumenairy.algebra.Aperture` (operator) | no | `apply_aperture(..., edge='hard')` |
| `JonesField.apply_aperture` | no | `apply_aperture(...,  edge='hard')` on `Ex` and `Ey` |
| `propagate_through_system`, `{'type': 'aperture'}` element | yes, NEW in 5.49.0 | `{'edge': 'hard'}` in the element dict |
| `propagate_through_system_jax`, same element (both routes) | yes, NEW in 5.49.0 | `{'edge': 'hard'}` in the element dict |
| `lumenairy.evaluate` on a prescription with a STOP surface | yes, NEW in 5.49.0 -- `aperture_edge=` / `aperture_edge_samples=` | `la.evaluate(rx, src, aperture_edge='hard')`, bit for bit |
| the GUI's **Coronagraph dock**, Stop 3 (it calls `apply_lyot_stop`) | no | re-record; see `GUI_CHANGELOG.md` |
| the worked AO loop in `lumenairy.analysis.ao`'s module docstring | it is an example, not an entry point | add `edge='hard'` to its `la.apply_aperture(...)` line if you are reproducing its printed numbers |
| a script emitted by `lumenairy.io.codegen` with `style='unrolled'` (the default) for a STOP surface | it emits no keyword | add `edge='hard'` to the generated `la.apply_aperture(...)` call, or re-pin |
| the same with `style='system'` | it emits no key | add `'edge': 'hard'` to the generated `{'type': 'aperture', ...}` element, or re-pin |
| an `apply_aperture` RESULT passed as an array `aperture=` to `plot_wavefront`, `plot_opd_summary` or a wrapper merit | not applicable -- these BOOLEAN-CAST the array | `edge='hard'` when building it, or weight by it / cast it yourself with the threshold you mean (`mask = arr >= 0.5`) |

*A grey mask boolean-casts to the union of the open area and the WHOLE rim:
measured +168 pixels (+1.3680 %) on a 12281-pixel disc at N = 256, dx = 4 um,
D = 0.5 mm (364 rim pixels; analytic disc 12271.8), identical on both builds.
That moves `plot_opd_summary`'s radial-RMS curve by up to 7.2741e-02 relative
and its automatic bin count by a whole bin on small grids (12 -> 13 at N = 48,
657 -> 697 pixels; both saturate at 32 by N = 256), the in-aperture RMS on a
NaN-masked map by 5.8832e-03 (PV 2.520837e-07 -> 2.536185e-07), and a wrapper
merit's integrated power by 7.7072e-03 -- where the cast also OVERSHOOTS the
correctly weighted grey mask by 8.9051e-03, because a rim pixel that transmits
a third of its area is counted whole.  `aperture=` is documented as a boolean
mask and still is; what changed is that the obvious way to BUILD one,
`apply_aperture(np.ones(...), ...)`, no longer produces one.  If you want the
area weighting the grey rim exists to give, multiply by the mask instead of
casting it.*

Every propagator downstream is itself unchanged -- `rayleigh_sommerfeld_propagate`,
the `propagate_huygens_fresnel_*` family, the ASM legs, GBD, the analytic and
traced lenses.  They move only because their INPUT moved, and are byte-identical
on an input that did not.  So are `apply_gaussian_aperture`,
`apply_apodized_pupil` and the thin lens's and mirror's own `aperture_diameter`
masks, which are different masks and were never `apply_aperture`.

#### Recipe

```python
# Pre-5.49 answer, bit for bit -- nothing else about the mask changed.
E = la.apply_aperture(E, dx, shape='circular', params={'diameter': D},
                      edge='hard')

# Same, inside a chain (NumPy or JAX):
elements = [{'type': 'aperture', 'shape': 'circular',
             'params': {'diameter': D}, 'edge': 'hard'}]

# Same, for a prescription whose STOP surface evaluate renders as an aperture.
# `aperture_edge_samples=` is there too, and is ignored on the 'hard' arm.
result = la.evaluate(rx, src, aperture_edge='hard')

# Keep the new default and re-record the pin instead (recommended -- the
# grey rim is the one with a convergence order):
E = la.apply_aperture(E, dx, shape='circular', params={'diameter': D})
```

`edge_samples` did NOT move: it stays at 4, which is the measured knee (2 -> 4
still gains 2.04x on the RS ladder at N = 512; 4 -> 8 gains nothing).
`edge_samples=1` is exactly the pre-5.49 pixel-centre indicator, so it is a
second spelling of the way back -- but `edge='hard'` is the one to use, since it
skips the sub-sampling loop entirely.

#### Also in 5.49.0: one aperture implementation behind both backends

`propagate_through_system_jax` carried its own copy of the pixel-centre
indicator; both its routes (the jit'd kernel and the `verbose=True` slow path)
now call `apply_aperture`, so one element dict gets one answer on either
backend.  **If you compared the two backends and relied on the JAX slow path's
output bytes, they changed independently of the default move**: that path
multiplied by a boolean mask, so a blocked pixel came back as a SIGNED zero
(2652 negative-zero real parts and 2762 negative-zero imaginary parts on one
128 x 128 fixture at 5.48.1), disagreeing with its own jit'd kernel and with the
NumPy chain, and it left a non-finite field non-finite outside the stop.  Both
routes now select rather than scale.  There is no way back to the signed zeros,
and no reason to want one.

### `gap_kernel='auto'` now falls back to `'fresnel'` inside a band in `k |z_eff| theta_env^4`

**What moved.**  `lumenairy.propagators.carrier._GAP_KERNEL_ACCURACY_TAU`
defaults to `1e-4` instead of `None`.  On a Collins carrier leg, `'auto'` now
compares the exact-kernel refinement's PREDICTED departure from the paraxial
truth, `sqrt(3/2) * k * |z_eff| * theta_env^4 / 8`, against that tolerance, and
takes the paraxial kernel above it.  `theta_env` is the ENVELOPE's analytic
`1/e^2` half-angle, not the beam's.

**Who is affected.**  Legs for which `k |z_eff| theta_env^4` is large -- a
NEAR-FOCUS condition at a fixed envelope angle (`z_eff = B/A` grows without
bound as a leg approaches the carrier's `A = 0` plane) and a WIDE-ENVELOPE
condition at a fixed distance, because `theta_env` enters at the FOURTH power.
Both happen in practice: a carrier mismatched to its beam leaves a residual
lens on the envelope and makes `theta_env` large on a leg that is nowhere near
a focus.  The threshold is closed form --
`|z_eff| > 8 tau / (sqrt(3/2) k theta_env^4)` -- so a design can be checked
without running anything, and `theta_env` is `2 sqrt(<theta^2>)` of the
ENVELOPE's own sampled spectrum, not the beam's angle.  Measured: on the
VERIFY-B4 F3 fixture (`w = 0.3 mm`, `lambda = 1.064 um`, `theta_env`
1.13e-03 rad) the rule fires within **23.5 um** of the focus and nowhere else;
on the Wave-5 hygiene-2 fixture within **1.54 um** of that carrier's `A = 0`
plane, which its published ladder never reaches; and on a 0.90-mismatched
NA-0.05 relay (`theta_env` 5.57e-03 rad) it fires **2.00 mm** from the `A = 0`
plane -- the one leg in the library's own test suite that this flip moves.

To see that the second condition is not the first in disguise: hold the LEG
fixed and move only the envelope.  On one 1.55 um relay (carrier `0.70 R0`,
`R0 = -20 mm`, readout a quarter of the way to the focus, so `z_eff` is
7.777778e-03 m, the plane sits 9.00 mm from `A = 0` and the beam is still 48.6
Rayleigh ranges short of its own focus), a 0.80 mm input beam gives
`theta_env` 1.715395e-02 rad and a departure of 4.179416e-04 and FALLS BACK,
while a 0.40 mm beam on the same leg gives 8.659722e-03 rad and 2.714408e-05
and keeps the exact kernel.  The departure ratio is 15.40, which is the angle
ratio 1.9809 to the fourth: the distance cancels.  (Measured 2026-09-20,
identical on both builds; `validation/probe_c5_round2/` and
`tests/unit/test_c5_three_defaults.py::test_a_wide_envelope_leg_far_from_any_focus_falls_back`.)

Entry points that can reach such a leg:
`propagate_carrier_referenced`, `propagate_traced_carrier_chain`,
`propagate_traced_carrier_chain_multi` and
`carrier_referenced_focus_readout`, each with `transport='collins'`.

**What it buys.**  On the two F3 rungs inside the band the relative L2 against
the analytic Gaussian goes from 2.3496e-03 to 1.4568e-14 (1 um) and from
2.3490e-04 to 1.1822e-14 (10 um).  The k4 wrap guard (the stats key of the same name) does not
fire at either
-- it bounds representability, not accuracy.

**Recipe -- keep 5.48.x exactly:**

```python
import lumenairy.propagators.carrier as _carrier
_carrier._GAP_KERNEL_ACCURACY_TAU = None      # the rule is not evaluated at all
```

**Recipe -- keep the exact kernel on one leg:** pass `gap_kernel='exact'`.  An
explicit `'exact'` is honoured over `tau`; only `'auto'` falls back.

**Caveat, stated both ways.**  The oracle behind the law is paraxial.  It
measures how far the exact kernel departs from the paraxial truth; it cannot
say which kernel is the more physical.  On a leg where the exact kernel is the
better physics this rule trades accuracy for agreement with that oracle, which
is why the opt-out is one line and an explicit request is never overridden.

On the ONE leg in the library's own suite that this flip moves, the question
was settled against an oracle that is not paraxial: the plain kernel reads
8.212599e-02 relative L2 from the exact scalar field and the refined one
8.222558e-02, so the rule moves that leg toward the truth.  Read the sizes
too.  Both kernels sit 8.2e-02 from the true field, because the refinement
lives in the reduced frame on the ENVELOPE's angle while the leg's own
non-paraxiality is set by the BEAM's NA -- at that fixture's NA (0.05) the
rule is arbitrating 1e-04 of an 8e-02 modelling error.  If your leg is
genuinely non-paraxial, neither kernel is the fix; a non-paraxial propagator
is.

### The dense GBD reconstruction counts its memory honestly

**What moved.**  `lumenairy.propagators.gbd.DENSE_MEM_BUDGET_ACCOUNTING`
defaults to `'measured'` instead of `'legacy'`.  The dense (`window=None`)
reconstruction sizes its beamlet chunk from `mem_budget_mb` using a per-cell
cost that was six times too small, so the budget was never a bound: measured at
`mem_budget_mb=512` with 1024 beamlets, the loop peaked at 3 074 MB on a
256-square grid (6.00x) and now peaks at 387 MB (0.756x).

**Who is affected.**  Any dense reconstruction whose `mem_budget_mb` actually
binds the chunk.  The returned field moves in the LAST BITS only (measured
2.1e-17 relative at N = 256, 1.8e-18 at N = 512), because the chunk boundary
sets the order the per-chunk reductions are summed in.  The windowed
(`window=5.0`) path, the FFT path and any call whose chunk was never bound are
untouched.  Entry points: `reconstruct_field_from_beamlets`,
`frame_completeness`, and `apply_real_lens_gbd` and its element family through
their own `mem_budget_mb`.

**New: the budget has a published floor, and below it the path is loud.**  The
chunk cannot go below one beamlet column, so
`lumenairy.propagators.gbd._dense_budget_floor_bytes(Ny, Nx)` --
`Ny*Nx*(48 + 128)` bytes, 11.534 MB at N = 256 and 46.137 MB at N = 512 -- is
the smallest budget that can be honoured.  Ask for less and the dense path now
emits a `RuntimeWarning` naming the floor and the two mitigations instead of
exceeding the request silently.  It warns rather than raises because at the
shipped `mem_budget_mb=512.0` default the floor binds on any square grid from
N = 1706 up -- it reads 511.6364 MB at N = 1705 and 512.2367 MB at N = 1706,
so 1706 is the first square grid that binds -- and refusing would break calls
that complete today.

**Recipe -- keep 5.48.x exactly:**

```python
import lumenairy.propagators.gbd as _gbd
_gbd.DENSE_MEM_BUDGET_ACCOUNTING = 'legacy'   # byte-identical to 5.48.x
```

**Recipe -- if the floor notice fires:** raise `mem_budget_mb` to the floor the
message quotes, or pass `window=5.0` to `reconstruct_field_from_beamlets` for
the bounded-support scatter-add, whose accounting has no one-column floor at
these sizes.  `window=5.0` changes the returned field by its own truncation
(tail `exp(-25)`, about 1e-11), which is why it is not applied for you.

**Also:** an unrecognised `DENSE_MEM_BUDGET_ACCOUNTING` now raises instead of
falling through to `'legacy'`.  A typo would otherwise silently restore the
six-fold under-count the new default exists to remove.  The check runs only
where the budget arithmetic runs, so a caller who never passes `mem_budget_mb`
is unaffected.

### The focus readouts blank the periodic replicas by default

**What moved.**  `replica_fill` defaults to `'zero'` instead of `'repeat'` on
`carrier_referenced_focus_readout`,
`carrier_referenced_exact_focus_readout` and the private Collins readout the
traced chain uses on `transport='collins'`.  A readout window wider than one
period of the transform behind it is filled, outside that period, with periodic
copies of the field -- `E(u + period) == E(u)` identically on the two readouts
that finish on `angular_spectrum_propagate_mft`, and identically in MODULUS,
up to a known phase, on the Collins one -- and those samples were never
measured.  The default now writes zeros there.

**Who is affected.**  Only a call that BOTH reaches outside one period AND has
the replica refusal waived.  At the shipped `on_replica='error'` such a request
raises, as it has since 5.44; the fill only decides what a waived readout
contains, and it does not change what is refused.  The public entry points that
can reach that state:

* `carrier_referenced_focus_readout(..., on_replica='warn' | 'ignore')`
* `carrier_referenced_exact_focus_readout(..., on_replica='warn' | 'ignore')`
* `propagate_traced_carrier_chain(..., focus_readout={... 'on_replica': ...})`
* `propagate_traced_carrier_chain_multi(..., output_grid={...},
  on_replica=...)`

Nothing else in the package calls those readouts.

**What does NOT change.**  The requested window size, the output pitch,
`centre_out`, the readout's leg and its standoff; the samples INSIDE one period
(bit-identical either way); and a window that fits inside one period, which is
returned by identity -- the same object -- on either setting.  The replica
REFUSAL is unchanged cell for cell over a ladder from 0.50 to 2.20 periods, and
it is taken before any fill runs.

**What does change, and why that is the point.**  A window-wide reduction that
was scoring a replica -- an argmax, a centroid, an encircled energy at large
radius, a returned-window power ratio -- moves to the beam.  On the P2 design
battery's unclipped doublet cell the same call goes from 20.50 um FWHM / 49.5 %
encircled energy inside two waists / 5.70x the stop plane's power to 18.50 um /
99.70 % / 0.99873x -- which is also what this readout returns at any standoff
long enough for one period to cover the window, i.e. three independent
geometries with no replicas in them agreeing to the digit.

**Recipe -- keep 5.48.x exactly:**

```python
F = la.carrier_referenced_focus_readout(..., on_replica='ignore',
                                        replica_fill='repeat')

res = la.propagate_traced_carrier_chain(
    ..., focus_readout=dict(dx_out=..., N_out=...,
                            on_replica='ignore', replica_fill='repeat'))
```

**How to tell what you were given.**  `_period_out['faithful_samples']` is the
`(nx, ny)` samples per axis that carry measurement, and
`_period_out['replica_fill']` (new) names the fill that was applied.  The
traced chain publishes both per stage under the keys
readout_faithful_samples and readout_replica_fill.

**This is not the 2026-08-06 shrink-and-zero defect.**  That one silently
re-sized a requested 2.87 mm window down to 1.29 mm and returned zeros over the
rest; it was refused then and is refused now.  The window and the returned grid
keep the size the caller asked for, and the part that is blanked is exactly the
part the transform never evaluated, reported in the result rather than assumed.

### the ray tracer's `sphere_normal` default moves to `'analytic'` (WP-C2)

`trace` and `trace_world` now compute a PURE SPHERE's surface normal from the
closed form `(-x/R, -y/R, sqrt(1 - h^2/R^2))` rather than by differentiating
the sag numerically.  The route shipped opt-in in 5.48.0 (`sphere_normal=`);
5.49.0 makes it the default, on the maintainer decision recorded as section 1.3
of `docs/audits/AUDIT_ADVERSARIAL_EXHAUSTIVE_2026_09_11/MAINTAINER_DECISIONS_2026_09.md`.

**The way back, and it is byte-identical:**

```python
result = trace(rays, surfaces, wavelength, sphere_normal='generic')
result = trace_world(rays, world_surfaces, wavelength, sphere_normal='generic')
```

The way back is byte-identical in a SECOND PROCESS against a read-only
`git archive 49ddf4bd`, not merely against this tree with the keyword ignored:
**594 of 594** recorded arrays are identical on both development mounts -- five
prescriptions at two field angles under both `output_filter` modes, every
history bundle, `x/y/z/L/M/N/opd/alive/code`.  At the DEFAULTS the same set
reads 172 of 594 identical, so the identity is not a switch that reaches
nothing.

Archive to archive against 49ddf4bd, with BOTH old keywords passed, **934 of
1008** recorded arrays (1 630 399 values) are byte-identical on the Windows
mount and **935 of 1008** on the WSL one; the **74** that are not (73 on WSL)
are exactly the answers of the entry points listed under "Every entry point has
one" below -- `trace_prescription` 27, `refocus` 26, `ray_fan_data` 8,
`opd_fan_data` 8, `spot_rms` 4 and `through_focus` 1 on Windows, the same less
`through_focus` on WSL.  Those entry points now carry the keywords themselves,
and that way back was measured separately: 742 of 742 arrays byte-identical
over all sixteen, on both mounts (and at 3 of 3 prescriptions over the
seventeenth, `apply_real_lens`, which round 3 added).

**What you get if you do nothing.**  A 1.08x to 1.44x faster trace on
prescriptions that contain spherical surfaces (medians 1.12x and 1.19x on the
two development mounts; 0.93x to 1.03x on prescriptions with no pure sphere,
which is the measurement's own resolution), a normal that is within **1.50 ULP**
of an 80-digit exact-input oracle out to `h = 0.95 |R|` against the previous
route's **1.75** -- identical on both development mounts, never worse there by
more than one unit at any of 672 points -- and answers that move by at most
1.8e-11 absolute and 3.4e-13 relative.  Above `0.95 |R|` both routes are at the
conditioning limit of `sqrt(1 - h^2/R^2)` and neither dominates point by point
(46 against 91 ULP at the clamp; at 14 of 1056 points on one mount and 18 on
the other the closed form rounds worse by more than a unit).  "More accurate"
is a bound out to `0.95 |R|` and a mean beyond it.  No
`alive` flag, error code or vignetting count moves on any shipped prescription:
360 000 traced rays over twelve prescription and field-angle combinations moved
zero of each.  CPU / JAX parity is unmoved (3.5e-18 m in position, 3.1e-17 m in
OPL, alive masks equal, under all four settings) -- the JAX tracer has always
used a closed-form sphere normal, so this brings the two backends closer.

**THE RIM BAND -- the one discontinuous change.**  The two routes evaluate the
`0.9999` domain clamp from different expressions, `(x*x + y*y)/(R*R)` against
`(1 + conic) * sqrt(x*x + y*y)**2 / R**2`, which differ by up to 1 ULP.  Over a
band about **one ULP of `h` wide at `h = 0.99995 |R|`** the two land on opposite
sides of the clamp: a ray the old route killed as `RAY_NAN` may now refract, or
die with an honest `RAY_TIR` / `RAY_APERTURE` instead, and vice versa.  A
directed nextafter walk constructs such points; no sampled bundle found one.
If a design deliberately works rays past `0.9999 R^2` of a spherical surface,
note that NEITHER route resolves the normal there better than about 1e-12
relative -- the cancellation in `sqrt(1 - u)` is in the inputs, not in the
algorithm -- so give the surface an explicit clear aperture instead of relying
on the clamp to define the edge.  The clamp itself is unchanged in 5.49.0 and
stays until a vignetting decision is taken on its own merits.

**AND WHAT A REAL DESIGN ACTUALLY MEETS THERE IS THE CLAMP, NOT THE BAND.**
Both routes refuse a ray above `h = 0.99995 |R|` and report it as `RAY_NAN` --
a NUMERICAL-FAULT code, not `RAY_APERTURE`, so it lands in
`raytrace.layout`'s fault histogram rather than its vignetting one.  That
clamp is unchanged by this release, and it is what a **ball lens or
hemisphere** meets, because such a part has its clear semi-diameter at `|R|`
by construction: of 60 000 rays packed into the outer 0.1 % of the aperture of
an R = 12.5 mm ball lens, **3024 (5.04 %) die `RAY_NAN`**, identically through
`sphere_normal='generic'` and `sphere_normal='analytic'`, identically on a
hemisphere, and identically on both development mounts.  A fast singlet cannot
reach it -- at f/1 its marginal ray is at half the radius (max `h/|R| = 0.495`
measured) -- so this is a catalogue-part fact rather than a general one, but
ball lenses and hemispheres are catalogue parts (fibre couplers, endoscope
objectives, immersion optics).

**The one-ULP band sits INSIDE that region, and it does not exist on the
meridian at all.**  The two gate expressions agree EXACTLY at `y = 0`: located
by 80-step bisection on the running build they bisect to the same float,
`0.9999499987499374`, at all eight radii tested, of both signs, on both
mounts.  So a meridional fan cannot enter the band, and only azimuths where
`(x*x + y*y)` and `sqrt(x*x + y*y)**2` round apart can.  Sampling cannot find
it either: 360 000 traced rays over twelve prescription and field-angle
combinations moved zero `alive` flags and zero error codes, and the
independent verification moved a further 580 000 with the same result.  Only a
directed nextafter walk reaches it.


**Every entry point has one.**  Seventeen exported functions trace
INTERNALLY, so their answers moved with `trace`.  All seventeen take
`sphere_normal=` and `renormalize=` themselves -- same names, same accepted
values -- and forward them verbatim to the trace they make:

| entry point | module |
|---|---|
| `trace_prescription`, `raytrace_system` | `lumenairy.raytrace.trace` |
| `ray_fan_data`, `ray_fan_data_world`, `opd_fan_data`, `opd_fan_data_world`, `through_focus_rms` | `lumenairy.raytrace.ray_fan` |
| `paraxial_focus_world` | `lumenairy.raytrace.world` |
| `ray_transfer_jacobian` | `lumenairy.raytrace.differential` |
| `caustic_diagnostic` | `lumenairy.analysis.aberration` |
| `eval_image_plane_wfe` | `lumenairy.analysis.image_plane_wfe` |
| `plot_lens_layout` | `lumenairy.analysis.plotting` |
| `fit_canonical_polynomials`, `fit_hf_polynomials` | `lumenairy.propagators.asymptotic_canonical_fit` |
| `apply_real_lens` (only under `seidel_correction=True`) | `lumenairy.elements` |
| `apply_real_lens_traced` | `lumenairy.elements` |
| `apply_real_lens_maslov` | `lumenairy.elements` |

Each defaults to `None`, which names nothing: an unkeyworded call takes
whatever the library's default is at the time it runs, so no call site pins
today's default into tomorrow's answer.  Pass
`sphere_normal='generic', renormalize='surface'` through any of them for the
pre-5.49.0 arithmetic -- byte-identical, measured archive to archive at 742 of
742 arrays on both development mounts over the first sixteen, with all
sixteen shown to move at the default so the identity is not a keyword going
nowhere, and at 3 of 3 prescriptions (a spherical singlet, a spherical
doublet and an aspheric singlet) for the seventeenth.

`apply_real_lens` joined the list in round 3 of this work package.  It traces
only when `seidel_correction=True` -- the residual fan the Seidel correction
is fitted to -- and it reached the tracer through a local import alias
(`trace as _rt_trace`) inside a private implementation, which is why two
entry-point censuses read it as not tracing at all.  With the correction OFF,
which is the default, the call is byte-identical with and without the two
keywords, measured on all three prescriptions on both mounts.  The pair is
also reachable through `LensConfig`: they are `LensNumerics` fields, accepted
by `apply_real_lens`, `apply_real_lens_traced` and `apply_real_lens_maslov`.

`spot_rms`, `spot_geo_radius` and `refocus` take no keyword because they do
not trace: they consume a `TraceResult`, so their answers move only because
their input does.  Trace the bundle with the keyword and hand the result to
them.

**Two populations do NOT have a keyword of their own, and both are answered
by the process-level default rather than by a call.**

*The designer GUI.*  Three class METHODS name a tracer and carry no keyword:
`SystemModel.run_trace` and `SystemModel.merit_function` (in
`lumenairy/ui/model.py`) and `ToleranceWorker.run` (in
`lumenairy/ui/tolerance_dock.py`).  Neither census
covers methods, and a GUI user drives these through the docks rather than by
keyword, so there is no keyword surface to add one to.  Their answers move
with the library default, and the way back for a GUI session is therefore the
process-level default: set it before the application starts, in the process
that will run it, by naming the route at the tracer --

```python
import functools

import lumenairy.raytrace.trace as _t
import lumenairy.raytrace.world_trace as _wt

_t.trace = functools.partial(_t.trace, sphere_normal='generic',
                             renormalize='surface')
_wt.trace_world = functools.partial(_wt.trace_world,
                                    sphere_normal='generic',
                                    renormalize='surface')
```

-- before importing `lumenairy.ui`, so the docks bind the wrapped tracer.
That is a process-wide setting and it changes every trace in the session,
which is the point: a GUI has one arithmetic, not one per widget.

*Twelve exported functions that reach a tracer only through a private helper
of their own module* -- `distortion_grid`, `distortion_vs_field`,
`field_aberration_sweep`, `footprint_per_surface`, `relative_illumination`
and `spot_diagram_vs_field` (all through one helper in
`lumenairy.analysis.field`), `apply_prescription_persurface_to_beamlets`,
`propagate_hfpi_through_prescription`, `propagate_traced_carrier_chain`,
`propagate_traced_carrier_chain_multi`, `apply_real_lens_traced_multibranch`
and `apply_real_lens_traced_uniform`.  Round 3 made this population visible
for the first time and recorded it rather than closing it; it is named in
`tests/unit/test_c2_analytic_normal_default.py` as a shrink-only exemption,
so the census still turns red if a NEW one appears.  The same process-level
default above is the way back for these until they grow keywords of their
own.

The **JAX** entry points -- `trace_jax`, `apply_real_lens_traced_jax`,
`apply_real_lens_maslov_jax`, `fit_canonical_polynomials_jax`,
`ray_transfer_jacobian_jax` -- take neither keyword, and that is structural
rather than an omission: the JAX tracer has always used a closed-form sphere
normal and has no per-surface rescale to hoist, so there is no switch to
expose.  Their answers do not move in 5.49.0.

**Unchanged on purpose.**  The private helpers `_refract`, `_reflect` and
`_surface_normal` keep their old defaults (`sphere_normal='generic'`,
`analytic_sphere=False`): `analysis.ghost` and the finite-difference
differential path call them directly, with no trace loop around them, and own
their own arithmetic policy.  `analysis.ghost` therefore still uses the generic
normal, and its answers do not move in 5.49.0.

#### 5.49.0 -- and the `renormalize` default moves to `'exit'`

`trace` and `trace_world` now rescale the direction cosines to unit length
once, on the bundle leaving the last surface, instead of after every refraction
and reflection.  The per-surface degenerate-direction diagnosis is unchanged:
a direction that collapses at surface 3 is still reported as having died at
surface 3.

**The way back, and it is byte-identical:**

```python
result = trace(rays, surfaces, wavelength, renormalize='surface')
```

**Why it moved, stated plainly.**  Not on a timing number: WP-B9's
1.03x-1.10x does not reproduce, and three timing instruments moved under load
on the development box (one read the block as exactly zero, two wall-clock runs
disagreed in SIGN).  It moved on a DETERMINISTIC element-operation count --
identical on both mounts to the last digit -- which says the hoist is worth
**0.9910x at two surfaces (a LOSS), 1.0050x at three, 1.0189x at seven and
1.0237x at thirteen**: it removes `n_refracting * (1 maximum + 3 divides)` and
adds one `_normalize_directions` (10 element passes), so it breaks even between
two and three surfaces.  Against a 60-digit end-to-end decimal trace it costs
no measurable accuracy: all four `(renormalize, sphere_normal)` combinations
land within 5.2e-18 m in position and 6.9e-17 m in OPL of the truth, and the
drift it leaves behind induces 3.0e-18 m of position error at thirteen surfaces
through a measured, LINEAR sensitivity of 1.786e-3 m per unit of drift -- at
the trace's own distance from the truth, not above it.  One rescale instead of
N is also the structurally simpler contract, with the fault diagnosis unmoved,
which is the argument section 1.3 of the maintainer ledger records.

**The one case that genuinely needs the old setting.**  Under
`output_filter='all'` only the FINAL bundle is rescaled, so the intermediate
`ray_history` bundles -- `result.rays_at(i)` for `i < len(surfaces) - 1` --
carry `| |d| - 1 |` BOUNDED BY `2 * n_surfaces * eps`, measured on a ladder
that is identical to the last digit on both development mounts:

| surfaces | 3 | 5 | 7 | 9 | 11 | 13 |
|---|---|---|---|---|---|---|
| history drift, worst | 6.66e-16 | 8.88e-16 | **1.22e-15** | 1.67e-15 | 1.67e-15 | 1.78e-15 |
| as a fraction of `n_surfaces * eps` | **1.000** | 0.800 | 0.786 | 0.833 | 0.682 | **0.615** |

**Size a tolerance from `2 * n_surfaces * eps`, not from `n_surfaces * eps`.**
That ladder is one element repeated, and `n_surfaces * eps` does not survive
ordinary stacks.  Re-measured over 90 combinations of surface count (3, 5, 7,
9, 13), glass (N-BK7, N-SF5, N-SF11), radius pair and field angle (0, 2,
5 deg), identical to the last digit on both mounts: **21 of 90 exceed
`n_surfaces * eps`**, worst **1.6667** (1.1102e-15 against 6.6613e-16 on a
three-surface N-SF11 stack at 5 deg), while **none of the 90 exceeds
`2 * n_surfaces * eps`**, the worst reading being 0.8333 of it.  The
coefficient is not constant either -- 1.00-1.67 at three surfaces down to
0.50-0.96 at thirteen -- so "about 0.6 of `n eps`" is 40 % under on a
triplet, and so is 1.0.  (The `<= 1e-15` the 5.48.x docstring promised was a
reading from a short stack; it is first exceeded between the **third** and
the **seventh** surface depending on the stack.)  The image-plane bundle that
`trace` returns is unit to 2.2e-16 as before, on every `output_filter`.  If
your code reads history direction cosines and treats them as exactly unit,
pass `renormalize='surface'`.

**What else moves:** `max |dx| = 6.6e-17 m`, `max |dopd| = 1.7e-16 m`,
`max |dL| = 7.2e-16` over a 3-to-13-surface ladder on spherical and conic
stacks, with every `alive` mask and error code equal.  The difference does not
grow with surface count.

**Every entry point has one** -- the same seventeen as for `sphere_normal`,
each taking `renormalize=` (default `None`) and forwarding it verbatim.  The
JAX entry points take neither keyword: the JAX body never rescales, so there is
no per-surface pass to hoist and nothing to switch.

### `transport='collins'` is the traced carrier chain's default

**This changes numerical answers on some carrier legs.  It is a
default-shift, and it is the first one this campaign has taken.**

#### What changed

The carrier chain's free-space transport was the Sziklas-Siegman co-moving
step.  It is now the Collins / ABCD-Fresnel integral, which is the same
theorem for a quadratic carrier, evaluated on a freely chosen output lattice
so that `m -> 0` (a leg landing on the carrier's geometric focus) stops being
a singularity.

#### Affected entry points -- exactly the three that take `transport=`

* `lumenairy.propagate_carrier_referenced`
* `lumenairy.propagate_traced_carrier_chain`
* `lumenairy.propagate_traced_carrier_chain_multi`

`carrier_referenced_focus_readout` GAINS a `transport` of its own in 5.49.0
AND its default moves to `'collins'` in the same release, which moves 5 of
this release's 103 archive-to-archive keys -- all five this readout's own,
and none of them a new refusal.  A chain caller is unaffected (the chain
names `transport=` on its readout), and a direct caller's way back is the
same one keyword; see "The focus readout's standoff leg" below.
`carrier_referenced_exact_focus_readout` does NOT take `transport` and does
not move.

`final_leg='exact'`'s own leg runs no carrier transport and is unchanged, but
the chain's GAP legs do, so a `final_leg='exact'` chain's returned field
moves wherever a gap leg moves.  MEASURED: bit-identical on six ordinary
two-group relays and on this release's own 103-key chain fixture (the field's
digest, `dx`, `R`, the stage count and every warning equal to 5.48.1; peak
79.78066764070186 bare, 80.46777771966885 with a readout).  What moves on
those archive keys is the per-stage DIAGNOSTIC dict -- a Collins gap leg
publishes seven collins_ stage keys (which quadrature ran, its three Kelly
conditions, which kernel, whether the output reference went flat and
whether the pitch floor bit) and a Sziklas one publishes none of them --
so `repr(stages)` differs while nothing the chain RETURNS does.  Where a
gap leg IS representable on the chirp-Z the field moves like any other
chain's; the way back is the same one keyword.

#### Recipe -- the way back is one keyword

```python
# 5.48 and earlier, and 5.49+ with the old arithmetic:
out = la.propagate_carrier_referenced(env, R, z, wl, dx,
                                      transport='sziklas')
res = la.propagate_traced_carrier_chain(E, groups, wl, dx,
                                        transport='sziklas', ...)
```

ONE release-level caveat, and it is not this default's: WP-C5 moves
`replica_fill`'s default from `'repeat'` to `'zero'` in the same release, and
that hits the SZIKLAS side too.  So `transport='sziklas'` is the pre-flip
TRANSPORT in every bit, but a readout whose window exceeds one Bluestein
period AND that waives `on_replica` also needs `replica_fill='repeat'` to
reproduce 5.48.1 exactly.  The shipped `on_replica='error'` refuses such a
window first, so this is reachable only with that guard downgraded.

`transport='sziklas'` is byte-identical to 5.48.1, proved archive to archive:
42 of 42 digest keys equal on both builds on this release's own harness, and
**103 of 103** on an independently written one, over every single-step branch
(including the focus crossing, the collimated and astigmatic arms and
complex64), both public readouts, the reconstruct / envelope / fit-radius /
aperture helpers, the chain with `repr(stages)`, and the multi orchestrator at
K = 1 and K = 2.

#### Which legs actually move

Not all of them, and the rule is checkable without running anything.  A leg
RESOLVES its quadrature between two evaluations that are exact complements, so
the legs that move are exactly those with

    N dx^2 <= lambda |z_eff|

-- necessary rather than sufficient, because the resolved output pitch is
floored at the value that still holds the beam's measured phase-space box and
where that floor bites the chirp-Z's own period condition is larger than the
co-moving reading.  Every other leg takes the transfer-function form, which IS
the Sziklas step, and is bit-identical.

**How wide is that in practice?**  MEASURED on a 192-cell sweep of
deliberately ordinary chains -- three prescriptions, one and two groups, two
grids, two beam widths, collimated and converging launches, two final
distances, with and without a focus readout, and no knob named anywhere --
**192 of 192 cells are bit-identical to 5.48.1**, on both builds.  Ordinary
relay legs are long and coarse, so their chirp-Z is not representable and
they resolve to the co-moving step.  What the flip buys shows up where the
chirp-Z IS representable: at and past the carrier's geometric focus, and on
fine grids.  (An earlier cut of this release moved about 51 of those 192 cells and
raised on 22; every one of those was the flat-reference leg with no fallback,
which is fixed.)  A focus READOUT moves only where the chain's own exit
lattice satisfies `K1 = 2 dx (|A| r/|B| + theta)/lambda <= 1`; everywhere else
the chain takes the Sziklas readout with the same arguments the pre-5.49.0
default passed, and the answer is bit-identical.  Which route ran is published
on the readout stage as `readout_route` / `readout_route_k1` /
`readout_route_reason`.

#### The focus readout's standoff leg: the default moves too

`carrier_referenced_focus_readout` carries the beam to a STOP PLANE short of
the target and finishes with a Bluestein zoom.  That first step is an
ordinary free-space carrier leg; until 5.49.0 it was pinned to the co-moving
step with no way to say otherwise.  In 5.49.0 it takes a `transport` of its
own **and defaults to `'collins'`**:

```python
# 5.49.0 default -- the accurate quadrature near a focus, nothing to pass:
F = la.carrier_referenced_focus_readout(env, R, z, wl, dx,
                                        dx_out=..., N_out=...)

# the 5.48-and-earlier arithmetic, one keyword:
F = la.carrier_referenced_focus_readout(env, R, z, wl, dx, dx_out=...,
                                        N_out=..., transport='sziklas')
```

**Why the default moved.**  Measured against a converged dense separable
Fresnel oracle (self-consistency 4.470e-05, convergence 64x -> 256x
5.14e-07) on this readout's own 128-grid fixture (`w = 120 um`,
`R = -30 mm`, `z = 30 mm`, `standoff = 1 mm`): the Collins leg reads relative
L2 **4.7340e-05** and the co-moving one **2.4049**.  Over five geometries x
six standoffs the co-moving leg trips the `on_focus_containment` refusal on
**7 of 30** and returns relL2 up to 4.876 on several of the rest; the Collins
leg refuses **0 of 30** and reads <= 3.846e-03 everywhere.  The co-moving
grid CONTRACTS toward the focus, which is the condition that guard exists to
complain about; the Collins leg floors its pitch at the value that still
holds the beam's phase-space box.

**What moves, if you call this entry point directly.**  5 of this release's
103 archive-to-archive keys, on both builds, all five this readout's own.
Two of them RAISED the containment `RuntimeError` on 5.48.1 and now return
(`standoff=1 mm` and `standoff=3 mm` on that fixture); one stops emitting the
containment warning; two return different bytes.  **Nothing raises that did
not raise before.**  If you call it through `propagate_traced_carrier_chain`
or `..._multi`, nothing moves at all -- the chain names `transport=` on its
readout at both call sites, so the 192-cell ordinary-chain census reads
192 / 0 / 0 across this flip on both builds.

**The way back is exact.**  `transport='sziklas'` reproduces the pre-flip
bytes on **103 of 103** keys on both builds, not only on the five that move,
and the chain's own `transport='sziklas'` selects the co-moving standoff leg
for you.  Near a focus it is the less accurate setting, so read the numbers
above before reaching for it.

Nothing else about the readout is transport-dependent: the standoff resolver
picks a leg length from the input grid and the beam's own fitted wavefront
(the same standoff on either quadrature), the reconstruction and the zoom are
the same code either way, and the containment guard measures whatever grid
the leg returned.
`propagate_traced_carrier_chain`'s readout FALLBACK names
`transport='sziklas'` explicitly, so it stays the pre-flip answer in every
bit.

#### The one call that now RAISES: `jax.grad` through a carrier leg

```python
# 5.48: worked (the default transport measures nothing).
# 5.49: ValueError naming the leg and three ways out.
g = jax.grad(lambda a: merit(la.propagate_carrier_referenced(
    a, R, z, wl, dx)))(amp)

# 5.49 recipe -- the shortest way out is the pre-5.49.0 transport:
g = jax.grad(lambda a: merit(la.propagate_carrier_referenced(
    a, R, z, wl, dx, transport='sziklas')))(amp)
```

The Collins leg resolves its output lattice AND its quadrature by MEASURING
the envelope's own phase-space box, and a Tracer has no entries to measure.
Silently switching transport under a trace was considered and rejected: the
two transports return different output LATTICES near a focus, so the gradient
would be of a different array than the eager call's.  The private
`_collins_transport` remains differentiable with the two decisions taken by
the caller (`gap_kernel='fresnel'`, `on_collins_sampling='ignore'`); see
`tests/unit/test_wave5_h2_collins_jax.py`.

#### What does NOT change: the readout's three Sziklas-only keys

`focus_readout={'standoff': ...}`, `focus_readout={'on_focus_containment':
...}` and `focus_readout={'bandlimit': ...}` -- and the same keys inside
`output_grid` on `propagate_traced_carrier_chain_multi` -- keep working
exactly as they did.  The first two were refused on an explicit
`transport='collins'` from 5.46.0; the third was accepted and SILENTLY
IGNORED there.  Since 5.49.0 naming any of the three SELECTS the Sziklas
readout, which is the route that has them.  The key does what it says,
nothing is accepted and ignored, and the stage records
`readout_route_reason='sziklas_only_key'`.

`final_distance=0` with a `focus_readout` still works on the default.

#### The near-focus interaction -- read this before upgrading

With Collins the default, a gap leg near a geometric focus is no longer split
into carrier -> through-waist ASM bridge -> carrier, and `gap_kernel='auto'`'s
exact-kernel refinement is then applied over a reduced frame `z_eff = B/A`
that diverges at the focus.  Its wrap guard bounds the WRAP of the kernel, not
its accuracy, so nothing warns.  MEASURED (VERIFY-WP-B4 F3; `w = 0.3 mm`,
N = 1024, `dx = 4 um`, `lambda = 1.064 um`, relative L2 against the analytic
Gaussian):

| distance short of `A = 0` | `gap_kernel='fresnel'` | `gap_kernel='auto'` |
|---|---|---|
| 1 um | 1.71e-14 | **2.35e-03** |
| 10 um | 1.33e-14 | 2.35e-04 |
| 100 um | 8.87e-15 | 2.36e-05 |
| 1 mm | 1.15e-14 | 2.41e-06 |

The cost is linear in `|z_eff|` and independent of N.  If you read a plane
within a few hundred microns of a carrier focus, pass
`gap_kernel='fresnel'` -- which is the ABCD-Fresnel integral the Collins stage
already is:

```python
res = la.propagate_traced_carrier_chain(E, groups, wl, dx,
                                        gap_kernel='fresnel', ...)
```

**The accuracy-keyed automatic fallback that does this for you SHIPS ON in
5.49.0, at `tau = 1e-4`.**  It lives at
`lumenairy.propagators.carrier._GAP_KERNEL_ACCURACY_TAU`; it is `None` in the
package that took THIS flip and the maintainer armed it in WP-C5 (ledger
0.1), so the 5.49.0 tree has it on and `gap_kernel='fresnel'` above is a
belt-and-braces measure rather than the only remedy.

**The two defaults interact, one way round.**  The switch is reached only
through `_collins_transport`, so it is INERT before this flip and LIVE after
it -- on exactly the legs this flip moves onto the chirp-Z.  A near-focus gap
leg that at 5.48.1 took the co-moving split takes a different transport AND a
different kernel on 5.49.0.  And what it fires on is
`k |z_eff| theta_env^4`: quartic in the ENVELOPE's own angular half-width, so
a WIDE-ANGLE envelope trips it as readily as a near focus.  An explicit
`gap_kernel='exact'` is never overridden and `gap_kernel='fresnel'` is
unaffected; only `'auto'` moves.  If you need the exact kernel inside the
band, ask for it by name:

```python
res = la.propagate_traced_carrier_chain(E, groups, wl, dx,
                                        gap_kernel='exact', ...)
```

#### A near-focus caveat: it is the returned LATTICE, and the remedy is `dx_out`

A leg landing very close to the carrier's own geometric focus is the one
place where the two transports return different output LATTICES rather than
different arithmetic on one: the co-moving pitch collapses as `|A| dx` and
the Sziklas step takes its near-focus bridge, while the Collins leg resolves
a FLAT reference and floors its pitch at `2 r_out/N`.  MEASURED on this
repository's own capstone composition (traced doublet + carrier gap leg +
universal-gated relay + carrier final leg onto the paraxial image, graded
against an independent ring-Huygens Debye integral), with the final leg at
`A = 1 + z/R = 0.006663`:

| final leg | pitch returned | EE50 | EE80 |
|---|---|---|---|
| `transport='sziklas'` | co-moving + bridge | 7.2890 um | **11.0139 um** |
| `transport='collins'` | 6.3126 um (the floor) | 6.2930 um | **12.3588 um** |

The co-moving column matches that oracle inside 6 % and the Collins column
misses by 11.2 %.  **SETTLED 2026-09-20: that is the returned SAMPLING, not
the field.**  The floored pitch puts about two samples inside EE80 where the
co-moving grid puts six, and the leg says so itself -- it emits `the Collins
chirp-Z stage is under-sampled -- K2 (output) 5.1055`.  Driven with an
explicit `dx_out`, the identical leg reads EE80 **11.0090 / 10.9921 /
11.0708 / 10.9417 / 10.9083 um** at 0.25 / 0.5 / 1 / 2 / 3 um, against the
oracle's 11.1102 um; resampled onto one common 0.5 um lattice by exact
full-N band-limited interpolation the two arms read 11.0575 um and
11.0568 um, **0.006 % apart**.

**So if you read a spot metric off a leg that lands within a percent of a
carrier focus, ask for a pitch that resolves the spot** -- that is the fix,
and it keeps the more accurate quadrature:

```python
# the Collins leg on a lattice that resolves the spot (a readout, so the
# output pitch is yours to choose):
F = la.carrier_referenced_focus_readout(env3, R3, z_to_image, wl, dx3,
                                        dx_out=0.5e-6, N_out=512)
```

`transport='sziklas'` is still the way back to the 5.48.1 arithmetic, but it
is NOT the remedy for this: the two arms agree about the field, and only one
of them let you choose the lattice.  A bare
`propagate_carrier_referenced` leg has no `dx_out` of its own -- its output
pitch is the floor `2 r_out/N` -- which is why a near-focus readout that can
name its own output pitch is a filed follow-up.

#### The Kelly sampling warning

`on_collins_sampling` defaults to `'warn'`, so a caller who never saw the
chirp-Z sampling warning could start seeing it.  MEASURED across the shipped
fixtures -- 21 Collins calls covering the single-step ladder, two chain
prescriptions with and without a readout, the multi orchestrator at K = 1 and
K = 2, and the focus readouts -- the count on the shipped default is **zero**,
on both builds, because both the legs and the readout resolve away from the
chirp-Z exactly where the conditions would fire.  MEASURED again on a
192-cell sweep of deliberately ordinary chains with no knob named anywhere:
**0 warnings over 0 cells**, the same as 5.48.1.  If you DO see it, it names
which of K1 / K2 / K3 fired and what to change; `on_collins_sampling='ignore'`
silences it and `'error'` promotes it.

#### Four defects fixed with the flip -- three of them only reachable if you were already opted in, one of them not

If you were already passing `transport='collins'` on 5.46-5.48:

* a COLLIMATED carrier (`R = +/-inf`) returned an all-NaN envelope on
  `dx = nan` whenever the leg resolved to the transfer-function form;
* an ASTIGMATIC carrier had no such fallback at all and could return a
  replica-contaminated window (measured at K1 = 1.02, K3 = 2.80 on WP-B4's own
  astigmatic fixture);
* a leg PAST the carrier's geometric focus (`A < 0`) likewise had none, and
  could read 3.0x wide of the analytic Gaussian (measured at K1 = 1.59,
  K3 = 2.59 on `test_carrier_referenced.py`'s focus-crossing oracle).

* a leg whose output reference the transport resolves FLAT had none either,
  and that one was reachable WITHOUT opting in, because the flipped gap legs
  reach it: on a single biconvex with a collimated launch and a bare 10 mm
  final leg -- nowhere near a focus, `R_out = -108 mm`, `A = 0.915` -- it ran
  at Kelly K1 = 29.17 and read 2.7x to 3.5x wide of the exact free-space
  second-moment law, DIVERGING with grid refinement.

All four are fixed in 5.49.0 and all four now return the Sziklas answer on
the legs where the chirp-Z is not representable.  ONE geometry still has no
fallback, and it is the one the Sziklas transport could never evaluate at
all: `A == 0` exactly, the carrier's own focus.  A flat output reference is
still RESOLVED and still returned where the chirp-Z can represent it.

---

## 5.50.0 -- the 5.46 deprecations are removed

Three GBD functions and one `CarrierField` behaviour were deprecated in 5.46.0,
scheduled for removal in 5.48 and slipped once to 5.50.  This release executes
those removals.  Code that ran on 5.49 without a `DeprecationWarning` from them
is not affected.

### GBD: `gbd_asm_gouy_phase`, `gbd_field_to_asm`, `asm_field_to_gbd` are gone

These three functions compensated a global phase between the Gaussian-beam
decomposition (GBD) and the angular spectrum method (ASM) that turned out to be
a sign error in the beamlet Gouy phase (audit S5, fixed in 5.46.0).  Since
5.46.0 they returned `0.0` and their input unchanged, and warned.  Importing
any of them now raises `ImportError`, and calling one through a module
attribute raises `AttributeError`.

```python
# 5.46 - 5.49 (no-op, warned):
E_asm = gbd_field_to_asm(E_gbd, z=z, wavelength=lam, dx=dx)
# 5.50: delete the call -- E_gbd already matches ASM in absolute phase
E_asm = E_gbd
```

To line up the global phase of a field from any propagator against a reference
field of the same beam (for example a field from another solver), use
`match_global_phase(E, reference)`.  It was never deprecated and is unchanged.

### `CarrierField` is frozen

Assigning to an attribute of a `CarrierField` (`field.envelope = ...`,
`field.wavelength = ...`, and so on) raised a `DeprecationWarning` from 5.46.0
and still took effect.  It now raises `dataclasses.FrozenInstanceError` and
changes nothing, the same as its `CarrierSpec` and `FieldGrid` members.

```python
import dataclasses
# 5.46 - 5.49 (warned):
field.wavelength = 1.55e-6
# 5.50: build a changed field; replace() re-runs every construction check
field = dataclasses.replace(field, wavelength=1.55e-6)
# provenance only: field = field.with_provenance(stage='relay')
# in-place accumulation (no rebind needed, bit-identical to `acc.envelope += other`):
np.add(acc.envelope, other, out=acc.envelope)
```

The freeze is shallow: the envelope ARRAY can still be modified in place, which
is what the accumulation line above relies on.  A `CarrierField` stays
unhashable, as it was while it was mutable.

### Removal horizon

`lumenairy._deprecation.REMOVAL_SCHEDULE` is empty again and
`NEXT_REMOVAL_VERSION` (and `API_TRANSITION_VERSION`, which is bound to it)
moves from `'5.50'` to `'5.52'`.  No live deprecation targets 5.52; the value is
the backstop horizon for the next deprecation cycle.

---

## 5.51.0 -- RCWA / PMM stack solvers

The CHANGELOG's "Changed defaults, and the way back" list is the full record;
this section is the recipe.

### `RCWAStack` patterned layers default to `formulation='auto'`

`RCWAStack.add_layer` and its builders (`add_graded_layer`,
`add_tapered_grating`, `add_tapered_ridges`, `add_tapered_pillars`) default to
`'auto'`.  On a 1-D stack an `eps_cell`, a y-invariant `shapes` list and the new
`segments=` resolve to Li's inverse rule (`'li'`); on a 2-D stack every
`eps_cell` and every list of axis-aligned rectangles resolves to `'li'`, and a
list holding a disk or an ellipse stays on the direct rule.  A JAX `eps_cell`
resolves as the same values as a NumPy array (a traced cell runs `'li'`; a
traced cell with several y-samples on a 1-D stack raises and asks for an
explicit `formulation=`).  TM results of metallic gratings move the most (on a
resonant metal-strip stack the direct rule is 0.143 off at `n_orders` 50;
`'li'` is 0.019 off).  `layer_absorption` of an `'li'` layer is now its
face-flux difference.

```python
# 5.50: the direct rule ran on every patterned layer, implicitly
st.add_layer(50e-9, eps_cell=cell)
# 5.51: the same numbers as 5.50, bit for bit
st.add_layer(50e-9, eps_cell=cell, formulation='laurent')
# which rule ran:
st.layers[-1].formulation, st.layers[-1].formulation_requested
```

### `rcwa_convergence` judges a relative error estimate

Without `bump=` the check now steps the truncation geometrically and compares a
relative error bound against `rtol` (default 1e-2), so a verdict can flip from
converged to not converged.  A call that passes `bump=` and no `rtol` keeps the
5.50 verdict and warnings, except that a stack whose pixel or tensor cell is
sampled too coarsely for the higher truncation now raises instead of returning
a verdict computed from an aliased solve (sample the cell more finely).

```python
# the 5.50 verdict
res, rep = rcwa_convergence(stack, bump=4, atol=1e-3)
# the 5.51 verdict (relative estimate; estimate=True adds a third solve)
res, rep = rcwa_convergence(stack)
rep["converged"], rep["err_estimate"]
```

### `PMMStack` refuses what it used to return silently

* An element smaller than 1e-5 of the wavelength made by a geometric layout,
  or 1e-6 of the wavelength made by a Chebyshev / uniform layout, raises
  `ValueError` before solving (a Chebyshev / uniform element between 1e-6 and
  2e-6 of the wavelength solves with a `UserWarning`).
  `allow_small_elements=True` solves anyway (with a `UserWarning`).
* `prepare().solve()` raises when the stack's layout (`period`, `degree`,
  `elements_per_region`, `grade`, `min_feature`, `layer_grids`,
  `window_halfwidth`, or the layers and their segments) changed after
  `prepare()`; call `prepare()` again.  A changed `n_substrate` /
  `n_superstrate` is recomputed, not refused.
* A gain substrate (`Im(n_substrate) < 0`) raises `ValueError` (its
  transmitted power was dropped silently); put the gain medium in a finite
  layer.  Gain LAYERS now give correct answers on every path.
* `grade=` accepts `False` / `True` (and `None`, `0`, `1`), `'chebyshev'`,
  `'geometric'` and `('geometric', ratio[, min_element_m])`; any other value
  raises `ValueError` (it ran Chebyshev grading).  The 2-D hybrid family
  refuses a geometric spec.  With the default geometric floor a traced (JAX)
  wavelength raises; pass `grade=('geometric', ratio, min_element_m)`.
* At an exact Rayleigh anomaly `solve()`, `solve_vs_wavelength()` and the
  prepared solve nudge the wavelength by about 1e-7 relative and emit
  `lumenairy.elements.rcwa.WoodNudgeWarning`.  A test suite that turns warnings
  into errors sees it only at such a point; move the wavelength off the
  anomaly.

### PMM results that move

Conical PMM results with Chebyshev layouts move at the old path's round-off
(structured modal solves; largest measured 2.2e-8, on two patterned layers over
a metal film, against discretization errors of 3e-4 .. 2e-2), `PMMStack`
results with uniform layers move at round-off (the uniform-layer fast path),
PMM solves that the forward-mode selector used to send to a wrong branch (very
small elements at oblique incidence, typically reading `R + T > 1` on an
absorbing structure) now return the right answer, and `PMMStack` solves with
gain layers (`Im(eps) < 0`) on the dense and conical paths, which returned
`R + T` of 1e1 .. 1e4, now agree with `RCWAStack`.  None of these has a switch
back.

---

## Unreleased -- Maslov / FGA: no rescaling unless asked, passivity refusal

The CHANGELOG `[Unreleased]` entries are the full record; this is the recipe.

### `apply_real_lens_maslov` returns the unscaled field by default

`normalize_output` now defaults to `'none'` (it was `'power'`) on
`apply_real_lens_maslov` and `apply_real_lens_maslov_vector`.  OLD Maslov
results were rescaled to exactly P = 1, so any absolute power read from them
was the input power by construction, not a computed transmission.  The raw
integral is already absolutely scaled, so new numbers differ from old ones by
the evaluator's own loss: about 1e-4 on a well-sampled on-axis call, 8.5 % for
a tilted input on the stationary-phase evaluator (0.915 at 15 mrad on an f/32
singlet).  To get the old answer:

```python
# before (implicit 'power')
E = apply_real_lens_maslov(E0, prescription=rx, wavelength=lam, dx=dx)
# after, same numbers as before
E = apply_real_lens_maslov(E0, prescription=rx, wavelength=lam, dx=dx,
                           normalize_output='power')
```

Maslov now applies the element's clear aperture; previously it treated a
stopped element as unstopped.  Its input is masked by the entrance clear
aperture (centred on the element axis) and the removed fraction is recorded,
with a warning above 1 %.  Old results of a clipped beam therefore change by
the power the stop removes: for a centred Gaussian, w = D/4 by 3.4e-4,
w = D/3 by 1.1 %, w = D/2 by 13.5 % (a beam at (0.9, 0.9) mm on a 2.5 mm
aperture: 0.999 -> 0.464, the stopped reference).  Absolute Maslov output
changes wherever the entrance aperture removes power, not only for large
clips: in the library's own test suite the mask removes more than 1e-6 of the
input on 135 test fixtures and more than 1e-2 on 18 (largest 0.593); none of
them pinned an absolute value, so no test moved -- check your own absolute
numbers against the removed fraction the numerics record carries for each
call (its resolved entry entrance_aperture_removed).  To compare
with the old unstopped result pass `entrance_aperture='ignore'`.

A DECENTRED entrance stop (first surface `decenter` with an entrance aperture)
now raises `ValueError` whatever the policies: the element cannot apply it (the
shared ray trace clips every surface's semi-diameter about the axis, ignoring
the decenter).  What to do: `apply_real_lens` with `stop_index` set applies it
about the stop surface's decenter (without `stop_index` its entrance aperture is
centred on the axis); `apply_real_lens_traced` is NOT a remedy (its aperture is
centred on the axis, and with `stop_index` its ray trace still clips about the
axis); for a lens decentred as a whole, shift the input by `-decenter`, run the
centred prescription and shift the output back.

A stop on a later surface that the mask cannot represent (a smaller
semi-diameter, or a decentred one) raises
`lumenairy._passivity.ApertureSpillError` when more than 5e-5 of the input
power lies outside it (warns above 1e-6); `apply_real_lens_traced` vignettes
its rays at each surface's semi-diameter (about the axis); or pass
`on_aperture_spill='warn'` / `'ignore'`.

### `apply_real_lens_fga`: `'none'` now means none, and is refused where it cannot be honest

FGA already defaulted to `'none'` but rescaled to the input power anyway on its
near-collimated content-sizing path (a collimated beam into a fast lens; it
warns "near-collimated") and with `momentum_sampling='adaptive'`.  OLD results
on those paths were therefore P = 1 by construction.  The unscaled field there
has the right shape but an absolute power that is not a physical quantity:
0.065-0.29 of the transmitted power on an f ~ 6 mm singlet, 3.4-15x below the
old P = 1 and falling further as the grid is refined (as dx^2); 1.4-1.7x for
the adaptive swarm.  So a call that asks for `'none'` on an under-complete
swarm (`p_max` at or below 0.75 of the beamlet completeness floor, 0.75
itself included, whoever chose it -- the auto content sizing or your own
`p_max`) or on the adaptive swarm --
the DEFAULT call on a collimated beam into a fast lens included -- now raises
`lumenairy._passivity.UncalibratedScaleError` (a `ValueError`).  What to do:

```python
# the old numbers (shape at the input power)
E = apply_real_lens_fga(E0, prescription=rx, wavelength=lam, dx=dx,
                        normalize_output='power')
# or a complete momentum swarm whose unscaled power is physical
# (p_max at or above the value the error message prints: the smallest
#  3-significant-figure p_max the guard accepts, rounded up)
E = apply_real_lens_fga(E0, prescription=rx, wavelength=lam, dx=dx, p_max=p_printed)
```

`on_uncalibrated_scale='warn'` returns the unscaled field with a warning.

### Results with more power than the input are refused

Maslov (all integrators; the vector wrapper on the polarisation pair) and FGA (scalar and
vector) raise `lumenairy._passivity.PowerGainError` (a `ValueError`) when the
UNSCALED output power exceeds the input power by more than 1e-2 (1 %), whatever
`normalize_output` asks for.  Before, these results were returned, most of
them rescaled to P = 1 by the old Maslov default.  What now raises, measured:
uniform quadrature on an under-resolved or small chart (`integration_method=
'quadrature'`, or `'auto'` resolving to it: 22.3x, 2.64x), an output plane too
close to the input for the chart (an identity leg: 3.1x at 0.1 mm), FGA with a
beam off axis on a coarse grid (1.46x at 15 mrad), FGA adaptive sampling when
its uncalibrated power lands above 1.01 (only with `on_uncalibrated_scale`
off: under `'none'` the adaptive swarm is refused earlier by that guard,
whatever its power), and smaller gains above 1 % (an
anamorphic Maslov fixture 1.026).  What to do: refine the sampling (more
`n_v2`, a finer `dx`), use `integration_method='stationary_phase'`, or, to
inspect the wrong result, pass `on_power_gain='warn'` (returned with a warning)
or `'ignore'` (recorded only).  The measured ratio is in the numerics
fingerprint either way (guard `maslov:power_gain` / `fga:power_gain`).

The check is necessary, not sufficient: a result can pass it and still be
several percent wrong (under-resolved quadrature at n_v2 = 80 keeps P 1.0083,
accepted, with a 9.2 % field error), and a failure that LOSES power -- a
missing stop, a vanishing identity leg -- is invisible to it.

### The record says what was applied

Every Maslov and FGA call records, under "resolved" in the numerics
fingerprint, the keys normalize_output_applied, power_ratio_unscaled and
normalize_scale.  An `roi=` call that asked for `'power'` records `'none'` as
applied (and the request under the key normalize_output_roi_fallback).
