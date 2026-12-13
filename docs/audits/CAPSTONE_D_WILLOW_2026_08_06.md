# CAPSTONE -- end-to-end design willow on the current tree
**2026-08-06.  Branch `feat/pmm-per-layer-roadmap`, commit `e9e49d2` as handed
over.  Nothing under `lumenairy/**` was modified by this run; no git command was
run.**

The acceptance criterion this document exists to answer, in the user's own
words: *"finally run design willow with all the fixes in and have it not take
24 hrs"*, with no paraxial / Fresnel approximation left anywhere the physics
allows one to be removed.

---

## 0. VERDICT

> **The full 32-order design-willow fan, on the EXACT final leg with no paraxial
> approximation anywhere the physics allows one to be removed, projects to
> 8.1 hours -- against the 24-hour bar, a 2.9x margin.  The single-beam
> acceptance banner reproduces BYTE-FOR-BYTE: `AT-PLANE dz=0: 3.350 um /
> 90.3 / 99.7 / 99.8`, on-axis, in 346 s.**

Two things qualify that, and both are in this document rather than in a
footnote:

1. **The shipped `n_workers=8` Newton pool does not fit this 128 GB box.**  The
   acceptance run with the runner's own defaults drove system commit to
   205.7 / 227.5 GB and free physical RAM to 0.0 GB and was stopped at 9.7 min.
   Every timing above is with the pool set to 1 (serial), which the library
   documents and tests as numerically identical.  Section 5.
2. **The projection is from a measured 3-order subset, not a completed
   32-order run.**  The full fan is ~8 h, past the 3 h per-stage ceiling this
   capstone was given.  The arithmetic is shown in 6.5.

The physics result is better than the bar asked for.  On the exact leg the
chain now delivers **EE3 90.7 / 90.6 / 90.1 %** at orders (0,0) / (-2,0) /
(-4,-2) against an independent skew-ray + Debye oracle of the same .zmx at
**~90.7 %**.  The recorded pre-capstone figures for the same orders were
**87.6 / -- / 65.3 %**: the field-angle EE3 collapse that the runner's own
banner still describes as an open lower bound **is gone**.

---

## 1. Box and build

```
Windows 11 Pro 10.0.26200        AMD Ryzen 9 5950X, 24 logical CPUs
131.0 GB physical RAM            227.5 GB commit limit
python 3.14.6                    numpy 2.4.4
lumenairy 5.32.1                 (working tree)
numba present (library gate _lens_traced._NUMBA_AVAILABLE = True)
```

Runner scripts added by this capstone (all under
`validation/repro_traced_carrier_willow/`; none of them is physics):

| file | what it does |
|---|---|
| `capstone_d_willow.py` | `preflight` assertions, `stageA` timed chain-A build, `stageD` Sziklas-Siegman residual table |
| `capstone_stageB.py` | runs `focus_scan_willow.py` UNMODIFIED via `runpy`; adds a memory sampler, a loud Newton-pool override, and an opt-in un-silencer for the harness's blanket warning filter |
| `capstone_stageC.py` | runs `fan_multi_willow.py` UNMODIFIED via `runpy`; adds per-line wall stamping, a memory sampler and the same override |

---

## 2. PRE-FLIGHT ASSERTIONS -- ALL PASS

`python capstone_d_willow.py preflight`.  Every item was probed against the running
library, not read off a docstring.

### (a) chain-A cache key -- 21 fields, `numba_available` from the library gate

```
fields (21): ['DOE_ELEM', 'FRAME_PITCH', 'LAM', 'OBJ_GAP', 'ORDERS', 'W0', 'Z1',
 'chain_defaults', 'd_willow_common_sha256', 'dx0', 'final_leg',
 'lumenairy_source_sha256', 'lumenairy_version', 'n', 'n_workers',
 'numba_available', 'ray_subsample', 'runner_sha256', 'schema',
 'traced_defaults', 'zmx_sha256']
[PASS] key has 21 fields                                   len = 21
[PASS] 'numba_available' is a key field
[PASS] numba_available is read from the LIBRARY gate       key=True  gate=True
       (independent find_spec('numba') = True)
digest[:12] = bae68ca5b3f6   schema = 2
lumenairy_source_sha256[:16] = c229cd0583c5feec
```

Round-2 finding V7 (the key re-derived numba with `import numba` instead of
reading `_lens_traced._NUMBA_AVAILABLE`) is closed in this tree: the key reads
the gate.

### (b) no pre-existing chain-A cache matches -- cold build expected

```
present: _chainA_1024_2000nm_rs2.npz  (15.0 MB)     <- schema-v1 naming
present: _chainA_1024_2000nm_rs4.npz  (15.5 MB)     <- schema-v1 naming
present: _chainA_2048_1000nm_rs4.npz  (60.4 MB)     <- schema-v1 naming
wanted : _chainA_v2_n1024_rs4_bae68ca5b3f6.npz
[PASS] no cache file matches this configuration (cold build expected)
[PASS] no schema-v2 cache file exists at all
```

The three legacy files are unreachable by the current key: they carry no
`key_json`, and the v2 filename pattern differs, so neither the name nor the
stored-key check can serve them.  The D6 failure mode (a Fresnel-kernel /
polynomial-fit field served silently as exact) cannot recur through them.

*(These two checks are a ONE-SHOT precondition, not an invariant: Stage A's
whole job is to build that cache, so re-running `preflight` afterwards reports
them as failed.  Verified on a re-run at the end of this capstone -- 16 pass,
those 2 fail, and the only schema-v2 files present are the two this capstone
wrote itself: `..._bae68ca5b3f6.npz` (`final_leg='exact'`) and
`..._bb31739add95.npz` (`final_leg='paraxial'`, from the inertness proof in
2.5).  The script now names them and says so rather than looking like a
regression.)*

### (c) `gap_kernel` resolves to EXACT on the chain path

Probed by spying on `carrier._envelope_tf_step` -- the single site that applies
the RESOLVED kernel -- while a real one-group willow chain ran (1.43 s at N=256):

```
chain signature default: gap_kernel='auto'
resolved kernels observed at the transfer-function site: ['exact']  (2 legs)
[PASS] every chain leg resolved to the EXACT gap kernel
[PASS] _carrier_step_fast('auto') resolves to 'exact'
```

Re-confirmed on the full chain A in Stage A: 3 legs, all `'exact'`.

### (d) `final_leg` resolves to `'exact'`; no live paraxial remnant

```
chain signature defaults: final_leg='auto', na_exact_threshold=0.15
resolver: do_exact = final_leg=='exact' or (final_leg=='auto' and na_exit > na_exact_threshold)
design willow na_exit = 0.405 > 0.15  ->  'auto' routes EXACT
[PASS] 'auto' routes EXACT at willow's na_exit=0.405
[PASS] chain_a() default is final_leg='exact'
```

Static scan of all three harness files (comments excluded):

```
_d_willow_common.py:285  def chain_a(..., final_leg='exact'):
_d_willow_common.py:323      final_distance=gap_to_doe, final_leg=final_leg)
focus_scan_willow.py:121    final_distance=TRAILING, focus_readout=_fr, final_leg='auto',
fan_multi_willow.py:218     final_distance=gap_to_doe, final_leg='paraxial')
fan_multi_willow.py:305 LEG = os.environ.get('LEG', 'paraxial')
fan_multi_willow.py:316     final_leg=LEG, ...
```

Two paraxial spellings survive in `fan_multi_willow.py`, and they are NOT the same
kind of thing:

* **line 218 is INERT.**  That is chain A, and it passes no `focus_readout`.
  The chain reads `final_leg` only inside
  `if is_final and focus_readout is not None` (`carrier.py:7516` and `:7785`),
  so on this call the argument cannot reach any branch.  It is dead spelling,
  not a paraxial leg -- but it is dead spelling that reads exactly like the D6
  bug, and `_d_willow_common.chain_a` (the shared setup) already says `'exact'`
  for the identical construction.  Worth deleting for that reason alone.
* **line 305 IS LIVE.**  `LEG` defaults to `'paraxial'` and is passed as the
  fan's `final_leg` for chain B, i.e. for the readout at the metasurface plane
  where `na_exit` is 0.405.  The capstone therefore runs Stage C with
  `LEG=auto`; the runner's own banner (lines 445-450) documents that the
  paraxial default is "~200 rad of wavefront wrong at this exit NA".

`focus_scan_willow.py`, the acceptance runner, is clean (`'auto'`).

### (e) `newton_fit` -> polynomial WITH `fit_radius_beam_factor` active

Probed by reading the live locals at the fit site, on the real chain:

```
apply_real_lens_traced signature defaults: newton_fit='auto',
                                           fit_radius_beam_factor=None
chain passed: fit_radius_beam_factor=[2.0], newton_fit=[<absent -> 'auto'>]
_FIT_RADIUS_BEAM_FACTOR_DEFAULT = 2.0

fit-site locals (all three evaluator builds identical):
  newton_fit               = 'polynomial'
  _newton_fit_requested    = 'auto'
  fit_radius_beam_factor   = 2.0
  _beam_fit_radius         = 0.009988126904482256 m
  _fit_r_max               = 0.009244392655807355 m
  _fit_r_geom              = 0.009244392655807355 m
  _fit_domain_basis_ok     = True
  _fit_poly_order          = 6
  _fit_why                 = 'r <= 9.2444 mm'
  _beam_decentred          = False

[PASS] polynomial (Chebyshev) evaluator was built   3 evaluator(s)
[PASS] SciPy RectBivariateSpline was NOT used       0 spline build(s)
[PASS] newton_fit resolved to 'polynomial'
[PASS] fit_radius_beam_factor reached the element as 2.0
[PASS] the beam-relative ray-fit disc is ACTIVE at the fit site
```

`_fit_domain_basis_ok = True` is the load-bearing one: it is
`newton_fit != 'spline'`, the gate the reverted `6dfc79d` spline default would
have turned off, taking `fit_radius_beam_factor` with it.

### (f) the replica guard is live on the readout path

```
Bluestein period of this readout: (1.024e-3, 1.024e-3) m
in-period window  (64 x 0.05 um = 3.2 um)      accepted: True
off-period window (2048 x 1.00 um = 2048.0 um = 2.000x the period)
  REFUSED: carrier_referenced_focus_readout: the requested readout REACHES
  OUTSIDE one Bluestein period ...
[PASS] an off-period readout is REFUSED by default (on_replica=error)
[PASS] the refusal comes from the replica guard (on_replica='ignore' passes)
[PASS] chain_multi default on_replica='error'
```

*Probe-bug note, recorded because the campaign's own rule is that a silent pass
is not a pass.*  The first cut of this probe used an 819.2 um window against a
1024 um period -- i.e. an IN-period window -- and the guard correctly accepted
it.  That read as a guard failure and was my probe's fault, not the library's.
The probe now sizes the bad window FROM the measured period.

### 2.5 `final_leg` inertness on chain A, proved by byte identity

Pre-flight (d) argues from the code that `fan_multi_willow.py:218` cannot matter.
`capstone_d_willow.py leginert` runs both spellings and compares the fields:

```
final_leg='exact'      2.25 s  cache _chainA_v2_n1024_rs4_bae68ca5b3f6.npz
final_leg='paraxial'   9.33 s  cache _chainA_v2_n1024_rs4_bb31739add95.npz
fields byte-identical: True   max|diff| = 0.000e+00
=> fan_multi_willow.py:218's final_leg='paraxial' is INERT (dead spelling)
```

Note the two builds still write DIFFERENT cache files: `final_leg` is part of
the key even where it is provably inert.  That is the right trade -- the key is
deliberately conservative, and the cost is one extra cold build (9.3 s), which
is what the D6 defect cost when it was NOT keyed.

---

## 3. STAGE A -- chain-A build, timed

`python capstone_d_willow.py stageA` (N=1024, rs=4, nw=8, `final_leg='exact'`).

```
cache file: _chainA_v2_n1024_rs4_bae68ca5b3f6.npz   exists before: False
COLD build : 9.27 s        peak RSS 0.585 GB
gap kernels resolved on the real chain-A legs: ['exact']  (3 steps)
R_doe = 703642.736070 mm   dx = 51.233355 um   P_in = 6.830658220e-08
env: (1024,1024) complex128, all finite, power 99.9207 % of input
cache written: True (16.2 MB)
WARM load  : 0.10 s        round-trip BYTE-IDENTICAL: True   (95.2x)
```

The documented expectation was 1-2 min; measured 9.27 s on this box.  The warm
reload is `np.array_equal`-identical in the envelope and exact in `R`, `dx` and
`P_in`, so the rebuilt schema-2 cache round-trips.

---

## 4. STAGE B -- the acceptance banner

### 4.1 First attempt -- shipped configuration, STOPPED at 9.7 min (OOM trajectory)

`python focus_scan_willow.py` with its own defaults (`N=2048, rs=4, n_workers=8,
NFC=8192, WF=4.0, NOUT=2048`).  Memory trace, sampled from the OS:

| t (min) | per-worker | python RSS total | system free | system commit |
|---|---|---|---|---|
| 5.6 | 2.6-2.7 GB WS | 20.9 GB | -- | -- |
| 7.1 | 6.8-11.6 GB WS | 70 GB | -- | -- |
| 7.9 | -- | 103.2 GB | 4.6 GB | -- |
| 9.0 | **19.0-22.1 GB commit** | 6.8 GB (trimmed) | 1.5 GB | 183.7 / 227.5 GB |
| 9.7 | -- | -- | **0.0 GB** | **203.8 / 227.5 GB** |
| kill | 22.08-22.11 GB commit x 8 | -- | 7.3 GB | 205.7 / 227.5 GB |

Working sets were being trimmed to zero by the OS from ~8 min (the parent
process itself read 0 MB WS while alive), i.e. the run was paging.  It was
stopped at 9.7 min; freeing the tree returned commit to 79.0 GB and free RAM to
64.0 GB, confirming the 8 python processes owned all of it.

**This is the capstone's most consequential finding; see section 5.**

### 4.2 Second attempt -- identical physics, serial Newton -- COMPLETE

`capstone_stageB.py` runs `focus_scan_willow.py` unmodified through `runpy` and
overrides exactly one argument, the chain's `n_workers`, 8 -> 1.

```
config: N=2048 rs=4 nfc=8192 wf=4.0 nout=2048 chain_kwargs={}  (pure library defaults)
chain done 308s
AT-PLANE: FWHM=3.350um EE3=90.3% EE6=99.7% EE12=99.8% off=(+0.00,+0.00)um
BEST-FOCUS[peak] dz=+0um: FWHM=3.350um EE3=90.3% EE6=99.7% EE12=99.8% pk=5.529e+03
BEST-FOCUS      dz=+5um: FWHM=3.450um EE3=89.6% EE6=99.7% EE12=99.8%
CAPSTONE STAGE B WALL 346.1 s (5.77 min)  peak RSS 20.86 GB at t=289 s
```

### 4.3 Banner: before vs after

| | FWHM (um) | EE3 % | EE6 % | EE12 % | offset |
|---|---|---|---|---|---|
| recorded acceptance (pre-capstone) | 3.350 | 90.3 | 99.7 | 99.8 | on-axis |
| **measured, this tree, 2026-08-06** | **3.350** | **90.3** | **99.7** | **99.8** | **(+0.00, +0.00) um** |

**Identical to every printed digit.**  That is the expected result and it is
the one that needed proving: the standoff resolver DID change in this campaign
(`_default_focus_standoff` now measures the beam about its own centroid rather
than about the grid origin), but `_envelope_amp_centroid` SNAPS a sub-pixel
centroid to exactly `(0.0, 0.0)`, which keeps every effectively-centred call on
the exact `centre == (0.0, 0.0)` short-circuit.  Design willow's acceptance beam is
on-axis, so it takes the snapped branch and the leg length is bit-for-bit the
old one.  Separately, the on-axis willow readout at `na_exit` 0.405 routes to
`carrier_referenced_exact_focus_readout`, which does not use that resolver at
all.  Two independent reasons for the number not to move; it did not move.

Liveness, checked before believing any of it:

* peak intensity is a smooth single-peaked function of `dz` over the full
  +/-80 um scan, maximised at `dz = 0` (`pk` 2.400e+02 at -80 um, 5.529e+03 at
  0, 3.226e+02 at +80 um) -- the window is not empty and the metric is not
  reading a constant;
* the physical best-focus criterion (`pk`) and the historical EE6 criterion
  now agree to within one 5 um scan step (0 vs +5 um);
* centroid offset `(+0.00, +0.00) um`: the spot is at the window centre, not
  pinned to an edge;
* `EE12 = 99.8 %` of the INPUT power -- the readout window holds essentially
  all of the beam, so the EE denominators are not hiding a clipped halo.

### 4.4 The acceptance runner silences its own guard surface

`focus_scan_willow.py:34` is a blanket `warnings.filterwarnings('ignore')`.  The
run in 4.2 printed **zero** warnings -- which is a filter, not evidence.  Every
`'warn'`-disposed guard on the chain (`on_ram_cap`, `on_rs_fine_clamp`,
`on_na_proximity`, `on_decentred_fit`, `on_gap_paraxial`, `on_gap_frame`) and
every element-level warning is invisible in a default run.

Re-run with that single blanket call neutralised (`CAPSTONE_WARN=1`; the
targeted `filterwarnings('ignore', message=...)` calls elsewhere are left
alone), the same acceptance emits:

1. `apply_real_lens_traced: the exit beam converges at NA_exit=0.0752, so the
   exit wavefront needs dx <= lambda/(2*NA_exit) = 8.71 um but the grid has
   dx = 23.94 um.  The beyond-Nyquist annulus of the exit phase ALIASES ...`
   -- a 2.75x exit-wavefront under-sampling on a coarse chain leg.
2. `apply_real_lens_traced Newton inversion: 104731/262144 pixels (40.0%) did
   not converge to tol=2.394e-07 m within 12 iterations.  Affected pixels keep
   their last Newton value, which may carry residual error.` -- and a second
   group at `76487/262144 (29.2%)`.

Neither invalidates the banner (`n_fine_cap` was nowhere near the RAM ceiling:
minimum system-available during the run was 92.58 GB, so
`_memory_bounded_n_fine`'s allowance was >= 46 GB against the 4.29 GB the
8192-point fine grid needs -- a factor of ~10 of headroom, i.e. the fine grid
was NOT degraded).  But "40 % of the Newton pixels kept their last iterate" is
a caveat that belongs next to `3.350 um / 90.3`, and today it is only visible
if you delete a line from the harness.

---

## 5. FINDING -- the Newton process pool has no memory clamp

**What.**  `apply_real_lens_traced(..., n_workers=K)` dispatches the Newton
inversion through `_invert_newton_parallel`
(`lumenairy/elements/_lens_traced.py:8458`), which splits the wave grid into
`K` chunks with `np.array_split` and submits all of them to a persistent
`ProcessPoolExecutor`.  There is **no memory accounting anywhere on that
path.**

**Why that bites design willow specifically.**  The exact high-NA final leg
re-traces the last group on a fine grid sized by `_fine_trace_group_exit`.  That
grid IS memory-clamped -- `_memory_bounded_n_fine` (`carrier.py:3729`) caps it
against `_FINE_GRID_RAM_FRAC (0.5) x available RAM` using a cost model of
`_FINE_GRID_WORK_ARRAYS (4) x 16 B x n^2`.  **That model is single-process.**
The grid it approves is then handed to `apply_real_lens_traced` with the
chain's `n_workers`, and the Newton over it is forked `n_workers` ways.

At `n_fine_cap = 8192` the clamp sees 4.29 GB against tens of GB of headroom
and approves.  Measured, the 8 workers then committed **22.1 GB each**.

**Contrast, in the same library.**  `_multi_resolve_workers`
(`carrier.py:8568`) does exactly the right thing for the OTHER pool -- it
clamps `congruence_workers` against free RAM, and its comment records the
identical failure being fixed there: *"3 workers each correctly decided they
could afford a 16384^2 fine grid (17.2 GB) and then collectively asked for
123 GB of a 127 GB box -- MEASURED on design willow's fan"*.  The Newton pool
never received that treatment.  There is also a precedent for the fix inside
`apply_real_lens_traced` itself: `parallel_amp_min_free_gb = 48.0` guards the
*thread* pool that doubles the amplitude working set.

**Measured scale of the overhead.**  Serial, the same chain peaked at
**20.86 GB** for the whole process tree.  With 8 workers the pool alone
committed ~177 GB.  The per-worker figure is ~20x what its 1/8 chunk of the
6.7e7-point Newton grid accounts for, so this is per-PROCESS overhead, not the
chunk data -- which is also why serial is not merely 1/8 the total but ~1/8.5
of it.

**Cost of the workaround.**  None to the answer, and less than expected to the
clock: the handoff's own measurements put the pool at 1.10-1.53x, and the
serial acceptance run completed in 346 s wall.  `_newton_invert_chunk` is
documented and tested to preserve the serial path's numerical behaviour
exactly, so `n_workers` is a speed knob only.

**Suggested remedy (not implemented here -- `lumenairy/**` is out of scope for
this capstone):** give `_invert_newton_parallel` the `_multi_resolve_workers`
treatment -- clamp `n_cpu` by measured free RAM against a per-worker estimate,
and announce the clamp.  Failing that, at minimum make
`_memory_bounded_n_fine`'s cost model multiply by the `n_workers` the caller is
about to use.

---

## 6. STAGE C -- the 32-order fan, on the EXACT final leg

### 6.1 What was run, and why not the runner's own default

`fan_multi_willow.py`'s `LEG` defaults to `'paraxial'`, which is the one live
paraxial choice left on the willow path (pre-flight (d)).  The capstone runs
`LEG=auto`, which at `na_exit` 0.405 resolves EXACT.  Everything else is the
runner's own default: `RN=1024`, `RS=4`, `DXO=0.2 um`, `TILE=1024`,
`NFC=16384`, `WF=4.0`, `on_replica='error'`, `on_tilt_exact_grid='error'`.
`n_workers` is 1 for the reason in section 5.

The full 32-order fan was NOT run to completion: at the measured per-order cost
it is ~7.4 h, well past the 3 h per-stage ceiling this capstone was given.  A
representative subset was run instead and the full fan projected from it, with
the arithmetic shown.

Order table (read from the design's own Dammann cell, 32 orders):
`mx in [-4..3]`, `my in [-2..1]`.  The subset is the on-axis order `(0,0)`, a
mid order `(-2,0)`, and the historical worst case `(-4,-2)`.

### 6.2 Run C-1 -- order (0,0), exact leg

```
config: N=1024 dx0=2.0000 um rs=4 nw=1
chain A done 9s: R_doe = 703642.7361 mm, dx = 51.2334 um, power 99.92% of input
common grid: dx_out=0.200 um N_out=8192 (1.638 mm), tile 1024 (204.8 um)
  [1/1] (+0,+0)
chain B done 828s  (final_leg='auto', n_fine_cap=16384, window_factor=4.0)

PER-FRAME POWER OF THE RECOMBINED FIELD -- ACCEPTANCE
  cells cover      : sum(cells)/total field power = 1.000000000
  max |share/design - 1| = 0.00000   rms 0.00000
  cell power vs the library's power_out: max |ratio - 1| = 4.441e-16
  library chief_ray vs exact skew trace: mean 0.000 um  max 0.000 um
  VERDICT: PASS   (all five checks ok)
CHAIN THROUGHPUT (power_exit/power_in): 0.99383
READOUT CAPTURE  (power_out/power_exit): 0.99998   max clip 0
  readout Bluestein period 4738.3 um -> largest safe tile 23690 px;
  tile used 1024 px (204.8 um)
PER-FRAME SPOT: FWHM 3.400 um, EE3 90.7 %, EE6 99.9 %, EE12 100.0 %
  centroid vs predicted chief ray: 0.000 um

CAPSTONE STAGE C WALL 838.1 s (13.97 min)  peak RSS 75.67 GB at t=758 s
```

Liveness, again before believing it: `capture` 0.99998 with `max clip 0` (the
readout window is not clipping), the tile is 204.8 um inside a 4738.3 um
Bluestein period (23x of margin, so the replica guard is not merely silent --
it is nowhere near firing), the library's chief-ray prediction agrees with the
independent exact skew ray trace to 0.000 um, and the cell integral agrees with
the library's own `power_out` to 4.4e-16.

**The on-axis order now lands ON the independent oracle.**  The runner's own
banner records an independent skew-ray + Debye oracle of the same .zmx at
EE3 ~90.7 %, EE6 ~99.9 %, and this run measures **EE3 90.7 %, EE6 99.9 %**.
The recorded pre-capstone figure for the same order was EE3 87.6 % (at
NFC 12288 / dx_out 0.4 um).

### 6.3 Run C-2 -- orders (-4,-2) and (-2,0), exact leg

Both on the FULL-FAN common grid (`N_out = 32768`, 6.554 mm -- the same grid a
32-order run uses, because the span is set by `max|m| = 4`), so the per-order
times below are directly usable for the projection.

```
KEEP: 2 of 32 orders -> [(-4, -2), (-2, 0)]
common grid: dx_out=0.200 um N_out=32768 (6.554 mm), tile 1024 (204.8 um)
exact skew-trace frame centres: x -1.9204..-0.9600 mm, y -0.9602..+0.0000 mm;
  implied x-pitch 960.000 +/- 0.000 um (design 480, these two orders are 2 apart)
  [1/2] (-4,-2)   at   9.77 s
  [2/2] (-2,+0)   at  921.91 s
chain B done 1822s  (final_leg='auto', n_fine_cap=16384, window_factor=4.0)

PER-FRAME POWER OF THE RECOMBINED FIELD -- ACCEPTANCE
  cells cover      : sum(cells)/total field power = 1.000000000
  of the incident  : 2.7472 +/- 0.0043 %   uniformity 0.9969
  design           : 2.7674 +/- 0.0050 %   uniformity 0.9964
  max |share/design - 1| = 0.00026   rms 0.00026
  cell power vs the library's power_out: max |ratio - 1| = 4.441e-16
  library chief_ray vs exact skew trace: mean 0.000 um  max 0.000 um
  VERDICT: PASS   (all five checks ok)
CHAIN THROUGHPUT: 0.99355  per-order 0.99331..0.99378 (spread 4.70e-04)
READOUT CAPTURE : 0.99995  per-order 0.99993..0.99998   max clip 0
  readout Bluestein period 4734.6..4738.3 um -> largest safe tile 23672 px;
  tile used 1024 px (204.8 um)
  centroid vs predicted chief ray: 0.150 +/- 0.135 um (max 0.286 um)

frame table: (m,n)  design%  FIELD%  ratio   throughput  capture  FWHM   EE3   EE6   EE12
    (-4,-2)  50.091  50.077  0.9997   0.99331  0.99993   3.800  90.1  99.9  100.0
    (-2,+0)  49.909  49.923  1.0003   0.99378  0.99998   3.400  90.6  99.9  100.0

CAPSTONE STAGE C WALL 1838.6 s (30.64 min)  peak RSS 92.14 GB at t=1736 s
```

The acceptance passes with **77x of margin** on its tightest bar
(`max |share/design - 1| = 0.00026` against `< 0.02`).

### 6.4 The field-angle EE3 collapse is gone

`fan_multi_willow.py`'s own banner (lines 491-515) still records the state of play
before this campaign, and states plainly that its per-order spot numbers are a
LOWER BOUND on design willow, not the design's performance, because an independent
skew-ray + Debye oracle of the same .zmx says willow is equally
diffraction-limited at every order (EE3 ~90.7 %, EE6 ~99.9 %, rms wavefront
0.078-0.082 waves).

| order | chief ray (mm) | recorded pre-capstone EE3 | **measured now** | oracle |
|---|---|---|---|---|
| (0,0) | 0.000 | 87.6 % | **90.7 %** | ~90.7 % |
| (-2,0) | -0.960 | (not recorded) | **90.6 %** | ~90.7 % |
| (-4,0) | -1.920 | 68.1 % | (not run) | ~90.7 % |
| (-4,-2) | (-1.920, -0.960) | 65.3 % | **90.1 %** | ~90.7 % |

EE6 is 99.9 % and EE12 100.0 % at every order measured.  The monotone decay in
chief-ray offset that the banner attributes, by elimination, to "the chain's
TILTED-CONGRUENCE TRANSPORT across the coarse legs" is no longer present at
these three orders: the spread across a 2.15 mm chief-ray excursion is
**0.6 EE3 points**.  The banner text is now stale and should be retired --
but note that (-4,0), the other row in the recorded table, was NOT re-run here,
so "gone" is established at three orders, not at all 32.

### 6.5 Projection to the full 32-order fan

Per-order cost, measured on the full-fan grid:

```
  (-4,-2)   921.91 - 9.77   =  912.1 s      extreme order, historical worst case
  (-2,+0)  1831.53 - 921.91 =  909.6 s      mid order
  ------------------------------------------------------------------
  mean 910.9 s, spread 2.5 s = 0.3 %
```

The spread across a 2.15 mm chief-ray excursion is 0.3 %, which is the
measurement this projection rests on: since niche D9 made the exact leg's
retrace window CHIEF-RAY-CENTRED, an off-axis order costs what an on-axis one
costs, so a mean over the subset is a sound estimator for the remaining 30
orders rather than an optimistic one.  (Order (0,0) measured 828 s in run C-1,
but on a 4x smaller common grid -- that number is NOT used here.)

```
  full 32-order fan
    = setup + chain A                                          9.8 s
    + 32 orders x 910.9 s                                  29 149  s
    + recombination / acceptance / per-frame metrics        <  60  s
                                                           ----------
    = 29 219 s  =  8.12 h          (conservative, at the slowest measured
                                    order 912.1 s: 29 257 s = 8.13 h)

  against the 24 h bar:  2.95x margin
  peak RSS: 92.14 GB (measured; identical for 32 orders -- the congruences
            are serial and the common grid is already the full-fan one)
```

**NOT claimed:** any speed-up from the Newton pool.  The 8-worker run never
completed (section 5), so there is no measured pool figure for this workload
and none is quoted.  The library's own cold/warm tables put the pool at
1.10-1.53x on chain-sized problems; if that carries to the fine retrace the
full fan lands nearer 5-7 h, but that is an inference, not a measurement.

---

## 7. STAGE D -- Sziklas-Siegman residual on the real willow chain

The SS co-moving frame (`m = R_out/R_in`, `z_eff = z R/R_out`, the `1/m`
amplitude, the piston) is the one structural paraxial element left on the willow
path.  Everything else is exact: ray trace, in-glass ASM, exact-sphere carrier
reference, exact gap kernel, exact final leg.

`FIX_D4_D6_D7_2026_08_06.md` section D11 measured, against an independent
plain-numpy exact ASM of the FULL field, how far the exact kernel sits from
truth INSIDE a scaled step.  Stage D reads every SS step the real willow chain
performs -- by spying on `carrier._carrier_step_fast`, the single site that
applies the rescale -- and maps each onto that table.  No new oracle was run.

```
  #  chain  R_in(mm)      z(mm)   R_out(mm)        m    |m-1|     resid  basis
  0  A         2.0007    45.9063     47.9070 23.94470 22.94470    --     NOT CALIBRATED (76x the D11 span)
  1  A       143.3724    10.0000    153.3724  1.06975  0.06975  1.17e-03  scaled below the span
  2  A     703591.1967    51.5393 703642.7361  1.00007  0.00007  1.22e-06  scaled below the span
  3  B     703642.7361     7.0000 703649.7361  1.00001  0.00001  1.66e-07  scaled below the span
  4  B     703664.7904     5.0000 703669.7904  1.00001  0.00001  1.19e-07  scaled below the span
  5  B     703671.9187     5.0000 703676.9187  1.00001  0.00001  1.19e-07  scaled below the span
  6  B      -263.1942    32.4787   -230.7155  0.87660  0.12340  2.06e-03  scaled below the span
  7  B       -60.1480     8.6779    -51.4701  0.85572  0.14428  2.41e-03  scaled below the span
  8  B       -24.4625     3.3233    -21.1392  0.86415  0.13585  2.27e-03  scaled below the span
  9  B        -7.7124     7.7058     -0.0066  0.00086  0.99914    --     NOT TAKEN in production (see below)
     TOTAL                                                      7.91e-03  linear sum over the 8 calibrated steps
                                                                4.07e-03  rss of the same
                                                                4.83e-02  CONSERVATIVE ENVELOPE (8 x the largest D11 row)
```

**Per-leg reading.**

* **Steps 3-5 are free.**  Three post-DOE legs run at `m` = 1.00001, i.e.
  effectively collimated.  That is the one regime where the exact kernel is
  genuinely exact (D11: 1e-12 against the ASM oracle) and composes across
  splits perfectly.  Their residuals are 1.2e-7, four decades below anything
  else.  Note this is also exactly where defect D11a used to make the leg
  silently paraxial; it is fixed, and pre-flight (c) confirms `'exact'` on
  every leg of the real chain.
* **Steps 6-8 dominate, and they sit ON a measured D11 row.**  Their `|m-1|` is
  0.123 / 0.144 / 0.136, just inside the D11 `m = 0.850` row (`|m-1|` = 0.150),
  whose DIRECTLY MEASURED 1-leg residual is **1.185e-3 .. 4.783e-3** depending
  on envelope NA.  So for the three legs that actually matter this is not an
  interpolation at all -- the calibration point is the geometry.
* **Step 9 does not happen.**  With `final_leg='exact'` -- what willow's
  `na_exit` 0.405 selects -- that leg is replaced by the fine retrace + exact
  sphere + band-limited ASM Bluestein zoom, which never enters the co-moving
  frame.  Its nominal `m` would have been 0.00086 (landing essentially on the
  focus), which is precisely why the exact leg exists.
* **Step 0 is NOT covered by any total.**  `m` = 23.94 -- the source beam
  expanding from its 2.0007 mm reference over 45.9 mm to the first group -- is
  76x outside the D11 span.  A linear extrapolation of a six-point,
  non-monotone table that far past its calibration is not a bound, and this
  capstone refuses to print one.  **Closing it needs the same measurement D11
  made, at that `m`.**  That is the one open item this stage leaves.

**Chain total, calibrated steps only: 4.1e-3 (rss) to 7.9e-3 (coherent),
conservative envelope 4.8e-2 relative L2 on the envelope.**

And the direction of the trade is settled by the same rows: on every one of
them the PARAXIAL kernel is **2.0x-6.8x further** from the oracle than the
exact one (the `exact/fres` column runs 0.148-0.503).  The SS-frame residual is
real, it is the dominant remaining model error on the willow path, and it is
strictly smaller than the correction the exact kernel buys.

---

## 8. STAGE TABLE

| stage | what | wall | peak RSS |
|---|---|---|---|
| pre-flight | 6 assertion groups, probed against the running library | 4.3-15 s | 0.6 GB |
| A | chain-A cold build (N=1024, rs=4, `final_leg='exact'`) | **9.27 s** | 0.585 GB |
| A (warm) | cache round-trip, byte-identical | **0.10 s** | -- |
| A' | `final_leg` inertness proof (2 cold builds + compare) | 11.6 s | -- |
| B (1st) | acceptance, SHIPPED `n_workers=8` | **STOPPED at 9.7 min** | 103 GB RSS / **205.7 GB commit**, 0.0 GB free |
| B | acceptance, serial Newton -- banner reproduced | **346.1 s** | 20.86 GB |
| B' | same, warnings un-silenced -- metrics identical | 342.7 s | 21.47 GB |
| C-1 | fan, order (0,0), exact leg, `N_out` 8192 | 838.1 s (chain B 828 s) | 75.67 GB |
| C-2 | fan, orders (-4,-2) + (-2,0), exact leg, `N_out` 32768 | **1838.6 s** (chain B 1822 s) | 92.14 GB |
| D | SS residual table (spy on the real chain) | 14.5 s | small |
| | **total measured, all stages** | **~57 min** | **92.14 GB** |
| | **projected, full 32-order fan** | **8.12 h** | 92.14 GB |

Run-to-run reproducibility of the acceptance: 346.1 s vs 342.7 s wall (1.0 %),
with `chain done` 308 s vs 306 s and every printed metric identical.

---

## 9. OPEN ITEMS THIS CAPSTONE LEAVES

1. **The Newton pool memory clamp** (section 5).  The one blocker to running
   design willow unattended at the shipped defaults on a 128 GB box.
2. **`focus_scan_willow.py:34`'s blanket `filterwarnings('ignore')`** (section
   4.4).  It hides a 2.75x exit-wavefront under-sampling on the coarse legs,
   29-40 % Newton non-convergence on six groups, a fine-retrace pitch
   (1.53 um) coarser than the exit sphere's Nyquist (1.42 um at the measured
   `NA_exit` 0.4623), and a prescription aperture 3.938 mm beyond the fine
   grid.  None of them invalidates the banner; all of them belong next to it.
3. **`fan_multi_willow.py`'s two paraxial spellings** (pre-flight (d)).  Line 218
   is proven inert and should be deleted; line 305's `LEG` default of
   `'paraxial'` is live and is the last paraxial choice on the willow path.
4. **The uncalibrated SS step** (section 7).  `m` = 23.94 on the source leg,
   outside D11's span.
5. **Order (-4,0)** was not re-run, so the claim in 6.4 rests on three orders.
6. **A completed 32-order fan** has still never been run end to end.  It is
   ~8 h; nothing in this capstone suggests it would fail, and every acceptance
   check it would apply passed on the subset.
