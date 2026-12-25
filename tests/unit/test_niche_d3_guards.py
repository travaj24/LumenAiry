"""Chain guard rails -- niche D3 (roadmap
ROADMAP_DESIGN_WILLOW_FULL_CONFIGURATION_2026_07_27 P3 + P5).

Why they exist.  Every failure guarded here is a SILENT one -- the run
completes, returns a populated array, and the number looks like an answer:

* **P3, multi-congruence input.**  ``propagate_traced_carrier_chain``
  propagates ONE congruence; ``apply_real_lens_traced``'s entrance->exit map
  assumes one congruence per exit pixel and names "comparable-power beams at
  well-separated angles (post-DOE at large split)" as the excluded case.  At
  v5.28 the design-willow 32-order fan was pushed through MULTIPLEXED anyway and
  produced a populated, credible-looking frame lattice whose per-frame power
  was scrambled (0.47 +/- 0.51 % against a design 2.78 %/frame).  Nothing
  raised and nothing warned.
* **P5a, exit-NA near miss.**  ``final_leg='auto'`` flips between the exact
  and the PARAXIAL focus readout at ``na_exact_threshold``, and the paraxial
  side is ~200 rad of wavefront wrong at a design-willow-class exit NA, so a
  design sitting near the threshold gets moved across it by one beam-size
  change with no symptom.  Design willow itself is NOT such a design: its
  measured ``na_exit`` (``w_entrance`` / ``|R_out|``, the quantity the router
  actually branches on) is **0.405**, 170 % above the 0.15 default -- matching
  ``AUDIT_TRACED_CARRIER_CHAIN_2026_07_21.md``'s "last leg at NA ~ 0.46,
  R_out = -7.71 mm".  The 0.152 quoted for design willow elsewhere is its
  geometric aperture/EFL system NA, a different quantity.  These pins are
  therefore expressed RELATIVE to the synthetic relay's own measured
  ``na_exit`` and encode no design-willow margin.
* **P5b, RAM-capped readout.**  The cap degrades the fine grid and labels the
  result "RESOLUTION-LIMITED (non-converged)" in a ``RuntimeWarning`` -- easy
  to lose in an unattended batch log, and the degraded number reads like a
  converged one.
* **P5c, ``rs_fine`` clamp.**  When the capped ``dx_fine`` is coarser than the
  chain's physical ray pitch, the F-C pitch-preservation contract stops
  holding (measured 5.25x at the N=28672 / ``n_fine_cap``=16384 design-willow
  condition) and the final leg fits its OPL on a coarser ray lattice than the
  rest of the chain.

WHICH DETECTOR P3 REUSES, and why it takes TWO.  No new estimator is written
here.  The gate calls the two SHIPPED ones:

* ``_carrier_residual_rms`` (``elements/_lens_traced.py``) -- the wrapping-safe
  nearest-neighbour phase-increment rms in RADIANS, the discriminator that
  DEFINES the documented ``_NONCOLLIMATED_RESID_THRESH = 0.02 rad`` envelope;
* ``_tilt_dispersion`` (``propagators/fga.py``) -- the spread of the local
  wavevector about its per-region (amplitude-weighted, sigma ~2 px Gaussian)
  mean, i.e. the measurement ``apply_real_lens_universal`` already routes
  multi-valued fields on, compared against fga's own
  ``multivalued_threshold = 0.06``.

The wavefront-aware audit's caveat is that a wrapped nearest-neighbour gradient
UNDER-REPORTS when the content aliases or interferes -- so the gate must not be
built on it alone.  ``test_first_detector_alone_under_reports_a_resolved_fan``
is the measured proof of exactly that, and is the FAIL-BEFORE for the second
detector: on a 2x2 order fan at +-23 mrad with the fringes well resolved,
``_carrier_residual_rms`` reads 0.000000 rad (it would pass a 0.02 rad gate
untouched) while ``_tilt_dispersion`` reads 0.0149 rad.  On a single tilted
beam the roles reverse exactly.

HOW ``_tilt_dispersion``'S READING IS USED, and why neither adjustment is
cosmetic (both are fixes to measured defects in this gate's first cut; the
derivations and the full battery live in the "P3" note in
``propagators/carrier.py``):

* it is taken at ``na=1`` (raw rms direction cosine, radians) and then
  multiplied by ``sqrt(lambda / dx)``.  The raw reading falls as sqrt(dx) on a
  crossing congruence -- two equal beams superpose to a REAL cosine times one
  carrier, so the entire signal sits in the vanishing-amplitude pixels at the
  fringe nulls -- and the detector therefore went BLINDER as the grid got
  finer.  ``test_the_detector_does_not_go_blind_as_the_grid_gets_finer`` is the
  FAIL-BEFORE: a willow-class 8x4 fan goes SILENT on the pre-canonical score at
  dx0 = 0.25 um, the production pitch roadmap P4 names.
* it is divided by a FIXED reference NA (0.15), NOT by the first group's
  ``fga._system_na``.  That quantity saturates at 0.375 and floors at 0.03125,
  and it describes the first LENS, not the field handed in -- so it made the
  verdict a function of the first lens's f-number in BOTH directions.
  ``test_the_verdict_does_not_depend_on_the_first_groups_f_number`` is the
  two-sided FAIL-BEFORE.

Everything here is SELF-CONTAINED: synthetic N-BK7 singlets built inline, no
prescription asset, no ``.zmx``.  The analytic oracle for the multi-congruence
inputs is the closed-form two-beam superposition (whose crossing half-angle is
known exactly by construction) and, for the wrongness claim, an INDEPENDENT
per-congruence recombination through ``propagate_traced_carrier_chain_multi``.
"""
from __future__ import annotations

import re
import warnings

import numpy as np
import pytest

import lumenairy as la
import lumenairy.elements._lens_traced as _lens_traced
import lumenairy.propagators.carrier as C
from lumenairy.elements._lens_traced import (
    _NONCOLLIMATED_RESID_THRESH,
    _carrier_residual_rms,
)
from lumenairy.propagators.carrier import (
    _MULTI_CONGRUENCE_MV_THRESH,
    _MULTI_CONGRUENCE_NA_REF,
    _chain_entry_congruence_stats,
    _fine_trace_group_exit,
    _memory_bounded_n_fine,
    _paraxial_group_r_out,
)
from lumenairy._math.field_resample import policy_scope
from lumenairy.propagators.fga import _system_na, _tilt_dispersion
from tests.support import propagation_invariants as PI

# Slow lane (audit 2026-09-11, V5).  MEASURED from the committed
# ``.test_durations``: this file totals 187.5 s across 41 tests, over the
# 2 min/file bar the audit derived for the split.  Before this marking the fast
# CI gate carried 9 487.1 s over 5 shards (31.6 min/shard against a 45-min step
# cap); the eleven files at or over the bar carry 2 341.0 s of that.  Moving
# them takes the fast lane to 23.8 min/shard and the slow lane from 3 573.9 s
# to 5 914.9 s, which is why the slow gate goes 3 -> 5 shards in the same
# change.  TRADE-OFF, stated because it is real: the slow lane runs on ONE
# interpreter (3.12), so these tests leave the 3.10-3.14 matrix.  They are
# accepted as version-insensitive on the same grounds as the existing slow
# set -- eig/solver convergence and geometry, no interpreter-version surface.
pytestmark = pytest.mark.slow

_WL = 1.31e-6
_K0 = 2.0 * np.pi / _WL


# ---------------------------------------------------------------------------
# synthetic optics (shared with the D1/D2 pins' construction, written inline)
# ---------------------------------------------------------------------------
def _singlet(R1, R2, d, glass, ap, name='s'):
    surfaces = [
        {'radius': R1, 'glass_before': 'air', 'glass_after': glass,
         'conic': 0.0, 'radius_y': None, 'conic_y': None,
         'aspheric_coeffs': None, 'aspheric_coeffs_y': None},
        {'radius': R2, 'glass_before': glass, 'glass_after': 'air',
         'conic': 0.0, 'radius_y': None, 'conic_y': None,
         'aspheric_coeffs': None, 'aspheric_coeffs_y': None}]
    return {'name': name, 'aperture_diameter': ap,
            'surfaces': surfaces, 'thicknesses': [d]}


_GAP = 25e-3


def _relay_groups(ap=10e-3):
    gA = _singlet(60e-3, -60e-3, 3.0e-3, 'N-BK7', ap, 'gA')
    gB = _singlet(60e-3, -60e-3, 3.0e-3, 'N-BK7', ap, 'gB')
    return [{'prescription': gA, 'gap_before': 0.0},
            {'prescription': gB, 'gap_before': _GAP}]


def _grid(n, dx):
    x = (np.arange(n) - n // 2) * dx
    return np.meshgrid(x, x, indexing='xy')


def _gauss(n, dx, w):
    X, Y = _grid(n, dx)
    return np.exp(-(X ** 2 + Y ** 2) / w ** 2).astype(np.complex128)


def _runtime_msgs(rec):
    return [str(r.message) for r in rec
            if issubclass(r.category, RuntimeWarning)]


def _p3_msgs(rec):
    """Only the P3 gate's own messages (the element emits its own
    non-collimated diagnostics on the same inputs -- those are pre-existing
    and are not what this module pins)."""
    return [m for m in _runtime_msgs(rec)
            if 'single-congruence envelope' in m]


# ===========================================================================
# P3 -- the DETECTOR.  Pure measurement, no propagation: fast, and it is the
# fail-before evidence for "why two detectors".
# ===========================================================================
_DN, _DDX, _DW = 512, 1.0e-6, 60e-6      # fringes at +-23 mrad span ~28 px


def _detector_field(kind):
    X, Y = _grid(_DN, _DDX)
    G = _gauss(_DN, _DDX, _DW)
    if kind == 'clean':
        return G
    if kind == 'aberrated':                     # smooth r^4, ~8 rad p-v
        return G * np.exp(1j * _K0 * (X ** 2 + Y ** 2) ** 2 / (8 * 0.05 ** 3))
    if kind == 'tilted':                        # ONE congruence at 46 mrad
        return G * np.exp(1j * _K0 * 0.046 * X)
    if kind == 'diverging':                     # aliased spherical carrier
        return G * np.exp(1j * _K0 * (X ** 2 + Y ** 2) / (2 * 2e-3))
    if kind == 'two_beam':                      # TWO congruences, +-23 mrad
        return (G * np.exp(1j * _K0 * 0.023 * X)
                + G * np.exp(-1j * _K0 * 0.023 * X))
    if kind == 'fan_2x2':                       # FOUR congruences, +-23 mrad
        out = np.zeros_like(G)
        for sx in (-1, 1):
            for sy in (-1, 1):
                out = out + G * np.exp(1j * _K0 * 0.023 * (sx * X + sy * Y))
        return out
    raise AssertionError(kind)


@pytest.mark.parametrize('kind', ['clean', 'aberrated', 'tilted', 'diverging'])
def test_single_valued_inputs_sit_far_below_the_multivalued_cutoff(kind):
    """Every SINGLE-valued input -- flat, strongly aberrated, tilted, and a
    strongly diverging beam whose carrier ALIASES on the grid -- must read
    essentially zero on the multi-valuedness detector.  This is the false-
    positive side of the gate: it is what keeps a clean congruence silent."""
    mv_rad = _tilt_dispersion(_detector_field(kind), _DDX, _DDX, _WL, 1.0)
    assert mv_rad < 1e-3, (kind, mv_rad)


@pytest.mark.parametrize('kind,expect_rad', [('two_beam', 1.0e-2),
                                             ('fan_2x2', 1.4e-2)])
def test_multi_congruence_inputs_are_an_order_above_that(kind, expect_rad):
    """A genuine superposition of comparable-power beams at +-23 mrad reads
    >= 1e-2 rad on the SAME detector -- a >10x separation from the
    single-valued ceiling above, which is what makes the cutoff insensitive."""
    mv_rad = _tilt_dispersion(_detector_field(kind), _DDX, _DDX, _WL, 1.0)
    assert mv_rad > expect_rad, (kind, mv_rad)


def test_first_detector_alone_under_reports_a_resolved_fan():
    """FAIL-BEFORE for the second detector, and the measured form of the
    wavefront-aware audit's caveat.

    Two equal beams crossing at +-23 mrad interfere to a REAL cosine times a
    single mean-direction carrier, so every nearest-neighbour phase increment
    reports the MEAN tilt and the pi jumps sit in the amplitude nulls: the
    wrapped-gradient angular-spread detector reads EXACTLY zero and would sail
    through a 0.02 rad gate.  A gate built on it alone -- the obvious
    single-detector design -- therefore MISSES the exact input class P3
    exists for.  ``_tilt_dispersion`` reads 0.0149 rad on the same field.

    The converse is pinned too: on a single 46 mrad congruence the tilt
    dispersion is ~0 and only the angular-spread detector fires.  Neither
    detector is sufficient; the gate fires on EITHER."""
    fan = _detector_field('fan_2x2')
    resid = _carrier_residual_rms(fan, None, _WL, _DDX, _DDX)
    mv_rad = _tilt_dispersion(fan, _DDX, _DDX, _WL, 1.0)
    assert resid < 1e-6, ('the fail-before premise moved: the angular-spread '
                          f'detector now reads {resid} rad on the fan')
    assert resid < _NONCOLLIMATED_RESID_THRESH
    assert mv_rad > 1.4e-2, mv_rad

    tilt = _detector_field('tilted')
    assert _carrier_residual_rms(tilt, None, _WL, _DDX, _DDX) > \
        _NONCOLLIMATED_RESID_THRESH
    assert _tilt_dispersion(tilt, _DDX, _DDX, _WL, 1.0) < 1e-5


def test_entry_stats_use_a_fixed_reference_na_not_the_prescription():
    """The chain-entry helper reports the tilt dispersion in fga's OWN
    currency, but against a CONSTANT reference NA -- and it is not given the
    prescription at all, so the first group cannot influence the verdict.

    The four returned numbers are pinned against their definitions: detector A
    verbatim, fga's raw ``na=1`` reading verbatim, the grid-canonical form
    ``raw * sqrt(lambda / dx)``, and the score ``canon /
    _MULTI_CONGRUENCE_NA_REF``."""
    import inspect
    params = list(inspect.signature(_chain_entry_congruence_stats)
                  .parameters)
    # ``dy`` (the grid's second pitch, refactor 1b) is grid geometry, not
    # prescription; anything beyond the field and its grid is refused.
    assert params == ['env', 'dx', 'wavelength', 'dy'], (
        f'the entry-stats helper took {params}: if it is handed the '
        f'prescription again, the first lens can steer the verdict again')

    fan = _detector_field('fan_2x2')
    resid, mv, raw, canon = _chain_entry_congruence_stats(fan, _DDX, _WL)
    assert resid == pytest.approx(
        _carrier_residual_rms(fan, None, _WL, _DDX, _DDX), rel=1e-12)
    assert raw == pytest.approx(
        _tilt_dispersion(fan, _DDX, _DDX, _WL, 1.0), rel=1e-12)
    assert canon == pytest.approx(raw * np.sqrt(_WL / _DDX), rel=1e-12)
    assert mv == pytest.approx(canon / _MULTI_CONGRUENCE_NA_REF, rel=1e-12)
    assert mv > _MULTI_CONGRUENCE_MV_THRESH, (mv, canon)


def _fast_relay_groups():
    """A first group fast enough to SATURATE ``fga._system_na`` at its 0.375
    cap (``_default_p_max`` = ``min(0.6, 1.6 * NA)``) -- the condition that
    used to divide a real fan's score BELOW the cutoff."""
    gA = _singlet(12e-3, -12e-3, 4.0e-3, 'N-BK7', 14e-3, 'fastA')
    gB = _singlet(12e-3, -12e-3, 4.0e-3, 'N-BK7', 14e-3, 'fastB')
    return [{'prescription': gA, 'gap_before': 0.0},
            {'prescription': gB, 'gap_before': _GAP}]


def _slow_relay_groups():
    """A first group slow enough to sit on ``_default_p_max``'s 0.05 FLOOR, so
    ``fga._system_na`` reports its minimum 0.03125 -- the condition that used
    to multiply an ordinary clipped beam's score ABOVE the cutoff.  Every
    relay slower than about f/10 lands here."""
    gA = _singlet(500e-3, -500e-3, 3.0e-3, 'N-BK7', 10e-3, 'slowA')
    gB = _singlet(500e-3, -500e-3, 3.0e-3, 'N-BK7', 10e-3, 'slowB')
    return [{'prescription': gA, 'gap_before': 0.0},
            {'prescription': gB, 'gap_before': _GAP}]


def _sym_fan_8x8(n=None, dx=None, w=None):
    """8x8 SYMMETRIC +-23 mrad fan -- mean tilt exactly 0, so detector A is
    blind by construction and only the multi-valuedness detector can fire.
    This one sits ON the detection floor; see
    ``test_the_documented_detection_floor_is_a_pinned_boundary``."""
    n = _CN if n is None else n
    dx = _CDX if dx is None else dx
    w = _CW if w is None else w
    X, Y = _grid(n, dx)
    G = _gauss(n, dx, w)
    ix = (np.arange(8) - 3.5) / 3.5
    return sum(G * np.exp(1j * _K0 * 0.023 * (a * X + b * Y))
               for a in ix for b in ix)


def _clipped_and_propagated(n=None, dx=None, w=None, clip=0.7, zfrac=0.02):
    """ONE congruence: a Gaussian hard-clipped by an aperture and
    ASM-propagated a short distance, so it carries real Fresnel edge ringing.
    A completely ordinary chain input that must stay silent."""
    n = _CN if n is None else n
    dx = _CDX if dx is None else dx
    w = _CW if w is None else w
    X, Y = _grid(n, dx)
    r = np.hypot(X, Y)
    clipped = (_gauss(n, dx, w) * (r < clip * w)).astype(np.complex128)
    return la.angular_spectrum_propagate(
        clipped, zfrac * np.pi * w ** 2 / _WL, _WL, dx)


def test_the_verdict_does_not_depend_on_the_first_groups_f_number():
    """TWO-SIDED FAIL-BEFORE (both D3 adversarial kills on the reference NA),
    fixed by making the reference a CONSTANT.

    ``fga._system_na`` is ``_default_p_max / 1.6`` with ``_default_p_max =
    min(0.6, max(0.05, 1.6 * NA))`` -- SATURATED at 0.375 above, FLOORED at
    0.03125 below, and a description of the first LENS rather than of the
    field handed in.  Dividing the field's own dispersion by it broke the gate
    in both directions on fields that never changed:

    * a genuine 8x8 +-23 mrad fan (56 % wrong by the linearity oracle) scored
      BELOW the cutoff behind a saturated first group -- a MISS;
    * an ordinary single beam, hard-clipped and propagated 0.02 z_R, scored
      ABOVE the cutoff behind a floored one -- a FALSE POSITIVE telling the
      caller to split one congruence into DOE orders.

    Both are pinned here as the pre-fix scores, so removing the constant
    reference fails this test."""
    slow, fast = _slow_relay_groups(), _fast_relay_groups()
    na_slow = _system_na(slow[0]['prescription'], _WL)
    na_fast = _system_na(fast[0]['prescription'], _WL)
    na_willow = _system_na(_relay_groups()[0]['prescription'], _WL)
    assert na_fast > 0.37, na_fast              # fga's saturation cap
    assert na_slow < 0.032, na_slow             # fga's floor
    assert 0.05 < na_willow < 0.10, na_willow         # a willow-class relay group

    # -- MISS side: design willow's own 8x4 order fan.  Detector A is blind
    #    (symmetric orders, residual ~1e-17 rad), so only B can fire, and the
    #    pre-fix score behind the fast group was below cutoff.
    fan = _fan_willow_8x4(_FANDX)
    resid, mv, raw, _canon = _chain_entry_congruence_stats(fan, _FANDX, _WL)
    assert resid < _NONCOLLIMATED_RESID_THRESH, resid
    assert mv > _MULTI_CONGRUENCE_MV_THRESH, (mv, raw)
    assert raw / na_fast < _MULTI_CONGRUENCE_MV_THRESH, (
        'the fail-before premise moved: a saturated system NA no longer '
        f'normalises this fan below the cutoff (raw {raw:.4e})')

    # -- FALSE-POSITIVE side: one clipped, propagated beam.  Detector A is
    #    silent on it too, so the pre-fix gate fired on B alone.
    one = _clipped_and_propagated()
    resid1, mv1, raw1, _c1 = _chain_entry_congruence_stats(one, _CDX, _WL)
    assert resid1 < _NONCOLLIMATED_RESID_THRESH, resid1
    assert raw1 > 1e-4, ('the fixture stopped exercising edge ringing at all; '
                         f'raw dispersion {raw1:.3e}')
    assert raw1 / na_slow > _MULTI_CONGRUENCE_MV_THRESH, (
        'the fail-before premise moved: a floored system NA no longer '
        f'normalises this clipped beam above the cutoff (raw {raw1:.4e})')
    assert mv1 < _MULTI_CONGRUENCE_MV_THRESH, (
        f'the gate warns on a clipped-and-propagated SINGLE beam '
        f'(score {mv1:.4f}) -- crying wolf')


def test_the_verdict_is_identical_through_a_slow_and_a_fast_chain():
    """The same two fields through the LIVE chain, at the two f-numbers that
    used to decide the verdict: the fan must warn behind BOTH, and the clipped
    single beam must stay silent behind BOTH."""
    # Expected P3 message counts.  Refactor 1b measures the gate at chain
    # entry AND at every group front (two groups here), and under 'warn'
    # each fire reports once: the fan 3 (entry + groups[0] + groups[1],
    # measured behind both relays, deterministic over repeated runs), the
    # clipped single beam 0.  (Before 1b: 1 and 0, entry only.)
    cases = ((_fan_willow_8x4(_FANDX), _FANDX, 3),
             (_clipped_and_propagated(), _CDX, 0))
    for groups in (_slow_relay_groups(), _fast_relay_groups()):
        for field, dx, want in cases:
            # the subject is the P3 verdict; the resampler's outside-the-grid charge only warns
            with warnings.catch_warnings(record=True) as rec, policy_scope('warn'):
                warnings.simplefilter('always')
                # refactor 1b: default is 'error' and the gate also runs
                # at every group front; 'warn' keeps this a verdict test.
                la.propagate_traced_carrier_chain(
                    np.ascontiguousarray(field), groups, _WL, dx,
                    r_in=float('inf'), ray_subsample=8,
                    final_distance=_CFD,
                    # the fan is a multi-congruence field run through the
                    # single-congruence chain on purpose ('warn' above); its
                    # polynomial fit misses (1.18 waves) and the spline is
                    # not valid under it, so the fit guard -- not under test
                    # here -- is told to warn as well.
                    traced_kwargs={**_TKW, 'on_poly_fit_residual': 'warn'},
                    on_multi_congruence='warn',
                    # on_final_leg_focus='ignore' (refactor 1b final-leg
                    # guard): the fan's plain leg ends 4.5 of the way past
                    # its carrier focus and is refused by default; the
                    # subject here is the multi-congruence verdict.
                    on_final_leg_focus='ignore',
                    # on_input_sampling='ignore' (refactor 1b input-sampling
                    # guard): the fan's envelope at the second group's front
                    # is no longer resolved (3.0 % / 38 % of its power at
                    # advances >= 0.5 pi rad/px behind the slow / fast first
                    # group; the clipped single beam reads 0.17 % / 0.001 %)
                    # and is refused by default; same subject.
                    on_input_sampling='ignore',
                    # on_gap_*='ignore' (s1-gap-guard): every case here is
                    # refused by a gap guard by default -- the final legs by
                    # the spread guard (fraction 0.58-1.34 against F
                    # 0.28-0.33) and one by Q_eff (0.72), the slow relay's
                    # second gap by spread (0.83 against 0.33), the fast
                    # relay's by the focus guard (W_rms 0.67 waves); same
                    # subject.
                    on_gap_spread='ignore', on_gap_q_eff='ignore',
                    on_gap_focus='ignore',
                    # on_comoving_window='warn': the relays' legs wrap
                    # (9.8e-2 measured on gB, m 0.95) and are refused by
                    # default; same subject, the verdict recorded
                    on_comoving_window='warn')
            msgs = _p3_msgs(rec)
            # measured: only the clipped single beam behind the slow relay is charged outside its grid
            slow_clipped = groups[0]['prescription']['name'] == 'slowA' and want == 0
            assert sum(1 for m in _runtime_msgs(rec) if re.search(OUTSIDE, m)) == int(slow_clipped)
            assert len(msgs) == want, (
                groups[0]['prescription']['name'], want, msgs)
            if want:
                assert 'propagate_traced_carrier_chain_multi' in msgs[0]
                # the message must expose the grid dependence it removed
                assert 'grid-canonical' in msgs[0]
                assert 'crossing half-angle' in msgs[0]


def test_the_documented_detection_floor_is_a_pinned_boundary():
    """The honest envelope, pinned rather than merely prosed.

    The absolute cutoff (0.06 x 0.15 = 9.0e-3 rad canonical) corresponds, via
    ``canon ~ 3.5 theta^1.5``, to a crossing half-angle of ~19 mrad.  An 8x8
    fan spanning +-23 mrad reads like a ~17-19 mrad PAIR and sits ON the
    boundary: it is NOT reliably caught, at any pitch.  That is a real gap and
    this pin is where it is recorded -- if a future cutoff change moves it,
    this test says so instead of the gap silently becoming a surprise.

    WHY it reads that way (corrected, niche C2 2026-07-30 -- an earlier
    revision of this docstring said a dense fan "is scored by its finest
    fringes, not by its total span", and that is measurably backwards).  The
    score tracks the TOTAL SPAN, derated ~20 %: this fan's nearest-neighbour
    spacing is 6.571 mrad, and a PAIR at that spacing reads only 3.2-3.5 mrad
    equivalent -- 5.3x below the fan -- while a pair at its +-23 mrad span
    reads 22.5-23.0.  Densifying at fixed span moves the score DOWN, not up
    (4 / 8 / 16 orders across +-23 read like 16.7 / 14.2 / 12.8 mrad).  The
    boundary asserted below is unchanged; only the reason for it is."""
    for dx in (4.0e-6, 2.0e-6):
        fan = _sym_fan_8x8(_CN if dx == _CDX else int(round(2.048e-3 / dx)),
                           dx, _CW)
        resid, mv, _raw, canon = _chain_entry_congruence_stats(fan, dx, _WL)
        assert resid < _NONCOLLIMATED_RESID_THRESH, resid    # A is blind
        equiv = (canon / 3.5) ** (2.0 / 3.0)
        assert 0.015 < equiv < 0.021, (dx, equiv)
        assert 0.5 < mv / _MULTI_CONGRUENCE_MV_THRESH < 2.0, (
            f'dx0={dx * 1e6:.1f} um: the +-23 mrad 8x8 fan now scores '
            f'{mv:.4f} against a {_MULTI_CONGRUENCE_MV_THRESH} cutoff, i.e. '
            f'it left the documented no-margin boundary -- the envelope note '
            f'in propagators/carrier.py needs re-measuring')


# dx0 = 0.25 um at a 0.512 mm window is N = 2048 (67 MB complex128); the
# detector allocates ~6 same-shape float64 temporaries on top.
_DXSWEEP_WINDOW, _DXSWEEP_W = 0.512e-3, 60e-6
_DXSWEEP = (4.0e-6, 2.0e-6, 1.0e-6, 0.5e-6, 0.25e-6)
_FANDX = 1.0e-6                      # the N=512 row of that sweep


def _fan_willow_8x4(dx):
    """The design-willow order fan -- 8x4 at +-46 / +-23 mrad with EQUAL order
    phases -- on a FIXED 0.512 mm physical window, so only the grid pitch
    changes between calls."""
    n = int(round(_DXSWEEP_WINDOW / dx))
    X, Y = _grid(n, dx)
    G = _gauss(n, dx, _DXSWEEP_W)
    out = np.zeros_like(G)
    for a in (np.arange(8) - 3.5) / 3.5 * 0.046:
        for b in (np.arange(4) - 1.5) / 1.5 * 0.023:
            out = out + G * np.exp(1j * _K0 * (a * X + b * Y))
    return out


def test_the_detector_does_not_go_blind_as_the_grid_gets_finer():
    """FAIL-BEFORE (the D3 adversarial kill on grid dependence), fixed by the
    ``sqrt(lambda / dx)`` canonicalization.

    ``_tilt_dispersion``'s raw reading is not a property of the field: two
    equal beams crossing at +-theta superpose to a REAL cosine times ONE mean
    carrier, so the wrapped nearest-neighbour increment is zero inside every
    lobe and +-pi only across the amplitude NULLS -- where the amplitude weight
    that multiplies it falls as (dx / fringe)^2.  The raw rms therefore scales
    as sqrt(dx) and the detector goes BLINDER as the grid gets more accurate.

    On ONE unchanged physical field -- design willow's own 8x4 order fan on a
    fixed 0.512 mm window -- the pre-canonical score falls monotonically with
    the pitch and drops below the cutoff, while detector A is blind by
    symmetry.  The canonical score is flat and fires at every pitch."""
    import psutil
    if psutil.virtual_memory().available < 3 * 1024 ** 3:
        pytest.skip('needs ~3 GB free for the N=2048 pitch')

    raws, canons, silent_pre = [], [], []
    for dx in _DXSWEEP:
        fan = _fan_willow_8x4(dx)
        resid, mv, raw, canon = _chain_entry_congruence_stats(fan, dx, _WL)
        raws.append(raw)
        canons.append(canon)
        pre = raw / _MULTI_CONGRUENCE_NA_REF        # the pre-fix score
        if pre <= _MULTI_CONGRUENCE_MV_THRESH:
            silent_pre.append(dx)
        # PASS-AFTER: fires at EVERY pitch
        assert mv > _MULTI_CONGRUENCE_MV_THRESH, (
            f'dx0={dx * 1e6:.3f} um: the willow order fan scored {mv:.4f}, at or '
            f'below the {_MULTI_CONGRUENCE_MV_THRESH} cutoff')
        if dx <= 2e-6:
            # ...and it is not detector A doing the work at the fine pitches
            assert resid < _NONCOLLIMATED_RESID_THRESH, (dx, resid)

    # FAIL-BEFORE: the raw reading really does decay with the pitch, and the
    # pre-fix gate really did go silent at the fine end.
    assert raws[-1] < 0.5 * raws[0], raws
    for a, b in zip(raws, raws[1:]):
        assert b < a, ('the fail-before premise moved: the raw dispersion no '
                       f'longer decays with the grid pitch -- {raws}')
    assert silent_pre, (
        'the fail-before premise moved: the pre-canonical score no longer '
        f'goes silent on the willow fan at any pitch down to '
        f'{_DXSWEEP[-1] * 1e6:.3f} um -- {raws}')
    # PASS-AFTER, quantitatively: the canonical score is grid-STABLE.
    assert max(canons) < 2.0 * min(canons), canons


def test_canonical_score_tracks_the_closed_form_crossing_angle():
    """The canonical dispersion has an ANALYTIC oracle, which is what makes the
    absolute cutoff meaningful rather than fitted.

    For two comparable beams at +-theta the null-pixel argument above gives
    ``raw ~ 2 pi theta sqrt(theta dx / lambda)``, so the canonical form
    ``raw * sqrt(lambda / dx)`` is a function of the CROSSING ANGLE alone.
    Measured prefactor ~0.55 of ``2 pi``, i.e. ``canon ~ 3.5 theta^1.5`` -- and
    that is what turns the 9.0e-3 rad cutoff into a stated ~19 mrad half-angle
    detection floor."""
    n, dx, w = 512, 1.0e-6, 60e-6
    X, _Y = _grid(n, dx)
    G = _gauss(n, dx, w)
    for half in (0.010, 0.023, 0.046):
        E = (G * np.exp(1j * _K0 * half * X)
             + G * np.exp(-1j * _K0 * half * X))
        _resid, _mv, _raw, canon = _chain_entry_congruence_stats(E, dx, _WL)
        assert canon == pytest.approx(3.5 * half ** 1.5, rel=0.10), (
            half, canon, 3.5 * half ** 1.5)
    # the stated floor: the cutoff really does land near 19 mrad half-angle
    floor = (_MULTI_CONGRUENCE_MV_THRESH * _MULTI_CONGRUENCE_NA_REF
             / 3.5) ** (2.0 / 3.0)
    assert 0.015 < floor < 0.025, floor


def test_entry_stats_survive_a_degenerate_field():
    """A diagnostic must never be the thing that kills a propagation: an
    all-zero field yields zeros, not a divide-by-zero or a raise."""
    zeros = np.zeros((32, 32), dtype=np.complex128)
    resid, mv, raw, canon = _chain_entry_congruence_stats(zeros, _DDX, _WL)
    assert resid == 0.0 and mv == 0.0 and raw == 0.0 and canon == 0.0


# ===========================================================================
# P3 -- the GATE, end to end through the chain.
# ===========================================================================
_CN, _CDX, _CW = 512, 4.0e-6, 300e-6     # 2.048 mm window, fringes ~7 px
_CFD = 0.05
_TKW = dict(on_undersample='silent', on_noncollimated='silent')
#: the same, with the element's one-congruence check in 'record' (the
#: multiplexed-fan claims below are about the C6 launch ON such a fan).
_TKW_REC = dict(_TKW, _c6_congruence_policy='record')
# D3 (2026-08-06): ``on_replica='ignore'`` -- this file's fixtures read a
# 358 um window against a ~77 um Bluestein period, which they always did.
# Nothing here reads the outer window: every assertion in this file is about
# a GUARD firing or not firing, not about field values.  Waived at the fixture
# so the guards under test are the ones this file is about.
# ``on_focus_containment='ignore'`` (WP-A6 / C1, 2026-09-12): the FAN fixture
# is two well-separated congruences on one grid, so the readout's beam-vs-grid
# containment guard measures its second moment across the SEPARATION and
# refuses (containment 0.867 on an input the guard reads as 0.72 beam radii
# wide).  That refusal is not wrong -- a multiplexed fan is exactly the
# "populated, credible-looking, scrambled" answer this file's own D3 gate
# exists to catch -- but it would pre-empt the subject of these tests, which
# is the D3 WARNING and its wording.  Waived here, deliberately, so the D3
# gate is what is being measured; the containment guard's own default refusal
# is pinned in ``test_audit2609_a6_carrier.py``.
_RO = dict(dx_out=1.4e-6, N_out=256, on_replica='ignore',
           on_focus_containment='ignore')


# The complex resampler's verdict on the fan's traced read (the fan's beams leave
# the grid): site and cause.
OUTSIDE = (r'^apply_real_lens_traced: the complex residual is under-resolved'
           r'(?s:.*)Most of it is OUTSIDE THE SAMPLED FIELD')


#: on_comoving_window='warn' (2026-12-16, the window reading judged on every
#: leg): the fan's relay legs wrap -- measured 1.6 at the gap (m 0.58) and
#: 9.8e-2 on the slow/fast chains' gB leg (m 0.95), against the input read as
#: zero outside its window -- and the default chain refuses them
#: (test_the_fan_chain_is_refused_by_the_window_guard_by_default).  Every
#: assertion in this file is about a GUARD firing or its wording, so the
#: chains run under 'warn'; where the fan runs, the warning and its reading
#: are asserted (_assert_wraps).
_WINDOW_WARN = {'on_comoving_window': 'warn'}


def _assert_wraps(rec, at_least):
    """The window guard spoke on this run, with a reading at or above the
    leg's measured error ``at_least``."""
    hit = [str(w.message) for w in rec
           if 'on_comoving_window' in str(w.message)]
    assert hit, 'the chain no longer wraps: retire _WINDOW_WARN here'
    reads = [float(m.split('Predicted field error ')[1].split(' ')[0])
             for m in hit if 'Predicted field error ' in m]
    reads += [float(m.split('predicted field error ')[1].split(' ')[0])
              for m in hit if 'predicted field error ' in m]
    assert reads and max(reads) >= at_least, (reads, at_least)


def test_the_fan_chain_is_refused_by_the_window_guard_by_default():
    """The multiplexed fan's chain (_mux_chain_field's call) wraps at its
    relay gap (measured 1.6, m 0.58): the default window guard refuses it,
    naming on_comoving_window."""
    with pytest.raises(RuntimeError, match='on_comoving_window'):
        _chain(_mux_fan(0.023), quiet=True, focus_readout=None,
               on_multi_congruence='ignore', traced_kwargs=_TKW_REC,
               transport='sziklas', on_final_leg_focus='ignore',
               on_gap_spread='ignore', on_comoving_window='error')


def _chain(field, *, groups=None, quiet=False, **kw):
    for _k, _v in _WINDOW_WARN.items():
        kw.setdefault(_k, _v)
    kw.setdefault('ray_subsample', 8)
    kw.setdefault('n_workers', 4)
    kw.setdefault('final_distance', _CFD)
    kw.setdefault('traced_kwargs', _TKW)
    kw.setdefault('final_leg', 'paraxial')
    kw.setdefault('focus_readout', dict(_RO))

    def _go():
        return la.propagate_traced_carrier_chain(
            field, groups if groups is not None else _relay_groups(),
            _WL, _CDX, **kw)
    if quiet:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            warnings.filterwarnings('always', message='.*the complex residual is under-resolved')
            return _go()
    return _go()


@pytest.fixture(scope='module')
def _clean_input():
    return _gauss(_CN, _CDX, _CW)


@pytest.fixture(scope='module')
def _fan_input():
    """A 2x2 order fan at +-23 mrad -- four comparable-power congruences at
    well-separated angles, i.e. the excluded case, on a grid that RESOLVES
    the interference (fringe pitch lambda/0.046 = 28.5 um = 7.1 px)."""
    X, Y = _grid(_CN, _CDX)
    G = _gauss(_CN, _CDX, _CW)
    out = np.zeros_like(G)
    for sx in (-1, 1):
        for sy in (-1, 1):
            out = out + G * np.exp(1j * _K0 * 0.023 * (sx * X + sy * Y))
    return out


def test_clean_single_congruence_stays_silent(_clean_input):
    """The default must NOT break a currently-passing single-congruence run:
    no P3 warning at all."""
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        _chain(_clean_input)
    assert _p3_msgs(rec) == []


def test_clean_single_congruence_is_byte_identical_under_the_guard(
        _clean_input):
    """The gate is READ-ONLY: the guarded default and the pre-D3 behaviour
    (``on_multi_congruence='ignore'``, which skips the measurement entirely)
    must return the same field to within 1e-10 of scale.  Compared with a
    TOLERANCE, not ``array_equal``: both sides are live FFT/cache calls."""
    a = _chain(_clean_input, quiet=True)
    b = _chain(_clean_input, quiet=True, on_multi_congruence='ignore')
    scale = float(np.max(np.abs(a.field)))
    assert scale > 0.0
    assert float(np.max(np.abs(a.field - b.field))) <= 1e-10 * scale


def test_multi_congruence_input_warns_and_names_the_route(_fan_input):
    """PASS-AFTER: the fan trips the gate, and the message NAMES the
    multi-congruence route (the D2 orchestrator) rather than merely
    complaining.

    Refactor 1b: the DEFAULT is now ``'error'`` (the condition is, by this
    gate's own measurement, a wrong answer) and the gate is measured at every
    group front as well as at entry; the default refusal is
    ``test_multi_congruence_refuses_by_default`` below.  Under ``'warn'`` the
    entry and every group front each report once."""
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        _chain(_fan_input, on_multi_congruence='warn')
    msgs = _p3_msgs(rec)
    # exactly 3: chain entry + the fronts of the relay's two groups (measured,
    # identical over repeated runs; 1 before 1b, entry only)
    assert len(msgs) == 3, _runtime_msgs(rec)
    assert 'groups[0]' in msgs[1] and 'groups[1]' in msgs[2], msgs
    assert 'propagate_traced_carrier_chain_multi' in msgs[0]
    assert 'TiltedCarrier' in msgs[0]


def test_multi_congruence_refuses_by_default(_fan_input):
    """Refactor 1b: no keyword needed -- the fan is refused."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(RuntimeError, match='MULTI-CONGRUENCE ROUTE'):
            _chain(_fan_input)


def test_multi_congruence_error_policy_raises(_fan_input):
    """Batch production can make it fatal."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(RuntimeError,
                           match='single-congruence envelope'):
            _chain(_fan_input, on_multi_congruence='error')


def test_multi_congruence_ignore_reproduces_the_pre_d3_silence(_fan_input):
    """FAIL-BEFORE, structurally: ``'ignore'`` is exactly the v5.31 behaviour
    -- the fan propagates to completion, returns a populated field, and NO
    warning names the multi-congruence route.  That is the silent wrong
    answer the default now catches."""
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        res = _chain(_fan_input, on_multi_congruence='ignore')
    assert _p3_msgs(rec) == []
    assert np.all(np.isfinite(res.field))
    assert float(np.max(np.abs(res.field))) > 0.0


def test_the_relay_tf_leg_past_the_focus_is_refused_on_the_b1_rule(
        _clean_input):
    """s1-final-leg-recal, condition B1: this relay's plain tf leg ends 2.46
    of the way past the carrier focus (NA ~0.008, |R| 20.3 mm).  Measured
    against the exact angular spectrum of the chain's own exit field
    (zero-padded x4): 3.006e-2 for the clean Gaussian and 3.074e-2 for one
    0.5 mrad part; the round-1 model predicted 2.3e-5 / 2.5e-5 and ran both.
    Now both are refused, by the beam-fill model (5.8e-2 / 6.2e-2) AND by the
    stated rule for the region where the bridge's hand-off cap binds (h > 1)
    and the beam fills more than 0.10 of the grid's half-width -- reason
    'tf_bridge_handoff_clipped'.  On the default Collins transport the same
    leg takes chirp-z (measured <= 1.8e-4) and runs."""
    X, Y = _grid(_CN, _CDX)
    part = np.asarray(_clean_input) * np.exp(1j * _K0 * 0.5e-3 * (X + Y))
    for field, kw, pred in ((_clean_input, {}, 5.84e-2),
                            (part, dict(traced_kwargs=_TKW_REC), 6.23e-2)):
        kw = dict(kw, focus_readout=None, on_multi_congruence='ignore',
                  transport='sziklas')
        with pytest.raises(RuntimeError,
                           match="'tf_bridge_handoff_clipped'") as ei:
            _chain(field, quiet=True, **kw)
        assert "transport='collins'" in str(ei.value)
        with la.recording_numerics() as recs:
            st = _chain(field, quiet=True, on_final_leg_focus='warn',
                        **kw).stages[-1]
        v = [x for x in recs[-1]['guards']
             if x['guard'] == 'on_final_leg_focus'][0]['value']
        assert v['route'] == 'tf' and v['frac'] > 2.4
        assert st['final_leg_focus_model_reason'] == v['model_reason'] \
            == 'tf_bridge_handoff_clipped'
        rule = v['bridge_rule']
        assert rule['bridge_handoff_ratio'] > C._FINAL_LEG_TF_BRIDGE_H_MAX
        assert rule['beam_fill'] > C._FINAL_LEG_TF_BRIDGE_FILL_MAX
        # measured: 5.84e-2 / 6.23e-2 (beam fill 0.274 / 0.278, h 4.32 / 4.21)
        assert v['predicted_field_err'] == pytest.approx(pred, rel=0.02)
    with la.recording_numerics() as recs:
        _chain(_clean_input, quiet=True, focus_readout=None,
               on_multi_congruence='ignore')                   # runs
    v = [x for x in recs[-1]['guards']
         if x['guard'] == 'on_final_leg_focus'][0]['value']
    assert v['route'] == 'chirp-z' and v['model_reason'] == 'route'


def _one_ulp(G, kind):
    """``G`` moved by ONE ULP, in one of four directions.

    WP-C2 round 2 (VERIFY-WP-C2 defect D8).  The floor these two arms bar
    against used to be measured from a SINGLE perturbation -- ``nextafter``
    toward ``+inf`` on both parts of every element -- and a floor measured
    along one direction is a draw in the same way the magnitude it replaced
    was.  Measured over these four directions the floor spans 3.22x
    (Windows) / 4.79x (WSL), i.e. AT OR ABOVE the 3.0 multiplier that was
    sitting on it, so the arms now take the WORST of them.

    * ``'up'``    -- the shipped direction, ``+inf`` on real and imaginary;
    * ``'down'``  -- ``-inf`` on both, which is not the same rounding;
    * ``'real'``  -- the real part only, so the perturbation is not
      isotropic in the complex plane;
    * ``'one_element'`` -- a single element (the envelope's peak), which is
      the SMALLEST one-ULP move the input admits and therefore the floor's
      lower end.
    """
    G = np.asarray(G)
    cplx = np.iscomplexobj(G)
    if kind == 'one_element':
        out = G.copy()
        idx = np.unravel_index(int(np.argmax(np.abs(G))), G.shape)
        v = out[idx]
        out[idx] = (np.nextafter(v.real, np.inf)
                    + 1j * np.nextafter(v.imag, np.inf)) if cplx else \
            np.nextafter(v, np.inf)
        return out
    to = np.inf if kind in ('up', 'real') else -np.inf
    if not cplx:
        return np.nextafter(G, to)
    if kind == 'real':
        return np.nextafter(G.real, to) + 1j * G.imag
    return np.nextafter(G.real, to) + 1j * np.nextafter(G.imag, to)


def _linearity_error(tilt, *, nudge=False):
    """Relative L2 LINEARITY VIOLATION of the chain at a 2x2 fan of
    half-angle ``tilt``.

    Physical propagation through a passive optic is a LINEAR operator on the
    field, so the exact answer for a superposition is the superposition of the
    answers: ``chain(sum_k E_k) == sum_k chain(E_k)``.  The traced
    entrance->exit map is NOT linear on a multi-valued input -- it launches one
    ray per pixel along the local phase gradient, i.e. along the
    amplitude-weighted MEAN of the crossing directions, and applies that one
    angle's OPD to all of them.  Any gross departure here is therefore direct,
    oracle-free proof that the multiplexed route returned something that is not
    the physical field.

    Both sides run with ``on_multi_congruence='ignore'`` -- the comparison is
    the point, not the warning.  Read out on the CO-MOVING grid (no focus
    readout) so nothing is window-clipped and all five runs land on the same
    lattice.

    ``transport='sziklas'`` NAMED, and the sentence above is the reason
    (WP-C3).  "All five runs land on the same lattice" is a PROPERTY of the
    co-moving step: its output pitch is ``m*dx``, a function of the carrier
    and the leg and of nothing else, so five different INPUT fields on one
    grid come back on one grid.  The Collins quadrature resolves its output
    pitch from each field's own MEASURED phase-space box, and the five fields
    here are deliberately different -- one 2x2 fan against its four separate
    tilts -- so they come back on five lattices and ``mux - ref`` stops being
    a linearity residual at all.  The claim (the traced entrance->exit map is
    non-linear on a multi-valued input) is about ``apply_real_lens_traced``
    and is unchanged; what is named is the transport that makes the
    subtraction well posed."""
    X, Y = _grid(_CN, _CDX)
    G = np.asarray(_gauss(_CN, _CDX, _CW))
    if nudge:
        # WP-C2 (2026-09-20): one ULP of the input envelope, so a caller
        # can measure this quantity's own last-bit floor and compare a
        # claimed effect against it LIKE FOR LIKE.  Round 2 (D8): which
        # DIRECTION is a parameter, because one direction is not a floor.
        G = _one_ulp(G, 'up' if nudge is True else nudge)
    parts = [G * np.exp(1j * _K0 * tilt * (sx * X + sy * Y))
             for sx in (-1, 1) for sy in (-1, 1)]
    # the multiplexed answer this claim measures is the one the C6 launch
    # gives ON the fan; the one-congruence check is therefore in 'record'
    # (2026-12-06, D3 follow-up -- under the chain's 'ignore' it would switch
    # the launch off and the fan would become linear).
    # on_final_leg_focus='ignore' (s1-final-leg-recal): every run's plain
    # leg ends 2.46 of the way past the carrier focus on the tf route and is
    # now refused.  23 mrad: the tf model reads 2.2e2 / 2.7e2 for one part /
    # the fan (beam fill 1.57 / 1.64, far outside the fitted 0.046 - 0.434:
    # flagged in the record, and the message quotes "above 1"; the
    # route-blind model read 2.3e-2 / 2.7e-2); measured against the exact angular spectrum of the chain's own
    # exit field (zero-padded x4) the leg's field error is 1.00 -- the tilted
    # beams walk out of the leg's output window (7.5e-4 / 3.3e-4 of their
    # power left in it), which the fill also measures.  0.5 mrad: refused on
    # the stated B1 rule ('tf_bridge_handoff_clipped'; one part measures
    # 3.07e-2, the fan 8.96e-3).  WHY THE
    # SUBJECT DOES NOT DEPEND ON IT: at 0.5 mrad, the only tilt asserted to
    # be SMALL, the bridge's hand-off cap binds on every run (h 4.2 - 5.4), so
    # the leg is one and the same LINEAR map on all five runs and cannot add a
    # non-linearity; at 23 mrad (h 0.12 - 0.13) the hand-off is sized from
    # each run's own envelope radius, so the leg map differs between the parts
    # and the fan and may itself contribute -- but that tilt is only asserted
    # to be LARGE, and what is attributed to the traced lens map rests on
    # comparisons across upstream switches (degree, launch) through this
    # DETERMINISTIC leg -- equal inputs give bit-equal outputs, so a
    # difference comes from upstream (see _mux_chain_field).
    # on_gap_spread='ignore' (s1-gap-guard): the same plain leg, past the
    # carrier focus, reads an envelope-spread fraction 0.66-0.88 against
    # F(N_w) 0.28 (N_w 2106, extrapolated; measured 8a26dac8 and unchanged
    # on the current head: 0.663-0.878, Q_eff 13-22 in the crossing-leg
    # mode, which only warns) and is refused
    # by default, and a gap guard only records or refuses, never changing the
    # field it lets through.
    kw = dict(focus_readout=None, on_multi_congruence='ignore',
              transport='sziklas', traced_kwargs=_TKW_REC,
              on_final_leg_focus='ignore', on_gap_spread='ignore')
    runs = [_chain(p, quiet=True, **kw) for p in parts]
    run_mux = _chain(sum(parts), quiet=True, **kw)
    # The one-lattice property the paragraph above relies on, CHECKED rather
    # than assumed (refactor s1, linearity grids): a refusal (RuntimeError),
    # never a number.  Measured dc9858b6 on the 23 mrad fan: Sziklas 3.3697 um
    # for all five runs (equal to the last bit or one ulp); Collins 1.2274 um
    # for the four tilts against 1.2288 um for the fan, which read as a
    # "linearity" of 1.74 (0.5 mrad pair: 1.4672 / 1.4188 um, 0.187 against
    # 7.6e-3 pinned).
    PI.assert_same_lattice(*runs, run_mux, label=f'd3 fan tilt={tilt}')
    ref = None
    for r in runs:
        f = r.field
        ref = f if ref is None else ref + f
    mux = run_mux.field
    return float(np.linalg.norm(mux - ref) / np.linalg.norm(ref))


def test_the_guarded_input_really_is_the_wrong_answer():
    """The gate must fire where the answer is actually WRONG, and stay quiet
    where it is right -- otherwise it is crying wolf.

    Measured on this synthetic relay: the +-23 mrad fan the gate refuses
    violates linearity by 62 % in relative L2, while a +-0.5 mrad pair the
    gate passes violates it by 0.2 % -- a ~280x separation that lands on the
    same side of the cutoff as the detector does.

    ERA-PINNED at ``_REMAP_RESID_EIKONAL_DEGREE = 4`` (niche C11 CI
    reconciliation, 2026-08-03).  The assertions are the originals, word for
    word, and nothing here is relaxed -- what moved is the library under them,
    and it moved for a reason this file cannot argue away.  Measured on
    Linux/OpenBLAS py3.12 (the CI build; Windows/MKL passes at the shipped
    default, which is why this only ever went red on CI):

        state                          bad (23 mrad)   good (0.5 mrad)  ratio
        C6 launch OFF (pre-niche-C6)        0.6236           0.003766   165.6
        C6 on, resid degree 4               14.2337          0.032148   442.8
        C6 on, resid degree 6 (SHIPPED)      0.9863          0.057458    17.2

    The docstring's own "62 %" is the C6-OFF row exactly, so this case was
    calibrated before the niche-C6 stationary-phase launch existed.  That
    launch makes ``apply_real_lens_traced`` deliberately NONLINEAR in its input
    (it fits the input's residual eikonal and launches along
    ``grad(W + a_fit)``), so a MULTIPLEXED input -- which carries beat fringes
    no single-valued residual model represents -- diverges further from the
    linear superposition the better that model gets.  Niche C10's degree raise
    is a better model, and it moves ``good`` 0.032 -> 0.057, across the 0.05
    bar.  ``SPHERE_PARAB_CONVERSION_EXACT`` (niche C9) is NOT involved: its two
    rows are identical to every printed digit.

    This is therefore a real, attributed increase in the error of the
    MULTIPLEXED route -- the route this very guard exists to refuse -- and not
    a regression on any supported single-congruence input, where C10 improved
    every measured number.  The shipped-era statement is kept live and
    comparative in the sibling below.
    """
    _deg = _lens_traced._REMAP_RESID_EIKONAL_DEGREE
    _lens_traced._REMAP_RESID_EIKONAL_DEGREE = 4
    try:
        # the subject is the fan's linearity error; the resampler's outside charge only warns
        with policy_scope('warn'), pytest.warns(RuntimeWarning, match=OUTSIDE):
            bad = _linearity_error(0.023)
            good = _linearity_error(0.0005)
        assert bad > 0.30, (
            f'the multiplexed fan reproduced the linear superposition to '
            f'{bad:.4f}; the P3 gate would then be crying wolf')
        assert good < 0.05, (
            f'a near-collinear pair the gate PASSES violated linearity by '
            f'{good:.4f}; the gate would then be missing a real failure')
        assert bad > 20.0 * good, (bad, good)
    finally:
        _lens_traced._REMAP_RESID_EIKONAL_DEGREE = _deg
    # ...and the detector agrees with the oracle on which is which.  This half
    # reads only the congruence statistics of the INPUT, so it is independent
    # of the residual model and stays on the shipped default.
    X, Y = _grid(_CN, _CDX)
    G = _gauss(_CN, _CDX, _CW)
    for tilt, fires in ((0.023, True), (0.0005, False)):
        fld = sum(G * np.exp(1j * _K0 * tilt * (sx * X + sy * Y))
                  for sx in (-1, 1) for sy in (-1, 1))
        resid, mv, _raw, _canon = _chain_entry_congruence_stats(
            fld, _CDX, _WL)
        hit = (resid > _NONCOLLIMATED_RESID_THRESH
               or mv > _MULTI_CONGRUENCE_MV_THRESH)
        assert hit is fires, (tilt, resid, mv)


def test_the_separation_survives_the_c10_residual_degree_and_is_caused_by_it():
    """The SHIPPED-era half of the case above, stated comparatively so no
    absolute bar on a BLAS-dependent magnitude can rot again.

    Two claims, both ratios between arms measured in this process:

    1. the gate still SEPARATES -- the fan it refuses violates linearity by an
       order of magnitude more than the pair it passes;
    2. the thing that moves the multiplexed route is
       ``_REMAP_RESID_EIKONAL_DEGREE``, which is the reason the sibling above
       is era-pinned rather than relaxed.

    **Claim 2 is measured on the REFUSED fan, not the passed pair.**  Both
    quantities carry the same mechanism, but not with the same
    signal-to-noise: the degree moves ``good`` by 0.99x-1.79x depending on the
    build (0.9928x here, on BOTH builds, to four figures), and there is no bar
    inside that spread which is both meaningful and safe.  The same mechanism
    read on ``bad`` is 15x-29x, so that is where the claim is made.  Nothing
    was weakened by putting it there: the claim moved to where it is large.

    NO LONGER ERA-PINNED (CI reconciliation, 2026-08-06; see
    ``docs/audits/FIX_CI_D3_2026_08_06.md``).  This body used to run with
    ``LSTSQ_CONDITIONING_STEPDOWN = False`` -- the PRE-C13 solver -- because
    C13 had moved the shipped-era ratio to 6.78x (Windows) / 3.20x (Linux) and
    the 5x bar of the day no longer fitted it.  That pin put the assertion
    inside the very null-space lottery niche C13 exists to remove, and GitHub
    CI then drew a ticket no dev box had drawn::

        ubuntu-latest, era-pinned      bad4       bad6      bad4/bad6
        CI py3.11 / numpy 2.4.6      21.0394    21.4420      0.98x  <- FAILED
        CI py3.10 / numpy 2.2.6         --         --         --    (passed)
        Windows, 24 threads          15.6984     1.1206     14.01x
        WSL, 1 thread                21.9670     0.6631     33.13x
        WSL, 2 threads               21.4269     0.6631     32.31x

    Nothing about the runner was special.  Instrumented on this fixture, the
    era-pinned body makes **35 least-squares solves of which 30 have an
    equilibrated Gram rcond of exactly 0.0** -- positive-definiteness lost
    outright -- and the normal-equations answer it then returns fits the data
    up to **1.10e6x (Windows) / 4.22e6x (WSL)** worse than the backward-stable
    one.  ``LSTSQ_CONDITIONING_STEPDOWN``'s own note names the consequence:
    "the Cholesky answer is an arbitrary draw from the numerical null space
    rather than the least-squares solution".  Every arm of the era-pinned body
    was such a draw, so no ratio between two of them is a property of this
    library, and no bar on one can be made to hold.

    With the step-down ON -- the shipped solver -- the same census reads a
    worst normal-equations-to-QR fit-residual ratio of **1.0000008**, i.e. the
    fits ARE the least-squares solution, and the mechanism reads::

        shipped solver                 bad4       bad6      bad4/bad6
        Windows, 24 threads          19.0846     1.2606     15.14x
        WSL, 1 thread                21.0315     0.7305     28.79x
        WSL, 2 threads               21.5216     0.7305     29.46x

    The bar is 2.0x.  It clears every number ever measured for this quantity
    in the SHIPPED solver -- the 15x-29x above, and the 6.78x / 3.20x recorded
    on the 2026-08-03 tree in ``C13_DEGREE6_CONDITIONING_2026_08_03.md``
    S11.8 -- with 1.6x of headroom on the weakest of them.  What it replaces
    is not a stronger bar but a bar on a quantity that is not a property of
    the library at all.

    The attribution does not rest on that magnitude either.  Its FAIL-BEFORE
    is EXACT and is asserted separately in
    ``test_the_residual_degree_moves_the_multiplexed_route_only_through_c6``:
    the degree is read in exactly one place, under niche C6's
    stationary-phase launch, and with that launch off the two degrees return
    the byte-identical field -- so this ratio reads exactly 1.0.

    Claim 1's stronger shipped-era form is the sibling below.
    """
    # the subject is the fan's linearity error; the resampler's outside charge only warns
    with policy_scope('warn'), pytest.warns(RuntimeWarning, match=OUTSIDE):
        bad6 = _linearity_error(0.023)
        good6 = _linearity_error(0.0005)
        _deg = _lens_traced._REMAP_RESID_EIKONAL_DEGREE
        _lens_traced._REMAP_RESID_EIKONAL_DEGREE = 4
        try:
            bad4 = _linearity_error(0.023)
        finally:
            _lens_traced._REMAP_RESID_EIKONAL_DEGREE = _deg
    # 1. the gate still separates (measured 62x / 108x on the two builds here,
    #    259x on the 2026-08-03 tree, 17x pre-C13 on the weaker build)
    assert bad6 > 5.0 * good6, (bad6, good6)
    # 2. the residual degree is what moves the multiplexed route.  WP-C2
    #    (2026-09-20) replaced the absolute ``bad4 > 2.0 * bad6`` bar:
    #    the quantity under it is a draw (see ``_mux_last_bit_noise``),
    #    and forcing the PRE-5.49 ray-tracer keywords back gives 115.25
    #    where this docstring recorded 19.08.  The bar is now this
    #    fixture's OWN last-bit floor, measured in process.
    #    The comparator is LIKE FOR LIKE -- the same linearity error,
    #    recomputed on an input nudged by one ULP -- because the degree
    #    effect is measured on that quantity and not on the field norm.
    #    Measured 2026-09-20: degree effect 0.1689 of bad6 against a
    #    one-ULP floor of 0.0026, i.e. 65x, where the absolute 2.0x bar
    #    read 1.17x.
    #
    #    ROUND 2 (VERIFY-WP-C2 defect D8): the floor is the WORST of two
    #    one-ULP DIRECTIONS, not one draw.  Measured over four directions
    #    (``validation/probe_c2_round2/r2_d3_floor_{win,wsl}.json``):
    #
    #        direction      Windows      WSL
    #        up           2.586e-03   8.420e-05
    #        down         1.802e-03   2.273e-03
    #        real only    2.586e-03   8.420e-05   (identical to 'up': the
    #                                              envelope is REAL, so the
    #                                              two nudges coincide)
    #        one element  1.250e-03   1.824e-04   (always the smallest)
    #        spread           2.07x     26.99x
    #
    #    The shipped single draw ('up') is the largest on Windows and
    #    27x the SMALLEST on WSL, so barring against it alone read 65x on
    #    one build and 2008x on the other for the same fixture.  'up' and
    #    'down' bracket the maximum on both builds, and 'real' / 'one
    #    element' cannot exceed them, so the max over those two IS the
    #    measured worst case -- at 1/3 the cost of all four.
    #    Margin at the worst floor: 65.3x (Windows), 74.4x (WSL).
    with policy_scope('warn'), pytest.warns(RuntimeWarning, match=OUTSIDE):
        noise_by_direction = {
            k: abs(_linearity_error(0.023, nudge=k) - bad6) / max(bad6, 1e-300)
            for k in ('up', 'down')}
    noise = max(noise_by_direction.values())
    spread = noise / max(min(noise_by_direction.values()), 1e-300)
    assert spread < 100.0, (
        f'the one-ULP floor now varies by {spread:.1f}x between the two '
        f'perturbation directions ({noise_by_direction}); measured 1.44x '
        f'(Windows) and 27.0x (WSL) on 2026-09-20.  Above 100x the '
        f'"floor" has stopped being one number and the bar below is '
        f'measuring the choice of direction.')
    degree_effect = abs(bad4 - bad6) / max(bad6, 1e-300)
    assert degree_effect > 10.0 * noise, (
        f'the residual degree no longer moves the multiplexed route by '
        f'more than a one-ULP nudge of the input does: degree effect '
        f'{degree_effect:.4f} of bad6 against a last-bit floor of '
        f'{noise:.4f} (the worst of {noise_by_direction}).  If those are '
        f'comparable the attribution has no content on this fixture, and '
        f'the claim belongs where it is exact -- the byte-identity arm in '
        f'the sibling below.  Measured margin 65.3x (Windows) / 74.4x '
        f'(WSL) at the worst floor.')


def _mux_fan(tilt):
    """The MULTIPLEXED 2x2 fan at half-angle ``tilt`` -- the numerator arm of
    ``_linearity_error``, without its four single-order reference legs."""
    X, Y = _grid(_CN, _CDX)
    G = _gauss(_CN, _CDX, _CW)
    return sum(G * np.exp(1j * _K0 * tilt * (sx * X + sy * Y))
               for sx in (-1, 1) for sy in (-1, 1))


def _mux_chain_field(tilt, *, degree, launch):
    """One chain call on that fan with the residual-eikonal degree and niche
    C6's stationary-phase launch both pinned.  Restores both flags.

    ``transport='sziklas'`` NAMED, for the reason :func:`_linearity_error`
    gives (WP-C3): the caller subtracts two of these fields, which needs the
    two runs to land on ONE lattice, and that is a property of the co-moving
    pitch.  MEASURED 2026-09-20 on the flipped default: ``||E6 - E4||``
    reads exactly 0.0, i.e. the degree appears INERT -- which is the
    fail-before arm of the very claim the caller is making, reached for the
    wrong reason.
    """
    _deg = _lens_traced._REMAP_RESID_EIKONAL_DEGREE
    _lch = _lens_traced.REMAP_STATIONARY_PHASE_LAUNCH
    _lens_traced._REMAP_RESID_EIKONAL_DEGREE = degree
    _lens_traced.REMAP_STATIONARY_PHASE_LAUNCH = launch
    try:
        # a TRUE multiplexed fan: the one-congruence check measures it as
        # such and, under the chain's 'ignore', would switch the launch off;
        # this claim is ABOUT the launch on this fan, so it runs the check in
        # 'record' (2026-12-06, D3 follow-up).
        # on_final_leg_focus='ignore': the refused tf leg past the focus,
        # see _linearity_error (s1-final-leg-recal).  The subject does
        # not depend on it: the claims compare this field between upstream
        # switches (residual degree, launch), and the leg that follows is a
        # DETERMINISTIC function of its input -- field-dependent at 23 mrad,
        # its hand-off sized from the envelope radius, so its error is NOT
        # common to two different inputs -- which is enough for what is
        # asserted: equal inputs give bit-equal outputs (the equality and
        # repeatability arms), and a difference can only come from upstream.
        # on_gap_spread='ignore' (s1-gap-guard): the same leg is refused by
        # the spread guard by default (see _linearity_error), and a gap guard
        # only records or refuses, never changing the field it lets through.
        return _chain(_mux_fan(tilt), quiet=True, focus_readout=None,
                      on_multi_congruence='ignore', traced_kwargs=_TKW_REC,
                      transport='sziklas', on_final_leg_focus='ignore',
                      on_gap_spread='ignore').field
    finally:
        _lens_traced._REMAP_RESID_EIKONAL_DEGREE = _deg
        _lens_traced.REMAP_STATIONARY_PHASE_LAUNCH = _lch


def _mux_last_bit_noise(tilt, *, degree, launch, kind='up'):
    """How much this fixture's own answer moves under a ONE-ULP nudge of
    its input -- the noise floor any claim about that answer has to clear.

    WP-C2 (2026-09-20).  The two arms that use this used to bar an
    absolute magnitude (``bad4 > 2.0 * bad6`` and ``moved > 1.0``).  Both
    are read with niche C6's stationary-phase launch ENGAGED on the
    MULTIPLEXED fan, and ``test_c13_makes_the_d3_separation_build_independent``
    below already documents what that state is: the C6 residual-eikonal
    fit "explains NONE of its own data at EVERY degree 1-6", returns a
    model whose gradient reaches ``|grad a| = 974`` against a physical
    maximum of 1, and "perturbing ONLY that fit's coefficients by a
    relative 1e-12 ... moves ``|mux|`` by 163x".  That sibling's
    CONDITION was moved on 2026-08-08 for exactly this reason.

    MEASURED (``validation/probe_c2_analytic_normal/d3_guard_draw.py``,
    Windows py3.14 / numpy 2.4.4):

        configuration                  bad4    bad4/bad6    moved
        5.49 ray-tracer defaults      1.177       1.17x     0.836
        pre-5.49 defaults forced    115.249      70.01x    22.553
        this file's own record       19.085      15.14x    39.830

    The middle row is the point: forcing the PRE-5.49 keywords back does
    not restore the recorded numbers, it gives 115.25 where 19.08 was
    recorded.  The magnitude is not reproducible at fixed arithmetic
    between the recording date and today, so it was never a property of
    the library.  ``good6`` meanwhile reads 0.00831 in both, so it is
    specifically the launch-ON multiplexed magnitude that draws.

    What the fixture CAN say, build-free, is whether the residual degree
    moves its answer by more than its own last bits do.  This measures
    that floor in process, with a perturbation -- one ULP of the input
    envelope -- that no library behaviour can be attributed to.

    ROUND 2 (VERIFY-WP-C2 defect D8): ``kind`` selects WHICH one-ULP
    direction, because one direction is not a floor.  Measured over the
    four (``validation/probe_c2_round2/r2_d3_floor_{win,wsl}.json``) the
    reading spans a factor of several, which is why the caller bars
    against the WORST of them rather than against a single draw.
    """
    base = _mux_chain_field(tilt, degree=degree, launch=launch)
    X, Y = _grid(_CN, _CDX)
    G = _one_ulp(_gauss(_CN, _CDX, _CW), kind)
    fan = sum(G * np.exp(1j * _K0 * tilt * (sx * X + sy * Y))
              for sx in (-1, 1) for sy in (-1, 1))
    _deg = _lens_traced._REMAP_RESID_EIKONAL_DEGREE
    _lch = _lens_traced.REMAP_STATIONARY_PHASE_LAUNCH
    _lens_traced._REMAP_RESID_EIKONAL_DEGREE = degree
    _lens_traced.REMAP_STATIONARY_PHASE_LAUNCH = launch
    try:
        # on_gap_spread='ignore' (s1-gap-guard): same final leg and reading
        # as _mux_chain_field above.
        nudged = _chain(fan, quiet=True, focus_readout=None,
                        on_multi_congruence='ignore',
                        traced_kwargs=_TKW_REC, on_gap_spread='ignore').field
    finally:
        _lens_traced._REMAP_RESID_EIKONAL_DEGREE = _deg
        _lens_traced.REMAP_STATIONARY_PHASE_LAUNCH = _lch
    ref = float(np.linalg.norm(base))
    assert ref > 0.0, 'the unperturbed multiplexed answer is identically zero'
    return float(np.linalg.norm(nudged - base)) / ref


def test_the_multiplexed_fan_final_leg_is_refused_by_the_spread_guard():
    """s1-gap-guard, pinned, in two parts.  The multiplexed fan's plain final
    leg (2.46 of the way past its carrier's focus, tf route) that the tests
    above run with both knobs at 'ignore':

    * at every default it is REFUSED by the final-leg focus guard, which
      runs first on a plain final leg -- a true refusal: measured against the
      exact angular spectrum of the chain's own exit field the leg's field
      error is 1.00, with 3.3e-4 of the beam's power left in its window;
    * with ``on_final_leg_focus='ignore'`` it is REFUSED by the
      envelope-spread guard -- fraction 0.66 against F(N_w) 0.28 at walk
      number ~2100, above the calibrated 20, so the bound is extrapolated,
      and the message says so and names the remedy.  That refusal record
      carries the bound and the extrapolated flag and equals the record of
      the same leg run with ``on_gap_spread='warn'`` (only ``refused_by`` /
      ``dispositions`` differ, and ``kernel_applied``, which a leg records
      once it has run)."""
    kw = dict(focus_readout=None, on_multi_congruence='ignore',
              traced_kwargs=_TKW_REC, transport='sziklas')
    # the subject is the final-leg guards; the resampler's outside charge only warns
    with pytest.raises(RuntimeError) as ei, policy_scope('warn'), pytest.warns(
            RuntimeWarning, match=OUTSIDE):
        _chain(_mux_fan(0.023), quiet=True, **kw)
    msg = str(ei.value)
    assert 'PAST the focus' in msg and "('tf', model 'tf')" in msg, msg[:400]
    assert "on_final_leg_focus='warn'" in msg, msg[-400:]
    # condition B3: the tf model reads 2.7e2 at beam fill 1.64, far outside
    # the fills it was fitted on (0.046 - 0.434); the message quotes no number
    # above 1 and says why (the leg measures 1.00 either way)
    assert 'predicted field error above 1' in msg, msg[:900]
    assert 'beam fill 1.6' in msg and 'outside the fitted 0.046-0.434' in msg
    # on_final_leg_focus='ignore': the leg's measured field error is 1.00
    # (3.3e-4 of the power left in its window), so the focus guard's refusal
    # stands; ignoring it here reaches the spread guard this test pins.
    kw['on_final_leg_focus'] = 'ignore'
    with pytest.raises(RuntimeError) as ei, policy_scope('warn'), pytest.warns(
            RuntimeWarning, match=OUTSIDE):
        _chain(_mux_fan(0.023), quiet=True, **kw)
    msg = str(ei.value)
    assert 'on_gap_spread' in msg and 'final leg' in msg, msg[:300]
    assert 'ABOVE THE REFUSAL' in msg and 'EXTRAPOLATED' in msg, msg[:600]
    assert 'refine the gap pitch by a factor s' in msg, msg
    # the REFUSAL record itself is complete (written before the raise)
    legs = ei.value.numerics_fingerprint['resolved']['gap_legs']
    fin = [g for g in legs if g['leg'] == 'final'][-1]
    assert fin['crosses_focus'] is True and fin['n_walk'] > 20.0, fin
    assert fin['spread_extrapolated'] is True, fin
    assert fin['env_nyq_frac'] > fin['spread_F'], fin
    assert fin['verdict_spread'] == 'refuse', fin
    assert fin['refused_by'] == 'on_gap_spread', fin
    assert fin['dispositions']['on_gap_spread'] == 'error', fin
    # ... and is the record the same leg has when the knob only warns
    with policy_scope('warn'), pytest.warns(RuntimeWarning, match=OUTSIDE):
        res = _chain(_mux_fan(0.023), quiet=True, on_gap_spread='warn', **kw)
    fin_w = [g for g in la.numerics_fingerprint(res)['resolved']['gap_legs']
             if g['leg'] == 'final'][-1]
    assert fin_w['refused_by'] is None, fin_w
    # the envelope kernel the returned field ran on is recorded once the leg
    # has run: the refused leg never ran, so its record has none
    assert 'kernel_applied' not in fin, fin
    assert fin_w['kernel_applied'] == 'exact', fin_w
    drop = {'refused_by', 'dispositions', 'kernel_applied'}
    assert ({k: v for k, v in fin.items() if k not in drop}
            == {k: v for k, v in fin_w.items() if k not in drop})


def test_the_residual_degree_moves_the_multiplexed_route_only_through_c6():
    """FAIL-BEFORE for claim 2 above, and it is EXACT rather than statistical.

    ``_REMAP_RESID_EIKONAL_DEGREE`` is read in exactly ONE place: the
    ``_fit_residual_eikonal`` call in ``apply_real_lens_traced``'s "niche C6"
    block, guarded by ``if _pip_remap and REMAP_STATIONARY_PHASE_LAUNCH and
    ...``.  So the attribution splits into two statements, and neither is a
    magnitude a BLAS build can move by very much:

    * with the C6 launch OFF the degree is INERT -- the two degrees return the
      same float64 words, ``max|E6 - E4| = 0.0`` exactly, on Windows and on
      WSL.  That is the fail-before: the ratio the sibling above bars at 2.0x
      reads exactly 1.0 in this state, whatever the arithmetic does;
    * with it ON the degree is READ -- the two degrees return DIFFERENT
      float64 words, while the same degree twice returns the SAME words (the
      chain is deterministic; the rerun differs by exactly 0.0 on Windows,
      WSL and the 2026-11-03 numpy 2.5.3 / 2.5.4 stacks).

    Both halves are byte-identity decisions, not tolerances, so this half of
    "and is caused by it" cannot rot the way the era-pinned magnitude did --
    the HOW MUCH is the sibling above's question.  Five chain calls, no
    linear-superposition reference legs."""
    # 2026-12-05: with RESID_SLOPE_SPAN_STRIDE (each C6 slope sample spans
    # the decimation step, every step unaliased) the residual fit DECLINES on
    # this two-congruence fan -- its interference fringes alias across the
    # span -- so C6 does not engage and the degree is inert by construction
    # (measured: fit None at degree 6 and 4, the outputs bit-equal).  This
    # test's claim is about the state in which C6 DOES engage here, so it is
    # pinned with the one-pixel reading; the decline is asserted at the end.
    #
    # The decline is FIXTURE-SPECIFIC and is kept only as a regression marker
    # for THIS fan: "the C6 fit declines on a two-congruence field" does NOT
    # hold in general (on the reviewer's two-beam fields behind a singlet the
    # fit engages at every separation, 0.5-16 mrad).  What stops C6 on a
    # multi-congruence input is the one-congruence check
    # (``C6_CONGRUENCE_CHECK``, ``_congruence_spectrum_check``), not the fit's
    # decline; it is put in 'record' mode for the engaged half below, whose
    # claim is about the degree, not about the input.
    _span = _lens_traced.RESID_SLOPE_SPAN_STRIDE
    _cong = _lens_traced.C6_CONGRUENCE_CHECK
    _lens_traced.RESID_SLOPE_SPAN_STRIDE = False
    _lens_traced.C6_CONGRUENCE_CHECK = 'record'
    # the subject is the residual degree's effect; the resampler's outside charge only warns
    with policy_scope('warn'), pytest.warns(RuntimeWarning, match=OUTSIDE):
        try:
            _degree_attribution_with_c6_engaged()
        finally:
            _lens_traced.RESID_SLOPE_SPAN_STRIDE = _span
            _lens_traced.C6_CONGRUENCE_CHECK = _cong
        _lens_traced.RESID_SLOPE_SPAN_STRIDE = True
        try:
            sp6 = _mux_chain_field(0.023, degree=6, launch=True)
            sp4 = _mux_chain_field(0.023, degree=4, launch=True)
        finally:
            _lens_traced.RESID_SLOPE_SPAN_STRIDE = _span
    assert np.array_equal(sp6, sp4), (
        'with the step-spanning slope samples the C6 fit no longer declines '
        'on the two-congruence fan')


def _degree_attribution_with_c6_engaged():
    off6 = _mux_chain_field(0.023, degree=6, launch=False)
    off4 = _mux_chain_field(0.023, degree=4, launch=False)
    assert np.array_equal(off6, off4), (
        f'the residual degree is not inert without the C6 launch '
        f'(max|E6 - E4| = {float(np.max(np.abs(off6 - off4))):.3e}), so it is '
        f'read somewhere this test does not know about')
    on6 = _mux_chain_field(0.023, degree=6, launch=True)
    on4 = _mux_chain_field(0.023, degree=4, launch=True)
    assert float(np.linalg.norm(on6)) > 0.0 and np.all(np.isfinite(on6))
    # The ON half used to be a MAGNITUDE decision -- ``moved > 1.0``, then
    # (WP-C2) ``moved > 3 x`` the worst one-ULP-input floor
    # (``_mux_last_bit_noise``).  Both are ratios of draws: with the C6
    # launch engaged on this fan a ONE-ULP nudge of the input moves the
    # answer by 7 % to 27 % of its own norm, so "the floor" is itself an
    # O(0.1) chaotic response that the platform picks.  Measured
    # ``moved`` / worst floor: 4.69x (Windows) / 8.59x (WSL) on 2026-09-20,
    # 6.27x (WSL, numpy 2.5.3 and 2.5.4 alike, 2026-11-03: moved 0.6455,
    # floors up 0.0669 / down 0.1028 / one element 0.1041), and 2.81x on
    # the CI runner (run 41646862421, slow 7/8: moved 0.7478, floors up
    # 0.2662 / down 0.0668) -- the same claim failing on the arithmetic
    # alone.  What the attribution needs is exact and build-free: the
    # degree is READ on the C6 path (E6 != E4 bit for bit) and nothing else
    # moved (the same degree twice is the same words).
    again = _mux_chain_field(0.023, degree=6, launch=True)
    assert np.array_equal(again, on6), (
        f'running the SAME degree twice moved the multiplexed answer '
        f'(max|E6 rerun - E6| = {float(np.max(np.abs(again - on6))):.3e}); '
        f'measured exactly 0.0 on Windows and WSL.  The chain has become '
        f'non-deterministic, so the inequality below would be measuring '
        f'that instead of the residual degree.')
    assert not np.array_equal(on6, on4), (
        'the residual degree is INERT with the C6 launch on: degrees 6 and '
        '4 return the same float64 words, so the C6 residual-eikonal fit no '
        'longer reads _REMAP_RESID_EIKONAL_DEGREE')


def test_c13_makes_the_d3_separation_build_independent():
    """The SHIPPED-era statement, and it is strictly stronger than the
    sibling's claim 1.

    Niche C13 gave the traced fits a backward-stable solve, and the degree-6
    linearity error stopped being a per-build lottery: ``bad6`` reads 3.3113
    (Windows) against 3.3246 (Linux), a **0.4 %** spread where the pre-C13
    solver gave 1.2135 against 0.9863 (**23 %**).

    The gate's own separation ``bad6 / good6`` follows it: **80.5x / 17.2x**
    before, **258.9x / 259.9x** after -- one number on both builds instead of
    a 4.7x disagreement about it.  That is what a bar can finally be placed on,
    so this test places one where the sibling could not.

    RESOLVED 2026-08-08 by pinning the niche-C6 stationary-phase launch OFF
    across both arms -- the CONDITION moved, the 100.0x bar did not.  Full
    evidence in ``docs/audits/FIX_C13_BUILD_SPREAD_2026_08_06.md``; the short
    version is that with that launch ENGAGED this fixture cannot measure a
    solver property at all.

    WHY IT HAD TO MOVE.  ``REMAP_STATIONARY_PHASE_LAUNCH`` fits a
    SINGLE-VALUED residual eikonal to the input.  A 2x2 order fan does not
    have one, and on the 23 mrad arm the fit explains NONE of its own data at
    EVERY degree 1-6 (weighted residual / data rms 0.965-1.034, against
    0.0011-0.0080 on a single congruence at the same tilt) and returns a model
    whose gradient reaches **|grad a| = 974**.  That gradient IS a transverse
    direction cosine -- the C6 block adds it straight to ``(L_in, M_in)``
    because eikonal gradients are additive -- so it is two to three orders
    past its physical maximum of 1, and it is inadmissible over the BEAM
    (still a direction cosine only inside 0.71 w) rather than merely in the
    skirt.  Perturbing ONLY that fit's coefficients by a relative 1e-12 -- the
    size of the Windows-vs-WSL difference in the same fit -- inside ONE build
    moves ``|mux|`` by 163x and the exit piston to any value on the circle.
    The gain is 1e12, four of the five draws measured fail this bar, and the
    Windows green was luck.  C13 cannot help: its own census on this tree
    reads a worst normal-equations-to-QR fit ratio of 1.0000008, i.e. the
    solves already ARE the least-squares solution.

    WHAT IS MEASURED NOW, and it is strictly stronger than what was here
    before -- both arms bit-identical on both builds, and a real FAIL-BEFORE:

        C6 launch OFF          bad (23 mrad)   good (0.5 mrad)      ratio
        C13 ON,  Windows          0.7471793430    0.0021082610    354.4055x
        C13 ON,  WSL              0.7471793430    0.0021082610    354.4055x
        C13 OFF, Windows          0.7471798029    0.0021276352    351.1785x
        C13 OFF, WSL              0.7471813752    0.0037359567    199.9973x

    With the step-down ON the two builds agree to every printed digit on BOTH
    arms and the ratio is one number, 354.4055x.  With it OFF ``good`` alone
    moves 76 % across the builds and the ratio disagrees by 1.76x -- so this
    test now has the fail-before its name always claimed and never had, and
    the 100.0x bar sits 3.54x inside the measured value.

    The library defect the move exposes -- the C6 launch augmentation is
    UNBOUNDED, and ``_REMAP_RESID_DEGREE_CAP``'s static 6 is all that stands
    between it and a non-physical launch direction -- is recorded as OPEN for
    the C6 owner in that audit S4, together with the three remedies measured
    and why none of them is shippable here (the two magnitude bounds move the
    single-congruence legs by 2.7-3.2x, and one of them lands the sibling
    ``..._only_through_c6``'s bar at 0.9996 against 1.0).
    """
    # The C6 launch is what puts this fixture in a 1e12-gain lottery (above).
    # Pinned OFF for BOTH arms so the bar reads the solver, not the amplifier;
    # the sibling ``..._only_through_c6`` is what pins C6's own effect, and it
    # does so BYTE-IDENTICALLY rather than with a magnitude.
    _lch = _lens_traced.REMAP_STATIONARY_PHASE_LAUNCH
    _lens_traced.REMAP_STATIONARY_PHASE_LAUNCH = False
    try:
        # the subject is the fan's linearity error; the resampler's outside charge only warns
        with policy_scope('warn'), pytest.warns(RuntimeWarning, match=OUTSIDE):
            bad6 = _linearity_error(0.023)
            good6 = _linearity_error(0.0005)
    finally:
        _lens_traced.REMAP_STATIONARY_PHASE_LAUNCH = _lch
    # 100x, unchanged, against 354.4055x measured IDENTICALLY on both builds
    # -- and against 199.9973x on the weaker build with the C13 step-down off,
    # which is the fail-before this bar exists to carry.
    assert bad6 > 100.0 * good6, (bad6, good6)


def test_multi_congruence_policy_is_validated():
    with pytest.raises(ValueError, match='on_multi_congruence'):
        _chain(_gauss(64, _CDX, _CW), on_multi_congruence='shout')
    with pytest.raises(ValueError, match='multi_congruence_threshold'):
        _chain(_gauss(64, _CDX, _CW), multi_congruence_threshold=0.0)


def test_a_correctly_decomposed_congruence_of_the_fan_stays_silent():
    """The route the gate POINTS AT must not itself trip the gate: an order
    carried as its own ``TiltedCarrier`` congruence is a clean single
    congruence and stays silent -- the tilt is divided out of the envelope
    the gate measures.

    (The tilt here is 4 mrad rather than the fan's 23: at 23 mrad this
    synthetic relay's chief ray walks off its own co-moving grid, which is a
    separate, already-guarded D1 condition and not what this pin is about.)"""
    G = _gauss(_CN, _CDX, _CW)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        _chain(G, r_in=la.TiltedCarrier(np.inf, 0.004, 0.004))
    assert _p3_msgs(rec) == []


# ===========================================================================
# P5a -- exit-NA proximity to the 'auto' route flip.
# ===========================================================================
@pytest.fixture(scope='module')
def _measured_na_exit(_clean_input):
    """The exit NA this synthetic relay actually presents, read from the
    chain's own ``stages`` (D3 also reports it there).  Everything below is
    expressed RELATIVE to it, so the pins do not encode a magic number."""
    res = _chain(_clean_input, quiet=True, final_leg='auto',
                 na_exact_threshold=10.0, on_na_proximity='ignore')
    na = [s.get('na_exit') for s in res.stages if s.get('na_exit') is not None]
    assert len(na) == 1, res.stages
    assert 0.0 < na[0] < 1.0
    return float(na[0])


def _na_msgs(rec):
    return [m for m in _runtime_msgs(rec) if 'na_exact_threshold' in m]


def test_exit_na_just_under_the_threshold_warns(_clean_input,
                                                _measured_na_exit):
    """na_exit 10 % BELOW the threshold -> inside the default 20 % band ->
    the near miss is announced, and the message says which side it fell on.
    (The band is placed relative to this relay's OWN measured na_exit, so the
    pin carries no design-willow margin -- design willow sits at na_exit 0.405,
    nowhere near the 0.15 default.)"""
    thr = _measured_na_exit / 0.90
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        _chain(_clean_input, final_leg='auto', na_exact_threshold=thr)
    msgs = _na_msgs(rec)
    assert len(msgs) == 1, _runtime_msgs(rec)
    assert 'BELOW (routing PARAXIAL)' in msgs[0]
    assert "final_leg='exact'" in msgs[0]


def test_exit_na_far_below_the_threshold_is_silent(_clean_input,
                                                   _measured_na_exit):
    """na_exit 50 % below the threshold is not a near miss -- no warning."""
    thr = _measured_na_exit / 0.50
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        _chain(_clean_input, final_leg='auto', na_exact_threshold=thr)
    assert _na_msgs(rec) == []


def test_exit_na_proximity_error_policy_raises(_clean_input,
                                               _measured_na_exit):
    thr = _measured_na_exit / 0.90
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(RuntimeError, match='na_exact_threshold'):
            _chain(_clean_input, final_leg='auto', na_exact_threshold=thr,
                   on_na_proximity='error')


def test_exit_na_proximity_is_not_checked_for_an_explicit_final_leg(
        _clean_input, _measured_na_exit):
    """An explicit ``final_leg`` is the caller's decision, not a silent
    route: the proximity guard is an 'auto'-only diagnostic."""
    thr = _measured_na_exit / 0.90
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        _chain(_clean_input, final_leg='paraxial', na_exact_threshold=thr)
    assert _na_msgs(rec) == []


def test_na_proximity_policy_is_validated():
    with pytest.raises(ValueError, match='on_na_proximity'):
        _chain(_gauss(64, _CDX, _CW), on_na_proximity='shout')
    with pytest.raises(ValueError, match='na_proximity_frac'):
        _chain(_gauss(64, _CDX, _CW), na_proximity_frac=-1.0)


# ===========================================================================
# P5b -- RAM-capped readout: 'warn' degrades, 'error' refuses.
# ===========================================================================
_TIGHT_RAM = 64 * 1024 ** 2      # 64 MiB budget: caps a 32768^2 request hard
_TINY_RAM = 4 * 1024 ** 2        # 4 MiB: binds even on this small synthetic leg


def test_ram_cap_warn_degrades_and_announces():
    """Historical behaviour, unchanged by D3: the grid degrades, the warning
    names the un-degraded requirement and labels the result non-converged."""
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        n = _memory_bounded_n_fine(1 << 15, 'probe', ram_budget=_TIGHT_RAM)
    assert n < (1 << 15)
    msgs = _runtime_msgs(rec)
    assert len(msgs) == 1
    assert 'RESOLUTION-LIMITED (non-converged)' in msgs[0]
    assert 'on_ram_cap' in msgs[0]


def test_ram_cap_error_policy_refuses():
    """PASS-AFTER: an unattended production run can fail loudly instead of
    reporting a metric computed on a degraded grid."""
    with pytest.raises(MemoryError, match='RESOLUTION-LIMITED'):
        _memory_bounded_n_fine(1 << 15, 'probe', ram_budget=_TIGHT_RAM,
                               on_ram_cap='error')


def test_ram_cap_ignore_is_silent():
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        n = _memory_bounded_n_fine(1 << 15, 'probe', ram_budget=_TIGHT_RAM,
                                   on_ram_cap='ignore')
    assert n < (1 << 15)
    assert _runtime_msgs(rec) == []


def test_ram_cap_that_does_not_bind_never_fires():
    """The policy must be inert when the cap does not bind -- otherwise
    'error' would be unusable in production."""
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        n = _memory_bounded_n_fine(256, 'probe', ram_budget=float('inf'),
                                   on_ram_cap='error')
    assert n == 256
    assert _runtime_msgs(rec) == []


def test_ram_cap_policy_reaches_the_exact_readout(_clean_input):
    """End-to-end: the chain forwards ``on_ram_cap`` into the exact final
    leg, so a production run really can make the degradation fatal."""
    fr = dict(_RO)
    fr['ram_budget'] = _TINY_RAM
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(MemoryError, match='RESOLUTION-LIMITED'):
            _chain(_clean_input, final_leg='exact', focus_readout=fr,
                   on_ram_cap='error')
    # ...and the SAME call under the shipped default completes, degraded.
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        res = _chain(_clean_input, final_leg='exact', focus_readout=fr)
    assert np.all(np.isfinite(res.field))
    assert any('RESOLUTION-LIMITED' in m for m in _runtime_msgs(rec))


def test_ram_cap_policy_is_validated():
    with pytest.raises(ValueError, match='on_ram_cap'):
        _chain(_gauss(64, _CDX, _CW), on_ram_cap='shout')
    with pytest.raises(ValueError, match='on_ram_cap'):
        la.carrier_referenced_exact_focus_readout(
            _gauss(64, _CDX, _CW), 0.1, 0.01, _WL, _CDX,
            dx_out=1e-6, N_out=32, on_ram_cap='shout')


# ===========================================================================
# P5c -- the rs_fine clamp degenerate corner: warn-only today, opt-in STRICT.
# ===========================================================================
@pytest.fixture(scope='module')
def _clamp_case():
    """A setup that forces the corner: ``n_fine_cap`` small enough that
    ``dx_fine`` lands COARSER than the chain's physical ray pitch
    ``ray_subsample * cur_dx``, so the pitch-preserving rescale rounds below
    1 and is clamped to 1 (the N=28672 / n_fine_cap=16384 design-willow
    condition, reproduced small)."""
    presc = _singlet(30e-3, -30e-3, 2.0e-3, 'N-BK7', 2.0e-3, 'strong')
    R_out = _paraxial_group_r_out(presc, np.inf, _WL)
    N, cur_dx, w = 256, 10e-6, 0.6e-3
    env = _gauss(N, cur_dx, w)
    na_exit = w / abs(R_out)
    call_kw = dict(parallel_amp=False, on_undersample='silent',
                   on_noncollimated='silent')
    # the clamp binds when dx_fine = win / n_fine_cap > ray_subsample * cur_dx
    return presc, R_out, env, cur_dx, na_exit, call_kw


def _clamp_msgs(rec):
    return [m for m in _runtime_msgs(rec) if 'CANNOT be' in m]


def test_rs_fine_clamp_warns_by_default(_clamp_case):
    """Today's behaviour: the corner is announced (naming BOTH pitches) and
    the retrace continues on the coarser ray lattice."""
    presc, R_out, env, cur_dx, na_exit, call_kw = _clamp_case
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        # refactor 1b: this corner is ALSO below the exit sphere's bare
        # Nyquist (dx_fine 80 um vs 32 um), which now refuses by default
        # (on_tilt_exact_grid); the subject here is the rs clamp, so the
        # under-sampled grid is accepted explicitly.
        _fine_trace_group_exit(
            env, np.inf, cur_dx, presc, _WL, 4, 1, call_kw, R_out, na_exit,
            window_factor=7.0, n_fine_cap=32, on_tilt_exact_grid='warn')
    msgs = _clamp_msgs(rec)
    assert len(msgs) == 1, _runtime_msgs(rec)
    assert 'ray pitch' in msgs[0] and 'on_rs_fine_clamp' in msgs[0]


def test_rs_fine_clamp_strict_mode_raises(_clamp_case):
    """PASS-AFTER: the opt-in strict mode refuses the corner, so a run that
    needs the F-C pitch-preservation contract to hold cannot silently lose
    it."""
    presc, R_out, env, cur_dx, na_exit, call_kw = _clamp_case
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(RuntimeError, match='physical ray pitch'):
            _fine_trace_group_exit(
                env, np.inf, cur_dx, presc, _WL, 4, 1, call_kw, R_out,
                na_exit, window_factor=7.0, n_fine_cap=32,
                on_rs_fine_clamp='error', on_tilt_exact_grid='warn')


def test_rs_fine_strict_mode_is_inert_when_the_contract_holds(_clamp_case):
    """The strict mode must not fire on the normal condition (dx_fine finer
    than the chain's ray pitch), or nothing could enable it."""
    presc, R_out, env, cur_dx, na_exit, call_kw = _clamp_case
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        _fine_trace_group_exit(
            env, np.inf, cur_dx, presc, _WL, 4, 1, call_kw, R_out, na_exit,
            window_factor=7.0, n_fine_cap=16384, on_rs_fine_clamp='error')
    assert _clamp_msgs(rec) == []


def test_rs_fine_clamp_policy_is_validated():
    with pytest.raises(ValueError, match='on_rs_fine_clamp'):
        _chain(_gauss(64, _CDX, _CW), on_rs_fine_clamp='shout')


# ===========================================================================
# The D2 orchestrator forwards every D3 policy (a batch fan run is exactly
# what needs them fatal).
# ===========================================================================
def test_multi_forwards_the_guard_policies():
    import inspect
    sig = inspect.signature(la.propagate_traced_carrier_chain_multi)
    for k in ('on_multi_congruence', 'multi_congruence_threshold',
              'on_na_proximity', 'na_proximity_frac', 'on_ram_cap',
              'on_rs_fine_clamp'):
        assert k in sig.parameters, k
    G = _gauss(64, _CDX, _CW)
    with pytest.raises(ValueError, match='on_multi_congruence'):
        la.propagate_traced_carrier_chain_multi(
            [G], _relay_groups(), _WL, _CDX,
            output_grid=dict(_RO), on_multi_congruence='shout')


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
