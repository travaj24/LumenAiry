"""WAVE5-E item E2 -- a durable fail-before for the C8 inverse-support bound at
the SHIPPED decentred-fit order.

WHY THIS FILE EXISTS.  ``test_niche_c7_ray_density_halo_check.py`` and
``test_niche_c8_inverse_support_bound.py`` state
``decentred_fit_poly_order=10`` -- the pre-WP-A26 default -- because that is the
order their 768^2 ``_GHOST`` geometry manufactures its lobe at.  That is the
right layer for those files (the stimulus is stated, not inherited), but it left
nothing exercising the order the library actually ships.  VERIFY-WP-B14 F1
measured that the defect class IS still reachable at the shipped default (ratio
301x at ``alpha=3.0, cx=1.5 mm, z=12 mm`` and 3164x at
``alpha=3.5, cx=1.35 mm, z=13 mm``, 768^2) and declined to turn it into a test,
because a 27-cell neighbourhood around the strongest cell reads ratio 1.00 in 23
of 27 -- the S1/S5 knife edge ``docs/TESTING_STANDARDS.md`` forbids pinning as a
single cell -- and the sweep costs ~14 min.

WHAT WAS SEARCHED (2026-09-15, Windows py3.14.6 / numpy 2.4.4,
``validation/probe_wave5_e/probe_e2_search.py``, per-arm JSON beside it).  A
432-cell sweep over ``alpha`` x ``cx`` x ``z`` x ``fit_radius_beam_factor`` at
``n = 256`` and ``n = 512``, plus four fine scans, asked whether any GEOMETRY
parameter the trip is monotone in exists:

===========================  ============================================
``fit_radius_beam_factor``   1.25 / 1.50 / 2.00 / 2.50 at one cell reads
                             ratio 1.0 / 1793.9 / 1.0 / 1.3
``cx`` (the decentre)        1.30 .. 1.70 mm in 0.10 mm steps reads
                             3.5 / 1.0 / 1793.9 / 1.0 / 170.7
``alpha`` (the aberration)   3.45 / 3.50 / 3.55 reads 1.0 / 1793.9 / 1.0
``n`` (the sampling)         128 / 192 / 256 / 512 / 768 at the cell below
                             reads 1.0 / 1.0 / 12.9 / 490.9 / 1.0
===========================  ============================================

-- none of them is.  Whether the order-16 fit's extrapolated inverse folds back
into the bright beam is a chaotic function of which traced samples the ray grid
happens to contain, which is exactly why F1 refused a single cell.

THE PARAMETER THE EFFECT IS MONOTONE IN is the HALO ANNULUS RADIUS, and it is
monotone for a reason rather than by luck: the C8 bound zeroes exit pixels with
no traced ray behind them, so the further out the annulus sits the larger the
fraction of it outside the traced footprint and the more completely the bound
must empty it.

THE CELL.  Of 216 cells at ``n = 256``, 47 trip in three or more annuli; of
those, the one below is the one that ALSO trips at ``n = 512`` -- i.e. the
cheapest sampling at which the stimulus survives a doubling.  Measured
suppression ``on/off`` per annulus (``validation/probe_wave5_e/
e2_radius_nstable_win32_314.json``):

    r >     2.0 w   2.5 w   3.0 w   3.5 w   4.0 w   4.5 w   5.0 w
    n=256   0.596   0.596   7.7e-2  9.0e-3  9.0e-3  2.4e-5  1.8e-7
    n=512   0.216   2.3e-2  2.0e-3  1.7e-4  1.3e-5  1.0e-6  7.5e-8

so five of the seven rungs clear 10x at 256 and **six of seven** do at 512 (the
2.0 w rung reads 0.216, i.e. 4.63x, which is below this file's own ``_TRIP``;
corrected 2026-09-19, VERIFY-WAVE5-E D5 -- the sentence used to say seven of
seven and contradicted the table printed three lines above it).  All seven
rungs are monotone at both samplings.  The pin requires
:data:`_REQUIRED_TRIPS` of them, not seven, and the 256^2 pair costs ~2 s
against the ~14 min the 768^2 sweep took.  The geometry is the ``_GHOST``
optic re-sampled onto 256 cells over the same 19.2 mm physical extent.

NOTHING HERE STATES A FIT ORDER.  The calls run at whatever
``lumenairy.elements._lens_traced._DECENTRED_FIT_POLY_ORDER`` ships, which is
the point of the file.  If a future re-derivation of that default makes the
class unreachable, the premise gate says so with every candidate's reading --
AND first proves the bound is not simply dead, by re-running the published
order-10 ``_GHOST`` control, which must still read 51.5x.

2026-12-06 -- THE SLOPE SAMPLER MOVED AND TOOK THE STIMULUS WITH IT.  The
step-spanning residual slope samples (``RESID_SLOPE_SPAN_STRIDE``, default
True since the stationary-phase-launch fix) changed which traced samples the
order-16 fit sees, and with them every candidate below stopped tripping.
Readings at the shipped settings, ``n = 256`` (suppression ``on/off`` per rung,
2.0 w .. 5.0 w), and with the slope sampler set back to one pixel:

  ===========================  =====================  ======================
  candidate                    shipped (span on)      span off (one pixel)
  ===========================  =====================  ======================
  a3.0 cx1.25 z12 frbf2.0      1 rung (5.0 w, 323x)   0 rungs
  a3.5 cx1.50 z12 frbf1.5      0 rungs                7 rungs, 10.6x flat
  a3.5 cx1.70 z12 frbf1.5      0 rungs                0 rungs
  a3.5 cx1.50 z12 frbf1.6      0 rungs                6 rungs, 8.5x..1.6e4x
  ===========================  =====================  ======================

and at ``n = 512`` none of the four trips under either sampler.  The trip was
always a chaotic function of the traced sample set (the table above this one
says so), and the sampler change re-rolled it; the ladder at the shipped
settings is therefore not reachable on these cells, which is what the
premise gate correctly reported (4 skips).  Rather than leave the bound
untested at the shipped order, the ladder now STATES its stimulus: the fit
order is still the shipped one, but the slope sampler is set to the one-pixel
reading (``_STIMULUS_SPAN = False``) on the candidate that gives a monotone
six-rung ladder.  The n-doubling arm, which no candidate can reach under
either sampler, is replaced by the bound's other side -- a well-behaved beam,
at the SHIPPED settings, must come back bit-identical with the bound on.
"""
from __future__ import annotations

import contextlib
import warnings

import numpy as np
import pytest

import lumenairy as la
from lumenairy.elements import _lens_traced as LT

_WL = 1.31e-6
_K0 = 2.0 * np.pi / _WL

#: The C8 ``_GHOST`` optic at its own 768-cell sampling.  Used ONLY by the
#: order-10 control on the skip path.
_GHOST = dict(n=768, dx=25e-6, w=1.5e-3, rc=-0.15, alpha=5.0,
              r1=150e-3, r2=-150e-3, th=4e-3, z=6e-3, ap=18e-3)

#: The same optic re-sampled onto ``_N`` cells over the SAME 19.2 mm extent --
#: the same optic and the same halo annulus, one third of the sampling.
_N = 256
_BASE = dict(_GHOST)
_BASE['n'] = _N
_BASE['dx'] = (_GHOST['n'] * _GHOST['dx']) / _N

#: Candidate stimuli at the SHIPPED default fit order, with the residual slope
#: sampler at :data:`_STIMULUS_SPAN`.  The list is a LADDER, not a pin: the
#: first candidate that reaches the bar is used and the rest are not
#: evaluated.  Readings 2026-12-06 at n = 256 with the one-pixel sampler (the
#: 2026-09-15 readings, taken before the step-spanning sampler, are in the
#: header): 6 rungs (8.5x .. 1.6e4x, monotone), 7 rungs (10.6x flat), 0, 0.
_CANDIDATES = (
    dict(alpha=3.5, cx=1.50e-3, z=12e-3, frbf=1.6),
    dict(alpha=3.5, cx=1.50e-3, z=12e-3, frbf=1.5),
    dict(alpha=3.0, cx=1.25e-3, z=12e-3, frbf=2.0),
    dict(alpha=3.5, cx=1.70e-3, z=12e-3, frbf=1.5),
)

#: The residual slope sampler the ladder runs at: False = the one-pixel
#: reading (``RESID_SLOPE_SPAN_STRIDE = False``).  STATED, not inherited: at
#: the shipped step-spanning sampler none of the candidates reaches the bar
#: (header table), so the stimulus is manufactured with the older sampler and
#: the BOUND is then exercised at the shipped fit order.  Nothing else is
#: changed.
_STIMULUS_SPAN = False

#: Well-behaved beams for the inert arm, run at the SHIPPED settings
#: (step-spanning sampler): every exit pixel the beam lights has traced data
#: behind it, so the bound must remove nothing.  Measured 2026-12-06: the
#: bound-on field equals the bound-off field exactly (max difference 0.0,
#: power change 0.0) on all of them.
_INERT = (
    dict(alpha=0.0, cx=0.0, z=12e-3, frbf=2.0),
    dict(alpha=1.0, cx=0.0, z=12e-3, frbf=2.0),
    dict(alpha=0.5, cx=1.25e-3, z=12e-3, frbf=2.0),
)

#: The ladder's free parameter: the inner radius of the halo annulus, in input
#: beam widths.  Seven rungs; :data:`_REQUIRED_TRIPS` must trip for the pin to
#: be a ladder.
_FACTORS = (2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0)

#: HOW MANY of the seven rungs the pin actually requires -- ONE number, read
#: by the stimulus gate and by the two fail-before assertions alike, so the
#: premise and the claim cannot drift apart (VERIFY-WAVE5-E D5).  Three, not
#: seven: a single cell is the S1/S5 shape ``docs/TESTING_STANDARDS.md``
#: forbids, and the measured ladders clear the bar in 5 of 7 rungs at n = 256
#: and 6 of 7 at n = 512, so three leaves two rungs of margin at the sampling
#: the pin runs at and three at the doubling.
_REQUIRED_TRIPS = 3

#: THE BAR.  A rung TRIPS when the bound removes a factor of 10 of amplitude
#: from the annulus.  Gap below: where the bound is inert the annulus MAXIMUM
#: is an untouched pixel, so the inert reading is exactly 1.0 and not
#: 1.0000001 -- every one of the 385 inert cells of the 432-cell sweep reads
#: exactly 1.0.  (Corrected 2026-09-19, VERIFY-WAVE5-E D7: this used to say
#: "the two FIELDS are BIT-IDENTICAL", which is not what an inert cell reads
#: -- an inert cell of the verifier's own, alpha = 3.0, cx = 1.40 mm,
#: z = 12 mm, frbf = 2.0, n = 256, moved total power by 3e-16 relative on
#: Windows and 3.3e-14 on WSL while all four annuli still read exactly 1.0.
#: The weaker statement about the maximum is the true one, and it is the one
#: the bar rests on.)  Gap above: the weakest tripping rung of the cell this
#: file selects reads 12.9x at n = 256 and 490.9x at n = 512.  So the bar sits
#: one decade above an exact identity and 1.3x to 49x below the signal.
_TRIP = 10.0

#: The published order-10 control on the ``_GHOST`` geometry: the bound removes
#: 4.594672922387141e-02 -> 8.913411901995892e-04, ratio 51.5478.  Reproduced
#: bit-for-bit by VERIFY-WP-B14 in three separate ``git archive`` trees and
#: again here on 2026-09-15 (4.595e-02 / 8.913e-04, 51.5).  Run only on the
#: skip path, to tell "the stimulus moved" from "the bound is dead".
_CONTROL_TRIP = 10.0

#: The complex resampler's verdict on the stimulus's read: site and cause.
_ALIASED = (r'^apply_real_lens_traced: the complex residual is under-resolved'
            r'(?s:.*)Most of it is content above(?s:.*)in the SAMPLES themselves')


def _flat():
    return {'radius': np.inf, 'glass_before': 'air', 'glass_after': 'air',
            'conic': 0.0, 'radius_y': None, 'conic_y': None,
            'aspheric_coeffs': None, 'aspheric_coeffs_y': None}


def _surf(r, gb, ga):
    d = _flat()
    d['radius'], d['glass_before'], d['glass_after'] = r, gb, ga
    return d


def _singlet(s, glass='N-BK7'):
    return {'name': 'wave5e_c8', 'aperture_diameter': s['ap'],
            'surfaces': [_surf(s['r1'], 'air', glass),
                         _surf(s['r2'], glass, 'air'), _flat()],
            'thicknesses': [s['th'], s['z']]}


def _field(s, cx):
    """Gaussian on a converging carrier sphere plus an ``alpha (r/w)^4``
    residual -- the construction the C6, C7 and C8 fixtures all use."""
    n, dx, w, rc, alpha = s['n'], s['dx'], s['w'], s['rc'], s['alpha']
    ax = (np.arange(n) - n // 2) * dx
    X, Y = np.meshgrid(ax, ax)
    sg = 1.0 if rc > 0 else -1.0
    rho = np.sqrt((X - cx) ** 2 + Y ** 2 + rc * rc)
    Wc = sg * (rho - abs(rc))
    r2 = (X - cx) ** 2 + Y ** 2
    a = (alpha / _K0) * (r2 / (w * w)) ** 2
    return (np.exp(-r2 / (w * w))
            * np.exp(1j * _K0 * (Wc + a))).astype(np.complex128)


def _call(s, *, bound, cx, frbf, order=None, span=None, on_resample=None):
    """One element call, at the SHIPPED default fit order unless ``order`` is
    given (only the control passes one), and at the shipped residual slope
    sampler unless ``span`` is given (the ladder passes
    :data:`_STIMULUS_SPAN`)."""
    E = _field(s, cx)
    presc = _singlet(s)
    old = (LT.REMAP_STATIONARY_PHASE_LAUNCH,
           LT.REMAP_STATIONARY_PHASE_FIT_GUARD,
           LT.REMAP_INVERSE_SUPPORT_BOUND,
           LT.RESID_SLOPE_SPAN_STRIDE)
    LT.REMAP_STATIONARY_PHASE_LAUNCH = True
    LT.REMAP_STATIONARY_PHASE_FIT_GUARD = True
    LT.REMAP_INVERSE_SUPPORT_BOUND = bool(bound)
    if span is not None:
        LT.RESID_SLOPE_SPAN_STRIDE = bool(span)
    kw = dict(wavelength=_WL, amplitude_model='ray_density',
              preserve_input_phase='remap', remap_sampling='full',
              parallel_amp=False, on_undersample='silent',
              on_noncollimated='silent', on_aperture_beam='silent',
              ray_subsample=4, fit_radius_beam_factor=float(frbf),
              dx=s['dx'],
              # on_poly_fit_residual='ignore' (refactor 1b fit-residual
              # guard): the manufactured-light STIMULUS is a map that misses
              # -- the consumed inverse map reads 0.116 waves rms against the
              # element's own trace (forward fit ~0.1), so the default refuses
              # it; the subject here is the C8 bound acting on that light.
              on_poly_fit_residual='ignore',
              # on_input_sampling='ignore' (refactor 1b input-sampling
              # guard): the alpha (r/w)^4 residual outruns the 256-cell grid
              # in the far wings (0.96 % of the input power at advances
              # >= 0.5 pi rad/px at the first candidate, 1.4 % at the
              # others), which the default refuses; the subject here is the
              # bound, not that input.
              on_input_sampling='ignore',
              # the stimulus is a decentred beam with 3 rad of (r/w)^4 whose
              # residual the C6 fit cannot follow; the one-congruence check
              # can trip on it (and there C6 IS worse: 0.985 vs 0.400 off on
              # the 2026-12-06 review fixture), but this file's claim is about
              # the C8 bound WITH the launch engaged, so the check records.
              _c6_congruence_policy='record', on_resample=on_resample)
    if order is not None:
        kw['decentred_fit_poly_order'] = int(order)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            warnings.filterwarnings('always', message='.*the complex residual is under-resolved')
            return np.asarray(la.apply_real_lens_traced(
                E, prescription=presc, carrier=s['rc'], **kw))
    finally:
        (LT.REMAP_STATIONARY_PHASE_LAUNCH,
         LT.REMAP_STATIONARY_PHASE_FIT_GUARD,
         LT.REMAP_INVERSE_SUPPORT_BOUND,
         LT.RESID_SLOPE_SPAN_STRIDE) = old


def _radii(s, cx):
    ax = (np.arange(s['n']) - s['n'] // 2) * s['dx']
    X, Y = np.meshgrid(ax, ax)
    return np.hypot(X - cx, Y)


def _ladder(Foff, Fon, s, cx):
    """``(factor, off, on, suppression)`` per annulus, each amplitude
    normalised by its OWN field's peak so the ladder reads a shape, not a
    scale."""
    R = _radii(s, cx)
    aoff, aon = np.abs(Foff), np.abs(Fon)
    poff = float(aoff.max()) or 1.0
    pon = float(aon.max()) or 1.0
    rows = []
    for f in _FACTORS:
        m = R > f * s['w']
        if not m.any():
            continue
        o = float(aoff[m].max()) / poff
        b = float(aon[m].max()) / pon
        rows.append((f, o, b, (b / o) if o > 0.0 else 1.0))
    return rows


def _evaluate(cand, n=_N, span=_STIMULUS_SPAN, on_resample=None):
    s = dict(_BASE)
    s['n'] = int(n)
    s['dx'] = (_GHOST['n'] * _GHOST['dx']) / float(n)
    s['alpha'], s['z'] = cand['alpha'], cand['z']
    Foff = _call(s, bound=False, cx=cand['cx'], frbf=cand['frbf'], span=span,
                 on_resample=on_resample)
    Fon = _call(s, bound=True, cx=cand['cx'], frbf=cand['frbf'], span=span,
                on_resample=on_resample)
    rows = _ladder(Foff, Fon, s, cand['cx'])
    # A rung the bound empties COMPLETELY reads suppression exactly 0.0, which
    # is the strongest evidence the ladder can produce -- not a miss.  The old
    # predicate (``r[3] > 0.0 and 1.0 / r[3] >= _TRIP``) discarded it, while
    # ``_fmt`` and ``_require`` both read the same 0.0 as ``inf``; the file
    # contradicted itself and a live stimulus could be turned into a skip
    # (VERIFY-WAVE5-E D4; measured: at n = 256 the 6.50 w and 6.75 w rungs of
    # a wider sweep read on == 0.0 exactly).  ``sup <= 1/_TRIP`` is the same
    # predicate ``_fmt``/``_require`` use, and it counts total removal.
    trips = [r for r in rows if r[3] <= 1.0 / _TRIP]
    return s, Foff, Fon, rows, trips


def _fmt(rows):
    return '\n  '.join(
        'r > %.1f w: off %.4e  on %.4e  ratio %.4g'
        % (f, o, b, (1.0 / sup) if sup > 0 else float('inf'))
        for f, o, b, sup in rows)


@pytest.fixture(scope='module')
def stimulus():
    """The first candidate that reaches the bar, or the reason none did.

    Module-scoped so the ladder is traced ONCE for the whole file: the pair of
    element calls at 256^2 is the entire cost of the first three tests (~2 s on
    the reference build, against ~14 min for the 768^2 sweep F1 ran).
    """
    readings = []
    # the stimulus outruns the 256-cell grid by construction (as the input-sampling waiver says)
    with pytest.warns(RuntimeWarning, match=_ALIASED):
        for cand in _CANDIDATES:
            s, Foff, Fon, rows, trips = _evaluate(cand, on_resample='warn')
            readings.append((cand, rows, len(trips)))
            if len(trips) >= _REQUIRED_TRIPS:
                return {'cand': cand, 's': s, 'Foff': Foff, 'Fon': Fon,
                        'rows': rows, 'trips': trips, 'readings': readings}
    return {'cand': None, 'readings': readings}


def _require(stim):
    """Premise gate.  Before skipping, PROVE the bound is not simply dead."""
    if stim['cand'] is not None:
        return
    Coff = _call(_GHOST, bound=False, cx=0.0, frbf=2.0, order=10)
    Con = _call(_GHOST, bound=True, cx=0.0, frbf=2.0, order=10)
    crows = _ladder(Coff, Con, _GHOST, 0.0)
    cbest = max((1.0 / r[3]) if r[3] > 0 else float('inf') for r in crows)
    assert cbest >= _CONTROL_TRIP, (
        'the C8 support bound removes NOTHING anywhere: the default-order '
        'ladder found no stimulus on %d candidates AND the published order-10 '
        'control on the _GHOST geometry -- which reads 51.5x here and in three '
        'of VERIFY-WP-B14\'s git-archive trees -- reads only %.4g.  That is '
        'the bound being dead, not the stimulus moving, so this is a hard '
        'failure and not a skip.\n  %s'
        % (len(_CANDIDATES), cbest, _fmt(crows)))
    lines = []
    for cand, rows, ntrip in stim['readings']:
        best = max(((1.0 / r[3]) if r[3] > 0 else 1.0) for r in rows) \
            if rows else 1.0
        lines.append(
            'alpha=%.2f cx=%.3f mm z=%.1f mm frbf=%.2f -> %d rungs at >= %gx, '
            'best ratio %.4g'
            % (cand['alpha'], cand['cx'] * 1e3, cand['z'] * 1e3,
               cand['frbf'], ntrip, _TRIP, best))
    pytest.skip(
        'premise absent: the C8 defect class is not reachable at the shipped '
        'decentred_fit_poly_order (%d) with the residual slope sampler at '
        'span=%s on any of the %d candidate stimuli, so there is no '
        'manufactured lobe for the bound to remove and this ladder would '
        'assert nothing.  The bound itself is ALIVE -- the order-10 _GHOST '
        'control reads %.4g against a bar of %g -- so this is the fit (or the '
        'slope sampler) having moved.  Every candidate\'s reading:\n  %s\n'
        'Re-run validation/probe_wave5_e/probe_e2_search.py to find the new '
        'reachable cells and replace _CANDIDATES.'
        % (int(LT._DECENTRED_FIT_POLY_ORDER), _STIMULUS_SPAN,
           len(_CANDIDATES), cbest, _CONTROL_TRIP, '\n  '.join(lines)))


def test_the_bound_removes_manufactured_light_at_the_shipped_fit_order(
        stimulus):
    """THE FAIL-BEFORE, at the order the library ships, as a LADDER.

    At least three annuli must trip -- the bound must remove a factor of
    :data:`_TRIP` of amplitude from each -- so the claim does not rest on the
    single cell VERIFY-WP-B14 F1 rightly refused to pin.  Measured
    2026-12-06 at ``n = 256`` (one-pixel slope sampler, shipped order): 6 of 7
    rungs trip, at 35.5x to 1.6e+04x (the 2.0 w rung reads 8.5x).

    Every number in the message is read at run time, so a build whose ladder is
    shorter says exactly how much shorter.
    """
    _require(stimulus)
    rows, trips, cand = stimulus['rows'], stimulus['trips'], stimulus['cand']
    assert len(trips) >= _REQUIRED_TRIPS, (
        'the default-order ladder must trip in at least %d annuli, not 1 -- a '
        'single cell is the shape TESTING_STANDARDS forbids.  Got %d of %d at '
        'alpha=%.2f cx=%.3f mm z=%.1f mm frbf=%.2f, n=%d:\n  %s'
        % (_REQUIRED_TRIPS, len(trips), len(rows), cand['alpha'],
           cand['cx'] * 1e3, cand['z'] * 1e3, cand['frbf'],
           stimulus['s']['n'], _fmt(rows)))


def test_the_suppression_is_monotone_in_the_annulus_radius(stimulus):
    """THE LADDER'S OWN SHAPE, which is what makes it durable.

    The C8 bound zeroes exit pixels with no traced ray behind them, so the
    further out the annulus the larger the fraction of it outside the traced
    footprint and the more completely the bound must empty it.  The suppression
    ``on/off`` must therefore be non-increasing in the radius -- a property of
    the mechanism, not of the cell.  Measured 2026-12-06: 1.18e-01 ->
    6.34e-05 across seven rungs at ``n = 256``.

    A build that tripped the rungs in a scattered order would pass the
    fail-before above and fail here, which is the point: that would be a
    coincidence, not the bound doing its job.
    """
    _require(stimulus)
    rows = stimulus['rows']
    sup = [r[3] for r in rows]
    assert len(sup) >= _REQUIRED_TRIPS, (
        f'the ladder needs >= {_REQUIRED_TRIPS} rungs; got {len(sup)}')
    # One part in 1e9 of slack -- the round-off of a ratio of two amplitudes
    # read from the same pair of fields, far below the decade a rung moves by.
    bad = [i for i in range(len(sup) - 1) if sup[i + 1] > sup[i] * (1 + 1e-9)]
    assert not bad, (
        'the bound\'s suppression must be non-increasing in the annulus '
        'radius; it rises at rung(s) %s:\n  %s' % (bad, _fmt(rows)))


def test_the_bound_is_subtractive_and_leaves_the_traced_core_alone(stimulus):
    """THE OTHER SIDE, on the same two fields, at no extra cost.

    The bound is a SUBTRACTION and nothing else: it must never raise total
    power, and it must not touch a pixel inside the beam, where every exit cell
    has traced data behind it.  Without this arm the ladder above would also
    pass for a bound that simply zeroed the whole field outside some radius,
    which is not what C8 claims to do.
    """
    _require(stimulus)
    Foff, Fon, s, cand = (stimulus['Foff'], stimulus['Fon'], stimulus['s'],
                          stimulus['cand'])
    p_off = float((np.abs(Foff) ** 2).sum())
    p_on = float((np.abs(Fon) ** 2).sum())
    assert p_on <= p_off * (1.0 + 1e-12), (
        f'the support bound must be power-subtractive; power went '
        f'{p_off!r} -> {p_on!r} ({p_on / p_off - 1.0:.3e} relative)')
    core = _radii(s, cand['cx']) <= s['w']
    assert core.any(), 'premise: the core mask must select pixels'
    d = float(np.max(np.abs(Foff[core] - Fon[core])))
    scale = float(np.abs(Foff[core]).max()) or 1.0
    assert d / scale < 1e-12, (
        f'the support bound must not touch a pixel inside one beam width, '
        f'where every exit cell has traced data behind it; it moved '
        f'{d / scale:.3e} of the core peak')


@pytest.mark.parametrize('cand', _INERT,
                         ids=['a%.1f_cx%.2fmm' % (c['alpha'], c['cx'] * 1e3)
                              for c in _INERT])
def test_the_bound_is_inert_on_a_well_behaved_beam_at_the_shipped_settings(
        cand):
    """THE BOUND'S OTHER SIDE, at the shipped fit order AND the shipped slope
    sampler, with no stated stimulus at all.

    Replaces the n-doubling arm (2026-12-06), which no candidate can reach
    under either slope sampler (header).  The bound zeroes only exit pixels
    with no traced ray behind them; on a beam whose inverse map is well
    behaved every lit pixel has one, so switching the bound on must change
    NOTHING -- not the annulus maxima, not one pixel, not the power.  A bound
    that clipped by radius, or that zeroed the edge of a correctly traced
    footprint, would fail here while still passing the ladder above.
    Measured: max |on - off| = 0.0 and power change 0.0 on all three beams.
    """
    s = dict(_BASE)
    s['alpha'], s['z'] = cand['alpha'], cand['z']
    # the subject is bit-inertness; measured: only the decentred beam's read aliases, and only warns
    with (pytest.warns(RuntimeWarning, match=_ALIASED) if cand['cx'] > 0.0
          else contextlib.nullcontext()):
        Foff = _call(s, bound=False, cx=cand['cx'], frbf=cand['frbf'], on_resample='warn')
        Fon = _call(s, bound=True, cx=cand['cx'], frbf=cand['frbf'], on_resample='warn')
    p_off = float((np.abs(Foff) ** 2).sum())
    assert p_off > 0.0, 'premise: the bound-off field must carry power'
    d = float(np.max(np.abs(Fon - Foff))) / float(np.abs(Foff).max())
    p_on = float((np.abs(Fon) ** 2).sum())
    rows = _ladder(Foff, Fon, s, cand['cx'])
    assert d == 0.0 and p_on == p_off, (
        'the support bound must leave a well-behaved beam untouched at the '
        'shipped settings (alpha=%.2f cx=%.3f mm): max |on - off| = %.3e of '
        'the peak, power %r -> %r\n  %s'
        % (cand['alpha'], cand['cx'] * 1e3, d, p_off, p_on, _fmt(rows)))
