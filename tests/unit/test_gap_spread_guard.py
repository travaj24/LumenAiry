"""The per-leg gap guards of the traced-carrier chain (s1-gap-guard).

* envelope spread: REFUSE when ``env_nyq_frac > F(N_w) = min(0.80, 0.65
  N_w^-0.11)``, WARN above ``0.85 F`` (``on_gap_spread``);
* ``Q_eff``: WARN above 0.05 rad, REFUSE above 0.15 (``on_gap_q_eff``);
* a focus inside an inter-group gap: REFUSE when the entering envelope's rms
  wavefront about its best sphere exceeds 0.03 waves (``on_gap_focus``).

The spread bound is EVIDENCE-BACKED: the calibration table
(``gap_spread_walk_table.json``, from validation/refactor/gap_spread_walk.py)
is committed beside this file and the first two tests re-derive the bound's
margins from it.  Loosening the bound, the warning factor or the limits it
was built on means redoing that calibration.
"""
import json
import os
import warnings

import numpy as np
import pytest

import lumenairy as la
from lumenairy.propagators import carrier as C

LAM = 1.31e-6
_TABLE = os.path.join(os.path.dirname(__file__), 'gap_spread_walk_table.json')
# the limits F was built on, and half of them for the warning
FULL = {'field_relL2': 0.010, 'intensity_relL2': 3e-4, 'wing_rel_L1': 0.05}
HALF = {'field_relL2': 0.005, 'intensity_relL2': 1.5e-4, 'wing_rel_L1': 0.025}


def _table():
    with open(_TABLE) as fh:
        t = json.load(fh)
    cols = t['columns']
    return [dict(zip(cols, r)) for r in t['rows']]


def _largest_passing_fraction(rows, nw, limits):
    """Largest fraction at which every limit holds, on every beam, at walk
    number ``nw``: power-law interpolation between the calibrated fractions
    (0.53 / 0.65 / 0.80); the largest calibrated fraction when all hold."""
    out = []
    for beam in sorted({r['beam'] for r in rows}):
        rr = sorted((r for r in rows if r['beam'] == beam and r['N_w'] == nw),
                    key=lambda r: r['frac_reading'])
        assert len(rr) == 3, (beam, nw)
        f = np.array([r['frac_reading'] for r in rr])
        best = np.inf
        for key, lim in limits.items():
            v = np.array([r[key] for r in rr])
            if v[-1] <= lim:
                fk = f[-1]
            else:
                i = int(np.argmax(v > lim))
                i0 = max(i - 1, 0)
                i1 = i0 + 1
                p = np.log(v[i1] / v[i0]) / np.log(f[i1] / f[i0])
                fk = f[i0] * (lim / v[i0]) ** (1.0 / p)
            best = min(best, fk)
        out.append(best)
    return min(out)


def test_calibration_table_covers_the_bound():
    rows = _table()
    nws = sorted({r['N_w'] for r in rows})
    assert nws[0] <= C._GAP_SPREAD_NW_CALIBRATED[0]
    assert nws[-1] >= C._GAP_SPREAD_NW_CALIBRATED[1]
    assert all(r['skirt_px'] >= 4 for r in rows)      # wing band resolved
    assert max(r['Q_eff'] for r in rows) <= 0.01        # fault A not mixed in


def test_refusal_bound_sits_under_the_measured_passing_fraction():
    """F(N_w) <= the largest fraction meeting field 1.0 %, intensity 3e-4 and
    wing 0.05 at EVERY calibrated walk number."""
    rows = _table()
    for nw in sorted({r['N_w'] for r in rows}):
        fmax = _largest_passing_fraction(rows, nw, FULL)
        assert C._gap_spread_bound(nw) <= fmax, (nw, C._gap_spread_bound(nw),
                                                 fmax)


def test_warning_sits_under_the_half_limit_fraction():
    """0.85 F(N_w) <= the largest fraction meeting HALF those limits at every
    calibrated walk number (the warning is "about half way to the refusal's
    error levels")."""
    rows = _table()
    for nw in sorted({r['N_w'] for r in rows}):
        fhalf = _largest_passing_fraction(rows, nw, HALF)
        assert C._GAP_SPREAD_WARN_FACTOR * C._gap_spread_bound(nw) <= fhalf, \
            (nw, fhalf)


def test_bound_formula_and_constants():
    assert (C._GAP_SPREAD_F0, C._GAP_SPREAD_EXP, C._GAP_SPREAD_CAP,
            C._GAP_SPREAD_WARN_FACTOR) == (0.65, 0.11, 0.80, 0.85)
    assert (C._GAP_Q_EFF_WARN, C._GAP_Q_EFF_REFUSE) == (0.05, 0.15)
    assert C._GAP_FOCUS_WRMS_TOL == 0.03
    assert C._gap_spread_bound(0.05) == 0.80                    # capped
    assert C._gap_spread_bound(1.0) == pytest.approx(0.65)
    assert C._gap_spread_bound(20.0) == pytest.approx(0.65 * 20 ** -0.11)
    assert C._gap_spread_bound(np.inf) == 0.0
    # the design's widest-spread gap: N_w 0.404 -> F 0.718
    assert C._gap_spread_bound(0.404) == pytest.approx(0.7179, abs=5e-4)


def test_refine_factor():
    # under the cap: reading / 0.80 (N_w stays under the cap after refining)
    assert C._gap_spread_refine_factor(0.9, 0.01) == pytest.approx(0.9 / 0.8,
                                                                   rel=1e-9)
    # long step: (reading / F)^(1 / 0.78)
    r, nw = 0.7, 5.0
    s = C._gap_spread_refine_factor(r, nw)
    assert s == pytest.approx((r / C._gap_spread_bound(nw)) ** (1 / 0.78),
                              rel=1e-6)
    assert r / s == pytest.approx(C._gap_spread_bound(nw * s * s), rel=1e-6)
    assert C._gap_spread_refine_factor(0.3, 5.0) == 1.0


def _rec(frac, nw, q=1e-4, crossing=False, wrms=None, applied=True):
    return {'where': 'groups[1] (test)', 'env_nyq_frac': frac, 'n_walk': nw,
            'q_eff': q, 'crosses_focus': crossing, 'w_rms_waves': wrms,
            'guards_applied': applied, 'R_in': -0.02, 'z': 0.01,
            'gap_na': 0.1, 'theta_env': 0.01, 'z_eff': -0.02, 'dx': 3e-5}


def _run_guard(rec, **kw):
    knobs = dict(on_gap_spread='error', on_gap_q_eff='error',
                 on_gap_focus='error')
    knobs.update(kw)
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        C._check_gap_leg(rec, 'fn', knobs['on_gap_spread'],
                         knobs['on_gap_q_eff'], knobs['on_gap_focus'])
    return [str(w.message) for w in wl]


def test_spread_refusal_message_states_what_it_must():
    with pytest.raises(RuntimeError) as ei:
        _run_guard(_rec(0.70, 5.0))
    m = str(ei.value)
    F = C._gap_spread_bound(5.0)
    assert '0.7000' in m and 'N_w' in m and ('%.4f' % F) in m
    assert 'long step' in m and 'ABOVE THE REFUSAL' in m
    assert 'refine the gap pitch by a factor s' in m
    s = C._gap_spread_refine_factor(0.70, 5.0)
    assert ('%.3g' % s) in m
    assert 'LOWER BOUND' in m and 'on_gap_spread' in m
    # review N1: the intensity reading is reported, not a limit of the bound
    assert '3e-4' not in m and 'intensity' not in m
    with pytest.raises(RuntimeError) as ei:
        _run_guard(_rec(0.85, 0.05))
    assert 'short step, capped' in str(ei.value)


def test_spread_warning_band_and_quiet_below():
    F = C._gap_spread_bound(1.0)
    msgs = _run_guard(_rec(0.9 * F, 1.0))
    assert len(msgs) == 1 and 'above the warning' in msgs[0]
    assert _run_guard(_rec(0.84 * F, 1.0)) == []
    # 'warn' turns the refusal into a warning; 'ignore' is silent
    assert len(_run_guard(_rec(1.1 * F, 1.0), on_gap_spread='warn')) == 1
    assert _run_guard(_rec(1.1 * F, 1.0), on_gap_spread='ignore') == []


def test_spread_extrapolated_above_the_calibration():
    rec = _rec(0.5, 40.0)
    with pytest.raises(RuntimeError) as ei:
        _run_guard(rec)
    assert rec['spread_extrapolated'] is True
    assert 'EXTRAPOLATED' in str(ei.value)
    rec = _rec(0.1, 0.05)
    _run_guard(rec)
    assert rec['spread_extrapolated'] is False
    assert rec['spread_regime'] == 'short step, capped'


def test_q_eff_warns_and_refuses():
    msgs = _run_guard(_rec(0.1, 1.0, q=0.06))
    assert len(msgs) == 1 and 'Q_eff' in msgs[0]
    with pytest.raises(RuntimeError, match='on_gap_q_eff'):
        _run_guard(_rec(0.1, 1.0, q=0.2))
    assert _run_guard(_rec(0.1, 1.0, q=0.04)) == []


def test_q_eff_message_states_the_law_as_a_central_estimate():
    with pytest.raises(RuntimeError) as ei:
        _run_guard(_rec(0.1, 1.0, q=0.2))
    msg = ' '.join(str(ei.value).split())
    assert ('a central estimate: measured 0.13-0.34 x Q_eff on smooth, tilted '
            'and collapsed-fit envelopes, 0.20-0.32 x Q_eff on hard-clipped '
            'beams'
            in msg), msg


def test_final_leg_past_the_focus_q_eff_warns_only_above_refusal():
    """On a final leg past its carrier's focus Q_eff never refuses: above
    0.15 it warns (an upper estimate, 2.5x pessimistic on the one crossing leg
    measured), below it stays silent; the spread guard applies in full."""
    rec = _rec(0.1, 1.0, q=0.2)
    rec['q_eff_mode'] = 'crossing final leg'
    msgs = _run_guard(rec)
    assert len(msgs) == 1 and 'PAST the focus' in msgs[0]
    assert 'UPPER ESTIMATE' in msgs[0] and '1.48 %' in msgs[0]
    rec = _rec(0.1, 1.0, q=0.1)
    rec['q_eff_mode'] = 'crossing final leg'
    assert _run_guard(rec) == []
    rec = _rec(1.1 * C._gap_spread_bound(1.0), 1.0, q=0.01)
    rec['q_eff_mode'] = 'crossing final leg'
    with pytest.raises(RuntimeError, match='on_gap_spread'):
        _run_guard(rec)


def test_focus_crossing_gap_q_eff_warns_only_above_refusal():
    """Review N5: an inter-group gap that crosses the focus is judged like a
    final leg past its focus: Q_eff never refuses, it warns above the refusal
    level; the spread guard applies in full and on_gap_focus judges the beam.
    The message names the route the leg takes (the bridge only on the
    Sziklas transfer-function route)."""
    def crossing(frac, q, wrms=0.01, route='tf'):
        rec = _rec(frac, 1.0, q=q, crossing=True, wrms=wrms)
        rec['q_eff_mode'] = 'focus-crossing gap'
        rec['leg_route'] = route
        return rec
    rec = crossing(0.1, 0.2)
    msgs = _run_guard(rec)
    assert len(msgs) == 1 and 'focus-crossing bridge)' in msgs[0], msgs
    assert 'on_gap_q_eff' in msgs[0] and 'UPPER ESTIMATE' in msgs[0]
    assert rec['verdict_q_eff'] == 'warn' and rec['refused_by'] is None
    assert rec['q_eff_refuse_bound'] is None
    msgs = _run_guard(crossing(0.1, 0.2, route='chirp-z'))
    assert len(msgs) == 1, msgs
    assert 'route: Collins chirp-z, no focus-crossing bridge' in msgs[0], msgs
    with pytest.raises(RuntimeError, match='on_gap_focus') as ei:
        _run_guard(crossing(0.1, 0.2, wrms=0.05, route='chirp-z'))
    m = ' '.join(str(ei.value).split())
    assert 'Collins chirp-z route' in m and 'hands the beam over' not in m, m
    assert _run_guard(crossing(0.1, 0.1)) == []
    with pytest.raises(RuntimeError, match='on_gap_spread'):
        _run_guard(crossing(1.1 * C._gap_spread_bound(1.0), 0.2))
    with pytest.raises(RuntimeError, match='on_gap_focus'):
        _run_guard(crossing(0.1, 0.2, wrms=0.05))


def test_gap_leg_scope_marks_a_crossing_inter_group_gap():
    n, dx, w = 128, 10e-6, 0.3e-3
    x = (np.arange(n) - n / 2) * dx
    env = np.exp(-(x[None, :] ** 2 + x[:, None] ** 2) / w ** 2).astype(complex)
    for inter, mode in ((True, 'focus-crossing gap'),
                        (False, 'crossing final leg')):
        rec = C._gap_leg_record('gap', 'g', w, -0.02, 0.03, LAM, dx, 0.01,
                                0.1, True)
        C._gap_leg_scope(rec, env, -0.02, 0.03, LAM, dx, dx, inter_group=inter)
        assert rec['crosses_focus'] is True and rec['q_eff_mode'] == mode
    rec = C._gap_leg_record('gap', 'g', w, -0.05, 0.01, LAM, dx, 0.01, 0.1,
                            True)
    C._gap_leg_scope(rec, env, -0.05, 0.01, LAM, dx, dx, inter_group=True)
    assert rec['crosses_focus'] is False and rec['q_eff_mode'] == 'standard'


def test_the_scope_label_names_the_route_the_leg_takes():
    """A scope label names the route the leg takes (the leg's own decision,
    _collins_leg_plan's form), never another; WHICH guards apply does not
    depend on the route (that is a separate ruling, to be measured)."""
    n, dx, w = 128, 10e-6, 0.3e-3
    x = (np.arange(n) - n / 2) * dx
    env = np.exp(-(x[None, :] ** 2 + x[:, None] ** 2) / w ** 2).astype(complex)
    for route, want in (('tf', 'focus-crossing gap (focus-crossing bridge)'),
                        ('chirp-z', 'focus-crossing gap (Collins chirp-z)')):
        rec = C._gap_leg_record('gap', 'g', w, -0.02, 0.03, LAM, dx, 0.01,
                                0.1, True)
        C._gap_leg_scope(rec, env, -0.02, 0.03, LAM, dx, dx,
                         inter_group=True, route=route)
        assert rec['leg_route'] == route and rec['guard_scope'] == want
        assert rec['guards_applied'] is True
    rec = {'leg': 'final', 'near_focus_landing': True,
           'crosses_focus': False, 'paraxial_readout': False}
    C._gap_leg_route_label(rec, 'chirp-z')
    assert rec['guard_scope'] == 'near-focus landing (Collins chirp-z)'
    assert 'no near-focus bridge' in rec['guard_scope_reason']
    assert 'final-leg focus guard' in rec['guard_scope_reason']
    C._gap_leg_route_label(rec, 'tf')
    assert rec['guard_scope'] == 'near-focus bridge landing'


def test_a_non_finite_reading_marked_as_judged_is_an_internal_error():
    """Only a leg that ends ON its carrier's focus has an infinite z_eff (N_w
    and Q_eff infinite), and _gap_leg_scope never marks such a leg as judged
    by the spread and Q_eff laws.  A record that says otherwise is a defect
    of the caller, raised as one, never read as a pass or a refusal."""
    for nw, q in ((1.0, float('nan')), (float('inf'), float('inf'))):
        with pytest.raises(ValueError, match='internal'):
            _run_guard(_rec(0.1, nw, q=q))


def _scoped(R, z, inter_group, route='chirp-z', leg=None, n=128, dx=10e-6,
            w=0.3e-3):
    """A gap-leg record of a smooth Gaussian envelope (W_rms ~ 0), scoped as
    the chain scopes it."""
    x = (np.arange(n) - n / 2) * dx
    env = np.exp(-(x[None, :] ** 2 + x[:, None] ** 2) / w ** 2).astype(complex)
    leg = leg or ('gap' if inter_group else 'final')
    rec = C._gap_leg_record(leg, 'groups[1] (test)', w, R, z, LAM, dx, 0.01,
                            0.1, True)
    C._gap_leg_scope(rec, env, R, z, LAM, dx, dx, inter_group=inter_group,
                     route=route)
    return rec


def test_an_inter_group_gap_ending_on_the_focus_is_refused_by_gap_focus():
    """R1(a): an inter-group gap that ends exactly on its carrier's focus
    (R + z == 0) is outside every gap law (z_eff and N_w infinite; the spread
    bound reads F(inf) = 0): the spread and Q_eff guards do not apply, and
    on_gap_focus refuses it with its own reason, 'ends on the focus'.  The
    record says which guard refused and why; 'warn' runs it with one warning,
    'ignore' records it only."""
    rec = _scoped(-0.02, 0.02, inter_group=True)
    assert rec['ends_on_focus'] is True and rec['crosses_focus'] is False
    assert rec['near_focus_landing'] is True and rec['guards_applied'] is False
    assert rec['q_eff_mode'] == 'standard' and np.isinf(rec['z_eff'])
    assert rec['guard_scope'] == 'ends on the focus (Collins chirp-z)'
    assert 'refused by on_gap_focus' in rec['guard_scope_reason']
    with pytest.raises(RuntimeError, match='on_gap_focus') as ei:
        _run_guard(rec)
    m = ' '.join(str(ei.value).split())
    assert 'ends EXACTLY on the focus' in m and "reason 'ends on the focus'" in m
    assert 'Remedy: move the next group' in m, m
    # not the spread bound F(inf) = 0, not a pitch factor
    assert 'on_gap_spread' not in m and 'refine the gap pitch' not in m, m
    assert rec['verdict_focus'] == 'refuse'
    assert rec['focus_refusal_reasons'] == ['ends_on_focus']
    assert rec['refused_by'] == 'on_gap_focus'
    assert rec['verdict_spread'] == rec['verdict_q_eff'] == 'not applied'
    msgs = _run_guard(_scoped(-0.02, 0.02, inter_group=True),
                      on_gap_focus='warn')
    assert len(msgs) == 1 and 'ends EXACTLY on the focus' in msgs[0], msgs
    rec = _scoped(-0.02, 0.02, inter_group=True)
    assert _run_guard(rec, on_gap_focus='ignore') == []
    assert rec['verdict_focus'] == 'refuse' and rec['refused_by'] is None
    # The transfer-function route (transport='sziklas') has no transfer
    # function onto the focus of a scalar carrier: no knob runs it, and the
    # refusal names the landing (never the step's bare "R_carrier == 0"
    # further down).  The record, written before the raise, names what
    # refused it: on_gap_focus at 'error', the route itself otherwise.
    for knob, by in (('error', 'on_gap_focus'),
                     ('warn', C._GAP_TF_ON_FOCUS_REFUSAL),
                     ('ignore', C._GAP_TF_ON_FOCUS_REFUSAL)):
        rec = _scoped(-0.02, 0.02, inter_group=True, route='tf')
        with pytest.raises(RuntimeError, match='ends EXACTLY on the focus') as ei:
            _run_guard(rec, on_gap_focus=knob)
        m = ' '.join(str(ei.value).split())
        assert 'under any on_gap_focus setting' in m, m
        assert "transport='collins'" in m, m
        assert rec['refused_by'] == by, (knob, rec['refused_by'])
        assert rec['verdict_focus'] == 'refuse'
    assert C._GAP_TF_ON_FOCUS_REFUSAL == 'tf route ends on the focus'


def test_the_tf_route_carries_an_astigmatic_leg_onto_one_axis_focus():
    """Re-review LOW (i): the hard refusal of a tf leg that ends on the focus
    holds for a SCALAR carrier only.  The astigmatic step (R_x != R_y) carries
    the axis that lands on its focus through that axis's 1-D bridge and returns
    it collimated (_axis_step -> _axis_bridge), so for such a carrier only
    on_gap_focus decides, as on the chirp-z route.  The chain itself only ever
    carries a scalar R into a leg (groups give a scalar exit radius, and a
    Collins leg's per-axis pair is collapsed onto R_x), so this is pinned on
    the step and on the guard function.

    The step runs on a window reaching 4.3 beam radii (N 256; window reading
    6.1e-6, 2026-12-16): at 2.1 radii (N 128) the bridge's hand-off lattice
    cannot hold the beam (reading 0.031) and the window guard refuses the
    step by default."""
    n, dx, w = 256, 10e-6, 0.3e-3
    x = (np.arange(n) - n / 2) * dx
    env = np.exp(-(x[None, :] ** 2 + x[:, None] ** 2) / w ** 2).astype(complex)
    cr = la.propagate_carrier_referenced(env, (-0.02, -0.03), 0.02, LAM, dx,
                                         transport='sziklas')
    assert np.all(np.isfinite(np.asarray(cr.env)))
    assert float(np.max(np.abs(cr.env))) > 0.0
    assert np.isinf(cr.R[0]) and cr.R[1] == pytest.approx(-0.01, rel=1e-12)
    # the guard: refused by on_gap_focus by default, runs under 'warn'
    rec = _scoped((-0.02, -0.03), 0.02, inter_group=True, route='tf')
    assert rec['ends_on_focus'] is True
    with pytest.raises(RuntimeError, match='on_gap_focus') as ei:
        _run_guard(rec)
    m = ' '.join(str(ei.value).split())
    assert 'under any on_gap_focus setting' not in m, m
    assert 'astigmatic transfer-function step carries that axis' in m, m
    assert "on_gap_focus='warn' runs it anyway" in m, m
    assert rec['refused_by'] == 'on_gap_focus'
    rec = _scoped((-0.02, -0.03), 0.02, inter_group=True, route='tf')
    msgs = _run_guard(rec, on_gap_focus='warn')
    assert len(msgs) == 1 and 'one axis of an astigmatic carrier' in msgs[0]
    assert rec['refused_by'] is None
    rec = _scoped((-0.02, -0.03), 0.02, inter_group=True, route='tf')
    assert _run_guard(rec, on_gap_focus='ignore') == []
    assert rec['refused_by'] is None and rec['verdict_focus'] == 'refuse'
    # an equal-radii pair is the scalar carrier: the hard refusal holds
    rec = _scoped((-0.02, -0.02), 0.02, inter_group=True, route='tf')
    with pytest.raises(RuntimeError, match='under any on_gap_focus setting'):
        _run_guard(rec, on_gap_focus='ignore')
    assert rec['refused_by'] == C._GAP_TF_ON_FOCUS_REFUSAL


def test_a_final_leg_ending_on_the_focus_is_left_to_the_final_leg_guard():
    """A plain final leg on the focus is scoped the same way, but judged by the
    final-leg focus guard (reason 'ends_on_focus'), so the gap guards dispose
    nothing; the record says who judges it.  A diverging carrier's negative
    leg back onto its virtual focus (R > 0, z = -R) is the same landing."""
    for R, z in ((-0.02, 0.02), (0.02, -0.02)):
        rec = _scoped(R, z, inter_group=False)
        assert rec['ends_on_focus'] is True and rec['crosses_focus'] is False
        assert rec['guards_applied'] is False and np.isinf(rec['z_eff'])
        assert 'judged by the final-leg focus guard' in rec['guard_scope_reason']
        assert _run_guard(rec) == []
        assert rec['verdict_focus'] is None and rec['refused_by'] is None


def test_an_astigmatic_carrier_is_judged_per_axis():
    """R1(b): one axis ending on its focus does not hide another: the record
    keeps the axis with a finite reading, and the scope reads every axis.

    * on / cross (x on its focus, y crosses its own): ends on the focus AND
      crosses it; W_rms is read; refused for the landing, and an aberrated
      beam adds the W_rms reason;
    * on / same-sign (y not yet at its focus): ends on the focus, refused;
    * on / on: ends on the focus, refused.
    A final leg in each of these is left to the final-leg focus guard."""
    on_cross = _scoped((-0.02, -0.01), 0.02, inter_group=True)
    assert on_cross['R_in'] == -0.01 and np.isfinite(on_cross['z_eff'])
    assert on_cross['ends_on_focus'] is True
    assert on_cross['crosses_focus'] is True
    assert on_cross['q_eff_mode'] == 'focus-crossing gap'
    assert on_cross['w_rms_waves'] is not None
    assert on_cross['guards_applied'] is False
    with pytest.raises(RuntimeError, match='on_gap_focus') as ei:
        _run_guard(on_cross)
    m = ' '.join(str(ei.value).split())
    assert 'one axis of an astigmatic carrier' in m, m
    assert 'another axis CROSSES its focus' in m, m
    assert on_cross['focus_refusal_reasons'] == ['ends_on_focus']
    # the crossing is still judged: an aberrated beam adds its own reason
    rec = _scoped((-0.02, -0.01), 0.02, inter_group=True)
    rec['w_rms_waves'] = 0.05
    msgs = _run_guard(rec, on_gap_focus='warn')
    assert rec['focus_refusal_reasons'] == ['ends_on_focus', 'w_rms']
    assert len(msgs) == 2 and 'CROSSES the focus' in msgs[1], msgs
    on_same = _scoped((-0.02, -0.05), 0.02, inter_group=True)
    assert on_same['R_in'] == -0.05 and np.isfinite(on_same['z_eff'])
    assert on_same['ends_on_focus'] is True
    assert on_same['crosses_focus'] is False
    assert on_same['w_rms_waves'] is None
    with pytest.raises(RuntimeError, match='on_gap_focus'):
        _run_guard(on_same)
    assert on_same['focus_refusal_reasons'] == ['ends_on_focus']
    on_on = _scoped((-0.02, -0.02), 0.02, inter_group=True)
    assert np.isinf(on_on['z_eff']) and on_on['ends_on_focus'] is True
    assert on_on['crosses_focus'] is False
    with pytest.raises(RuntimeError, match='on_gap_focus'):
        _run_guard(on_on)
    for R in ((-0.02, -0.01), (-0.02, -0.05), (-0.02, -0.02)):
        rec = _scoped(R, 0.02, inter_group=False)
        assert rec['ends_on_focus'] is True and rec['guards_applied'] is False
        assert _run_guard(rec) == []
    assert _scoped((-0.02, -0.01), 0.02,
                   inter_group=False)['q_eff_mode'] == 'crossing final leg'


def test_one_ulp_short_of_the_focus_is_a_near_landing_not_a_focus_landing():
    """Exact equality R + z == 0 is the definition of ending on the focus.  An
    inter-group gap one ulp short of it is a near-focus landing, unjudged by
    the gap guards as before (a known limitation, CHANGELOG).  One ulp past
    it crosses the focus and is judged as any crossing gap: W_rms (a smooth
    beam passes), and the spread guard in full, which at the walk number of
    a leg ending 1e-18 m past the focus (N_w far above the calibrated 20,
    the bound EXTRAPOLATED) refuses it."""
    short = _scoped(-0.02, float(np.nextafter(0.02, 0.0)), inter_group=True)
    assert short['ends_on_focus'] is False and short['crosses_focus'] is False
    assert short['near_focus_landing'] is True
    assert short['guards_applied'] is False
    assert _run_guard(short) == []
    past = _scoped(-0.02, float(np.nextafter(0.02, 1.0)), inter_group=True)
    assert past['ends_on_focus'] is False and past['crosses_focus'] is True
    assert past['guards_applied'] is True
    with pytest.raises(RuntimeError, match='on_gap_spread') as ei:
        _run_guard(past)
    assert 'EXTRAPOLATED' in str(ei.value)
    assert past['verdict_focus'] == 'pass'
    assert past['refused_by'] == 'on_gap_spread'


def test_focus_in_gap_refuses_an_aberrated_crossing():
    with pytest.raises(RuntimeError, match='CROSSES the focus'):
        _run_guard(_rec(0.1, 1.0, crossing=True, wrms=0.05))
    assert _run_guard(_rec(0.1, 1.0, crossing=True, wrms=0.01)) == []
    assert len(_run_guard(_rec(0.1, 1.0, crossing=True, wrms=0.05),
                          on_gap_focus='warn')) == 1


def test_guards_not_applied_dispose_nothing():
    assert _run_guard(_rec(0.95, 50.0, q=1.0, applied=False)) == []


def test_wrms_estimator_on_known_aberration():
    """Spherical aberration a (r/w)^4 waves on a Gaussian: the estimator's rms
    about the best sphere equals the directly computed intensity-weighted rms
    of a rho^4 with piston, tilt and defocus removed; defocus and tilt alone
    read ~0."""
    n, dx, w = 512, 10e-6, 1.0e-3
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    rho2 = (X * X + Y * Y) / w ** 2
    A = np.exp(-rho2)
    for a in (0.05, 0.3):
        E = A * np.exp(2j * np.pi * a * rho2 ** 2)
        I = A ** 2
        sel = I > 1e-6 * I.max()
        u, v, wt = X[sel] / w, Y[sel] / w, I[sel]
        W = a * (u * u + v * v) ** 2
        B = np.stack([np.ones_like(u), u, v, u * u + v * v], 1)
        sw = np.sqrt(wt)
        cb = np.linalg.lstsq(B * sw[:, None], W * sw, rcond=None)[0]
        ref = np.sqrt((wt * (W - B @ cb) ** 2).sum() / wt.sum())
        assert C._envelope_wrms_waves(E, dx, LAM) == pytest.approx(ref,
                                                                   rel=0.02)
    E = A * np.exp(2j * np.pi * (0.8 * rho2 + 0.5 * X / w))
    assert C._envelope_wrms_waves(E, dx, LAM) < 1e-4


def _aberrated(n, span, w, a):
    dx = span / n
    x = (np.arange(n) - n / 2) * dx
    u = x[None, :] / w
    v = x[:, None] / w
    rho2 = u * u + v * v
    return (np.exp(-rho2) * np.exp(2j * np.pi * (a * rho2 ** 2 + 0.2 * a * rho2 * u
                                                 + 0.3 * a * (u * u - v * v)))), dx


def test_wrms_lattice_agrees_with_the_full_fit():
    """Review N7: above ``_WRMS_LATTICE_MAX`` the W_rms fit runs on every
    k-th row and column.  TOLERANCE, stated: the lattice reading agrees with
    the full-grid fit to 1e-4 relative (measured at most 7e-6 at N 2048 / 4096,
    k 2 / 4, on spherical, coma, astigmatic and mixed high-order wavefronts;
    validation/refactor/gap_wrms_lattice.py), and on a grid no larger than
    the cap it IS the full fit.  k = 4 is exercised here on a 2048 grid by
    lowering the cap."""
    for a in (0.05, 0.4):
        E, dx = _aberrated(1024, 8e-3, 1.5e-3, a)
        assert C._envelope_wrms_waves(E, dx, LAM) ==             C._envelope_wrms_waves(E, dx, LAM, lattice_max=None)
        E, dx = _aberrated(2048, 8e-3, 1.5e-3, a)
        full = C._envelope_wrms_waves(E, dx, LAM, lattice_max=None)
        for cap in (1024, 512):                       # k = 2, k = 4
            lat = C._envelope_wrms_waves(E, dx, LAM, lattice_max=cap)
            assert lat == pytest.approx(full, rel=1e-4), (a, cap, lat, full)


def test_wrms_memory_does_not_grow_with_the_grid():
    """Review N7 memory model: above the cap the fit's peak allocation is
    that of a cap-sized grid, whatever N is (measured 0.31 GB at N 2048 and
    4096, against 0.83 / 2.92 GB for the full fit).  Checked as N-independence:
    the peak at N 4096 within 25 % of the peak at N 2048."""
    import tracemalloc
    peaks = []
    for n in (2048, 4096):
        E, dx = _aberrated(n, 8e-3, 1.5e-3, 0.2)
        tracemalloc.start()
        C._envelope_wrms_waves(E, dx, LAM)
        peaks.append(tracemalloc.get_traced_memory()[1])
        tracemalloc.stop()
        del E
    assert peaks[1] <= 1.25 * peaks[0], peaks


def _singlet(R, ap, name):
    def s(r, gb, ga):
        return {'radius': r, 'glass_before': gb, 'glass_after': ga,
                'conic': 0.0, 'radius_y': None, 'conic_y': None,
                'aspheric_coeffs': None, 'aspheric_coeffs_y': None}
    return {'name': name, 'aperture_diameter': ap,
            'surfaces': [s(R, 'air', 'N-BK7'), s(-R, 'N-BK7', 'air')],
            'thicknesses': [3e-3]}


@pytest.mark.parametrize('case', [
    # the good relay (a focus in the gap, unaberrated beam) and the D1 relay
    ('R100', 100e-3, 1.0e-3, 200e-3, 8e-3, 10e-6, True),
    ('D1', 60e-3, 1.0e-3, 25e-3, 10e-3, 12e-6, False)])
def test_must_not_refuse_relays_run_quietly(case):
    lab, RS, w, gap, ap, dx, crossing = case
    n = 1024
    x = (np.arange(n) - n // 2) * dx
    X, Y = np.meshgrid(x, x)
    E0 = np.exp(-(X ** 2 + Y ** 2) / w ** 2).astype(complex)
    groups = [{'prescription': _singlet(RS, ap, 'g1'), 'gap_before': 0.0},
              {'prescription': _singlet(RS, ap, 'g2'), 'gap_before': gap}]
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        res = la.propagate_traced_carrier_chain(
            E0, groups, LAM, dx, r_in=np.inf, ray_subsample=4, n_workers=1,
            final_distance=0.0)
    gw = [str(m.message) for m in wl
          if any(k in str(m.message) for k in ('on_gap_spread', 'on_gap_q_eff',
                                               'on_gap_focus'))]
    assert gw == [], gw[:1]
    g = la.numerics_fingerprint(res)['resolved']['gap_legs'][0]
    assert g['crosses_focus'] is crossing and g['guards_applied'] is True
    assert g['env_nyq_frac'] < 0.1 * g['spread_F']
    assert g['q_eff'] < 0.01 * C._GAP_Q_EFF_WARN
    if crossing:
        assert g['w_rms_waves'] < 0.01 * C._GAP_FOCUS_WRMS_TOL
