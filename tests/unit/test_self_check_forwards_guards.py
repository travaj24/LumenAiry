"""``propagate_traced_carrier_chain(self_check='dx')`` forwards every argument
(s1-gap-guard review B1).

The self-check runs the chain again through the same entry point.  Its keyword
list used to be written out by hand and had lost the three gap knobs
(``on_gap_spread`` / ``on_gap_q_eff`` / ``on_gap_focus``) and, before them,
``on_final_leg_focus``, ``on_input_sampling``, ``on_gap_paraxial``,
``on_gap_frame``, ``gap_kernel`` and others: a caller's opt-out did not reach
the run, so the named remedy "``'warn'`` runs it anyway" was false there.  The
forwarded set is now read off the signature.

Two kinds of test:

* STRUCTURAL: the names the self-check forwards are the signature's names minus
  the self-check's own two, and every guard knob arrives with the caller's
  value (not the default);
* DECISIONS: per guard knob, the same call with and without
  ``self_check='dx'`` makes the same decision -- refuses with the same message
  at the default, runs when the knob is set to ``'warn'``.  These calls have no
  focus readout, so the self-check declines its control run (with a warning)
  and the decision is the primary run's.
"""
import inspect
import warnings

import numpy as np
import pytest

import lumenairy as la
from lumenairy.propagators import carrier as C

from . import test_niche_gap_frame_observable as G

LAM = 1.31e-6

# a value other than the default for every guard knob of the chain
_NON_DEFAULT = {
    'on_multi_congruence': 'warn', 'multi_congruence_threshold': 0.07,
    'on_na_proximity': 'ignore', 'na_proximity_frac': 0.25,
    'on_ram_cap': 'ignore', 'on_rs_fine_clamp': 'ignore',
    'on_tilt_exact_grid': 'warn', 'on_decentred_fit': 'ignore',
    'decentre_fit_frac': 0.6, 'on_carrier_frame': 'warn',
    'carrier_frame_frac': 0.006, 'on_gap_paraxial': 'error',
    'gap_sag_tol': 0.31, 'gap_env_phi_tol': 0.32, 'on_gap_frame': 'error',
    'gap_kernel': 'exact', 'on_collins_sampling': 'ignore',
    'mft_method': 'direct', 'on_final_leg_focus': 'warn',
    'on_input_sampling': 'warn', 'on_gap_spread': 'warn',
    'on_gap_q_eff': 'warn', 'on_gap_focus': 'ignore',
    'on_readout_clip': 'ignore', 'readout_capture_tol': 0.02,
    'on_landing_frame_tilt': 'warn', 'on_comoving_window': 'warn',
}


def _guard_knobs(sig):
    """The signature's guard knobs: every ``on_*`` disposition, the gap
    tolerances and kernel, and the MFT route."""
    return {n for n in sig.parameters
            if n.startswith('on_') or n.startswith('gap_')
            or n.endswith('_frac') or n.endswith('_threshold')
            and n != 'na_exact_threshold'} | {'mft_method'}


def test_self_check_forwards_every_argument_with_the_callers_value(
        monkeypatch):
    sig = inspect.signature(C.propagate_traced_carrier_chain)
    # every guard knob of the signature is exercised with a non-default value
    knobs = _guard_knobs(sig)
    assert knobs <= set(_NON_DEFAULT), sorted(knobs - set(_NON_DEFAULT))
    for n, v in _NON_DEFAULT.items():
        assert sig.parameters[n].default != v, n
    orig = C.propagate_traced_carrier_chain
    seen = {}

    def spy(**kw):
        seen.update(kw)
        return 'primary'

    monkeypatch.setattr(C, 'propagate_traced_carrier_chain', spy)
    monkeypatch.setattr(C, '_run_chain_dx_self_check',
                        lambda kw, res, tol: None)
    n, dx = 64, 10e-6
    E = np.ones((n, n), complex)
    groups = [{'prescription': G._RELAY[0]['prescription'], 'gap_before': 0.0}]
    out = orig(E, groups, LAM, dx, r_in=np.inf, self_check='dx',
               **_NON_DEFAULT)
    assert out == 'primary'
    assert set(seen) == set(sig.parameters) - set(C._SELF_CHECK_OWN_PARAMS)
    assert set(C._SELF_CHECK_OWN_PARAMS) == {'self_check', 'self_check_tol'}
    for k, v in _NON_DEFAULT.items():
        assert seen[k] == v, (k, seen[k], v)
    assert seen['groups'] == groups and seen['groups'] is not groups


def _decision(call, _seen=None):
    """'ran', or (exception type, message) of the refusal."""
    try:
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter('always')
            call()
    except (RuntimeError, ValueError) as e:
        return type(e).__name__, str(e)
    finally:
        if _seen is not None:
            _seen.extend(rec)
    return 'ran'


def _same_decision_both_ways(run, _seen=None, **kw):
    plain = _decision(lambda: run(**kw), _seen)
    checked = _decision(lambda: run(self_check='dx', **kw), _seen)
    assert checked == plain, (kw, plain, checked)
    return plain


# --- fixtures, each refused by ONE knob at the default ---------------------
def _unguarded_relay(**kw):
    """The design battery's corrected relay at 2.5x the beam diameter with
    its ray-fit guard off (w 2 mm, 1310 nm): its 5 mm gap is refused by
    on_gap_q_eff (0.313 against 0.15) and by the spread guard (0.950 against
    F 0.545).  Measured against the exact sphere-frame leg on the same
    envelope, the gap step is 7.8 % off in field."""
    from . import test_niche_p2_design_battery as B
    # the battery sets the two gap knobs to 'warn' for this relay; this test
    # is about their defaults, so it names them unless the caller does
    kn = {'on_gap_q_eff': 'error', 'on_gap_spread': 'error', **kw}
    return B._run_chain(B._d_relay, 2.0e-3, 2.5, None, wl=LAM,
                        final_distance=0.0, **kn)[0]


def _fast_final_leg(**kw):
    """A 2 mm plain final leg behind an f = 8 mm singlet (the former known
    defect's fixture).  It RUNS at every default: Q_eff 0.0106 and spread
    fraction 0.113 both pass, and the leg is about 0.3 % off the exact one.
    (Its earlier refusal, Q_eff 0.21 and spread 0.50, read a lattice ripple
    of the bilinear coarse-to-fine OPL upsample, since made cubic.)"""
    nb = float(la.get_glass_index('N-BK7', LAM))
    R = 2 * (nb - 1) * 8e-3
    n = 512
    dx = 4.0e-3 / n
    x = (np.arange(n) - n // 2) * dx
    E = np.exp(-(x[None, :] ** 2 + x[:, None] ** 2) / 0.8e-3 ** 2).astype(
        complex)
    groups = [{'prescription': la.make_singlet(R, -R, 2e-3, 'N-BK7',
                                               aperture=4e-3),
               'gap_before': 0.0}]
    return la.propagate_traced_carrier_chain(E, groups, LAM, dx,
                                             final_distance=2e-3, n_workers=1,
                                             **kw)


def _focus_relay(**kw):
    """Two R 25 mm singlets, w 2.0 mm, 52 mm gap through the focus: refused
    by on_gap_focus only (W_rms 0.131 waves against 0.03)."""
    from . import test_gap_leg_record as R
    n, dx, w = 1024, 10e-6, 2.0e-3
    x = (np.arange(n) - n // 2) * dx
    E = np.exp(-(x[None, :] ** 2 + x[:, None] ** 2) / w ** 2).astype(complex)
    groups = [{'prescription': R._singlet(25e-3, 8e-3, 'g1'),
               'gap_before': 0.0},
              {'prescription': R._singlet(25e-3, 8e-3, 'g2'),
               'gap_before': 52e-3}]
    # its gap also wraps (0.23 measured; refused by on_comoving_window by
    # default, test_gap_leg_record.test_the_relay_gap_is_refused_by_the_
    # window_guard): this test is about another knob, so 'warn', asserted
    kw = {'on_comoving_window': 'warn', **kw}
    return la.propagate_traced_carrier_chain(
        E, groups, LAM, dx, r_in=np.inf, ray_subsample=4, n_workers=1,
        final_distance=0.0, on_multi_congruence='warn', **kw)


def _past_focus(**kw):
    """A plain final leg 1.2x past the focus of an f = 8 mm singlet at exit NA
    0.096: refused by on_final_leg_focus (measured 0.131 field error)."""
    from . import test_final_leg_focus_guard as FL
    fd = 1.2 * -FL._exit(0.80e-3)[2]
    n = FL.N
    dx = FL.SPAN / n
    return la.propagate_traced_carrier_chain(
        FL._gauss(n, dx, 0.80e-3), [{'prescription': FL._lens(),
                                     'gap_before': 0.0}],
        LAM, dx, final_distance=fd, n_workers=1, **kw)


def _aliased_input(**kw):
    """The gap-frame fixture's aliased quartic input: refused by
    on_input_sampling at the first group's front vertex."""
    from . import test_input_sampling_guard as IS
    # the relay's gap wraps on this input (1.2 measured; refused by
    # on_comoving_window by default): 'warn' here, asserted by the caller
    kw = {'on_comoving_window': 'warn', **kw}
    return la.propagate_traced_carrier_chain(
        IS._quartic(IS._ALIASED), G._RELAY, G._WL, G._DX, r_in=np.inf,
        ray_subsample=4, n_workers=1,
        traced_kwargs=dict(parallel_amp=False), final_distance=0.0,
        on_multi_congruence='ignore', **kw)


def test_gap_q_eff_and_spread_knobs_reach_the_self_checked_run():
    d = _same_decision_both_ways(_unguarded_relay)
    assert d[0] == 'RuntimeError' and 'on_gap_q_eff' in d[1]
    d = _same_decision_both_ways(_unguarded_relay, on_gap_q_eff='warn')
    assert d[0] == 'RuntimeError' and 'on_gap_spread' in d[1]
    assert _same_decision_both_ways(_unguarded_relay, on_gap_q_eff='warn',
                                    on_gap_spread='warn') == 'ran'


def test_the_former_fast_leg_defect_runs_with_passing_readings():
    """The positive case: the fast final leg runs at every default, through
    the self-check too, and its record reads both gap guards as passing."""
    assert _same_decision_both_ways(_fast_final_leg) == 'ran'
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res = _fast_final_leg()
    legs = la.numerics_fingerprint(res)['resolved']['gap_legs']
    fin = [g for g in legs if g['leg'] == 'final'][-1]
    assert fin['q_eff'] == pytest.approx(0.0106, rel=0.05), fin
    assert fin['env_nyq_frac'] == pytest.approx(0.113, rel=0.05), fin
    assert fin['verdict_q_eff'] == 'pass' and fin['verdict_spread'] == 'pass', fin


def _window_spoke(seen):
    return any('on_comoving_window' in str(m.message) for m in seen)


def test_gap_focus_knob_reaches_the_self_checked_run():
    d = _same_decision_both_ways(_focus_relay)
    assert d[0] == 'RuntimeError' and 'on_gap_focus' in d[1]
    seen = []
    assert _same_decision_both_ways(_focus_relay, _seen=seen,
                                    on_gap_focus='warn') == 'ran'
    assert _window_spoke(seen)


@pytest.mark.slow
def test_final_leg_focus_knob_reaches_the_self_checked_run():
    d = _same_decision_both_ways(_past_focus)
    assert d[0] == 'RuntimeError' and 'PAST the focus' in d[1]
    # past the focus the gap guards judge the leg too, at their defaults:
    # spread fraction 0.056 against F 0.305 passes, Q_eff 0.18 only warns on
    # a leg that crosses the focus
    assert _same_decision_both_ways(
        _past_focus, on_final_leg_focus='warn') == 'ran'


def test_input_sampling_knob_reaches_the_self_checked_run():
    d = _same_decision_both_ways(_aliased_input)
    assert d[0] == 'ValueError' and 'on_input_sampling' in d[1]
    # the aliased input trips the gap guards too (relay's gap: Q_eff 0.556,
    # spread fraction 1.31 against F 0.303, both refused); they record only,
    # so the input-sampling knob decides
    from lumenairy._math.field_resample import policy_scope
    seen = []
    # the resampler refuses the aliased input too; this test checks the knob reaches the run
    with policy_scope('warn'):
        assert _same_decision_both_ways(
            _aliased_input, _seen=seen, on_input_sampling='warn',
            on_gap_spread='ignore', on_gap_q_eff='ignore') == 'ran'
    assert any(issubclass(m.category, RuntimeWarning)
               and 'in the SAMPLES themselves' in str(m.message) for m in seen)
    assert _window_spoke(seen)


def test_gap_frame_knob_reaches_the_self_checked_run():
    """on_gap_paraxial / on_gap_frame are warn by default; 'error' must refuse
    through the self-check as it does without it (the gap-frame fixture's
    arm-C input)."""
    env0, _, _ = G._gauss(G._N, G._DX, G._W0)
    X = (np.arange(G._N) - G._N / 2) * G._DX
    r2 = X[None, :] ** 2 + X[:, None] ** 2
    env = env0 * np.exp(1j * G._K * G._A4 * r2 ** 2)

    # the arm-C input is refused by both gap guards on the relay's gap (Q_eff
    # 0.161, spread fraction 0.682 against F 0.303); they record only, so the
    # gap-frame knob decides
    def run(**kw):
        return la.propagate_traced_carrier_chain(
            env, G._RELAY, G._WL, G._DX, r_in=np.inf, ray_subsample=4,
            n_workers=1, traced_kwargs=dict(parallel_amp=False),
            final_distance=0.0, on_multi_congruence='ignore',
            on_gap_spread='ignore', on_gap_q_eff='ignore',
            **{'on_comoving_window': 'warn', **kw})
    # the arm-C input's relay gap wraps (0.50 measured): refused by default,
    # run under 'warn' for the knob, the warning asserted
    with pytest.raises(RuntimeError, match='on_comoving_window'):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            from lumenairy._math.field_resample import policy_scope as _ps
            with _ps('warn'):
                run(on_comoving_window='error')
    from lumenairy._math.field_resample import policy_scope
    seen = []
    # the relay's beam reaches the grid edge; this test checks the knob reaches the run
    with policy_scope('warn'):
        assert _same_decision_both_ways(run, _seen=seen) == 'ran'
        d = _same_decision_both_ways(run, on_gap_frame='error')
    assert any(issubclass(m.category, RuntimeWarning)
               and 'OUTSIDE THE SAMPLED FIELD' in str(m.message) for m in seen)
    assert _window_spoke(seen)
    assert d != 'ran' and 'on_gap_frame' in d[1], d
