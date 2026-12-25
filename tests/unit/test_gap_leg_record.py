"""The chain's per-leg gap record (s1-gap-guard, RECORD ONLY).

Every inter-group gap and every final leg of ``propagate_traced_carrier_chain``
publishes its geometry and the two numbers that order the co-moving step's
error -- ``q_eff = k |z_eff| (w/|R|)^2 theta_env^2`` and the walk number
``n_walk = |z_eff| lambda / (4 dx^2)`` -- beside the envelope-spread fraction,
in the numerics record (``resolved['gap_legs']``) and, for the gaps, in the
stage dict (``gap_z``, ``gap_q_eff``, ``gap_n_walk``, ``gap_dx``).  Nothing
here warns or refuses; the record must not change the field.
"""
import warnings

import numpy as np
import pytest

import lumenairy as la
from lumenairy.propagators.carrier import _gap_leg_record, _gap_stage_keys

LAM = 1.31e-6
K = 2.0 * np.pi / LAM


def _singlet(R, ap, name):
    def s(r, gb, ga):
        return {'radius': r, 'glass_before': gb, 'glass_after': ga,
                'conic': 0.0, 'radius_y': None, 'conic_y': None,
                'aspheric_coeffs': None, 'aspheric_coeffs_y': None}
    return {'name': name, 'aperture_diameter': ap,
            'surfaces': [s(R, 'air', 'N-BK7'), s(-R, 'N-BK7', 'air')],
            'thicknesses': [3e-3]}


def _relay(final_distance, **kw):
    """The two-singlet review relay R 25 mm, w 2.0 mm, gap 52 mm (a
    focus-crossing gap; on_multi_congruence='warn' lets it run)."""
    n, dx, w = 1024, 10e-6, 2.0e-3
    x = (np.arange(n) - n // 2) * dx
    X, Y = np.meshgrid(x, x)
    E0 = np.exp(-(X ** 2 + Y ** 2) / w ** 2).astype(complex)
    groups = [{'prescription': _singlet(25e-3, 8e-3, 'g1'), 'gap_before': 0.0},
              {'prescription': _singlet(25e-3, 8e-3, 'g2'),
               'gap_before': 52e-3}]
    # the gap guards refuse this relay (focus in the gap); 'warn' lets the
    # record be read (test_gap_spread_guard.py tests the refusal itself)
    # ... and the focus-crossing gap wraps too (measured 0.23 against the
    # input read as zero outside its window; refused by on_comoving_window by
    # default, test_the_relay_gap_is_refused_by_the_window_guard): these tests
    # read records, so it runs under 'warn' with the verdict asserted
    kw = {'on_gap_focus': 'warn', 'on_gap_q_eff': 'warn',
          'on_gap_spread': 'warn', 'on_comoving_window': 'warn', **kw}
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        res = la.propagate_traced_carrier_chain(
            E0, groups, LAM, dx, r_in=np.inf, ray_subsample=4, n_workers=1,
            final_distance=final_distance, on_multi_congruence='warn',
            on_final_leg_focus='warn', **kw)
    legs = la.numerics_fingerprint(res)['resolved']['gap_legs']
    if kw['on_comoving_window'] == 'warn':
        assert any('on_comoving_window' in str(w.message) for w in wl)
        assert max(g['wrap']['predicted'] for g in legs
                   if g.get('wrap')) >= 0.23
    return res, legs


def test_the_relay_gap_is_refused_by_the_window_guard():
    """The review relay's focus-crossing gap wraps (0.23 measured): with
    every other knob as in _relay, the default window guard refuses it."""
    with pytest.raises(RuntimeError, match='on_comoving_window'):
        _relay(0.0, on_comoving_window='error')


@pytest.fixture(scope='module')
def relay():
    return _relay(0.0)


def _gap_stage(res):
    st = [s for s in res.stages if 'gap_q_eff' in s]
    assert len(st) == 1, [s.get('name') for s in res.stages]
    return st[0]


def test_relay_gap_stage_carries_the_record(relay):
    res, legs = relay
    st = _gap_stage(res)
    assert st['gap_z'] == 52e-3
    # the record's numbers are the stage's own diagnostics put together
    assert st['gap_q_eff'] == pytest.approx(
        K * abs(st['gap_z_eff']) * st['gap_na'] ** 2
        * st['gap_env_theta'] ** 2, rel=1e-12)
    assert st['gap_n_walk'] == pytest.approx(
        abs(st['gap_z_eff']) * LAM / (4.0 * st['gap_dx'] ** 2), rel=1e-12)
    # the gap-start pitch the fraction refers to
    assert st['gap_dx'] == pytest.approx(
        LAM / (2.0 * st['gap_env_theta'] / st['gap_env_nyq_frac']), rel=1e-9)
    # Q_eff 0.0317 (|z_eff|; crossing gap, z_eff < 0) and fraction 0.0737, was 0.0376 / 0.0803:
    # the cubic OPL upsample removed the bilinear one's lattice ripple from the gap envelope.
    assert st['gap_z_eff'] < 0.0
    assert st['gap_q_eff'] == pytest.approx(0.03166, rel=0.02)
    assert st['gap_env_nyq_frac'] == pytest.approx(0.0737, rel=0.02)


def test_relay_numerics_record_lists_the_gap(relay):
    res, legs = relay
    st = _gap_stage(res)
    assert [g['leg'] for g in legs] == ['gap']      # final_distance 0: no leg
    g = legs[0]
    assert g['where'].startswith('groups[1]')
    for key, skey in (('z', 'gap_z'), ('z_eff', 'gap_z_eff'),
                      ('gap_na', 'gap_na'), ('theta_env', 'gap_env_theta'),
                      ('env_nyq_frac', 'gap_env_nyq_frac'),
                      ('q_eff', 'gap_q_eff'), ('n_walk', 'gap_n_walk'),
                      ('dx', 'gap_dx')):
        assert g[key] == pytest.approx(st[skey], rel=1e-12), key


def test_final_leg_gains_the_record():
    res, legs = _relay(5e-3)
    assert [g['leg'] for g in legs] == ['gap', 'final']
    f = legs[1]
    assert f['z'] == 5e-3
    assert f['route'] == 'plain leg, sphere frame'
    assert f['theta_env'] > 0.0 and 0.0 < f['env_nyq_frac'] < 1.0
    assert f['q_eff'] == pytest.approx(
        K * abs(f['z_eff']) * f['gap_na'] ** 2 * f['theta_env'] ** 2,
        rel=1e-12)
    assert f['n_walk'] == pytest.approx(
        abs(f['z_eff']) * LAM / (4.0 * f['dx'] ** 2), rel=1e-12)


def test_silenced_gap_guards_still_record_the_spread():
    """The record is not a guard: silencing every gap guard keeps the measured
    spread (it used to be skipped and read 0) and leaves the field alone."""
    res_on, legs_on = _relay(0.0)
    res_off, legs_off = _relay(0.0, on_gap_paraxial='ignore',
                               on_gap_frame='ignore')
    assert legs_off[0]['theta_env'] == legs_on[0]['theta_env'] > 0.0
    assert legs_off[0]['q_eff'] == legs_on[0]['q_eff']
    assert np.array_equal(np.asarray(res_on.field),
                          np.asarray(res_off.field))


def test_design_like_gap_record():
    """The production design's widest-spread gap, from its stage records:
    gap-start R -17.61 mm, NA 0.1705, leg 0.9995 mm, pitch 29.31 um, spread
    0.01176 rad (fraction 0.5262) -> z_eff 1.0589 mm, Q_eff 0.0204,
    N_w 0.404."""
    R, z, dx, th = -17.61e-3, 0.9995e-3, 29.31e-6, 0.01176
    w = 0.1705 * abs(R)
    rec = _gap_leg_record('gap', 'gap into the last fast group', w, R, z,
                          LAM, dx, th, 0.5262, True)
    assert rec['z_eff'] == pytest.approx(z * R / (R + z), rel=1e-12)
    assert rec['z_eff'] == pytest.approx(1.0589e-3, rel=2e-3)
    assert rec['gap_na'] == pytest.approx(0.1705, rel=1e-12)
    assert rec['q_eff'] == pytest.approx(0.0204, rel=0.01)
    assert rec['n_walk'] == pytest.approx(0.404, rel=0.01)
    assert rec['env_nyq_frac'] == 0.5262
    keys = _gap_stage_keys(rec)
    assert set(keys) == {'gap_z', 'gap_q_eff', 'gap_n_walk', 'gap_dx'}


def test_record_edge_cases():
    # collimated carrier: z_eff = z, no carrier NA, Q_eff 0
    c = _gap_leg_record('gap', 'w', 2e-3, np.inf, 0.05, LAM, 20e-6, 0.004,
                        0.1, True)
    assert c['z_eff'] == 0.05 and c['gap_na'] == 0.0 and c['q_eff'] == 0.0
    assert c['n_walk'] == pytest.approx(0.05 * LAM / (4 * (20e-6) ** 2))
    # astigmatic carrier: the axis with the larger |z_eff| is recorded
    a = _gap_leg_record('gap', 'w', 2e-3, (-0.02, -0.05), 0.01, LAM, 20e-6,
                        0.004, 0.1, True)
    assert a['R_in'] == -0.02 and a['R_in_axes'] == [-0.02, -0.05]
    assert a['z_eff'] == pytest.approx(0.01 * -0.02 / (-0.02 + 0.01))
    # a leg landing on the focus
    f = _gap_leg_record('final', 'w', 2e-3, -0.01, 0.01, LAM, 20e-6, 0.004,
                        0.1, True)
    assert np.isinf(f['z_eff']) and np.isinf(f['q_eff'])
    # not a co-moving step (exact readout): geometry only
    e = _gap_leg_record('final', 'final leg', 0.0, -0.02, 0.005, LAM, 1e-6,
                        None, None, None, route='exact readout')
    assert e['q_eff'] is None and e['n_walk'] is None
    assert e['theta_env'] is None and e['route'] == 'exact readout'
