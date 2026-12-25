"""Every traced call records the fit route it took, in one explicit entry.

Refactor stage 1, package 1b (coordinator item after the design-larch anchor
tiles could not show which route each traced call took).  The route was
readable only by combining four fields, and ``resolved['newton_fit']`` read
'polynomial' on a call the fit-residual guard had rebuilt with the spline;
the final fine re-trace carried its group's label.  Now each
``apply_real_lens_traced`` record has ``resolved['fit_route']`` --
{route, requested, forward_fit, judged_model, residual, action, threshold,
call} with route one of 'polynomial kept' / 'spline fallback' /
'spline forced' / 'inverse map' -- ``newton_fit`` states the forward fit
actually built, and the fine re-trace is labelled '... fine retrace'.
Record only: no returned value changes.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

import lumenairy as la

LAM = 1.31e-6


def _singlet(name, R=12e-3):
    def s(r, gb, ga):
        return {'radius': r, 'glass_before': gb, 'glass_after': ga,
                'conic': 0.0, 'radius_y': None, 'conic_y': None,
                'aspheric_coeffs': None, 'aspheric_coeffs_y': None}
    return {'name': name, 'aperture_diameter': 8e-3,
            'surfaces': [s(R, 'air', 'N-BK7'), s(-R, 'N-BK7', 'air')],
            'thicknesses': [3e-3]}


def _traced_children(rec):
    out = []
    for ch in rec.get('children') or ():
        if ch.get('entry', '').endswith('apply_real_lens_traced'):
            out.append(ch)
        out.extend(_traced_children(ch))
    return out


def _window_reads(rec):
    """The predicted field errors the window guard quoted in ``rec``."""
    out = []
    for w in rec:
        m = str(w.message)
        if 'on_comoving_window' not in m:
            continue
        for key in ('Predicted field error ', 'predicted field error '):
            if key in m:
                out.append(float(m.split(key)[1].split(' ')[0]))
    return out


def _relay_input():
    n, dx = 1024, 10e-6
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    E = np.exp(-(X ** 2 + Y ** 2) / 2.25e-3 ** 2).astype(complex)
    return E, dx


def test_the_relay_is_refused_by_the_window_guard_by_default():
    """The relay below wraps at its gap (reading 2.8): with every other knob
    as the record tests run it, the default window guard refuses it."""
    E, dx = _relay_input()
    groups = [{'prescription': _singlet('g1'), 'gap_before': 0.0},
              {'prescription': _singlet('g2'), 'gap_before': 26e-3}]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(RuntimeError, match='on_comoving_window'):
            la.propagate_traced_carrier_chain(
                E, groups, LAM, dx, r_in=np.inf, ray_subsample=4,
                n_workers=1, final_distance=0.0, on_multi_congruence='warn',
                on_gap_focus='warn', on_gap_spread='warn')


def _relay(group1_kw=None):
    """Two R 12 mm singlets, one on-axis w 2.25 mm beam (the 1b review's
    relay): group 1's order-6 polynomial misses the traced rays by 0.135
    wave, group 2's by 0.0004."""
    n, dx = 1024, 10e-6
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    E = np.exp(-(X ** 2 + Y ** 2) / 2.25e-3 ** 2).astype(complex)
    groups = [{'prescription': _singlet('g1'), 'gap_before': 0.0,
               **(group1_kw or {})},
              {'prescription': _singlet('g2'), 'gap_before': 26e-3}]
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        # 'warn': the element's one-congruence check refuses this relay at
        # groups[1] by default (GAP-FOCUS); the subject here is the record
        # on_gap_focus / on_gap_spread='warn' (s1-gap-guard): the gap crosses
        # the first singlet's focus with 1.52 waves rms entering it
        # (on_gap_focus) and reads a spread fraction 0.850 > F 0.410 -- both
        # refuse by default (the GAP-FOCUS relays of this family are 0.56-0.87
        # off); its Q_eff 9.64 only warns on a focus-crossing gap, so that
        # guard runs at its default.  The subject here is the record.
        # on_comoving_window='warn' (2026-12-16): the same gap leg wraps on
        # either quadrature (window reading 2.8, a fraction 0.62 of the
        # power beyond the transfer-function window) and the default chain
        # refuses it (test_the_relay_is_refused_by_the_window_guard_by_
        # default); the warning and its reading are asserted below.
        res = la.propagate_traced_carrier_chain(
            E, groups, LAM, dx, r_in=np.inf, ray_subsample=4, n_workers=1,
            final_distance=0.0, on_multi_congruence='warn',
            on_gap_focus='warn', on_gap_spread='warn',
            on_comoving_window='warn')
    reads = _window_reads(rec)
    assert reads and 1e-3 < max(reads) < 5.6, reads
    kids = _traced_children(la.numerics_fingerprint(res))
    assert len(kids) == 2, [k['entry'] for k in kids]
    return [k['resolved'] for k in kids]


@pytest.fixture(scope='module')
def auto_relay():
    return _relay()


def test_auto_records_the_spline_fallback(auto_relay):
    r = auto_relay[0]
    fr = r['fit_route']
    assert fr['route'] == 'spline fallback', fr
    assert fr['requested'] == 'auto' and fr['forward_fit'] == 'spline'
    assert fr['judged_model'] == 'forward_polynomial'
    assert fr['action'] == 'spline'
    assert fr['residual']['opl_rms_waves'] == pytest.approx(0.1354, abs=1e-3)
    assert fr['threshold'] == {'opl_rms_waves': 0.01, 'pos_rms_px': 0.1}
    assert fr['call'] == 'propagate_traced_carrier_chain groups[0] (g1)'
    # the old field no longer reads 'polynomial' on a spline call
    assert r['newton_fit'] == 'spline'
    assert r['newton_fit_requested'] == 'auto'


def test_auto_records_the_polynomial_kept(auto_relay):
    r = auto_relay[1]
    fr = r['fit_route']
    assert fr['route'] == 'polynomial kept', fr
    assert fr['forward_fit'] == 'polynomial' == r['newton_fit']
    assert fr['action'] == 'none'
    assert fr['residual']['opl_rms_waves'] == pytest.approx(4.05e-4, abs=5e-5)
    assert fr['call'] == 'propagate_traced_carrier_chain groups[1] (g2)'


def test_a_forced_spline_is_recorded_as_forced():
    r = _relay({'traced_kwargs': {'newton_fit': 'spline'}})[0]
    fr = r['fit_route']
    assert fr['route'] == 'spline forced', fr
    assert fr['requested'] == 'spline' == r['newton_fit']


def test_the_exact_final_leg_records_the_inverse_map_and_its_own_label():
    presc = la.make_singlet(R1=40e-3, R2=-40e-3, d=3e-3, glass='N-BK7',
                            aperture=2.0e-3)
    n, dx = 256, 8e-6
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    E = np.exp(-(X ** 2 + Y ** 2) / (0.3e-3) ** 2).astype(complex)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res = la.propagate_traced_carrier_chain(
            E, [presc], LAM, dx, ray_subsample=2, n_workers=1,
            final_distance=36e-3, final_leg='exact',
            focus_readout={'dx_out': 1e-6, 'N_out': 128})
    kids = _traced_children(la.numerics_fingerprint(res))
    assert len(kids) == 1, [k['entry'] for k in kids]
    r = kids[0]['resolved']
    fr = r['fit_route']
    assert fr['route'] == 'inverse map', fr
    assert fr['judged_model'] == 'inverse_map' and fr['action'] == 'none'
    assert fr['residual']['opl_rms_waves'] < 1e-9
    # the fine re-trace names itself
    assert fr['call'].endswith('groups[0] (Singlet (N-BK7)) fine retrace'), fr
    assert r['c6_congruence']['call'] == fr['call']
