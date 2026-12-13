"""What a congruence refusal says: the measurement, then the readings in order.

Refactor stage 1, package 1b, review condition 1c (REVIEW_S1_GUARDS.md, E1
and its follow-ups).  A refusal by the element's one-congruence check or by
the chain's detectors does not prove a second beam: on two-singlet relays the
element's check refused ONE beam whose field had been damaged by the chain's
transport across a focus inside the preceding gap (open defect GAP-FOCUS).
So every such message states what was measured and then the possible
readings IN THIS ORDER: (1) a second beam -- with the split-the-input remedy
offered only for that reading; (2) a field damaged upstream, naming
GAP-FOCUS; then the keyword to proceed at one's own risk.  The old messages
asserted "the input is not ONE congruence" and led with "propagate each beam
in its own call", a remedy that is impossible for one beam.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

import lumenairy as la

LAM = 1.31e-6
K = 2 * np.pi / LAM


def _gauss(n, dx, w, tilt=(0.0, 0.0), c=(0.0, 0.0), R=None):
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    E = np.exp(-((X - c[0]) ** 2 + (Y - c[1]) ** 2) / w ** 2) * np.exp(
        1j * K * (tilt[0] * X + tilt[1] * Y))
    if R is not None:
        E = E * np.exp(1j * K * np.sign(R)
                       * (np.sqrt(X ** 2 + Y ** 2 + R ** 2) - abs(R)))
    return E.astype(complex)


def _assert_order(msg, *keys):
    idx = [msg.index(k) for k in keys]
    assert idx == sorted(idx), (list(zip(keys, idx)), msg)


def test_the_element_refusal_states_the_measurement_then_the_readings():
    """Two beams on one carrier through a slow singlet (the fixture of
    test_multi_congruence_detector's launch test): the element's check
    refuses.  The message: measurement, (1) a second beam with the split
    remedy conditional on it, (2) a damaged field naming GAP-FOCUS, then the
    keyword."""
    n, dx, w, x0, th, rc = 512, 12e-6, 1.5e-3, 0.6e-3, 2.85e-3, -1.0
    presc = la.make_singlet(R1=200e-3, R2=-200e-3, d=4e-3, glass='N-BK7',
                            aperture=5.5e-3)
    E = (_gauss(n, dx, w, (th, 0), c=(-x0, 0), R=rc)
         + _gauss(n, dx, w, (-th, 0), c=(x0, 0), R=rc))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError) as ei:
            la.apply_real_lens_traced(
                E, carrier=la.TiltedCarrier(rc, 0.0, 0.0), prescription=presc,
                wavelength=LAM, dx=dx, ray_subsample=1, n_workers=1,
                amplitude_model='ray_density', preserve_input_phase='remap',
                remap_sampling='full', fit_radius_beam_factor=2.0,
                on_noncollimated='ignore')
    msg = str(ei.value)
    _assert_order(msg, 'MEASURED', 'angular spectrum', 'SECOND BEAM',
                  'Only if the input really holds several beams',
                  'in its own call', 'DAMAGED UPSTREAM', 'GAP-FOCUS',
                  "on_multi_congruence='warn'")
    assert 'AT YOUR OWN RISK' in msg
    # the old unconditional lead remedy is gone
    assert 'Propagate each beam (emitter x order) in its own call, or' \
        not in msg


@pytest.fixture(scope='module')
def two_beam_envelope():
    n, dx, w = 512, 12e-6, 1.5e-3
    return (_gauss(n, dx, w, (2.85e-3, 0)) + _gauss(n, dx, w, (-2.85e-3, 0)),
            dx)


def test_the_chain_entry_refusal_states_the_measurement_then_the_readings(
        two_beam_envelope):
    E, dx = two_beam_envelope
    presc = la.make_singlet(R1=200e-3, R2=-200e-3, d=4e-3, glass='N-BK7',
                            aperture=6e-3)
    with pytest.raises(RuntimeError) as ei:
        la.propagate_traced_carrier_chain(E, [presc], LAM, dx,
                                          ray_subsample=2)
    msg = str(ei.value)
    _assert_order(msg, 'single-congruence envelope', 'MEASURED',
                  'detectors C/D', 'SECOND BEAM',
                  'Only if the input really holds several beams',
                  'MULTI-CONGRUENCE ROUTE', 'DAMAGED UPSTREAM', 'GAP-FOCUS',
                  "on_multi_congruence='warn'")
    assert 'AT YOUR OWN RISK' in msg
    # at chain entry there is no preceding gap of this chain to name
    assert 'PRECEDING GAP' not in msg


def test_a_group_front_refusal_names_the_preceding_gap(two_beam_envelope):
    """At a group front the chain names the gap it has just stepped (the
    place GAP-FOCUS acts).  Called through the detector function itself: a
    chain whose entry passes and whose front refuses needs a field that
    changes congruence in a gap, which is the defect, not a fixture."""
    from lumenairy.propagators.carrier import _check_chain_entry_congruence
    E, dx = two_beam_envelope
    with pytest.raises(RuntimeError) as ei:
        _check_chain_entry_congruence(
            E, dx, LAM, 'error', 0.06,
            'propagate_traced_carrier_chain: groups[1] (g2) front vertex',
            gap_before_m=26e-3)
    msg = str(ei.value)
    _assert_order(msg, 'MEASURED', 'SECOND BEAM', 'DAMAGED UPSTREAM',
                  'FOCUS INSIDE THE PRECEDING GAP (26.000 mm)', 'GAP-FOCUS',
                  "on_multi_congruence='warn'")
