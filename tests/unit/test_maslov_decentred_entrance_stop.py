"""Maslov and a DECENTRED entrance stop (first-surface ``decenter``).

The review of package s1-maslov-norm (round 4, B4) wrote the two cases below
(``reports/review_s1_maslov_norm/r4/test_decentred_entrance_stop.py``).  Both
failed on ec80f91c, because the spill of the input outside the decentred stop
was measured about the AXIS instead of about the stop:

* beam on axis, stop decentred to (0.9, 0.9) mm: 0.576 of the beam lies outside
  the stop, yet the call returned P 0.9999 and recorded spill 6e-7 -- a silent
  wrong answer;
* beam at (0.9, 0.9) mm, inside that stop (outside fraction 2.5e-7): refused
  with ApertureSpillError, spill 0.533 -- a false refusal.

Ruling (coordinator): measure about the stop's own centre and apply the mask
there if the element can; otherwise refuse every decentred entrance stop.  The
element CANNOT: the shared ray trace vignettes every surface's semi-diameter
about the optical axis and ignores the surface ``decenter``, so even with the
input masked about the decentre its own rays are clipped in the wrong place
(measured, beam inside the stop, N 512 on a 5.2 mm grid: P 0.917 against the
stopped references' 1.000, focal intensity 0.28 off).  So the call is REFUSED
outright, whatever ``entrance_aperture`` and ``on_aperture_spill`` say, with a
message that says why and what does apply such a stop (apply_real_lens with
stop_index set; NOT apply_real_lens_traced, which centres its aperture on the
axis -- its defect is a strict expected failure in
test_propagation_known_defects.py).

The reviewer's two cases are kept with his fixture and helpers; what they
assert follows the ruling (case 1: refused, not returned; case 2: not refused
FOR SPILL -- no spill measured about the axis -- but refused as a decentred
stop).

ASCII only.
"""
import warnings

import numpy as np
import pytest

import lumenairy as la
from lumenairy._passivity import ApertureSpillError

LAM = 1.31e-6
N, SPAN = 256, 2.6e-3
DX = SPAN / N
A = 1.25e-3                     # clear-aperture radius
DEC = (0.9e-3, 0.9e-3)          # entrance-stop decenter


def _rx(dec_front=DEC, dec_rear=DEC, rear_sd=None):
    nb = float(la.get_glass_index('N-BK7', LAM))
    R = 2 * (nb - 1) * 30e-3
    s = [{'radius': R, 'conic': 0.0, 'glass_before': 'air', 'glass_after': 'N-BK7'},
         {'radius': -R, 'conic': 0.0, 'glass_before': 'N-BK7', 'glass_after': 'air'}]
    if dec_front is not None:
        s[0]['decenter'] = dec_front
    if dec_rear is not None:
        s[1]['decenter'] = dec_rear
    if rear_sd is not None:
        s[1]['semi_diameter'] = rear_sd
    return {'name': 'dec', 'aperture_diameter': 2 * A, 'surfaces': s, 'thicknesses': [2e-3]}


def _beam(x0, y0, w=30e-3 / 64):
    x = (np.arange(N) - N // 2) * DX
    return np.exp(-((x[None, :] - x0) ** 2 + (x[:, None] - y0) ** 2) / w ** 2).astype(np.complex128)


def _outside_decentred_stop(E):
    x = (np.arange(N) - N // 2) * DX
    I = np.abs(E) ** 2
    out = (x[None, :] - DEC[0]) ** 2 + (x[:, None] - DEC[1]) ** 2 > A * A
    return float(I[out].sum() / I.sum())


def _guards(name):
    fp = la.last_numerics_fingerprint() or {}
    return [q for q in fp.get('guards', []) if q.get('guard') == name]


def _maslov(E, presc=None, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return np.asarray(la.apply_real_lens_maslov(
            E, prescription=presc or _rx(), wavelength=LAM, dx=DX,
            integration_method='stationary_phase', **kw))


def test_beam_on_axis_outside_a_decentred_stop_is_not_accepted_silently():
    """0.58 of this beam lies outside the decentred stop; the call must not
    return (ec80f91c: returned P 0.9999, spill recorded 6e-7)."""
    E = _beam(0.0, 0.0)
    assert _outside_decentred_stop(E) > 0.5
    with pytest.raises(ValueError, match='entrance stop is decentred') as ei:
        _maslov(E)
    assert not isinstance(ei.value, ApertureSpillError)
    g = _guards('maslov:decentred_entrance_stop')
    assert g and g[-1]['fired'] is True
    assert g[-1]['value'] == pytest.approx(list(DEC), rel=1e-12)
    # nothing was measured about the axis and passed off as the spill
    assert not _guards('maslov:aperture_spill')


def test_beam_inside_a_decentred_stop_is_not_refused_for_spill():
    """This beam sits inside the decentred stop (outside fraction 2.5e-7); it
    must not be refused FOR SPILL (ec80f91c: ApertureSpillError, spill 0.533
    measured about the axis).  It is refused as a decentred stop."""
    E = _beam(*DEC)
    assert _outside_decentred_stop(E) < 1e-5
    with pytest.raises(ValueError, match='entrance stop is decentred') as ei:
        _maslov(E)
    assert not isinstance(ei.value, ApertureSpillError)
    assert not _guards('maslov:aperture_spill')


def test_the_refusal_names_what_does_apply_a_decentred_stop():
    """The advice is true (measured on these two cases: apply_real_lens with
    stop_index=0 passes 0.4241 / 1.0000, the in-stop fractions; without
    stop_index 1.0000 / 0.4668; apply_real_lens_traced 1.0000 / 0.4579, and
    0.4241 / 0.4668 with stop_index=0): apply_real_lens with stop_index set is
    named, traced is named as NOT a remedy, and the old "traced/analytic apply
    every stop" is gone."""
    with pytest.raises(ValueError) as ei:
        _maslov(_beam(0.0, 0.0))
    msg = str(ei.value)
    assert 'apply_real_lens applies a decentred stop' in msg and 'stop_index' in msg
    assert 'apply_real_lens_traced is not a remedy' in msg
    assert 'apply every stop' not in msg


@pytest.mark.parametrize('kw', [dict(entrance_aperture='ignore'),
                                dict(on_aperture_spill='ignore'),
                                dict(on_aperture_spill='warn')])
def test_refused_outright_whatever_the_policies(kw):
    with pytest.raises(ValueError, match='entrance stop is decentred'):
        _maslov(_beam(*DEC), **kw)


def test_vector_wrapper_refuses_too():
    E = _beam(*DEC)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match='entrance stop is decentred'):
            la.apply_real_lens_maslov_vector(np.stack([E, 0 * E]), prescription=_rx(),
                                             wavelength=LAM, dx=DX,
                                             integration_method='stationary_phase')


def test_a_decentred_later_stop_is_judged_about_its_own_centre():
    """Centred entrance, rear surface decentred by (0.9, 0.9) mm with the same
    1.25 mm semi-diameter: the on-axis beam has 0.58 of its power outside the
    rear stop.  ec80f91c did not judge it at all (same radius as the entrance);
    now the spill guard measures it about the rear stop's centre (and the axis,
    where the ray trace clips it) and refuses."""
    E = _beam(0.0, 0.0)
    with pytest.raises(ApertureSpillError, match='decentred to'):
        _maslov(E, presc=_rx(dec_front=None, dec_rear=DEC))
    g = _guards('maslov:aperture_spill')[-1]
    assert g['fired'] is True and g['value'] > 0.5
