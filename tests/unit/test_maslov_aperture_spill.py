"""Maslov honours the element's entrance clear aperture.

``apply_real_lens_maslov`` used ``aperture_diameter`` only to size its ray
chart; nothing masked the field, so a beam clipped by the stop came back as if
the lens were unstopped -- silently wrong by a large factor (a beam at
(0.9, 0.9) mm: power 0.999 where the stopped truth is 0.464).  Review of
package s1-maslov-norm, round 3 B3 (coordinator ruling): the element MASKS its
input with its entrance clear aperture -- radius min(aperture_diameter / 2,
first surface semi-diameter), centred on the element axis in the lab frame,
power-area-weighted edge pixels -- and records the fraction of input power
removed (guard ``maslov:entrance_aperture``), warning above 1 %.  A stop on
a later surface the entrance mask cannot represent keeps the spill guard
(``on_aperture_spill``: refuse above 5e-5, warn above 1e-6); a decentred
entrance stop is refused outright (review round 4, B4:
test_maslov_decentred_entrance_stop.py).  ``entrance_aperture='ignore'``
restores the old unstopped behaviour for comparison.

Accuracy with the mask (f/32 singlet, 2.5 mm aperture, N 256; Maslov vs the
stopped traced reference, against the spread between the traced and analytic
references; focal intensity relative L2 / |dEE| at 1 spot radius):

    case                    removed   Maslov I   spread I   Maslov dEE1  spread dEE1
    decentred, spill 2e-5   2e-5      1.5e-4     3.4e-3     2.4e-5       2.3e-4
    decentred, spill 1e-3   1.0e-3    1.1e-3     9.0e-3     4.0e-4       1.2e-3
    decentred, spill 9e-3   9.1e-3    3.2e-3     1.4e-2     1.8e-3       2.1e-3
    centred w 0.6 mm        1.4e-4    3.8e-4     1.7e-3     3.9e-6       1.4e-4
    centred w 1.0 mm        2.6e-2    3.9e-3     8.2e-3     1.2e-3       2.0e-3
    centred w 1.5 mm        0.107     6.8e-3     1.3e-2     2.9e-3       4.6e-3
    (0.6, 0) mm             2.7e-3    1.8e-3     1.1e-2     7.8e-4       1.9e-3
    (0.9, 0.9) mm           0.534     2.0e-2     3.3e-2     4.9e-3       7.4e-3

Every row is at or below the spread on intensity and EE at 1 spot radius; at
3 spot radii the low-spill rows differ by 1.4e-4, the evaluator's own on-axis
power loss (P 0.99987 with no aperture at all), above a spread of 1e-5.  The
worst row's dB cut: the Maslov profile follows both references to -50 dB and
smooths the hard-edge diffraction ripples below that.

ASCII only.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

import lumenairy as la
from lumenairy._passivity import ApertureSpillError, PowerGainError

LAM = 1.31e-6
K0 = 2 * np.pi / LAM
F_LENS = 30e-3
W = 30e-3 / 64
N, SPAN = 256, 2.6e-3
DX = SPAN / N


def _singlet(ap=2.5e-3):
    nb = float(la.get_glass_index('N-BK7', LAM))
    R = 2.0 * (nb - 1.0) * F_LENS
    return la.make_singlet(R, -R, 2e-3, 'N-BK7', aperture=ap)


def _beam(x0, y0, w=W, tilt=0.0):
    x = (np.arange(N) - N // 2) * DX
    E = np.exp(-((x[None, :] - x0) ** 2 + (x[:, None] - y0) ** 2) / w ** 2)
    if tilt:
        E = E * np.exp(1j * K0 * tilt * x[None, :])
    return E.astype(np.complex128)


def _mft(U, z, nf, dxf):
    """Fresnel integral from the centred grid to an (nf, nf) window."""
    x1 = (np.arange(N) - N // 2) * DX
    x2 = (np.arange(nf) - nf // 2) * dxf
    V = U * np.exp(1j * K0 * (x1[None, :] ** 2 + x1[:, None] ** 2) / (2 * z))
    A = np.exp(-1j * K0 * np.outer(x2, x1) / z)
    return (A @ V @ A.T) * DX * DX / (LAM * z)


def _focal_intensity_error(out, ref):
    """Focal intensity relative L2 of ``out`` against ``ref`` (absolute units),
    at the reference's best focus, on a 1/8-spot-radius grid."""
    w_spot = LAM * F_LENS / (np.pi * W)
    dxf = w_spot / 8.0
    zs = np.linspace(0.85, 1.02, 35) * F_LENS
    zf = zs[int(np.argmax([np.max(np.abs(_mft(ref, z, 64, 2 * dxf))) for z in zs]))]
    Ir = np.abs(_mft(ref, zf, 128, dxf)) ** 2
    Io = np.abs(_mft(out, zf, 128, dxf)) ** 2
    return float(np.linalg.norm(Io - Ir) / np.linalg.norm(Ir))


def _fp():
    return la.last_numerics_fingerprint() or {}


def _guard(name):
    return [g for g in _fp().get('guards', []) if g.get('guard') == name][-1]


def _traced(E, presc=None):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return np.asarray(la.apply_real_lens_traced(E, prescription=presc or _singlet(),
                                                    wavelength=LAM, dx=DX, ray_subsample=4,
                                                    n_workers=2))


def _analytic(E):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return np.asarray(la.apply_real_lens(E, prescription=_singlet(), wavelength=LAM, dx=DX))


def _maslov(E, presc=None, **kw):
    return np.asarray(la.apply_real_lens_maslov(E, prescription=presc or _singlet(),
                                                wavelength=LAM, dx=DX,
                                                integration_method='stationary_phase', **kw))


def _P(out, E):
    return float(np.sum(np.abs(out) ** 2) / np.sum(np.abs(E) ** 2))


def test_the_levels_are_the_stated_ones():
    from lumenairy.elements import lenses_maslov as LM
    assert LM.APERTURE_REMOVED_WARN == 1e-2
    assert LM.APERTURE_SPILL_REFUSE == 5e-5 and LM.APERTURE_SPILL_WARN == 1e-6


@pytest.mark.parametrize('label,E', [
    ('(0.9, 0.9) mm', _beam(0.9e-3, 0.9e-3)),
    ('(0.6, 0) mm', _beam(0.6e-3, 0.0)),
    ('centred w 1.0 mm', _beam(0.0, 0.0, w=1.0e-3)),
])
def test_stopped_beam_matches_the_stopped_reference_by_profile(label, E):
    """The review's cases: power AND focal profile at or below the spread
    between the two independent stopped references (traced, analytic)."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        out = _maslov(E)
    removed = _fp()['resolved']['entrance_aperture_removed']
    ref, ana = _traced(E), _analytic(E)
    assert abs(_P(out, E) - _P(ref, E)) <= max(abs(_P(ana, E) - _P(ref, E)), 1e-3), label
    assert _focal_intensity_error(out, ref) <= _focal_intensity_error(ana, ref), label
    assert removed > 1e-3


def test_removal_above_one_percent_warns_below_is_silent():
    with pytest.warns(RuntimeWarning, match='entrance clear aperture'):
        _maslov(_beam(0.9e-3, 0.9e-3))
    g = _guard('maslov:entrance_aperture')
    assert g['fired'] is True and 0.53 < g['value'] < 0.54
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        _maslov(_beam(0.6e-3, 0.0))
    assert not [w for w in rec if 'entrance clear aperture' in str(w.message)]
    g = _guard('maslov:entrance_aperture')
    assert g['fired'] is False and 2.5e-3 < g['value'] < 2.8e-3


def test_ignore_restores_the_unstopped_behaviour_and_records_it():
    E = _beam(0.9e-3, 0.9e-3)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        # the unmasked off-axis beam reaches its grid edge; this test checks the record
        out = _maslov(E, entrance_aperture='ignore', on_resample='warn')
    assert any(issubclass(w.category, RuntimeWarning)
               and 'OUTSIDE THE SAMPLED FIELD' in str(w.message) for w in rec)
    r = _fp()['resolved']
    assert r['entrance_aperture_removed'] == 0.0 and 0.53 < r['entrance_aperture_outside'] < 0.54
    assert _fp()['params']['entrance_aperture'] == 'ignore'
    assert _P(out, E) > 0.99                       # the old unstopped answer
    with pytest.raises(ValueError, match='entrance_aperture'):
        _maslov(E, entrance_aperture='off')


def test_mask_is_in_the_lab_frame_whatever_the_input_tilt():
    """The aperture is centred on the element axis in lab coordinates: a beam
    at x0 = 0.6 mm loses the same fraction whether or not it is tilted
    (15 mrad), and that fraction is the analytic in-aperture integral."""
    fr = []
    for tilt in (0.0, 0.015):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            _maslov(_beam(0.6e-3, 0.0, tilt=tilt))
        fr.append(_fp()['resolved']['entrance_aperture_removed'])
    x = (np.arange(N) - N // 2) * DX
    I = np.abs(_beam(0.6e-3, 0.0)) ** 2
    outside = float(I[(x[None, :] ** 2 + x[:, None] ** 2) > (1.25e-3) ** 2].sum() / I.sum())
    assert fr[0] == pytest.approx(fr[1], rel=1e-12)
    assert fr[0] == pytest.approx(outside, rel=0.05)


def test_passivity_is_judged_against_the_unmasked_input():
    """The power-gain check compares with the caller's UNMASKED input: the
    mask's removal shows as a loss and cannot offset a gain.  The tiny
    small-chart quadrature fixture (2.64x, an aperture of 0.15 mm on a w 40 um
    beam) is still refused, and the record carries both numbers."""
    n, dx = 48, 4.0e-6
    x = (np.arange(n) - n / 2) * dx
    E = np.exp(-(x[None, :] ** 2 + x[:, None] ** 2) / (40e-6) ** 2).astype(np.complex128)
    rx = la.make_singlet(6e-3, -6e-3, 0.7e-3, 'N-BK7', aperture=1.5e-4)
    kw = dict(prescription=rx, wavelength=1.0e-6, dx=dx, integration_method='quadrature',
              n_v2=16, poly_order=3, ray_field_samples=8, ray_pupil_samples=8)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(PowerGainError):
            la.apply_real_lens_maslov(E, **kw)
    r = _fp()['resolved']
    assert r['entrance_aperture_removed'] > 0.0 and r['power_ratio_unscaled'] > 2.0
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        out = np.asarray(la.apply_real_lens_maslov(E, on_power_gain='ignore', **kw))
    r = _fp()['resolved']
    assert r['power_ratio_unscaled'] == pytest.approx(_P(out, E), rel=1e-12)


def test_a_smaller_later_stop_keeps_the_spill_guard():
    """A3: a stop the entrance mask cannot represent (here a 0.8 mm
    semi-diameter on the second surface of the 2.5 mm singlet) is judged at the
    entrance plane by the spill guard: refused above 5e-5 with the reason."""
    rx = _singlet()
    rx['surfaces'][1]['semi_diameter'] = 0.8e-3
    E = _beam(0.0, 0.0, w=0.7e-3)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ApertureSpillError, match='smaller stop on a later surface'):
            _maslov(E, presc=rx)
    g = _guard('maslov:aperture_spill')
    assert g['fired'] is True and g['value'] > 5e-5


def test_no_aperture_is_recorded_as_such():
    rx = _singlet()
    rx.pop('aperture_diameter', None)
    for s in rx['surfaces']:
        s.pop('semi_diameter', None)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        _maslov(_beam(0.0, 0.0), presc=rx)
    g = _guard('maslov:entrance_aperture')
    assert g['fired'] is None and 'no aperture' in g['message']


def test_vector_wrapper_masks_once_on_the_raw_pair():
    E = _beam(0.9e-3, 0.9e-3)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        # the masked beam's hard edge is aliased; this test checks the mask is applied once
        out = np.asarray(la.apply_real_lens_maslov_vector(
            np.stack([E, 0.2 * E]), prescription=_singlet(), wavelength=LAM, dx=DX,
            integration_method='stationary_phase', on_resample='warn'))
    assert any(issubclass(w.category, RuntimeWarning)
               and 'in the SAMPLES themselves' in str(w.message) for w in rec)
    r = _fp()['resolved']
    assert 0.53 < r['entrance_aperture_removed'] < 0.54
    # Fresnel transmission ~0.92 of what passes the stop (0.466): a single mask
    assert 0.40 < float(np.sum(np.abs(out) ** 2)) / float(1.04 * np.sum(np.abs(E) ** 2)) < 0.47
