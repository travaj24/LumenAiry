"""The FGA element keeps the sign of its field past the plane where its beamlet
amplitude factor turns through pi, and refuses a prescription inside which
that happens.

The Herman-Kluk factor ``a = sqrt(det Z)`` was taken as the principal root.
Past a thin lens each principal-axis phase of a beamlet passes pi/2 at about
twice the focal length, ``arg det Z`` crosses pi there, and the principal root
flips: a w 150 um beam through an R +-20 mm singlet came back with a phase
offset of exactly pi from 40 mm on (relative L2 error 2.0, silently), on the
scalar, vector and coarse paths alike.  The root is now continued along the
image-side leg; a crossing inside the prescription (a two-lens relay) is read
before the transport and refused under ``on_beamlet_width``.

References: the split-step element plus the exact angular spectrum on a grid
zero-padded 4x.  ``dq_step=5`` is stated so the rows do not depend on the
default centre spacing.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

import lumenairy as la
from lumenairy.propagators import fga

pytest.importorskip('numba')

LAM, N, DX, W = 1e-6, 128, 8e-6, 150e-6
PAD = 3 * N // 2


def _beam():
    x = (np.arange(N) - N / 2) * DX
    X, Y = np.meshgrid(x, x)
    return np.exp(-(X ** 2 + Y ** 2) / W ** 2).astype(complex)


def _singlet(radius_y=None):
    p = la.make_singlet(R1=0.02, R2=-0.02, d=2e-3, glass='N-BK7', aperture=2.5e-3)
    if radius_y is not None:
        p = dict(p)
        s = [dict(q) for q in p['surfaces']]
        s[0]['radius_y'] = radius_y
        p['surfaces'] = s
    return p


def _relay(gap):
    a = _singlet()
    return {'name': 'relay', 'aperture_diameter': 2.5e-3,
            'surfaces': [dict(s) for s in a['surfaces']] * 2,
            'thicknesses': [2e-3, gap, 2e-3]}


def _ref(E, p, z):
    a = np.asarray(la.apply_real_lens(np.pad(E, PAD), prescription=p, wavelength=LAM, dx=DX))
    return np.asarray(la.angular_spectrum_propagate(a, z, LAM, DX))[PAD:PAD + N, PAD:PAD + N]


def _offset_err(out, ref):
    """(fitted phase offset of out against ref, relative L2 error)."""
    c = np.vdot(ref, out) / np.vdot(ref, ref)
    return float(np.angle(c)), float(np.linalg.norm(out - ref) / np.linalg.norm(ref))


def _fga(E, p, z, **kw):
    return np.asarray(la.apply_real_lens_fga(E, prescription=p, wavelength=LAM, dx=DX,
                                             output_plane_distance=z, dq_step=5, **kw))


def _principal_only(monkeypatch):
    """The prefactor as it was: principal root, no continuation on the leg."""
    orig = fga._hk_prefactor
    monkeypatch.setattr(fga, '_hk_prefactor',
                        lambda M, go, gi, kw2, *a, **k: orig(M, go, gi, kw2))


@pytest.mark.parametrize('zmm', [40, 45, 52, 60])
def test_the_field_past_twice_the_focal_length_keeps_its_sign(zmm, monkeypatch):
    """Phase offset against the reference: 0 now; pi with the principal root
    (measured +-3.14 at every one of these planes)."""
    E, p, z = _beam(), _singlet(), zmm * 1e-3
    ref = _ref(E, p, z)
    off, err = _offset_err(_fga(E, p, z), ref)
    assert abs(off) < 0.05, off
    if zmm == 45:
        assert err < 3e-3, err                  # measured 1.07e-3
    _principal_only(monkeypatch)
    off_old, err_old = _offset_err(_fga(E, p, z), ref)
    assert abs(abs(off_old) - np.pi) < 0.05, off_old
    assert err_old > 1.9, err_old


def test_before_the_turn_the_field_is_unchanged_bit_for_bit(monkeypatch):
    """At 5 and 30 mm no beamlet's factor has turned through pi: the continued
    root is the principal root, bit for bit."""
    E, p = _beam(), _singlet()
    new = [_fga(E, p, z) for z in (5e-3, 30e-3)]
    _principal_only(monkeypatch)
    old = [_fga(E, p, z) for z in (5e-3, 30e-3)]
    for a, b in zip(new, old):
        assert np.array_equal(a, b)


def test_an_astigmatic_lens_keeps_its_sign_past_its_turn(monkeypatch):
    """Line foci near 19.7 and 23.6 mm (surface 1 radius 30 mm in y): one turn
    of pi between 42 and 44 mm, where the two principal-axis phases sum to pi
    (not two steps of pi/2, not at either line focus).  At 46 mm: offset 0
    now, pi with the principal root."""
    E, p, z = _beam(), _singlet(radius_y=0.03), 46e-3
    ref = _ref(E, p, z)
    off, _ = _offset_err(_fga(E, p, z), ref)
    assert abs(off) < 0.05, off
    _principal_only(monkeypatch)
    off_old, _ = _offset_err(_fga(E, p, z), ref)
    assert abs(abs(off_old) - np.pi) < 0.05, off_old


def test_the_vector_entry_keeps_its_sign(monkeypatch):
    E, p, z = _beam(), _singlet(), 45e-3
    ref = _ref(E, p, z)
    Ev = np.stack([E, np.zeros_like(E)])
    out = la.apply_real_lens_fga_vector(Ev, prescription=p, wavelength=LAM, dx=DX,
                                        output_plane_distance=z, dq_step=5)
    off, err = _offset_err(np.asarray(out[0]), ref)
    assert abs(off) < 0.05, off
    _principal_only(monkeypatch)
    out = la.apply_real_lens_fga_vector(Ev, prescription=p, wavelength=LAM, dx=DX,
                                        output_plane_distance=z, dq_step=5)
    off_old, _ = _offset_err(np.asarray(out[0]), ref)
    assert abs(abs(off_old) - np.pi) < 0.05, off_old


def test_the_coarse_path_keeps_its_sign(monkeypatch):
    E, p, z = _beam(), _singlet(), 45e-3
    ref = _ref(E, p, z)
    off, _ = _offset_err(_fga(E, p, z, coarse_stride=2), ref)
    assert abs(off) < 0.05, off
    _principal_only(monkeypatch)
    off_old, _ = _offset_err(_fga(E, p, z, coarse_stride=2), ref)
    assert abs(abs(off_old) - np.pi) < 0.05, off_old


def test_a_relay_whose_frame_passes_a_focus_inside_is_refused():
    """Two R +-20 mm singlets 30 mm apart, read 20 mm past the second: the
    factor's phase is tracked to 1.15 pi at the last surface, so the
    principal root there has the wrong sign.  Refused by default; under
    'warn' the answer is indeed the reference with its sign flipped
    (measured offset pi, error 2.0, 8.4e-4 after the sign)."""
    E, p, z = _beam(), _relay(30e-3), 20e-3
    with pytest.raises(ValueError, match='passes a focus inside the element'):
        _fga(E, p, z)
    rec = la.last_numerics_fingerprint()['resolved']
    assert rec['fga_frame_focus_rays'] > 0
    assert 1.05 < rec['fga_frame_focus_phase'] < 1.3, rec['fga_frame_focus_phase']
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        out = _fga(E, p, z, on_beamlet_width='warn')
    msgs = [str(m.message) for m in w if issubclass(m.category, RuntimeWarning)]
    assert any('passes a focus inside the element' in m for m in msgs), msgs
    assert all('passes a focus inside the element' in m for m in msgs), msgs
    off, err = _offset_err(out, _ref(E, p, z))
    assert abs(abs(off) - np.pi) < 0.05 and err > 1.9, (off, err)


@pytest.mark.parametrize('case', ['singlet 5 mm', 'singlet 45 mm', 'two singlets 3 mm apart'])
def test_the_frame_focus_reading_is_silent_without_an_internal_focus(case):
    E = _beam()
    if case.startswith('two'):
        p, z = _relay(3e-3), 5e-3
    else:
        p, z = _singlet(), float(case.split()[1]) * 1e-3
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        try:
            _fga(E, p, z, on_power_gain='warn')
        except ValueError as e:                 # another guard is not under test
            assert 'focus inside' not in str(e), str(e)
    assert not any('focus inside' in str(m.message) for m in w)
    rec = la.last_numerics_fingerprint()['resolved']
    assert rec['fga_frame_focus_rays'] == 0
    assert rec['fga_frame_focus_phase'] < 0.95, rec['fga_frame_focus_phase']
