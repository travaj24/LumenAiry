"""A stated FGA momentum grid and the beamlet width.

A uniform momentum sum of spacing ``dp = 2 p_max / (n_p - 1)`` makes each
beamlet's reconstruction periodic with period ``wavelength / dp``; the
replicas sit at ``exp(-(wavelength / (dp w0))^2 / 4)`` of the beamlet's
weight, 1e-5 at ``wavelength / (dp w0) = 6.8``.  The automatic grid meets
that by construction.  A grid the caller states is honoured: the automatic
width is capped to it (floored at 5 pixels), and a stated grid that breaks the
condition at the width in use is refused, the message naming the n_p that
meets it.

Measured with the width matched to the optics and the grid stated (5 mm past
a low-NA singlet, w 150 um, 128 x 8 um, against the split-step element plus
the exact angular spectrum): p_max 0.02 / n_p 9 (ratio 3.15) came back 0.19
relative L2 off (P 1.27), 0.03 / 11 (2.63) 0.49 (P 1.98), 0.03 / 21 (5.25)
2.0e-3.

ASCII only.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

import lumenairy as la
from lumenairy.propagators import fga

pytest.importorskip('numba')

LAM = 1e-6
N, DX, Z = 128, 8e-6, 5e-3


def _low_na():
    return la.make_singlet(R1=0.02, R2=-0.02, d=2e-3, glass='N-BK7',
                           aperture=0.9e-3)


def _beam(w=150e-6):
    x = (np.arange(N) - N / 2) * DX
    X, Y = np.meshgrid(x, x)
    return np.exp(-(X ** 2 + Y ** 2) / w ** 2).astype(complex)


def _rec():
    return (la.last_numerics_fingerprint() or {}).get('resolved', {})


def _kw(**extra):
    return dict(prescription=_low_na(), wavelength=LAM, dx=DX,
                output_plane_distance=Z, **extra)


def test_a_stated_grid_caps_the_automatic_width_and_is_accurate():
    """p_max 0.03, n_p 21 (dp 0.003): the matched width (63.5 um) gives
    wavelength / (dp w0) = 5.25; the cap brings the width to 49 um (ratio
    6.79).  Against the split-step element plus the exact angular spectrum
    the capped call is within the 3e-3 target (measured: see the bar)."""
    E = _beam()
    out = np.asarray(la.apply_real_lens_fga(E, **_kw(p_max=0.03, n_p=21)))
    rec = _rec()
    assert rec['fga_w0_source'] == 'capped by the stated momentum grid', rec
    w_cap = LAM / (fga._DP_REPLICA_FACTOR * 0.003)
    assert abs(rec['fga_w0'] - w_cap) <= 1e-12, (rec['fga_w0'], w_cap)
    assert rec['fga_momentum_replica_ratio'] >= fga._DP_REPLICA_FACTOR * (1 - 1e-3)
    ref = np.asarray(la.angular_spectrum_propagate(
        np.asarray(la.apply_real_lens(E, prescription=_low_na(), wavelength=LAM,
                                      dx=DX)), Z, LAM, DX))
    err = float(np.linalg.norm(out - ref) / np.linalg.norm(ref))
    assert err < 3e-3, err


def test_an_unstated_grid_keeps_the_matched_width():
    la.apply_real_lens_fga(_beam(), **_kw())
    assert _rec()['fga_w0_source'] == 'matched'
    la.apply_real_lens_fga(_beam(), **_kw(p_max=0.03))
    assert _rec()['fga_w0_source'] == 'matched'


def test_a_grid_too_coarse_at_the_floor_width_is_refused_naming_n_p():
    """p_max 0.03, n_p 11 (dp 0.006): the cap (24.5 um) is under the 5-pixel
    floor (40 um), where the ratio is 4.17 -- refused before the transport,
    naming n_p >= 18 at that width."""
    with pytest.raises(ValueError, match=r'n_p >= 18 at this width') as exc:
        la.apply_real_lens_fga(_beam(), **_kw(p_max=0.03, n_p=11))
    assert 'stated momentum grid' in str(exc.value)
    assert _rec()['fga_w0_source'] == 'floor'


def test_the_named_n_p_is_accepted_when_passed_back():
    la.apply_real_lens_fga(_beam(), **_kw(p_max=0.03, n_p=18))
    assert _rec()['fga_momentum_replica_ratio'] >= fga._DP_REPLICA_FACTOR * (1 - 1e-3)


def test_a_stated_width_is_judged_not_narrowed():
    """w0 63.5 um stated with p_max 0.02, n_p 15 (ratio 5.51): refused, the
    width left as stated; on 'warn' it runs with the warning."""
    w = 63.46e-6
    with pytest.raises(ValueError, match='stated momentum grid'):
        la.apply_real_lens_fga(_beam(), **_kw(w0=w, p_max=0.02, n_p=15))
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        la.apply_real_lens_fga(_beam(), **_kw(w0=w, p_max=0.02, n_p=15,
                                               on_beamlet_width='warn'))
    assert any('stated momentum grid' in str(r.message) for r in rec)
    r = _rec()
    assert r['fga_w0_source'] == 'caller (w0)' and r['fga_w0'] == w
    assert 5.4 < r['fga_momentum_replica_ratio'] < 5.6


def test_the_vector_entry_applies_the_same_rule():
    E = _beam()
    J = np.stack([E, 0.5j * E])
    with pytest.raises(ValueError, match=r'n_p >= 18 at this width'):
        la.apply_real_lens_fga_vector(J, **_kw(p_max=0.03, n_p=11))
    la.apply_real_lens_fga_vector(J, **_kw(p_max=0.03, n_p=21))
    assert _rec()['fga_w0_source'] == 'capped by the stated momentum grid'
