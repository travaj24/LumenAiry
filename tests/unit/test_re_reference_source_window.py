"""re_reference / aggregate refuse a target window wider than the source cell.

Census H11, refactor 1b.  The zero-distance ASM-MFT resample is periodic with
the SOURCE cell (N_s * d_s), so a target window wider than it was filled with
periodic replicas of the source field: study83 smoke b2 put 9.0x the power on
the common grid, with only a kernel-internal warning.  Here the 9x case is
reproduced (target 3x the source cell in each axis), refused by default, and
the remedy (``pad_source=True``) is checked against the exact answer -- the
source field zero-padded -- on the PROFILE (relative L2 of the field and its
largest error), not only on power.  On main the default call returns the 9x
field (``power_out / power_in`` = 9.0).
"""
import warnings

import numpy as np
import pytest

import lumenairy as la
from lumenairy.propagators import carrier_field as CF

LAM = 1.31e-6


def _field(n, dx, w):
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    env = np.exp(-(X ** 2 + Y ** 2) / w ** 2).astype(complex)
    g = CF.FieldGrid(shape=(n, n), dx=dx)
    return CF.CarrierField(envelope=env, grid=g, carrier=CF.CarrierSpec(
        R=np.inf), wavelength=LAM)


def test_replicating_resample_refuses_and_the_padded_remedy_is_exact():
    src = _field(128, 1e-6, 20e-6)
    tgt = CF.FieldGrid(shape=(384, 384), dx=1e-6)         # 3x the cell
    car = CF.CarrierSpec(R=np.inf)
    with pytest.raises(ValueError, match='outside the SOURCE'):
        CF.re_reference(src, car, tgt)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        rep9 = CF.re_reference(src, car, tgt, on_source_window='ignore')
    p_in = src.power()
    assert rep9.power() / p_in == pytest.approx(9.0, rel=1e-3)   # the defect
    out = CF.re_reference(src, car, tgt, pad_source=True)
    exact = np.pad(src.envelope, 128)                   # zero outside source
    e = out.envelope
    rel = np.linalg.norm(e - exact) / np.linalg.norm(exact)
    assert rel < 1e-10
    assert np.abs(e - exact).max() / np.abs(exact).max() < 1e-10
    assert out.power() / p_in == pytest.approx(1.0, abs=1e-12)
    fp = la.numerics_fingerprint(out)
    m = [g for g in fp['guards'] if g['guard'] == 'on_source_window:measurement']
    assert m and m[0]['fired'] and m[0]['disposition'] == 'pad'


def test_a_target_inside_the_source_cell_is_untouched():
    src = _field(256, 1e-6, 20e-6)
    tgt = CF.FieldGrid(shape=(200, 200), dx=1.1e-6, origin=(5e-6, -3e-6))
    car = CF.CarrierSpec(R=np.inf)
    a = CF.re_reference(src, car, tgt)
    b = CF.re_reference(src, car, tgt, pad_source=True)     # no-op here
    assert np.array_equal(a.envelope, b.envelope)


def test_offset_window_counts_twice():
    """An off-centre window spends the cell at weight two: 2|c| + W > P."""
    src = _field(128, 1e-6, 10e-6)
    tgt = CF.FieldGrid(shape=(100, 100), dx=1e-6, origin=(20e-6, 0.0))
    with pytest.raises(ValueError, match='outside the SOURCE'):
        CF.re_reference(src, CF.CarrierSpec(R=np.inf), tgt)


def test_aggregate_forwards_the_guard():
    src = _field(128, 1e-6, 20e-6)
    tgt = CF.FieldGrid(shape=(384, 384), dx=1e-6)
    car = CF.CarrierSpec(R=np.inf)
    with pytest.raises(ValueError, match='outside the SOURCE'):
        CF.aggregate([src, src], car, tgt)
    res = CF.aggregate([src, src], car, tgt, weights=[1.0, -0.5],
                       pad_source=True)
    exact = 0.5 * np.pad(src.envelope, 128)
    assert np.linalg.norm(res.field.envelope - exact) / np.linalg.norm(
        exact) < 1e-10
