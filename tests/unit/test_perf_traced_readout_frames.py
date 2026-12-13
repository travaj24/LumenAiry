"""perf/traced-pipeline: the multi-window exact readout must be BIT-IDENTICAL
to calling the single-window readout once per window.

``carrier_referenced_exact_focus_readout_frames`` shares the frame-independent
prefix (sphere reference, resample, reconstruction, forward FFT, transfer
function) between windows.  Its whole claim is that it runs the same
operations on the same inputs as the per-window call, so the test asks for
``np.array_equal`` -- not a tolerance -- over a ladder of configurations
(centred / decentred / tilted input, complex128 / complex64, windows on and
off the chief ray), and for the reported Bluestein period to agree too.
The public ``angular_spectrum_propagate_mft`` is split into two helpers by the
same change; its output is pinned against an inline copy of the pre-split
arithmetic below.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from lumenairy.propagators.carrier import (
    carrier_referenced_exact_focus_readout,
    carrier_referenced_exact_focus_readout_frames,
)

LAM = 1.31e-6


def _field(n, dx, R, w, dtype=np.complex128, x0=0.0, y0=0.0, L=0.0, M=0.0):
    c = (np.arange(n) - n / 2) * dx
    X, Y = c[None, :], c[:, None]
    r2 = (X - x0) ** 2 + (Y - y0) ** 2
    k = 2 * np.pi / LAM
    S = np.sign(R) * (np.sqrt(r2 + R * R) - abs(R))
    E = np.exp(-r2 / w ** 2) * np.exp(1j * k * (S + L * X + M * Y))
    E = E * (1.0 + 0.05 * np.cos(3e4 * X) * np.sin(2e4 * Y))   # aberration
    return E.astype(dtype)


CASES = [
    # name, n, dx, R, w, dtype, centre, tilt, windows
    ('onaxis_full', 512, 2.0e-6, -2.0e-3, 2.0e-4, np.complex128,
     (0.0, 0.0), (0.0, 0.0),
     [(0.0, 0.0), (6.0e-6, -4.0e-6), (-1.2e-5, 8.0e-6)]),
    ('onaxis_c64', 512, 2.0e-6, -2.0e-3, 2.0e-4, np.complex64,
     (0.0, 0.0), (0.0, 0.0),
     [(0.0, 0.0), (4.0e-6, 2.0e-6)]),
    ('decentred_tilted', 512, 2.0e-6, -2.0e-3, 1.5e-4, np.complex128,
     (1.0e-4, -6.0e-5), (0.01, -0.006),
     [(1.0e-4 + 2.0e-3 * 0.0, -6.0e-5), (1.1e-4, -5.0e-5)]),
]


@pytest.mark.parametrize('case', CASES, ids=[c[0] for c in CASES])
def test_frames_bit_identical_to_per_window_calls(case):
    name, n, dx, R, w, dt, centre, tilt, windows = case
    E = _field(n, dx, R, w, dt, x0=centre[0], y0=centre[1],
               L=tilt[0], M=tilt[1])
    z = abs(R) * 0.98
    kw = dict(dx_out=2e-7, N_out=64, window_factor=6.0, centre=centre,
              tilt=tilt, on_replica='warn', on_readout_window='warn')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        ref, pref = [], []
        for c in windows:
            p = {}
            ref.append(carrier_referenced_exact_focus_readout(
                E, R, z, LAM, dx, centre_out=c, _period_out=p, **kw))
            pref.append(p)
        pnew = [{} for _ in windows]
        new = carrier_referenced_exact_focus_readout_frames(
            E, R, z, LAM, dx, centres_out=windows, _period_out=pnew, **kw)
    assert len(new) == len(ref)
    for a, b, pa, pb in zip(ref, new, pref, pnew):
        assert a.dtype == b.dtype and a.shape == b.shape
        assert np.array_equal(a.view(np.uint8), b.view(np.uint8))
        assert pa == pb


def test_full_grid_leg_mode_bit_identical():
    """The staged pipeline's leg 'full': N_fine = N, window_factor 1e6."""
    n, dx, R = 384, 2.0e-6, -1.5e-3
    E = _field(n, dx, R, 1.8e-4)
    kw = dict(dx_out=2e-7, N_out=48, N_fine=n, window_factor=1e6,
              on_replica='warn', on_readout_window='warn')
    wins = [(0.0, 0.0), (2e-6, 0.0), (0.0, -3e-6), (5e-6, 5e-6)]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        ref = [carrier_referenced_exact_focus_readout(
            E, R, abs(R), LAM, dx, centre_out=c, **kw) for c in wins]
        new = carrier_referenced_exact_focus_readout_frames(
            E, R, abs(R), LAM, dx, centres_out=wins, **kw)
    for a, b in zip(ref, new):
        assert np.array_equal(a.view(np.uint8), b.view(np.uint8))


def test_asm_mft_public_output_unchanged_by_the_split():
    """Inline copy of the pre-split angular_spectrum_propagate_mft arithmetic
    (NumPy branch) against the public function: bit-identical."""
    from lumenairy.propagators import fft_infra as FI
    from lumenairy.propagators._bluestein import _bluestein_centred_2d
    from lumenairy.propagators.mft import angular_spectrum_propagate_mft
    n, dx, z = 256, 1.0e-6, 3.0e-4
    rng = np.random.default_rng(3)
    E = (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))
    E = E * np.exp(-(((np.arange(n) - n / 2) * dx)[None, :] ** 2
                     + ((np.arange(n) - n / 2) * dx)[:, None] ** 2) / (6e-5) ** 2)
    dxo, No, co = 2.5e-7, 64, (3e-6, -2e-6)
    got = angular_spectrum_propagate_mft(E, z, LAM, dx, dxo, No, centre_out=co,
                                         bandlimit=True,
                                         _bluestein_separable=True)
    # pre-split reference
    k = 2 * np.pi / LAM
    fx = (np.arange(n, dtype=np.float64) - n // 2) / (n * dx)
    kx = (2 * np.pi * fx) ** 2
    kz2 = k * k - kx[None, :] - kx[:, None]
    pm = kz2 > 0
    kz = np.where(pm, np.sqrt(np.where(pm, kz2, 0.0)), 0.0)
    from lumenairy.propagators.mft import _asm_H_from_kz
    H = _asm_H_from_kz(kz, pm, z, E.dtype, np)
    fmax = n * dx / (2.0 * LAM * abs(z))
    bl = (np.abs(fx)[None, :] < fmax) & (np.abs(fx)[:, None] < fmax)
    H = np.where(bl, H, 0.0).astype(E.dtype)
    A = np.fft.fftshift(FI._fft2(np.fft.ifftshift(E))) * H
    alpha = dxo / (n * dx)
    kc_x = No / 2.0 - co[0] / dxo
    kc_y = No / 2.0 - co[1] / dxo
    F = _bluestein_centred_2d(A, alpha, alpha, No, No,
                              n_centre_in_x=float(n // 2),
                              n_centre_in_y=float(n // 2),
                              k_centre_out_x=kc_x, k_centre_out_y=kc_y,
                              sign=+1, xp=np, fft2=FI._fft2, ifft2=FI._ifft2,
                              target_cdtype=E.dtype, separable=True,
                              method='auto')
    ref = F * E.dtype.type(1.0 / (n * n))
    assert np.array_equal(got.view(np.uint8), ref.view(np.uint8))
