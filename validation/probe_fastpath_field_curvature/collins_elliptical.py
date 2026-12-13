"""carrier_referenced_focus_readout on an ELLIPTICAL beam: transport='collins'
vs 'sziklas' vs an exact angular-spectrum zoom of the full field.

usage: python collins_elliptical.py   (from the worktree root)
"""
import sys
import warnings

import numpy as np

sys.path.insert(0, '.')
import lumenairy as la  # noqa: E402
from lumenairy.propagators.carrier import carrier_referenced_focus_readout  # noqa: E402

LAM = 1.31e-6
K = 2 * np.pi / LAM


def run(N, dx, wx, wy, R=-20e-3):
    x = (np.arange(N) - N // 2) * dx
    X, Y = np.meshgrid(x, x)
    env = np.exp(-(X / wx) ** 2 - (Y / wy) ** 2).astype(complex)
    z = -R
    dxo, No = 2e-6, 128
    out = {}
    for tr in ('collins', 'sziklas'):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            out[tr] = np.asarray(carrier_referenced_focus_readout(
                env, R, z, LAM, dx, dx_out=dxo, N_out=No, transport=tr,
                on_focus_containment='ignore', on_replica='ignore'))
    full = env * np.exp(1j * K * (X ** 2 + Y ** 2) / (2 * R))
    ref = np.asarray(la.angular_spectrum_propagate_mft(full, z, LAM, dx, dxo, No,
                                                       bandlimit=False))
    Pin = float(np.sum(np.abs(env) ** 2)) * dx * dx
    for tr, F in out.items():
        P = float(np.sum(np.abs(F) ** 2)) * dxo * dxo
        c = np.vdot(ref, F) / np.vdot(ref, ref)
        fe = np.linalg.norm(F - c * ref) / np.linalg.norm(F)
        Ie = np.linalg.norm(np.abs(F) ** 2 - np.abs(ref) ** 2) / np.linalg.norm(np.abs(ref) ** 2)
        print(f"  N={N} dx={dx*1e6:.1f}um w=({wx*1e3:.2f},{wy*1e3:.2f})mm {tr:8s}: P/Pin {P/Pin:.5f}  "
              f"field {fe:.2e}  I {Ie:.2e}", flush=True)
    Pr = float(np.sum(np.abs(ref) ** 2)) * dxo * dxo
    print(f"  reference P/Pin {Pr/Pin:.5f}", flush=True)


if __name__ == '__main__':
    for (wx, wy) in ((0.30e-3, 0.20e-3), (0.20e-3, 0.30e-3), (0.25e-3, 0.25e-3)):
        for N, dx in ((512, 4e-6), (768, 3e-6)):
            run(N, dx, wx, wy)
