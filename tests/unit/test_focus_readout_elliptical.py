"""carrier_referenced_focus_readout with the default transport='collins' on
an ELLIPTICAL beam (2026-12-05, found by the invariants review).

The Collins standoff leg sizes its output lattice per axis and returns
``dx = (dx_x, dx_y)``, ``R = (R_x, R_y)`` for an x / y-asymmetric beam; the
readout took ``[0]`` of both and reconstructed / zoomed the y axis with the x
pitch and radius.  Measured at focus (R = -20 mm), N 512 / 768: power
1.0217 / 1.0127 for a 0.30 x 0.20 mm beam and 0.9788 / 0.9874 transposed,
field 1.0-2.2e-2 and focal intensity 2.1-3.6e-2 off the exact ASM zoom;
circular beams exact; transport='sziklas' 3.7e-4.  Now both axes are carried.
See validation/probe_fastpath_field_curvature/collins_elliptical.py.
"""
import warnings

import numpy as np
import pytest

import lumenairy as la
from lumenairy.propagators.carrier import carrier_referenced_focus_readout

LAM = 1.31e-6
K = 2 * np.pi / LAM
R = -20e-3


def _scores(N, dx, wx, wy, transport):
    x = (np.arange(N) - N // 2) * dx
    X, Y = np.meshgrid(x, x)
    env = np.exp(-(X / wx) ** 2 - (Y / wy) ** 2).astype(complex)
    dxo, No = 2e-6, 128
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        F = np.asarray(carrier_referenced_focus_readout(
            env, R, -R, LAM, dx, dx_out=dxo, N_out=No, transport=transport,
            on_focus_containment='ignore', on_replica='ignore'))
    full = env * np.exp(1j * K * (X ** 2 + Y ** 2) / (2 * R))
    ref = np.asarray(la.angular_spectrum_propagate_mft(full, -R, LAM, dx, dxo,
                                                       No, bandlimit=False))
    P = float(np.sum(np.abs(F) ** 2)) * dxo * dxo
    Pin = float(np.sum(np.abs(env) ** 2)) * dx * dx
    c = np.vdot(ref, F) / np.vdot(ref, ref)
    fe = float(np.linalg.norm(F - c * ref) / np.linalg.norm(F))
    Ie = float(np.linalg.norm(np.abs(F) ** 2 - np.abs(ref) ** 2)
               / np.linalg.norm(np.abs(ref) ** 2))
    return P / Pin, fe, Ie


@pytest.mark.parametrize('N,dx', [(512, 4e-6), (768, 3e-6)])
@pytest.mark.parametrize('wx,wy', [(0.30e-3, 0.20e-3), (0.20e-3, 0.30e-3)])
@pytest.mark.parametrize('transport', ['collins', 'sziklas'])
def test_elliptical_beam_matches_the_exact_zoom(N, dx, wx, wy, transport):
    p, fe, Ie = _scores(N, dx, wx, wy, transport)
    assert abs(p - 1.0) < 1e-4, p            # collins before: 1.0217 / 0.9788
    assert fe < 2e-3, fe                     # before: 1.0-2.2e-2
    assert Ie < 2e-3, Ie                     # before: 2.1-3.6e-2
