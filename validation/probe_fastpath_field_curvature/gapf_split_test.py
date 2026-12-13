"""GAP-FOCUS fault A, isolated: the carrier step on a FAST converging beam, with and without envelope angles.

The field E(r) = A(r) exp(i k W(r)) exp(i k S_sphere(r; R)) (A Gaussian of 1/e^2 radius w, W an optional
spherical-aberration phase W40 (r/w)^4 in metres) is carried a distance z the way the chain's sphere-frame leg
does it -- envelope E conj(sphere(R)) through propagate_carrier_referenced, then re-attached to sphere(R + z) --
and compared with the EXACT propagation of the same field (radial QDHT, non-paraxial), point by point.

usage: python gapf_split_test.py <R_mm> <w_mm> <W40_waves list> <z_mm list> [N] [dx_um]
"""
import json
import sys

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import j0, j1, jn_zeros

from lumenairy.propagators import carrier as CR

R = float(sys.argv[1]) * 1e-3
W = float(sys.argv[2]) * 1e-3
W40S = [float(v) for v in sys.argv[3].split(',')]
ZL = [float(v) * 1e-3 for v in sys.argv[4].split(',')]
N = int(sys.argv[5]) if len(sys.argv) > 5 else 1024
DX = float(sys.argv[6]) * 1e-6 if len(sys.argv) > 6 else 10e-6
LAM = 1.31e-6
K = 2 * np.pi / LAM
NQ, RMAX = 9000, 6.5e-3
alpha = jn_zeros(0, NQ + 1)
S_ = alpha[-1]
alpha = alpha[:-1]
r_n = alpha * RMAX / S_
nu = alpha / (2 * np.pi * RMAX)
J1a = np.abs(j1(alpha))
T = (2.0 / S_) * j0(np.outer(alpha, alpha) / S_) / np.outer(J1a, J1a)
kz = 2 * np.pi * np.sqrt((1 / LAM ** 2 - nu ** 2).astype(complex))
prop = lambda E, z: (T @ ((T @ (E / J1a)) * np.where(nu < 1 / LAM, np.exp(1j * kz * z), 0))) * J1a
sphere = lambda r, Rc: np.exp(1j * K * np.sign(Rc) * (np.sqrt(r * r + Rc * Rc) - abs(Rc)))
AP = 4e-3     # clear aperture radius (as the singlet)


def field(r, W40):
    A = np.exp(-(r / W) ** 2) * (r <= AP)
    return A * np.exp(1j * K * W40 * LAM * (r / W) ** 4) * sphere(r, R)


def spl(r, E):
    i = np.where(np.abs(E) > 1e-9 * np.abs(E).max())[0]
    rf, Ef = r[i[0]:i[-1] + 1], E[i[0]:i[-1] + 1]
    A, P = CubicSpline(rf, np.abs(Ef)), CubicSpline(rf, np.unwrap(np.angle(Ef)))
    def f(rq):
        o = np.zeros(rq.shape, complex)
        ins = (rq >= rf[0]) & (rq <= rf[-1])
        o[ins] = A(rq[ins]) * np.exp(1j * P(rq[ins]))
        return o
    return f


xx = (np.arange(N) - N / 2) * DX
X, Y = np.meshgrid(xx, xx)
RR = np.hypot(X, Y)
out = {}
for W40 in W40S:
    env = (field(RR, W40) * np.conj(sphere(RR, R))).astype(complex)
    Eexact0 = field(r_n, W40)
    th_env, nyq = CR._gap_envelope_angular_spread(env, DX, LAM)[:2]
    NA = W / abs(R)
    th = None
    for z in ZL:
        import os, time
        _t0 = time.perf_counter()
        if os.environ.get('GAPF_EXACT') == '1':
            env_o, R_o, dx_o, _info = CR._exact_sphere_leg(env, R, z, LAM, DX)
        else:
            res = CR.propagate_carrier_referenced(env, R, z, LAM, DX)
            env_o, R_o, dx_o, _info = np.asarray(res[0]), float(res[1]), float(res[2]), {}
        _dt = time.perf_counter() - _t0
        n = env_o.shape[-1]
        row = env_o[n // 2, n // 2:]
        rc = np.arange(row.size) * dx_o
        Ec = row * sphere(rc, R_o)
        ex = prop(Eexact0, z)
        # compare on the chain's samples inside the beam, envelope frame of the exact field (carrier removed)
        sel = (rc > 0) & (np.abs(row) > 1e-3 * np.abs(row).max())
        Er = spl(r_n, ex * np.conj(sphere(r_n, R_o)))(rc[sel]) * sphere(rc[sel], R_o)
        w = rc[sel] * np.gradient(rc)[sel]
        c = np.sum(np.conj(Er) * Ec[sel] * w) / np.sum(np.abs(Er) ** 2 * w)
        rel = float(np.sqrt(np.sum(np.abs(Ec[sel] - c * Er) ** 2 * w) / np.sum(np.abs(Ec[sel]) ** 2 * w)))
        Q = K * z * NA ** 2 * th_env ** 2
        out['W40 %.2f z %.2f' % (W40, z * 1e3)] = dict(field_relL2=rel, theta_env=float(th_env), nyq_frac=float(nyq), NA=NA, Q_rad=float(Q))
        print('R %.1f mm w %.2f mm (NA %.3f) W40 %.2f waves theta_env %.4f rad, z %.2f mm: Q = k z NA^2 theta^2 = %.4f rad, field relL2 %.4f  [%s %.2f s %s]' % (R * 1e3, W * 1e3, NA, W40, th_env, z * 1e3, Q, rel, 'EXACT' if _info else 'co-moving', _dt, _info), flush=True)
json.dump(out, open('split_test_R%g_w%g.json' % (R * 1e3, W * 1e3), 'w'), indent=1)
