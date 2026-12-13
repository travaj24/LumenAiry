"""GAP-FOCUS fault A calibration: the present carrier step's field error against Q = k z (w/|R|)^2 theta_env^2,
sweeping carrier NA (w/|R|), envelope aberration (W40) and distance z SEPARATELY.

Field: Gaussian (1/e^2 radius w, 4 mm clear aperture) on an exact converging sphere R, with W40 waves of
spherical aberration (W40 (r/w)^4) in the envelope; carried z by propagate_carrier_referenced (the chain's
sphere-frame step) and compared with the exact radial propagation (QDHT, non-paraxial).  theta_env from the
chain's own estimator.  Writes <out>.json and <out>.png (error vs Q, one plot, points marked by which of the three
was swept).

usage: python gapf_q_sweep.py <out_prefix>
"""
import json
import sys

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import j0, j1, jn_zeros

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from lumenairy.propagators import carrier as CR  # noqa: E402

OUT = sys.argv[1]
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
AP = 4e-3
N, DX = 1024, 10e-6
xx = (np.arange(N) - N / 2) * DX
X, Y = np.meshgrid(xx, xx)
RR = np.hypot(X, Y)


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


def case(R, w, W40, z):
    fld = lambda r: np.exp(-(r / w) ** 2) * (r <= AP) * np.exp(1j * K * W40 * LAM * (r / w) ** 4) * sphere(r, R)
    env = (fld(RR) * np.conj(sphere(RR, R))).astype(complex)
    th = float(CR._gap_envelope_angular_spread(env, DX, LAM)[0])
    res = CR.propagate_carrier_referenced(env, R, z, LAM, DX)
    eo, Ro, dxo = np.asarray(res[0]), float(res[1]), float(res[2])
    n = eo.shape[-1]
    row = eo[n // 2, n // 2:]
    rc = np.arange(row.size) * dxo
    Ec = row * sphere(rc, Ro)
    ex = prop(fld(r_n), z)
    sel = (rc > 0) & (np.abs(row) > 1e-3 * np.abs(row).max())
    Er = spl(r_n, ex * np.conj(sphere(r_n, Ro)))(rc[sel]) * sphere(rc[sel], Ro)
    wt = rc[sel] * np.gradient(rc)[sel]
    c = np.sum(np.conj(Er) * Ec[sel] * wt) / np.sum(np.abs(Er) ** 2 * wt)
    err = float(np.sqrt(np.sum(np.abs(Ec[sel] - c * Er) ** 2 * wt) / np.sum(np.abs(Ec[sel]) ** 2 * wt)))
    na = min(w, AP) / abs(R)
    return dict(R_mm=R * 1e3, w_mm=w * 1e3, W40=W40, z_mm=z * 1e3, na=na, theta_env=th, nyq_frac=th / (LAM / (2 * DX)),
                Q=K * z * na ** 2 * th ** 2, err=err)


rows = []
# base point and one-axis sweeps
base = dict(R=-11.394e-3, w=2.0e-3, W40=1.0, z=2e-3)
sweeps = {
    'NA (w)': [dict(base, w=v) for v in (0.5e-3, 0.8e-3, 1.2e-3, 1.6e-3, 2.0e-3, 2.4e-3)],
    'NA (R)': [dict(base, R=v, z=min(base['z'], 0.4 * abs(v))) for v in (-8e-3, -11.394e-3, -16e-3, -24e-3, -40e-3, -80e-3)],
    'aberration': [dict(base, W40=v) for v in (0.05, 0.1, 0.3, 0.6, 1.0, 2.0, 3.0, 4.0)],
    'distance': [dict(base, z=v) for v in (0.25e-3, 0.5e-3, 1e-3, 2e-3, 4e-3, 6e-3, 8e-3)],
    'mixed': [dict(R=R, w=w, W40=a, z=z) for R in (-11.394e-3, -24.3e-3) for w in (1.0e-3, 2.25e-3)
              for a in (0.3, 3.0) for z in (1e-3, 0.3 * abs(R))],
}
for lab, cs in sweeps.items():
    for c in cs:
        r = case(c['R'], c['w'], c['W40'], c['z'])
        r['sweep'] = lab
        rows.append(r)
        print('%-10s R %7.2f w %.2f W40 %.2f z %5.2f mm: NA %.3f theta %.4f (%.2f Nyq)  Q %.3e rad  err %.4f'
              % (lab, r['R_mm'], r['w_mm'], r['W40'], r['z_mm'], r['na'], r['theta_env'], r['nyq_frac'], r['Q'], r['err']),
              flush=True)
json.dump(rows, open(OUT + '.json', 'w'), indent=1)
fig, ax = plt.subplots(figsize=(8, 5.5))
for lab, mk in zip(sweeps, 'osd^x'):
    q = [r['Q'] for r in rows if r['sweep'] == lab]
    e = [r['err'] for r in rows if r['sweep'] == lab]
    ax.loglog(q, e, mk, label=lab + ' swept', ms=6, mfc='none' if mk != 'x' else None)
ax.axhline(0.01, color='k', lw=0.6, ls=':')
ax.axhline(0.03, color='k', lw=0.6, ls=':')
ax.axhline(0.10, color='k', lw=0.6, ls=':')
ax.set_xlabel('Q = k z (w/|R|)^2 theta_env^2 (rad)')
ax.set_ylabel('field rel L2 of the carrier step vs exact')
ax.set_title('Fault A: present carrier step error against Q (isolated converging beam, 1310 nm)', fontsize=10)
ax.grid(alpha=0.3, which='both')
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT + '.png', dpi=130)
