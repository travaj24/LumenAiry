"""GAP-FOCUS step 2b: the SHAPE of the plain carrier step's phase error, the envelope sampling, and the chain's
own published gap diagnostics.

For singlet 1 (spline route) + plain leg z: phase of chain(z) x conj(exact transport of the chain's OWN z = 0
field) over the beam (|E| > 1e-2 max), fitted with piston + r^2 + r^4 + r^6 (power-weighted), and the field
rel L2 left after each fit order.  Envelope sampling: the chain's field with its carrier removed (sphere
and parabola), the largest phase step per pixel inside the beam, against pi (Nyquist).  Prints the final
stage's published diagnostics (gap_*).

usage: python gapf_phase.py <RS_mm> <w_mm> <f4_npz> <zlist_mm>
"""
import json
import sys
import warnings

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import j0, j1, jn_zeros

import lumenairy as la

RS, W = float(sys.argv[1]) * 1e-3, float(sys.argv[2]) * 1e-3
G = np.load(sys.argv[3])
ZL = [float(z) * 1e-3 for z in sys.argv[4].split(',')]
LAM = 1.31e-6
K = 2 * np.pi / LAM
r_n = G['r']
NQ, RMAX = r_n.size, 6.5e-3
alpha = jn_zeros(0, NQ + 1)
S_ = alpha[-1]
alpha = alpha[:-1]
nu = alpha / (2 * np.pi * RMAX)
J1a = np.abs(j1(alpha))
T = (2.0 / S_) * j0(np.outer(alpha, alpha) / S_) / np.outer(J1a, J1a)
kz = 2 * np.pi * np.sqrt((1 / LAM ** 2 - nu ** 2).astype(complex))
prop = lambda E, z: (T @ ((T @ (E / J1a)) * np.where(nu < 1 / LAM, np.exp(1j * kz * z), 0))) * J1a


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


s = lambda r, gb, ga: {'radius': r, 'glass_before': gb, 'glass_after': ga, 'conic': 0.0, 'radius_y': None,
                       'conic_y': None, 'aspheric_coeffs': None, 'aspheric_coeffs_y': None}
sing = {'name': 'g1', 'aperture_diameter': 8e-3, 'surfaces': [s(RS, 'air', 'N-BK7'), s(-RS, 'N-BK7', 'air')],
        'thicknesses': [3e-3]}
n, dx = 1024, 10e-6
xx = (np.arange(n) - n / 2) * dx
X, Y = np.meshgrid(xx, xx)
E0 = np.exp(-(X ** 2 + Y ** 2) / W ** 2).astype(complex)


def run(z):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return la.propagate_traced_carrier_chain(E0, [{'prescription': sing, 'gap_before': 0.0}], LAM, dx, r_in=np.inf,
                                                 ray_subsample=4, n_workers=4, final_distance=z,
                                                 traced_kwargs={'newton_fit': 'spline'})


def carrier(r, R, kind):
    if kind == 'parabola':
        return np.exp(1j * K * r ** 2 / (2 * R))
    return np.exp(1j * K * np.sign(R) * (np.sqrt(R * R + r * r) - abs(R)))


r0 = run(0.0)
row0 = np.asarray(r0.field)[n // 2, n // 2:]
rc0 = np.arange(row0.size) * float(r0.dx)
c0 = carrier(rc0, r0.R, 'parabola')
E1c = spl(rc0, row0 * np.conj(c0))(r_n) * carrier(r_n, r0.R, 'parabola')
for z in [0.0] + ZL:
    r = run(z) if z else r0
    f = np.asarray(r.field)
    m = f.shape[-1]
    row = f[m // 2, m // 2:]
    rc = np.arange(row.size) * float(r.dx)
    amp = np.abs(row)
    beam = amp > 1e-2 * amp.max()
    rec = {'z_mm': z * 1e3, 'R_mm': None if r.R is None else r.R * 1e3, 'dx_um': float(r.dx) * 1e6}
    for kind in ('sphere', 'parabola'):
        env = row * np.conj(carrier(rc, r.R, kind)) if (r.R is not None and np.isfinite(r.R)) else row
        dph = np.abs(np.angle(env[1:] * np.conj(env[:-1])))
        rec['env_max_phase_step_per_px_%s' % kind] = float(dph[beam[1:] & beam[:-1]].max())
    if z:
        Er = spl(r_n, prop(E1c, z))(rc[beam])
        q = row[beam] * np.conj(Er)
        w = np.abs(Er) ** 2 * rc[beam]
        ph = np.unwrap(np.angle(q))
        rr = rc[beam] * 1e3
        rec['fit'] = {}
        for order, cols in (('piston', [rr ** 0]), ('r2', [rr ** 0, rr ** 2]), ('r4', [rr ** 0, rr ** 2, rr ** 4]),
                            ('r6', [rr ** 0, rr ** 2, rr ** 4, rr ** 6])):
            A = np.vstack(cols).T * np.sqrt(w)[:, None]
            c, *_ = np.linalg.lstsq(A, ph * np.sqrt(w), rcond=None)
            res = ph - np.vstack(cols).T @ c
            rec['fit'][order] = dict(coef_rad_per_mm_power=[float(v) for v in c],
                                     phase_rms_rad=float(np.sqrt(np.sum(w * res ** 2) / np.sum(w))))
        st = r.stages[-1]
        rec['stage_gap'] = {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                            for k, v in st.items() if str(k).startswith('gap')}
    print(json.dumps(rec), flush=True)
