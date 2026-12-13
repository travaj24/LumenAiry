"""GAP-FOCUS profile figures: radial intensity at a plane along the gap (singlet 1 + plain leg z), chain against the
exact Hankel field, linear and dB, one plot per figure, lettered lines.  Optional switches per line:
'present' (defaults), 'bridgefix' (CHAIN_BRIDGE_FIX on).

usage: python gapf_profiles.py <RS_mm> <w_mm> <z_mm> <f4_npz> <outdir> <tag> [bridgefix]
"""
import os
import sys
import warnings

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import j0, j1, jn_zeros

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

import lumenairy as la  # noqa: E402
import lumenairy.propagators.carrier as CR  # noqa: E402

RS, W, Z = (float(v) * 1e-3 for v in sys.argv[1:4])
F4, OUT, TAG = sys.argv[4], sys.argv[5], sys.argv[6]
VARIANTS = ['present'] + (['bridgefix'] if len(sys.argv) > 7 and sys.argv[7] == 'bridgefix' else [])
os.makedirs(OUT, exist_ok=True)
LAM = 1.31e-6
G = np.load(F4)
r_n, E1 = G['r'], G['E1']
NQ, RMAX = r_n.size, 6.5e-3
alpha = jn_zeros(0, NQ + 1)
S_ = alpha[-1]
alpha = alpha[:-1]
nu = alpha / (2 * np.pi * RMAX)
J1a = np.abs(j1(alpha))
T = (2.0 / S_) * j0(np.outer(alpha, alpha) / S_) / np.outer(J1a, J1a)
kz = 2 * np.pi * np.sqrt((1 / LAM ** 2 - nu ** 2).astype(complex))
Ez = (T @ ((T @ (E1 / J1a)) * np.where(nu < 1 / LAM, np.exp(1j * kz * Z), 0))) * J1a
s = lambda r, gb, ga: {'radius': r, 'glass_before': gb, 'glass_after': ga, 'conic': 0.0, 'radius_y': None,
                       'conic_y': None, 'aspheric_coeffs': None, 'aspheric_coeffs_y': None}
sing = {'name': 'g1', 'aperture_diameter': 8e-3, 'surfaces': [s(RS, 'air', 'N-BK7'), s(-RS, 'N-BK7', 'air')],
        'thicknesses': [3e-3]}
n, dx = 1024, 10e-6
xx = (np.arange(n) - n / 2) * dx
X, Y = np.meshgrid(xx, xx)
E0 = np.exp(-(X ** 2 + Y ** 2) / W ** 2).astype(complex)
P_in = float(np.sum(np.abs(E0) ** 2) * dx * dx)
curves = []
for v in VARIANTS:
    CR.CHAIN_BRIDGE_FIX = (v == 'bridgefix')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r = la.propagate_traced_carrier_chain(E0, [{'prescription': sing, 'gap_before': 0.0}], LAM, dx, r_in=np.inf,
                                              ray_subsample=4, n_workers=4, final_distance=Z,
                                              traced_kwargs={'newton_fit': 'spline'})
    f = np.asarray(r.field)
    m = f.shape[-1]
    row = f[m // 2, m // 2:]
    rc = np.arange(row.size) * float(r.dx)
    I = np.abs(row) ** 2        # the chain's field is the physical field, same units as the exact one
    curves.append((rc, I, {'present': 'chain, present code', 'bridgefix': 'chain, CHAIN_BRIDGE_FIX on'}[v]))
Iz = np.abs(Ez) ** 2
curves.append((r_n, Iz, 'exact (Hankel)'))
rmax = 1.5 * max(rc[np.abs(row) ** 2 > 1e-4 * (np.abs(row) ** 2).max()].max(), 1e-5)
pk = Iz[r_n < rmax].max()
for kind in ('linear', 'dB'):
    fig, ax = plt.subplots(figsize=(8, 5))
    for k, (rr, II, lab) in enumerate(curves):
        y = II / pk if kind == 'linear' else 10 * np.log10(np.maximum(II / pk, 1e-12))
        ax.plot(rr * 1e3, y, lw=1.3, label='%s  %s' % ('ABC'[k], lab))
    ax.set_xlim(0, rmax * 1e3)
    if kind == 'dB':
        ax.set_ylim(-60, 3)
    ax.set_xlabel('radius (mm)')
    ax.set_ylabel('intensity / exact peak' + (' (dB)' if kind == 'dB' else ''))
    ax.set_title('Two-singlet relay RS %g mm, w %g mm: %g mm after singlet 1, %s' % (RS * 1e3, W * 1e3, Z * 1e3, kind),
                 fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'gapf_%s_z%g_%s.png' % (TAG, Z * 1e3, kind)), dpi=130)
    plt.close(fig)
print('wrote', TAG, Z * 1e3, flush=True)
