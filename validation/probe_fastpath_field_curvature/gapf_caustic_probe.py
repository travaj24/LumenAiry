"""How the bridge's caustic estimate (rays read from the envelope's total phase gradient) depends on its
support threshold and power quantiles -- on the singlet-1 exit of the reviewer's relays, against the exact
trace's caustic (g4: 2 sigma, power-weighted).

usage: python gapf_caustic_probe.py <RS_mm> <w_mm> [n_workers]

Two weightings are printed for each support threshold: by intensity (the
power-weighted statistic this probe was written for) and by the weight the
bridge itself sizes with (intensity x r^2, rays clear of the axis only; the
8th value ``_ray_crossings`` returns).
"""
import sys
import warnings

import numpy as np

import lumenairy as la
import lumenairy.propagators.carrier as CR

RS, W = float(sys.argv[1]) * 1e-3, float(sys.argv[2]) * 1e-3
NW = int(sys.argv[3]) if len(sys.argv) > 3 else 4
LAM = 1.31e-6
s = lambda r, gb, ga: {'radius': r, 'glass_before': gb, 'glass_after': ga, 'conic': 0.0, 'radius_y': None,
                       'conic_y': None, 'aspheric_coeffs': None, 'aspheric_coeffs_y': None}
sing = {'name': 'g1', 'aperture_diameter': 8e-3, 'surfaces': [s(RS, 'air', 'N-BK7'), s(-RS, 'N-BK7', 'air')],
        'thicknesses': [3e-3]}
n, dx = 1024, 10e-6
xx = (np.arange(n) - n / 2) * dx
X, Y = np.meshgrid(xx, xx)
E0 = np.exp(-(X ** 2 + Y ** 2) / W ** 2).astype(complex)
with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    r = la.propagate_traced_carrier_chain(E0, [{'prescription': sing, 'gap_before': 0.0}], LAM, dx, r_in=np.inf,
                                          ray_subsample=4, n_workers=NW, final_distance=1e-9,
                                          traced_kwargs={'newton_fit': 'spline'})
# the chain's stored envelope at the exit, sphere-referenced: field x conj(sphere(R))
f = np.asarray(r.field)
R = float(r.R)
m = f.shape[-1]
x = (np.arange(m) - m // 2) * float(r.dx)
XX, YY = np.meshgrid(x, x)
k = 2 * np.pi / LAM
env = f * np.exp(-1j * k * np.sign(R) * (np.sqrt(XX ** 2 + YY ** 2 + R * R) - abs(R)))
print('R %.4f mm, dx %.3f um' % (R * 1e3, float(r.dx) * 1e6))
for frac in (1e-6, 1e-4, 1e-2):
    x0, y0, tx, ty, zs, w, na, wz = CR._ray_crossings(env, R, LAM, float(r.dx), True, frac=frac,
                                                      dy=float(r.dx))
    for label, conv, wt in (('intensity', zs * np.sign(-R) > 0, w),
                            ('bridge   ', (zs * np.sign(-R) > 0) & (wz > 0), wz)):
        zz, ww = zs[conv] * np.sign(-R), wt[conv]
        mu = np.sum(ww * zz) / np.sum(ww)
        sd = np.sqrt(np.sum(ww * (zz - mu) ** 2) / np.sum(ww))
        q = {qq: CR._wq(zz, ww, qq) * 1e3 for qq in (1e-3, 1e-2, 0.025, 0.975, 0.99, 1 - 1e-3)}
        print('support > %.0e of peak, %s weights: NA_max %.3f; crossing mean %.3f mm, 2 sigma %.3f mm; '
              'quantiles (mm) %s'
              % (frac, label, na, mu * 1e3, 2 * sd * 1e3, {kq: round(v, 3) for kq, v in q.items()}),
              flush=True)
