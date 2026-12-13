"""STUDY83 11.21 item 2: the same single rays through Zemax and through our
exact-ray tracer (the full imported prescription), surface by surface:
intercept (nm), direction (urad) and cumulative optical path (waves).

Zemax rays: zos_index_rays_larch.py (REAX/REAY/REAZ, RAGA/RAGB/RAGC global
direction cosines, OPTH).  Ours: an object point at the Zemax field point,
launched along Zemax's object-space direction, traced through
surfaces_from_prescription(load_zemax_zmx(...)); surfaces matched by vertex z.
Order (0,0) only (the grating surfaces are flat there).

Corner order (cfg2 field 4, order (-2,-4)): at the DOE plane (the silica's
exit face, Zemax surfaces 10 and 12) the order is applied as the reference
does: L += mx lambda / P, M += my lambda / P, OPL += (mx x + my y) lambda / P.

Apertures: the imported semi-diameters are configuration-1 values; the
corner order lands outside the last three (S26-S28, 1.6-3.9 mm) and our
trace marks the ray dead there.  RAYS_OPEN_APERTURES=1 (the default for
cfg2_f4) opens every aperture so the ray-by-ray comparison continues.
Positions are compared in Zemax global coordinates (gx, gy), which are the
same as the local ones except inside the coordinate-break pair 11/13.

usage: python rays_vs_zemax_larch.py <zos_index_rays.json> [cfg1_f1|cfg2_f4]
"""
import dataclasses
import json
import os
import sys
import warnings

warnings.simplefilter('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, TREE)
sys.path.insert(1, os.path.join(TREE, 'validation', 'repro_traced_carrier_larch'))  # this tree's runner
import numpy as np  # noqa: E402
import lumenairy as la  # noqa: E402
import _d_larch_common as C  # noqa: E402
from lumenairy.raytrace import Surface  # noqa: E402
from lumenairy.raytrace.surface import RayBundle  # noqa: E402
from lumenairy.raytrace.trace import surfaces_from_prescription, trace  # noqa: E402

LAM = C.LAM
Z = json.load(open(sys.argv[1]))
rx = la.load_zemax_zmx(C.ZMX)
sf = surfaces_from_prescription(rx)
sf[-1] = dataclasses.replace(sf[-1], thickness=0.0)
_CASE0 = sys.argv[2] if len(sys.argv) > 2 else 'cfg1_f1'
if os.environ.get('RAYS_OPEN_APERTURES', '1' if _CASE0 != 'cfg1_f1' else '0') == '1':
    sf = [dataclasses.replace(s_, semi_diameter=np.inf) for s_ in sf]
obj = Surface(radius=np.inf, conic=0.0, semi_diameter=np.inf, glass_before='air', glass_after='air',
              is_mirror=False, thickness=float(C.OBJ_GAP), label='obj')
surfs = [obj] + sf
zv = np.concatenate([[0.0], np.cumsum([s_.thickness for s_ in surfs])])[:len(surfs)]   # vertex z of each (m)
zs = Z['cfg1_surfaces']
zmx_z = np.array([d['glcz'] for d in zs]) * 1e-3
match = {}
for k in range(1, len(surfs)):
    cand = [i for i in range(len(zs)) if abs(zmx_z[i] - zv[k]) < 1e-9 and abs((1 / (zs[i]['radius'] * 1e-3) if zs[i]['radius'] and np.isfinite(zs[i]['radius']) else 0.0)
                                                                            - (1 / surfs[k].radius if np.isfinite(surfs[k].radius) else 0.0)) < 1e-9]
    cand = [i for i in cand if i not in match.values()]
    if cand:
        match[k] = cand[0]
CASE = sys.argv[2] if len(sys.argv) > 2 else 'cfg1_f1'
rays = Z[CASE + '_rays']
MX, MY = (0, 0) if CASE == 'cfg1_f1' else (-2, -4)
K_DOE = 7                       # our index of the silica exit face (= Zemax 10, the DOE plane)
print('surface (ours -> Zemax)  ray      d_intercept(nm)  d_direction(urad)  d_OPL(waves)')
first = {}
worst = [0.0, 0.0, 0.0]
for nm, rows in rays.items():
    r3 = rows[3]
    L0, M0 = r3['L'], r3['M']
    b = RayBundle(x=np.array([rows[0]['x'] * 1e-3]), y=np.array([rows[0]['y'] * 1e-3]), z=np.zeros(1),
                  L=np.array([L0]), M=np.array([M0]), N=np.array([np.sqrt(1 - L0 * L0 - M0 * M0)]),
                  wavelength=LAM, alive=np.ones(1, bool), opd=np.zeros(1))
    res1 = trace(b, surfs[:K_DOE + 1], LAM, output_filter='all')
    bd = res1.rays_at(K_DOE)
    g = LAM / float(C.DOE_PERIOD)
    Ld = np.asarray(bd.L) + MX * g
    Md = np.asarray(bd.M) + MY * g
    b2 = RayBundle(x=np.asarray(bd.x), y=np.asarray(bd.y), z=np.zeros(1), L=Ld, M=Md,
                   N=np.sqrt(1 - Ld ** 2 - Md ** 2), wavelength=LAM, alive=np.ones(1, bool),
                   opd=np.asarray(bd.opd) + (MX * np.asarray(bd.x) + MY * np.asarray(bd.y)) * g)
    res2 = trace(b2, surfs[K_DOE + 1:], LAM, output_filter='all')

    class _R:
        @staticmethod
        def rays_at(k):
            return res1.rays_at(k) if k <= K_DOE else res2.rays_at(k - K_DOE - 1)
    res = _R()
    for k, i in sorted(match.items()):
        if (MX or MY) and i in (11, 13):
            continue                    # coordinate breaks (no ray data of their own)
        if (MX or MY) and k == K_DOE:
            continue                    # before / after the grating at the same plane
        rk = res.rays_at(k)
        zr = rows[i]
        dpos = np.hypot(float(rk.x[0]) - zr['gx'] * 1e-3, float(rk.y[0]) - zr['gy'] * 1e-3) * 1e9
        ddir = np.hypot(float(rk.L[0]) - zr['L'], float(rk.M[0]) - zr['M']) * 1e6
        dopl = (float(rk.opd[0]) - zr['opth'] * 1e-3) / LAM
        if nm in ('chief', 'py+1', 'px-1'):
            print(f'  {k:2d} -> {i:2d}  {nm:7s}  {dpos:12.3f}  {ddir:14.4f}  {dopl:+12.5f}'
                  f'{"" if bool(rk.alive[0]) else "  (ours: dead)"}')
        worst = [max(worst[0], dpos), max(worst[1], ddir), max(worst[2], abs(dopl))]
        if nm not in first and (abs(dopl) > 1e-3 or dpos > 10):
            first[nm] = (k, i, dpos, ddir, dopl)
print(f'all {len(rays)} rays, all matched surfaces: max |d_intercept| {worst[0]:.3g} nm, '
      f'max |d_direction| {worst[1]:.3g} urad, max |d_OPL| {worst[2]:.3g} waves')
print('first departure per ray (ours idx, Zemax surface, nm, urad, waves):', first)
