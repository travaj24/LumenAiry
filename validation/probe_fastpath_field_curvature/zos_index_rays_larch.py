"""Design larch, Zemax side for STUDY83 11.21: per-surface media and indices,
environment settings, and single real rays (chief + marginals) read at EVERY
surface: global intercept (GLCX/GLCY/GLCZ via the ray's global coordinates),
local direction cosines, and the optical path length to the surface.

Writes <out>/zos_rays_cfg<c>_f<f>.json and prints the index table.
usage: zos_index_rays_larch.py <out_dir>    (.venv-zemax interpreter; ASCII)
"""
import json
import os
import sys

import clr

clr.AddReference(r'<home>\Documents\Zemax\ZOS-API\Libraries\ZOSAPI_NetHelper.dll')
import ZOSAPI_NetHelper  # noqa: E402
ZOSAPI_NetHelper.ZOSAPI_Initializer.Initialize()
zdir = ZOSAPI_NetHelper.ZOSAPI_Initializer.GetZemaxDirectory()
clr.AddReference(os.path.join(zdir, 'ZOSAPI.dll'))
clr.AddReference(os.path.join(zdir, 'ZOSAPI_Interfaces.dll'))
import ZOSAPI  # noqa: E402

ZMX = (r'<workspace>'
       r'\<designs>\larch'
       r'\larch_doe.zmx')
OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
app = ZOSAPI.ZOSAPI_Connection().CreateNewApplication()
s = app.PrimarySystem
s.LoadFile(ZMX, False)
env = s.SystemData.Environment
info = {}
for a in ('Temperature', 'Pressure', 'AdjustIndexToEnvironment'):
    try:
        info[a] = str(getattr(env, a))
    except Exception as e:  # noqa: BLE001
        info[a] = 'n/a ' + str(e)[:60]
print('environment', info, flush=True)
mfe = s.MFE
MOT = ZOSAPI.Editors.MFE.MeritOperandType
lde = s.LDE
NS = lde.NumberOfSurfaces


def op(t, *a):
    a = list(a) + [0] * (8 - len(a))
    return float(mfe.GetOperandValue(t, *a))


RMAX = (2 * 0.1225 ** 2) ** 0.5
res = {'environment': info}
for cfg in (1, 2):
    s.MCE.SetCurrentConfiguration(cfg)
    surfs = []
    for i in range(NS):
        srf = lde.GetSurfaceAt(i)
        surfs.append(dict(i=i, material=str(srf.Material), thickness=float(srf.Thickness),
                          radius=float(srf.Radius), conic=float(srf.Conic), type=str(srf.TypeName),
                          comment=str(srf.Comment), index=op(MOT.INDX, i, 1),
                          glcz=op(MOT.GLCZ, i)))
    res[f'cfg{cfg}_surfaces'] = surfs
    if cfg == 1:
        print('surface  material         index(1.31um)      thickness(mm)   glcz(mm)', flush=True)
        for d in surfs:
            print(f"{d['i']:3d}  {d['material'][:16]:16s} {d['index']:.9f}  {d['thickness']:+.6f}  {d['glcz']:.6f}  {d['type']} {d['comment']}", flush=True)
    for fnum, (fx, fy) in ((1, (0.0, 0.0)), (4, (0.1225, 0.1225))):
        if (cfg, fnum) not in ((1, 1), (2, 4)):
            continue
        hx, hy = fx / RMAX, fy / RMAX
        rays = {}
        for nm, (px, py) in (('chief', (0, 0)), ('py+0.7', (0, 0.7)), ('py-0.7', (0, -0.7)), ('py+1', (0, 1)),
                             ('py-1', (0, -1)), ('px+0.7', (0.7, 0)), ('px-0.7', (-0.7, 0)), ('px+1', (1, 0)),
                             ('px-1', (-1, 0))):
            rows = []
            for i in range(NS):
                rows.append(dict(i=i,
                                 x=op(MOT.REAX, i, 1, hx, hy, px, py), y=op(MOT.REAY, i, 1, hx, hy, px, py),
                                 z=op(MOT.REAZ, i, 1, hx, hy, px, py),
                                 gx=op(MOT.RAGX, i, 1, hx, hy, px, py), gy=op(MOT.RAGY, i, 1, hx, hy, px, py),
                                 gz=op(MOT.RAGZ, i, 1, hx, hy, px, py),
                                 L=op(MOT.RAGA, i, 1, hx, hy, px, py), M=op(MOT.RAGB, i, 1, hx, hy, px, py),
                                 N=op(MOT.RAGC, i, 1, hx, hy, px, py),
                                 opth=op(MOT.OPTH, i, 1, hx, hy, px, py)))
            rays[nm] = rows
        res[f'cfg{cfg}_f{fnum}_rays'] = rays
        print(f'cfg {cfg} f{fnum}: rays traced', flush=True)
json.dump(res, open(os.path.join(OUT, 'zos_index_rays.json'), 'w'), indent=1)
app.CloseApplication()
print('DONE')
