"""Design larch, Zemax side of the reference-vs-Zemax gap, at the PUPIL.

For config 1 field 1 (on axis, order (0,0)) and config 2 field 4 (corner
emitter (7,7), order (-2,-4)): a 2-D grid of real rays at normalised pupil
coordinates (Px, Py) is traced (batch ray trace) to (a) surface 1 -- the
object-space direction cosines and the ray intensity (the apodization),
(b) the stop surface ("truncate here") -- positions and intensity, (c) the
image surface -- positions, direction cosines, OPD (OPDMode.Current, waves)
and intensity.  Also prints the aperture / apodization / ray-aiming /
polarization settings and every surface aperture.  Writes
<out>/zos_pupil_cfg<c>_f<f>.npz.  Run with the .venv-zemax interpreter.
ASCII only.

usage: zos_pupil_larch.py <out_dir> [n_grid=65] [grid=edges|cells]
  edges: linspace(-1, 1, n) (the pupil edge sampled); cells: n x n cell centres ((i + 0.5)/n * 2 - 1)
"""
import os
import sys

import clr
import numpy as np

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
NG = int(sys.argv[2]) if len(sys.argv) > 2 else 65
GRID = sys.argv[3] if len(sys.argv) > 3 else 'edges'
os.makedirs(OUT, exist_ok=True)
app = ZOSAPI.ZOSAPI_Connection().CreateNewApplication()
s = app.PrimarySystem
s.LoadFile(ZMX, False)
sd = s.SystemData
ap = sd.Aperture
print('aperture', ap.ApertureType, ap.ApertureValue, 'apodization', ap.ApodizationType, ap.ApodizationFactor)
for nm in ('RayAiming', 'RayAimingMethod'):
    try:
        print('ray aiming', getattr(sd.RayAiming, nm))
    except Exception as e:  # noqa: BLE001
        pass
try:
    pol = sd.Polarization
    print('polarization: unpolarized', pol.Unpolarized, 'method', pol.Method,
          'convert thin film phases', pol.ConvertThinFilmPhasesToRayEquivalent)
except Exception as e:  # noqa: BLE001
    print('polarization settings not read:', e)
lde = s.LDE
NS = lde.NumberOfSurfaces
STOP = None
for i in range(NS):
    srf = lde.GetSurfaceAt(i)
    try:
        apd = srf.ApertureData
        at = str(apd.CurrentType)
    except Exception:  # noqa: BLE001
        at = '?'
    cm = str(srf.Comment)
    if 'truncate' in cm.lower():
        STOP = i
    if at not in ('None', '?') or i in (0, 1, 2, NS - 1) or srf.IsStop:
        extra = ''
        try:
            st = apd.CurrentTypeSettings
            for a in ('MaximumRadius', 'MinimumRadius', 'XHalfWidth', 'YHalfWidth', 'ApertureXDecenter', 'ApertureYDecenter'):
                if hasattr(st, a):
                    extra += f' {a}={getattr(st, a)}'
        except Exception:  # noqa: BLE001
            pass
        print(f'surface {i}: type {srf.TypeName} comment "{cm}" stop {srf.IsStop} semi-dia {srf.SemiDiameter:.4f} aperture {at}{extra}')
print('stop surface used:', STOP, 'image surface', NS - 1)
RMAX = (2 * 0.1225 ** 2) ** 0.5
RT = ZOSAPI.Tools.RayTrace


def trace(hx, hy, P, to_surf):
    rt = s.Tools.OpenBatchRayTrace()
    norm = rt.CreateNormUnpol(len(P), RT.RaysType.Real, to_surf)
    for px, py in P:
        norm.AddRay(1, hx, hy, float(px), float(py), RT.OPDMode.Current)
    rt.RunAndWaitForCompletion()
    norm.StartReadingResults()
    res = []
    for _ in P:
        r = norm.ReadNextResult(0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        res.append(list(r))
    rt.Close()
    return np.array(res, dtype=float)


p = np.linspace(-1, 1, NG) if GRID == 'edges' else (np.arange(NG) + 0.5) / NG * 2 - 1
PX, PY = np.meshgrid(p, p)
ok = PX ** 2 + PY ** 2 <= 1.0 + 1e-12
P = list(zip(PX[ok], PY[ok]))
for cfg, fnum, (fx, fy) in ((1, 1, (0.0, 0.0)), (2, 4, (0.1225, 0.1225))):
    s.MCE.SetCurrentConfiguration(cfg)
    hx, hy = fx / RMAX, fy / RMAX
    out = {'px': PX[ok], 'py': PY[ok], 'ng': NG, 'grid': GRID}
    for lab, surf in (('obj', 1), ('stop', STOP), ('img', NS - 1)):
        r = trace(hx, hy, P, surf)
        # columns: ok, rayNumber, err, vig, X, Y, Z, L, M, N, l2, m2, n2, opd, intensity
        for k, c in (('err', 2), ('vig', 3), ('x', 4), ('y', 5), ('L', 7), ('M', 8), ('N', 9), ('opd', 13), ('I', 14)):
            out[f'{lab}_{k}'] = r[:, c]
        print(f'cfg {cfg} field {fnum} -> surface {surf} ({lab}): rays {len(P)}, errors {int((r[:, 2] != 0).sum())}, '
              f'vignetted {int((r[:, 3] != 0).sum())}', flush=True)
    np.savez_compressed(os.path.join(OUT, f'zos_pupil_cfg{cfg}_f{fnum}.npz'), **out)
    # the requested single-ray table along the axes
    for ax in ('Py', 'Px'):
        for v in (0.0, 0.25, 0.5, 0.75, 0.9, 1.0):
            pp = [(0.0, v)] if ax == 'Py' else [(v, 0.0)]
            ro = trace(hx, hy, pp, 1)[0]
            rs_ = trace(hx, hy, pp, STOP)[0]
            L, M = ro[7], ro[8]
            sn = float(np.hypot(L, M))
            print(f'cfg {cfg} f{fnum} {ax}={v:.2f}: object L {L:+.6f} M {M:+.6f} sin {sn:.6f} tan {sn/np.sqrt(1-sn*sn):.6f} '
                  f'I_obj {ro[14]:.6f} | stop x {rs_[4]:+.4f} y {rs_[5]:+.4f} mm I_stop {rs_[14]:.6f}', flush=True)
app.CloseApplication()
print('DONE')
