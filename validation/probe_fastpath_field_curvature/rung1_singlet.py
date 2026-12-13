"""Rung 1: one singlet, collimated Gaussian at the DOE order angles.

For each fast analytic surface model, the exit-plane field is reduced to rays
and compared with the exact ray trace through the same prescription:
best-focus error (RMS / tangential / sagittal), landing error at the oracle
focus, residual wavefront modes, power.

usage: python rung1_singlet.py [f_mm] [N] [dx_um]
"""
import sys
import warnings

import numpy as np

from _probe_common import (la, gauss_beam, oracle_rays, wave_rays,
                           focus_metrics, residual_modes, timed)

warnings.filterwarnings('ignore')
LAM = 1.31e-6
PER = 113.76e-6
f_mm = float(sys.argv[1]) if len(sys.argv) > 1 else 100.0
N = int(sys.argv[2]) if len(sys.argv) > 2 else 4096
dx = float(sys.argv[3]) * 1e-6 if len(sys.argv) > 3 else 4e-6
W = 2.5e-3

n = la.get_glass_index('N-BK7', LAM)
R = 2 * (n - 1) * f_mm * 1e-3          # thin-lens biconvex
presc = la.make_singlet(R, -R, 5e-3, 'N-BK7', aperture=25.4e-3)

ORDERS = [(0, 0), (1, 0), (2, 0), (4, 0), (4, 2)]
METHODS = {
    'thin': lambda L, M: dict(),
    'thin+slant': lambda L, M: dict(slant_correction=True),
    'thin+car': lambda L, M: dict(carrier=la.TiltedCarrier(np.inf, L, M),
                                  on_screen_obliquity='silent'),
    'tf': lambda L, M: dict(surface_model='tangent_facet'),
    'tf+car': lambda L, M: dict(surface_model='tangent_facet',
                                carrier=la.TiltedCarrier(np.inf, L, M),
                                screen_obliquity=False,
                                on_screen_obliquity='silent'),
    'tf_remap': lambda L, M: dict(surface_model='tangent_facet_remap'),
    'tf_remap+car': lambda L, M: dict(surface_model='tangent_facet_remap',
                                      carrier=la.TiltedCarrier(np.inf, L, M),
                                      screen_obliquity=False,
                                      on_screen_obliquity='silent'),
}
_sel = [s for s in (sys.argv[4].split(',') if len(sys.argv) > 4 else [])]
if _sel:
    METHODS = {k: v for k, v in METHODS.items() if k in _sel}

print(f"singlet N-BK7 n={n:.5f} R=+-{R*1e3:.2f} mm t=5 mm  f~{f_mm} mm  "
      f"N={N} dx={dx*1e6:.2f} um  w={W*1e3} mm")
for (mx, my) in ORDERS:
    L = mx * LAM / PER
    M = my * LAM / PER
    az = np.arctan2(M, L) if (mx or my) else 0.0
    orc = oracle_rays(presc, LAM, W, L, M, n_across=161, extent=2.2)
    fo = focus_metrics(orc, az)
    print(f"\n=== order ({mx},{my})  L={L:.5f} M={M:.5f}  oracle: z_rms={fo['z_rms']*1e3:.4f} mm "
          f"z_tan={fo['z_tan']*1e3:.4f} z_sag={fo['z_sag']*1e3:.4f} "
          f"land=({fo['cx']*1e6:.2f},{fo['cy']*1e6:.2f}) um rms={fo['rms']*1e6:.2f} um")
    E0 = gauss_beam(N, dx, W, L, M, LAM)
    P0 = np.sum(np.abs(E0) ** 2)
    for name, kwf in METHODS.items():
        kw = kwf(L, M)
        try:
            E1, dt, gb = timed(la.apply_real_lens, E0, prescription=presc,
                               wavelength=LAM, dx=dx, **kw)
        except Exception as e:  # noqa: BLE001
            print(f"  {name:12s} FAILED: {type(e).__name__}: {str(e)[:200]}")
            continue
        from _probe_common import focus_compare
        fc = focus_compare(E1, dx, LAM, orc, az, z_land=fo['z_rms'])
        fcb = focus_compare(E1, dx, LAM, orc, az)
        md = residual_modes(E1, dx, LAM, orc)
        P1 = np.sum(np.abs(E1) ** 2)
        print(f"  {name:12s} dz_rms={fcb['dz_rms']*1e6:+9.2f} um "
              f"dz_tan={fcb['dz_tan']*1e6:+9.2f} "
              f"dz_sag={fcb['dz_sag']*1e6:+9.2f}  "
              f"dland=({fc['dcx']*1e6:+7.2f},{fc['dcy']*1e6:+7.2f}) um  "
              f"W: foc={md['defocus']:+.4f} ast0={md['astig0']:+.4f} "
              f"ast45={md['astig45']:+.4f} comx={md['coma_x']:+.4f} "
              f"comy={md['coma_y']:+.4f} sph={md['spher']:+.4f} "
              f"rms_ptf={md['rms_ptf_waves']:.4f} wv  P/P0={P1/P0:.6f}  "
              f"step={md['max_phase_step']:.2f}  {dt:.1f}s {gb:.2f}GB")
