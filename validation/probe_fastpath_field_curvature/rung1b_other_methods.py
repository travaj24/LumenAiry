"""Rung 1b: the same singlet / order ladder as rung 1, for the NON-screen fast
methods: apply_real_lens_traced (single grid), apply_real_lens_maslov,
apply_real_lens_gbd, apply_real_lens_fga.

usage: python rung1b_other_methods.py f_mm N dx_um methods [orders]
  methods: traced,traced_car,maslov,gbd,fga
  orders : "0,0;2,0;4,0"
"""
import sys
import warnings

import numpy as np

from _probe_common import (la, gauss_beam, oracle_rays, wave_rays,
                           focus_metrics, residual_modes, timed)

warnings.filterwarnings('ignore')
LAM = 1.31e-6
PER = 113.76e-6
f_mm = float(sys.argv[1])
N = int(sys.argv[2])
dx = float(sys.argv[3]) * 1e-6
methods = sys.argv[4].split(',')
orders = ([tuple(int(v) for v in s.split(',')) for s in sys.argv[5].split(';')]
          if len(sys.argv) > 5 else [(0, 0), (2, 0), (4, 0)])
W = 2.5e-3
n = la.get_glass_index('N-BK7', LAM)
R = 2 * (n - 1) * f_mm * 1e-3
presc = la.make_singlet(R, -R, 5e-3, 'N-BK7', aperture=25.4e-3)


def call(name, E, L, M):
    if name == 'traced':
        return la.apply_real_lens_traced(E, prescription=presc, wavelength=LAM,
                                         dx=dx, ray_subsample=4)
    if name == 'traced_car':
        return la.apply_real_lens_traced(E, prescription=presc, wavelength=LAM,
                                         dx=dx, ray_subsample=4,
                                         carrier=la.TiltedCarrier(np.inf, L, M))
    if name == 'maslov':
        return la.apply_real_lens_maslov(E, prescription=presc, wavelength=LAM,
                                         dx=dx, collimated_input=False)
    if name == 'gbd':
        return la.apply_real_lens_gbd(E, prescription=presc, wavelength=LAM,
                                      dx=dx)
    if name == 'fga':
        return la.apply_real_lens_fga(E, prescription=presc, wavelength=LAM,
                                      dx=dx)
    raise ValueError(name)


print(f"singlet f~{f_mm} mm N={N} dx={dx*1e6} um w={W*1e3} mm", flush=True)
for (mx, my) in orders:
    L = mx * LAM / PER
    M = my * LAM / PER
    az = np.arctan2(M, L) if (mx or my) else 0.0
    orc = oracle_rays(presc, LAM, W, L, M, n_across=161, extent=2.2)
    fo = focus_metrics(orc, az)
    print(f"\n=== order ({mx},{my}) oracle z_rms={fo['z_rms']*1e3:.4f} mm "
          f"z_tan={fo['z_tan']*1e3:.4f} z_sag={fo['z_sag']*1e3:.4f}", flush=True)
    E0 = gauss_beam(N, dx, W, L, M, LAM)
    P0 = np.sum(np.abs(E0) ** 2)
    for name in methods:
        try:
            E1, dt, gb = timed(call, name, E0, L, M)
        except Exception as e:  # noqa: BLE001
            print(f"  {name:10s} FAILED {type(e).__name__}: {str(e)[:300]}",
                  flush=True)
            continue
        E1 = np.asarray(E1)
        if not np.all(np.isfinite(E1)):
            print(f"  {name:10s} non-finite output", flush=True)
            continue
        wr = wave_rays(E1, dx, LAM)
        fw = focus_metrics(wr, az, z_land=fo['z_rms'])
        md = residual_modes(E1, dx, LAM, orc)
        P1 = np.sum(np.abs(E1) ** 2)
        print(f"  {name:10s} dz_rms={(fw['z_rms']-fo['z_rms'])*1e6:+9.2f} um "
              f"dz_tan={(fw['z_tan']-fo['z_tan'])*1e6:+9.2f} "
              f"dz_sag={(fw['z_sag']-fo['z_sag'])*1e6:+9.2f} "
              f"dland=({(fw['cx']-fo['cx'])*1e6:+7.2f},{(fw['cy']-fo['cy'])*1e6:+7.2f}) um "
              f"W: foc={md['defocus']:+.4f} ast0={md['astig0']:+.4f} "
              f"comx={md['coma_x']:+.4f} sph={md['spher']:+.4f} "
              f"rms_ptf={md['rms_ptf_waves']:.4f} wv P/P0={P1/P0:.5f} "
              f"step={md['max_phase_step']:.2f} {dt:.1f}s {gb:.2f}GB", flush=True)
