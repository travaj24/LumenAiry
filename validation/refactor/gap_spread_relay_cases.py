"""Gap-guard calibration: the inter-group gap records (Q_eff and the envelope-spread fraction) on the two-singlet
relay cases of the GAP-FOCUS debug report, as the chain itself publishes them.

Cases (N-BK7 biconvex singlets R1 = -R2 = RS, 3 mm thick; Gaussian input 1/e^2 radius w, 1310 nm):
  must refuse: RS 12 w 2.25 / 2.00 / 1.75 (gap 26 mm), RS 25 w 3.00 / 2.00 (gap 52 mm) -- 8 mm aperture,
               N 1024 x 10 um (the relay test's grid);
  must pass:   RS 100 w 1.00 gap 200 mm (good relay; same grid);
               D1 relay: RS 60, 10 mm aperture, w 1.0 mm, gap 25 mm, N 1024 x 12 um, on a TiltedCarrier
               (46 mrad, the test_niche_d1 fixture) and on axis.
The chain runs with its defaults except on_multi_congruence='warn' (the wrong relays are refused at groups[1] by
default; 'warn' lets the gap record be read) and final_distance 0.  Q_eff = k |gap_z_eff| gap_na^2 gap_env_theta^2
from the stage's own fields.  Reads the stage that holds the gap (the second group's stage).

usage: python gap_spread_relay_cases.py <out_json> [case labels, comma separated]
"""
import json
import sys
import time
import warnings

import numpy as np

import lumenairy as la

LAM = 1.31e-6
K = 2 * np.pi / LAM
OUT = sys.argv[1]
ONLY = set(sys.argv[2].split(',')) if len(sys.argv) > 2 else None


def singlet(R, ap, name):
    def s(r, gb, ga):
        return {'radius': r, 'glass_before': gb, 'glass_after': ga, 'conic': 0.0, 'radius_y': None,
                'conic_y': None, 'aspheric_coeffs': None, 'aspheric_coeffs_y': None}
    return {'name': name, 'aperture_diameter': ap, 'surfaces': [s(R, 'air', 'N-BK7'), s(-R, 'N-BK7', 'air')],
            'thicknesses': [3e-3]}


CASES = [
    # label, RS, w, gap, aperture, N, dx, tilt
    ('R12_w2.25', 12e-3, 2.25e-3, 26e-3, 8e-3, 1024, 10e-6, 0.0),
    ('R12_w2.00', 12e-3, 2.00e-3, 26e-3, 8e-3, 1024, 10e-6, 0.0),
    ('R12_w1.75', 12e-3, 1.75e-3, 26e-3, 8e-3, 1024, 10e-6, 0.0),
    ('R25_w3.00', 25e-3, 3.00e-3, 52e-3, 8e-3, 1024, 10e-6, 0.0),
    ('R25_w2.00', 25e-3, 2.00e-3, 52e-3, 8e-3, 1024, 10e-6, 0.0),
    ('R100_w1.00', 100e-3, 1.00e-3, 200e-3, 8e-3, 1024, 10e-6, 0.0),
    ('D1_R60_tilted', 60e-3, 1.00e-3, 25e-3, 10e-3, 1024, 12e-6, 0.046),
    ('D1_R60_onaxis', 60e-3, 1.00e-3, 25e-3, 10e-3, 1024, 12e-6, 0.0),
]
rows = []
for lab, RS, w, gap, ap, N, dx, tilt in CASES:
    if ONLY and lab not in ONLY:
        continue
    x = (np.arange(N) - N // 2) * dx
    X, Y = np.meshgrid(x, x)
    E0 = np.exp(-(X ** 2 + Y ** 2) / w ** 2).astype(complex)
    groups = [{'prescription': singlet(RS, ap, 'g1'), 'gap_before': 0.0},
              {'prescription': singlet(RS, ap, 'g2'), 'gap_before': gap}]
    r_in = la.TiltedCarrier(np.inf, tilt, 0.0) if tilt else np.inf
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        try:
            res = la.propagate_traced_carrier_chain(E0, groups, LAM, dx, r_in=r_in, ray_subsample=4, n_workers=1,
                                                    final_distance=0.0, on_multi_congruence='warn')
            err = None
        except Exception as e:  # noqa: BLE001
            res, err = None, '%s: %s' % (type(e).__name__, str(e)[:300])
    row = dict(case=lab, RS_mm=RS * 1e3, w_mm=w * 1e3, gap_mm=gap * 1e3, N=N, dx_um=dx * 1e6, tilt=tilt,
               t_s=time.perf_counter() - t0, error=err,
               warnings=sorted({'%s: %s' % (m.category.__name__, str(m.message)[:160]) for m in wl}))
    if res is not None:
        for st in res.stages:
            if st.get('gap_env_nyq_frac') is None:
                continue
            na, th, ze = float(st['gap_na']), float(st['gap_env_theta']), float(st['gap_z_eff'])
            row.update(stage=st.get('name'), R_in_mm=float(st.get('R_in', np.nan)) * 1e3, gap_na=na,
                       gap_env_theta=th, gap_env_nyq_frac=float(st['gap_env_nyq_frac']),
                       gap_env_spectral=st.get('gap_env_spectral'), gap_z_eff_mm=ze * 1e3,
                       Q_eff=K * abs(ze) * na ** 2 * th ** 2, Q_full=K * gap * na ** 2 * th ** 2,
                       dx_gap_um=(LAM / (2 * th / float(st['gap_env_nyq_frac'])) * 1e6
                                  if th and st['gap_env_nyq_frac'] else None))
    rows.append(row)
    print('%-14s gap stage %s R_in %s mm  na %s theta %s frac %s z_eff %s mm  Q_eff %s (Q over z %s)  %.1f s  %s' % (
        lab, row.get('stage'), '%.3f' % row.get('R_in_mm', np.nan), '%.4f' % row.get('gap_na', np.nan),
        '%.5f' % row.get('gap_env_theta', np.nan), '%.4f' % row.get('gap_env_nyq_frac', np.nan),
        '%.3f' % row.get('gap_z_eff_mm', np.nan), '%.4g' % row.get('Q_eff', np.nan),
        '%.4g' % row.get('Q_full', np.nan), row['t_s'], err or ''), flush=True)
    with open(OUT, 'w') as fh:
        json.dump(rows, fh, indent=1)
