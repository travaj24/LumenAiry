"""Gap-guard calibration: how the envelope-spread error depends on how far the aliased light walks.

Walk number  N_w = z_eff * theta_N^2 / lambda = z_eff * lambda / (4 dx^2)   (theta_N = lambda / (2 dx), the
grid's Nyquist tilt; z_eff = z R / (R + z) the co-moving reduced distance, taken in magnitude).  Content the grid
folds from just above +theta_N to just above -theta_N travels at an angle wrong by about 2 theta_N, so over the
leg it walks 2 z_eff theta_N = 4 N_w dx: N_w is that walk in units of four pixels.

Isolated test, same step / reference / metrics as gap_spread_calibration.py: a smoothly tapered Gaussian
(1/e^2 radius w) with spherical aberration in the envelope tuned to the envelope spread theta = 0.0118 rad; the
pitch sets the fraction (0.53 / 0.65 / 0.80) and the leg sets N_w (0.2, 0.4, 1, 2, 5, 10, 20).
  conv: converging, gap-start R -137.46 mm (the longest production gap's radius), w 1.5 mm (carrier NA 0.011,
        so Q_eff = 2 pi f^2 NA^2 N_w stays <= 0.01 and fault A does not confound);
  coll: collimated (R 1.69 km), w 3.0 mm.
The wing figure (misplaced power fraction between the reference's -30 and -45 dB radii, ring-averaged) is
reported with the skirt width in output pixels (must be >= 4).

usage: python gap_spread_walk.py <out_dir>
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gap_spread_calibration as G  # noqa: E402

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
LAM = G.LAM
TH = G.THETA_DESIGN
NWS = (0.2, 0.4, 1.0, 2.0, 5.0, 10.0, 20.0)
FS = (0.53, 0.65, 0.80)
rows = []
t0 = time.perf_counter()
for tag, W, R, rmax, nq in (('conv', 1.5e-3, -137.46e-3, 9e-3, 4000),
                            ('coll', 3.0e-3, 1690.0, 16e-3, 5000)):
    q = G.QDHT(rmax, nq)
    W40 = G.tune_W40(q, W, TH)
    th_true = q.theta999(G.env_fn(q.r, W, W40))
    for nw in NWS:
        for f in FS:
            dx = f * LAM / (2 * th_true)
            z_eff = nw * 4 * dx * dx / LAM
            z = z_eff if R > 1.0 else z_eff * abs(R) / (abs(R) + z_eff)
            half = 3.4 * W + 0.04 * z_eff
            N = max(512, int(np.ceil(2 * half / dx / 32.0)) * 32)
            r = G.run_case(q, tag, W, R, z, W40, dx, N, False)
            r.pop('_profile', None)
            r['N_w'] = nw
            r['N_w_formed'] = abs(r['z_eff_mm'] * 1e-3) * LAM / (4 * dx * dx)
            r['skirt_px'] = (r['r_m45dB_um'] - r['r_m30dB_um']) / r['dx_out_um']
            rows.append(r)
            print('WALK %s N_w %5.1f f %.2f (read %.3f) z %.2f mm z_eff %.2f mm dx %.1f um Qeff %.1e | field %.4f '
                  'int %.1e dEE %.4f | wing L1 %.4f (skirt %.1f px) | core L1 %.1e' % (
                      tag, r['N_w_formed'], r['frac_true'], r['frac_reading'], r['z_mm'], r['z_eff_mm'], dx * 1e6,
                      r['Q_eff'], r['field_relL2'], r['intensity_relL2'], r['dEE_points_max'], r['wing_rel_L1'],
                      r['skirt_px'], r['core_rel_L1']), flush=True)
    del q
print('total %.1f s' % (time.perf_counter() - t0))
with open(os.path.join(OUT, 'gap_spread_walk.json'), 'w') as fh:
    json.dump(rows, fh, indent=1, default=float)
