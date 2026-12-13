"""GAP-FOCUS: what the chain's OWN guards say on the reviewer's two-singlet relays (spline route).

Runs singlet 1 -> gap -> singlet 2 (final_distance 0) and prints every warning / refusal and the per-stage
gap diagnostics the chain publishes (gap_phi_sag_in/out, gap_phi_drop, gap_na, gap_env_theta,
gap_env_nyq_frac, gap_env_phi_drop ...).

usage: python gapf_relay_guards.py <RS_mm> <w_mm> <gap_mm> [N] [dx_um]
"""
import json
import sys
import warnings

import numpy as np

import lumenairy as la

RS, W, GAP = (float(v) * 1e-3 for v in sys.argv[1:4])
N = int(sys.argv[4]) if len(sys.argv) > 4 else 1024
DX = float(sys.argv[5]) * 1e-6 if len(sys.argv) > 5 else 10e-6
LAM = 1.31e-6
s = lambda r, gb, ga: {'radius': r, 'glass_before': gb, 'glass_after': ga, 'conic': 0.0, 'radius_y': None,
                       'conic_y': None, 'aspheric_coeffs': None, 'aspheric_coeffs_y': None}
sing = lambda nm: {'name': nm, 'aperture_diameter': 8e-3, 'surfaces': [s(RS, 'air', 'N-BK7'), s(-RS, 'N-BK7', 'air')],
                   'thicknesses': [3e-3]}
xx = (np.arange(N) - N / 2) * DX
X, Y = np.meshgrid(xx, xx)
E0 = np.exp(-(X ** 2 + Y ** 2) / W ** 2).astype(complex)
with warnings.catch_warnings(record=True) as wl:
    warnings.simplefilter('always')
    try:
        r = la.propagate_traced_carrier_chain(E0, [{'prescription': sing('g1'), 'gap_before': 0.0},
                                                   {'prescription': sing('g2'), 'gap_before': GAP}], LAM, DX,
                                              r_in=np.inf, ray_subsample=4, n_workers=4, final_distance=0.0,
                                              traced_kwargs={'newton_fit': 'spline'})
        err = None
    except Exception as e:
        r, err = None, '%s: %s' % (type(e).__name__, str(e)[:400])
out = dict(case='R%g w%g gap%g N%d dx%g' % (RS * 1e3, W * 1e3, GAP * 1e3, N, DX * 1e6), error=err,
           warnings=sorted({'%s: %s' % (x.category.__name__, str(x.message)[:260]) for x in wl}))
if r is not None:
    out['stages'] = [{k: (float(v) if isinstance(v, (int, float, np.floating)) else str(v)[:80]) for k, v in st.items()
                      if str(k).startswith('gap') or k in ('name', 'R_in', 'R_out', 'w', 'dx', 'power')} for st in r.stages]
print(json.dumps(out, indent=1), flush=True)
