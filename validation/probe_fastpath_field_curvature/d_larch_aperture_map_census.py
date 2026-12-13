"""Aperture-map fit quality for the exit-pupil stop over all 45 orders of the
corner emitters (7,7) and (0,0), at polynomial degree 8 / 10 / 12: fit
residual in q (max and rms over the pupil q <= 1, max in the edge band
0.95-1.05), rays in the band, first loss in the optics; refusals reported.

usage: python d_larch_aperture_map_census.py <out.json>
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.abspath(os.path.join(HERE, '..', '..'))
SETUP = os.path.join(TREE, 'validation', 'repro_traced_carrier_larch_plate')
os.environ.update({'D_LARCH_Z1_MM': '10', 'D_LARCH_SUBSTRATE': 'plate', 'D_LARCH_W0_UM': '3.90', 'MPLBACKEND': 'Agg'})
sys.path.insert(0, TREE)
import lumenairy  # noqa: E402,F401
sys.path.insert(1, SETUP)
os.chdir(SETUP)
import superpose_larch as S  # noqa: E402

rows = []
for (ix, iy) in ((7, 7), (0, 0)):
    for my in range(-4, 5):
        for mx in range(-2, 3):
            for deg in (8, 10, 12):
                try:
                    m = S.aperture_map(ix, iy, mx, my, 9.722e-3, deg=deg)
                    r = dict(emitter=[ix, iy], order=[mx, my], deg=deg, refused=None,
                             **{k: m[k] for k in ('fit_max_pupil', 'fit_rms_pupil', 'fit_max_band_0p95_1p05',
                                                  'fit_max_edge', 'n_band', 'q_lost', 'edge_radius')})
                except RuntimeError as e:
                    r = dict(emitter=[ix, iy], order=[mx, my], deg=deg, refused=str(e))
                rows.append(r)
json.dump(rows, open(sys.argv[1], 'w'), indent=1)
for deg in (8, 10, 12):
    rr = [r for r in rows if r['deg'] == deg and not r['refused']]
    nref = sum(1 for r in rows if r['deg'] == deg and r['refused'])
    w = max(rr, key=lambda r: r['fit_max_band_0p95_1p05'])
    print(f"degree {deg}: {len(rr)} maps, {nref} refused; worst edge-band max {w['fit_max_band_0p95_1p05']:.2e} "
          f"(e{w['emitter'][0]}{w['emitter'][1]} order {tuple(w['order'])}); max over the pupil "
          f"{max(r['fit_max_pupil'] for r in rr):.2e}; rms over the pupil <= {max(r['fit_rms_pupil'] for r in rr):.2e}; "
          f"rays in band >= {min(r['n_band'] for r in rr)}; first loss q >= {min(r['q_lost'] for r in rr if r['q_lost']):.4f}")
for r in rows:
    if r['refused']:
        print('REFUSED', r['emitter'], r['order'], r['deg'], r['refused'][:200])
