"""Exact ray optical path from each emitter (object plane z = 0, all emitters in phase there) along its
beam-axis ray to its image point, DOE as a grating kick -- the same trace as the production
phase_check_larch.py (opl_and_image) -- for all 64 emitters of the given orders.  Run from the frozen setup
folder with the production env file called (imports its superpose_larch).

usage: python d_larch_ray_opl_dump.py <out.json> mx,my [mx,my ...]
"""
import json
import os
import sys

import numpy as np

FROZEN = os.getcwd()
sys.path.insert(0, os.environ['D_LARCH_LIB_TREE'])
import lumenairy  # noqa: E402,F401
sys.path.insert(1, FROZEN)
import superpose_larch as S  # noqa: E402
from lumenairy.raytrace import trace  # noqa: E402
from lumenairy.raytrace.trace import _make_bundle  # noqa: E402

C = S.C
sf = C.full_system_surfaces()
idoe = C.full_system_doe_index()
out = {'lam': C.LAM, 'convention': 'phase = +k OPL (production phase_check)', 'orders': {}}
for a in sys.argv[2:]:
    mx, my = (int(v) for v in a.split(','))
    rows = {}
    cen = S.frame_centre(mx, my, S.DXO)
    for iy in range(8):
        for ix in range(8):
            sd = {idoe: (float(mx), float(my), S.PERIOD, S.PERIOD)}
            t = trace(_make_bundle([S.OFFS[ix]], [S.OFFS[iy]], [0.0], [0.0], C.LAM), sf, C.LAM, surface_diffraction=sd)
            r = t.image_rays
            rows['%d,%d' % (ix, iy)] = dict(opl_m=float(r.opd[0]), x_img=float(r.x[0]), y_img=float(r.y[0]))
    out['orders']['%d,%d' % (mx, my)] = dict(frame_centre=[float(cen[0]), float(cen[1])], emitters=rows)
    print(a, 'done', flush=True)
json.dump(out, open(sys.argv[1], 'w'), indent=1)
