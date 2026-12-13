"""W0 sensitivity at frame level: frames (0,0) and (-2,-4) summed from a run folder's tiles with the record's
treatment (mirror-made tiles flipped, row/column 0 zeroed), then haze on the 204.8 um tile, haze including the
light beyond the tile (coarse coherent sum), spot FWHM and EE3 / EE6 / EE12 -- with the summation copy's own
spot_metrics and disc mask, so the 3.90 run reproduces the record.

usage: python d_larch_w4_frames.py <out.json> <label=SE> [label=SE ...]
"""
import importlib.util
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import d_larch_score_production as SP  # noqa: E402
from d_larch_37e_haze_complete import frame as coarse_frame  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    'sumcopy', os.path.join(HERE, '..', 'repro_traced_carrier_larch_plate', 'superpose_sum_larch.py'))
SUM = importlib.util.module_from_spec(spec)
spec.loader.exec_module(SUM)
MAG = -23.947 / 35.0
OFFS = (np.arange(8) - 3.5) * 35e-6
N, DX = 1024, 2e-7


def fine_frame(se, mx, my):
    F = np.zeros((N, N), complex)
    for iy in range(8):
        for ix in range(8):
            (jx, jy, kx, ky), fx, fy = SP.source_of(ix, iy, mx, my)
            f = np.asarray(np.load(os.path.join(se, 'tiles', 't_e%d%d_%s.npz' % (jx, jy, SP.tag(kx, ky))))['fine'], complex)
            if fx or fy:
                f = np.array(f)
                f[0, :] = 0
                f[:, 0] = 0
                f = SP.flip(f, fx, fy)
                f[0, :] = 0
                f[:, 0] = 0
            F += f
    return F


def main():
    outp = sys.argv[1]
    c = (np.arange(N) - N // 2) * DX
    X, Y = np.meshgrid(c, c)
    allm = np.zeros((N, N), bool)
    for iy in range(8):
        for ix in range(8):
            allm |= (X - MAG * OFFS[ix]) ** 2 + (Y - MAG * OFFS[iy]) ** 2 < (6e-6) ** 2
    out = {}
    for arg in sys.argv[2:]:
        lab, se = arg.split('=', 1)
        out[lab] = {}
        for mx, my in ((0, 0), (-2, -4)):
            F = fine_frame(se, mx, my)
            I = np.abs(F) ** 2
            sp = SUM.spot_metrics(I, DX)
            h = float(I[~allm].sum() / I.sum())
            W, Oc, Ob = coarse_frame(se, mx, my)
            O = Oc + Ob
            rec = dict(haze_tile_pct=100 * h, haze_complete_pct=100 * (h * W + O) / (W + O),
                       fwhm_um=sp['fwhm'] * 1e6, ee3_x64=64 * sp['ee3'], ee6_x64=64 * sp['ee6'], ee12_x64=64 * sp['ee12'])
            out[lab][SP.tag(mx, my)] = rec
            print(lab, SP.tag(mx, my), json.dumps({k: round(v, 4) for k, v in rec.items()}), flush=True)
    json.dump(out, open(outp, 'w'), indent=1)


if __name__ == '__main__':
    main()
