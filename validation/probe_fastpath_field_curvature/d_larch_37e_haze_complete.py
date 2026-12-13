"""study83e: per-frame haze INCLUDING the light beyond the 204.8 um frame tile.

For every frame (45 orders) the own-order COARSE field is summed coherently over the 64 emitters exactly as
the record does (mirror-made tiles flipped, row/column 0 zeroed in mirror-made tiles), on the 2 um coarse grid
(+-1.024 mm about the frame centre).  With W = coarse power inside the fine-tile window (+-102.4 um about the
frame centre) and O = coarse power outside it,
    haze_complete = (h W + O) / (W + O),
h = the record's tile-limited haze (fine grid).  O is split into the part inside the frame's own cell
(+-pitch/2 = +-239.35 um) and the part beyond it.  Light beyond +-1.024 mm is not in the coarse tiles.

usage: python d_larch_37e_haze_complete.py <SE> <metrics_record.json> <out.json> [mx,my ...]
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import d_larch_score_production as SP  # noqa: E402

HW = 102.4e-6
CELL = 478.704e-6 / 2


def frame(se, mx, my):
    Cs, cf = None, None
    for iy in range(8):
        for ix in range(8):
            (jx, jy, kx, ky), fx, fy = SP.source_of(ix, iy, mx, my)
            d = np.load(os.path.join(se, 'tiles', 't_e%d%d_%s.npz' % (jx, jy, SP.tag(kx, ky))))
            C = np.asarray(d['coarse'], complex)
            m = json.loads(str(d['meta']))
            if fx or fy:
                C = SP.flip(C, fx, fy)
                C[0, :] = 0
                C[:, 0] = 0
            if Cs is None:
                Cs = np.zeros_like(C)
                cc = SP.mirror_centre(m['centre_coarse'], fx, fy)
                cf = SP.mirror_centre(m['centre_fine'], fx, fy)
            Cs += C
    I = np.abs(Cs) ** 2
    n = I.shape[0]
    X, Y = np.meshgrid(cc[0] + (np.arange(n) - n // 2) * 2e-6, cc[1] + (np.arange(n) - n // 2) * 2e-6)
    win = (np.abs(X - cf[0]) < HW) & (np.abs(Y - cf[1]) < HW)
    cell = (np.abs(X - cf[0]) < CELL) & (np.abs(Y - cf[1]) < CELL)
    W = float(I[win].sum())
    Oc = float(I[cell & ~win].sum())
    Ob = float(I[~cell].sum())
    return W, Oc, Ob


def main():
    se, mrec, outp = sys.argv[1:4]
    rec = json.load(open(mrec))['payload']['rows']
    orders = ([tuple(int(v) for v in a.split(',')) for a in sys.argv[4:]] if len(sys.argv) > 4 else
              [(mx, my) for my in range(-4, 5) for mx in range(-2, 3)])
    out = {}
    for mx, my in orders:
        t = SP.tag(mx, my)
        W, Oc, Ob = frame(se, mx, my)
        h = rec[t]['haze_pct'] / 100
        O = Oc + Ob
        out[t] = dict(haze_tile_pct=100 * h, haze_complete_pct=100 * (h * W + O) / (W + O),
                      outside_tile_frac=O / (W + O), outside_tile_in_cell_frac=Oc / (W + O),
                      beyond_cell_frac=Ob / (W + O))
        print('%s: haze tile %.4f %% complete %.4f %%; outside tile %.2e (in own cell %.2e, beyond %.2e)'
              % (t, out[t]['haze_tile_pct'], out[t]['haze_complete_pct'], out[t]['outside_tile_frac'],
                 out[t]['outside_tile_in_cell_frac'], out[t]['beyond_cell_frac']), flush=True)
    hc = [v['haze_complete_pct'] for v in out.values()]
    summ = dict(min=min(hc), max=max(hc), mean=float(np.mean(hc)),
                added_min=min(v['haze_complete_pct'] - v['haze_tile_pct'] for v in out.values()),
                added_max=max(v['haze_complete_pct'] - v['haze_tile_pct'] for v in out.values()))
    print('haze complete: min %.4f max %.4f mean %.4f %%; added %.4f .. %.4f %% points'
          % (summ['min'], summ['max'], summ['mean'], summ['added_min'], summ['added_max']), flush=True)
    json.dump({'frames': out, 'summary': summ}, open(outp, 'w'), indent=1)


if __name__ == '__main__':
    main()
