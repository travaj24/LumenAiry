"""study83e: (A) how much of each emitter's power lies OUTSIDE its fine frame tile (+-102.4 um about
the frame centre), and whether the per-frame haze (computed on the fine frame only) is complete;
(B) how much of one emitter's power lands in the NEIGHBOURING frames' windows -- chain (study83e,
study83d) against the exact reference (hard stop in the exit pupil).

All fractions are of the power inside +-1.024 mm about the own frame centre (the coarse tile's
extent), evaluated identically for chain and reference.

(A) single emitters: a corner (7,7) and a centre (3,3) emitter, order (0,0), from the coarse tile
    (directly computed tiles in tiles_accept) and from the reference's crop_wide (1.5 um grid,
    +-1.152 mm).  Whole frames (0,0) and (-2,-4): the coherent own-order COARSE sum of all 64
    emitters (mirror-made tiles flipped as the sum does, index 0 zeroed in mirror-made tiles = the
    record's treatment); the haze the frame would have if the light outside the fine window were
    counted: (h W + O) / (W + O), with W, O the coarse frame power inside / outside the window.
(B) power of emitter (3,3) order (0,0) inside the +-102.4 um windows of the four nearest frames.

usage: python d_larch_37e_outside_window.py <SE37e> <SE37d> <ref_e33_00.npz> <ref_e77_00.npz> <metrics_record.json> <out.json>
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import d_larch_score_production as SP  # noqa: E402

HW = 102.4e-6      # fine-tile half width
CW = 1024e-6       # coarse-tile half width


def coarse_xy(m, n=1024, dx=2e-6):
    x = m['centre_coarse'][0] + (np.arange(n) - n // 2) * dx
    y = m['centre_coarse'][1] + (np.arange(n) - n // 2) * dx
    return np.meshgrid(x, y)


def fractions(I, X, Y, fc, neigh):
    inside_c = (np.abs(X - fc[0]) < CW) & (np.abs(Y - fc[1]) < CW)
    tot = float(I[inside_c].sum())
    win = (np.abs(X - fc[0]) < HW) & (np.abs(Y - fc[1]) < HW)
    out = dict(outside_fine_window=float(I[inside_c & ~win].sum()) / tot)
    for k, c in neigh.items():
        w = (np.abs(X - c[0]) < HW) & (np.abs(Y - c[1]) < HW)
        out['in_window_' + k] = float(I[w].sum()) / tot
    return out


def load(se, sub, ix, iy, mx, my):
    d = np.load(os.path.join(se, sub, 't_e%d%d_%s.npz' % (ix, iy, SP.tag(mx, my))))
    return d, json.loads(str(d['meta']))


def main():
    se, sd, r33, r77, mrec, outp = sys.argv[1:7]
    _, m00 = load(se, 'tiles', 4, 4, 0, 0)
    fc = m00['centre_fine']
    neigh = {}
    for (mx, my) in ((1, 0), (0, 1)):
        _, mm = load(se, 'tiles', 4, 4, mx, my)
        neigh['%+d%+d' % (mx, my)] = mm['centre_fine']
        neigh['%+d%+d' % (-mx, -my)] = [2 * fc[0] - mm['centre_fine'][0], 2 * fc[1] - mm['centre_fine'][1]]
    res = {'frame_centre_00_um': [v * 1e6 for v in fc],
           'neighbour_centres_um': {k: [v * 1e6 for v in c] for k, c in neigh.items()}, 'single': {}, 'frames': {}}
    for (ix, iy), ref in (((3, 3), r33), ((7, 7), r77)):
        row = {}
        for nm, s in (('study83e', se), ('study83d', sd)):
            d, m = load(s, 'tiles_accept', ix, iy, 0, 0)
            C = np.abs(np.asarray(d['coarse'], complex)) ** 2
            X, Y = coarse_xy(m)
            row[nm] = fractions(C, X, Y, fc, neigh)
            row[nm]['fine_over_coarse_power'] = float(m['P_fine'] / m['P_coarse'])
        ex = np.load(ref, allow_pickle=True)
        W = np.asarray(ex['crop_wide'], complex)
        dx = float(ex['dx'])
        n = W.shape[0]
        cc = ex['crop_centre_xy']
        x = cc[0] + (np.arange(n) - n // 2) * dx
        y = cc[1] + (np.arange(n) - n // 2) * dx
        X, Y = np.meshgrid(x, y)
        row['reference'] = fractions(np.abs(W) ** 2, X, Y, fc, neigh)
        row['reference']['crop_half_width_um'] = n // 2 * dx * 1e6
        res['single']['e%d%d_00' % (ix, iy)] = row
        print('e%d%d (0,0):' % (ix, iy), json.dumps(row), flush=True)
    rec = json.load(open(mrec))['payload']['rows']
    for (mx, my) in ((0, 0), (-2, -4)):
        t = SP.tag(mx, my)
        Cs = None
        for iy in range(8):
            for ix in range(8):
                (jx, jy, kx, ky), fx, fy = SP.source_of(ix, iy, mx, my)
                d, m = load(se, 'tiles', jx, jy, kx, ky)
                C = np.asarray(d['coarse'], complex)
                if fx or fy:
                    C = np.array(C)
                    C[0, :] = 0
                    C[:, 0] = 0
                    C = SP.flip(C, fx, fy)
                    # zero after the flip too: index 0 of the mirrored tile is the stale row
                    C[0, :] = 0
                    C[:, 0] = 0
                if Cs is None:
                    Cs = np.zeros_like(C)
                    cf = SP.mirror_centre(m['centre_coarse'], fx, fy)
                Cs += C
        I = np.abs(Cs) ** 2
        n = I.shape[0]
        X, Y = np.meshgrid(cf[0] + (np.arange(n) - n // 2) * 2e-6, cf[1] + (np.arange(n) - n // 2) * 2e-6)
        fcm = cf
        win = (np.abs(X - fcm[0]) < HW) & (np.abs(Y - fcm[1]) < HW)
        Wp, Op = float(I[win].sum()), float(I[~win].sum())
        h = rec[t]['haze_pct'] / 100
        res['frames'][t] = dict(outside_fine_window_frac=Op / (Wp + Op), haze_record_pct=h * 100,
                                haze_if_outside_counted_pct=(h * Wp + Op) / (Wp + Op) * 100)
        print('frame', t, res['frames'][t], flush=True)
    json.dump(res, open(outp, 'w'), indent=1)


if __name__ == '__main__':
    main()
