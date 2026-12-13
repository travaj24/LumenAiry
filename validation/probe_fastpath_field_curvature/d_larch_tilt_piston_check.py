"""Tilt of the chain field against the reference, with the PISTON removed before the
phase fit (d_larch_score_corrected.field_numbers fits angle(T conj R) directly, which
wraps across the spot when the relative piston is near +-pi and returns a false tilt).

usage: python d_larch_tilt_piston_check.py <SE_dir> <ix,iy,mx,my|ref.npz> ...
       (ix < 0: on-axis tile from <SE>/tiles_onaxis; or  file=<tile.npz>|ref.npz  for any tile, unflipped)
Also prints the tilt from the ORIGINAL fit (no piston removal) for comparison.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import d_larch_score_corrected as SC  # noqa: E402
import d_larch_score_production as SP  # noqa: E402


def main():
    se = sys.argv[1]
    for arg in sys.argv[2:]:
        case, ef = arg.split('|')
        if case.startswith('file='):
            p = case[5:]
            ix = iy = mx = my = 0
            fx = fy = False
            label = os.path.basename(p)
        else:
            ix, iy, mx, my = (int(v) for v in case.split(','))
            label = 'e%d%d (%+d,%+d)' % (ix, iy, mx, my)
            if ix < 0:
                p = os.path.join(se, 'tiles_onaxis', 't_e%d%d_%s.npz' % (ix, iy, SP.tag(mx, my)))
                fx = fy = False
            else:
                (jx, jy, kx_, ky_), fx, fy = SP.source_of(ix, iy, mx, my)
                p = os.path.join(se, 'tiles', 't_e%d%d_%s.npz' % (jx, jy, SP.tag(kx_, ky_)))
        d = np.load(p)
        m = json.loads(str(d['meta']))
        F = SP.flip(np.asarray(d['fine'], complex), fx, fy)
        cf = SP.mirror_centre(m['centre_fine'], fx, fy)
        ex = np.load(ef, allow_pickle=True)
        n = F.shape[0]
        xt = cf[0] + (np.arange(n) - n // 2) * 2e-7
        yt = cf[1] + (np.arange(n) - n // 2) * 2e-7
        cl = ex['chief_landing_xy']
        si = np.nonzero(np.abs(xt - cl[0]) <= 12.8e-6)[0]
        sj = np.nonzero(np.abs(yt - cl[1]) <= 12.8e-6)[0]
        T = F[np.ix_(sj, si)]
        R = SP.dft_on(np.asarray(ex['crop_design'], complex), float(ex['dx']), ex['crop_centre_xy'], xt[si], yt[sj])
        w = np.abs(R) ** 2
        q = T * np.conj(R)
        piston = float(np.angle(np.sum(q)))
        q0 = q * np.exp(-1j * piston)
        X, Y = np.meshgrid(xt[si] - cl[0], yt[sj] - cl[1])
        kx = ky = 0.0
        for _ in range(3):
            ph = np.angle(q0 * np.exp(-1j * (kx * X + ky * Y)))
            A = np.vstack([np.ones(w.size), X.ravel(), Y.ravel()]).T * np.sqrt(w.ravel())[:, None]
            sol, *_ = np.linalg.lstsq(A, ph.ravel() * np.sqrt(w.ravel()), rcond=None)
            kx += sol[1]
            ky += sol[2]
        old = SC.field_numbers(F, xt, yt, ex)
        print('%s flipped %s: relative piston %+.4f rad; tilt with piston removed %+.2e %+.2e rad/um; '
              'original fit %+.2e %+.2e rad/um; field relL2 %.4f'
              % (label, [bool(fx), bool(fy)], piston, kx * 1e-6, ky * 1e-6, old['tilt_rad_per_um'][0],
                 old['tilt_rad_per_um'][1], old['field_rel_l2']), flush=True)


if __name__ == '__main__':
    main()
