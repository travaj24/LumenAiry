"""study83e mirror pairs: the production mirror-made tile (source flipped as the sum does) against the
same beam computed DIRECTLY, field and intensity rel L2 over the whole tile and with index 0 (the
row and column flip_tile cannot mirror) excluded; fine and coarse.

usage: python d_larch_mirror_pairs_37e.py <SE> <ix,iy,mx,my|direct_tile.npz> ...
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import d_larch_score_production as SP  # noqa: E402


def rel(a, b):
    return (float(np.linalg.norm(a - b) / np.linalg.norm(b)),
            float(np.linalg.norm(np.abs(a) ** 2 - np.abs(b) ** 2) / np.linalg.norm(np.abs(b) ** 2)))


def main():
    se = sys.argv[1]
    for arg in sys.argv[2:]:
        case, dp = arg.split('|')
        ix, iy, mx, my = (int(v) for v in case.split(','))
        (jx, jy, kx, ky), fx, fy = SP.source_of(ix, iy, mx, my)
        s = np.load(os.path.join(se, 'tiles', 't_e%d%d_%s.npz' % (jx, jy, SP.tag(kx, ky))))
        d = np.load(dp)
        out = []
        for k in ('fine', 'coarse'):
            A = SP.flip(np.asarray(s[k], complex), fx, fy)
            B = np.asarray(d[k], complex)
            fa, ia = rel(A, B)
            a, b = A[1:, 1:], B[1:, 1:]
            fe, ie = rel(a, b)
            c = np.vdot(b, a) / np.vdot(b, b)
            fp = float(np.linalg.norm(a - c * b) / np.linalg.norm(a))
            # remove a linear phase too (intensity-weighted fit of angle(a conj b) after the piston)
            q = a * np.conj(c * b)
            w = np.abs(b) ** 2
            n = a.shape[0]
            J, I = np.mgrid[0:n, 0:n]
            m = w > w.max() * 1e-6
            ph = np.angle(q[m])
            M = np.vstack([np.ones(m.sum()), I[m], J[m]]).T * np.sqrt(w[m])[:, None]
            sol = np.linalg.lstsq(M, ph * np.sqrt(w[m]), rcond=None)[0]
            a2 = a * np.exp(-1j * (sol[0] + sol[1] * I + sol[2] * J))
            ft = float(np.linalg.norm(a2 - c * b) / np.linalg.norm(a))
            out.append('%s field %.2e -> %.2e (index 0 excluded) -> %.2e (piston/amplitude removed; |c|-1 %.1e, '
                       'arg c %.1e rad) -> %.2e (tilt removed too: %.1e %.1e rad/px), intensity %.2e -> %.2e'
                       % (k, fa, fe, fp, abs(c) - 1, np.angle(c), ft, sol[1], sol[2], ia, ie))
        print('e%d%d (%+d,%+d) from e%d%d (%+d,%+d) flipped %s: %s' % (ix, iy, mx, my, jx, jy, kx, ky,
                                                                       [bool(fx), bool(fy)], '; '.join(out)), flush=True)


if __name__ == '__main__':
    main()
