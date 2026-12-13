"""Is Zemax's image-space OPD consistent with its OWN ray intercepts?

For a field written as a sum of plane waves over image-space direction cosines
(L, M) at the image plane, E(x, y) = int A exp(i k [W(L, M) + L x + M y]), the
stationary point gives the ray landing x - x0 = -dW/dL, y - y0 = -dW/dM
(W in metres, x0/y0 the reference point).  So the wavefront can be rebuilt
from Zemax's ray positions at the image surface alone (no OPD), by a least-
squares fit of the polynomial whose gradient matches them, and its defocus /
spherical compared with those of Zemax's OPD (plane removed), with the same
Zernike basis and weights as zos_pupil_compare.py (normalised pupil about the
chief direction).

usage: python zos_opd_vs_rays.py <zos_pupil.npz> [label]
"""
import sys

import numpy as np

LAM = 1.31e-6


def main():
    z = np.load(sys.argv[1])
    lab = sys.argv[2] if len(sys.argv) > 2 else ''
    ok = (z['img_err'] == 0) & (z['img_vig'] == 0) & np.isfinite(z['img_opd'])
    L, M = z['img_L'][ok], z['img_M'][ok]
    x, y = z['img_x'][ok] * 1e-3, z['img_y'][ok] * 1e-3
    W = z['img_opd'][ok] * LAM                        # waves -> m
    I = z['img_I'][ok]
    c = np.argmin(z['px'][ok] ** 2 + z['py'][ok] ** 2)
    Lc, Mc, xc, yc = L[c], M[c], x[c], y[c]
    u, v = L - Lc, M - Mc
    rz = float(np.hypot(u, v).max())
    pu, pv = u / rz, v / rz
    # polynomial in (pu, pv) up to degree 8 (no constant); gradient basis
    terms = [(i, j) for d in range(1, 9) for i in range(d + 1) for j in [d - i]]
    def val(i, j):
        return pu ** i * pv ** j
    def dval(i, j):
        du = (i * pu ** (i - 1) * pv ** j if i else 0 * pu) / rz
        dv = (j * pu ** i * pv ** (j - 1) if j else 0 * pv) / rz
        return du, dv
    out = {}
    for name, sgn in (('rays (x = -dW/dL)', -1.0), ('rays (x = +dW/dL)', +1.0)):
        G = np.vstack([np.concatenate(dval(i, j)) for (i, j) in terms]).T
        rhs = np.concatenate([sgn * (x - xc), sgn * (y - yc)])
        # the landing reference point is free (x0, y0): a pure tilt of W -- solved with the fit
        cf, *_ = np.linalg.lstsq(G, -rhs if sgn < 0 else rhs, rcond=None)
        Wr = sum(cf[k] * val(i, j) for k, (i, j) in enumerate(terms))
        out[name] = Wr
    out['zemax OPD'] = W - (W[c])
    rho = np.hypot(pu, pv)
    Z = np.column_stack([np.ones_like(rho), pu, pv, 2 * rho ** 2 - 1, 6 * rho ** 4 - 6 * rho ** 2 + 1])
    w = I
    sw = np.sqrt(w)
    print(f'{lab}: chief image direction ({Lc:+.6f}, {Mc:+.6f}), landing ({xc*1e3:+.6f}, {yc*1e3:+.6f}) mm, '
          f'pupil radius {rz:.5f} (direction cosine), {ok.sum()} rays')
    res = {}
    for name, Wv in out.items():
        cf, *_ = np.linalg.lstsq(Z * sw[:, None], (Wv / LAM) * sw, rcond=None)
        rem = Wv / LAM - Z[:, :3] @ cf[:3]
        rem = rem - np.sum(w * rem) / np.sum(w)
        res[name] = cf
        print(f'   {name:22s} defocus {cf[3]:+.5f}  spherical {cf[4]:+.5f}  rms(tilt removed) '
              f'{np.sqrt(np.sum(w * rem ** 2) / np.sum(w)):.5f} waves')
    d = out['zemax OPD'] - out['rays (x = -dW/dL)']
    d = d / LAM
    cf, *_ = np.linalg.lstsq(Z * sw[:, None], d * sw, rcond=None)
    rem = d - Z @ cf
    print(f'   Zemax OPD minus ray-built W: defocus {cf[3]:+.5f} spherical {cf[4]:+.5f}, '
          f'rms after piston/tilt/defocus/spherical {np.sqrt(np.sum(w * rem ** 2) / np.sum(w)):.2e} waves')


if __name__ == '__main__':
    main()
