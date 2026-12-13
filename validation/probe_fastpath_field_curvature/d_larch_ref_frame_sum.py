"""Frame sum from EXACT references (one per emitter), on the production frame grids.

Each emitter's reference field (crop_wide, or crop_design when no wide crop) is evaluated by an exact DFT
on the production fine grid (1024 x 0.2 um about the frame centre) and coarse grid (1024 x 2 um).  With
--mirror (order (0,0) only) the references of emitters ix, iy >= 4 stand in for the other 48: the relay is
rotationally symmetric and the order (0,0) is mirror symmetric, so E_(7-ix, iy)(x, y) = E_(ix, iy)(-x, y)
etc.; the mirrored field is evaluated at mirrored coordinates (exact, no pixel shift).  The references carry
the absolute optical path from the emitter plane (all emitters in phase there) and a common launch power,
so the coherent sum is sum_e E_e (the production sum's inter-emitter phases) and the incoherent sum is
sum_e |E_e|^2.

Writes <out.npz>: fine_coh, coarse_coh (complex), fine_inc, coarse_inc (float), the grids' centres, and the
single fields of the pair (3,3) / (4,3) on the fine grid (for the pair-interference check).

usage: python d_larch_ref_frame_sum.py <refdir> <mx> <my> <cx_fine_m> <cy_fine_m> <cx_coarse_m> <cy_coarse_m> <out.npz> [--mirror]
"""
import glob
import os
import sys

import numpy as np

SFX = '_stop19p444mm_pointsrc_apodtan_w3p90_plate_pupilstop.npz'


def dft_on(Ec, dxe, cc, xs, ys):
    ne = Ec.shape[0]
    Af = np.fft.fft2(Ec)
    f = np.fft.fftfreq(ne, dxe)
    return (np.exp(2j * np.pi * np.outer(ys - (cc[1] - ne // 2 * dxe), f)) @ Af
            @ np.exp(2j * np.pi * np.outer(xs - (cc[0] - ne // 2 * dxe), f)).T) / (ne * ne)


def main():
    refdir, mx, my = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    cxf, cyf, cxc, cyc = (float(v) for v in sys.argv[4:8])
    out = sys.argv[8]
    mirror = '--mirror' in sys.argv
    if mirror:
        assert (mx, my) == (0, 0)
    n = 1024
    xf = cxf + (np.arange(n) - n // 2) * 2e-7
    yf = cyf + (np.arange(n) - n // 2) * 2e-7
    xc = cxc + (np.arange(n) - n // 2) * 2e-6
    yc = cyc + (np.arange(n) - n // 2) * 2e-6
    Fc = np.zeros((n, n), complex)
    Cc = np.zeros((n, n), complex)
    Fi = np.zeros((n, n))
    Ci = np.zeros((n, n))
    pair = {}
    used = []
    for iy in range(8):
        for ix in range(8):
            sx = -1.0 if (mirror and ix < 4) else 1.0
            sy = -1.0 if (mirror and iy < 4) else 1.0
            jx = 7 - ix if sx < 0 else ix
            jy = 7 - iy if sy < 0 else iy
            fn = os.path.join(refdir, 'exact_eikonal_ref_d_larch_em%d%d_m%+d%+d%s' % (jx, jy, mx, my, SFX))
            if not os.path.exists(fn):
                c = glob.glob(os.path.join(refdir, 'exact_eikonal_ref_d_larch_em%d%d_m%+d%+d_*.npz' % (jx, jy, mx, my)))
                raise SystemExit('missing reference %s (found %s)' % (fn, c))
            ex = np.load(fn, allow_pickle=True)
            W = np.asarray(ex['crop_wide'], complex)
            if W.size == 0:
                W = np.asarray(ex['crop_design'], complex)
            dx = float(ex['dx'])
            cc = ex['crop_centre_xy']
            # mirrored emitter: E(x, y) = E_src(sx x, sy y) -> evaluate the source at mirrored coordinates
            Ef = dft_on(W, dx, cc, sx * xf, sy * yf)
            Ec = dft_on(W, dx, cc, sx * xc, sy * yc)
            Fc += Ef
            Cc += Ec
            Fi += np.abs(Ef) ** 2
            Ci += np.abs(Ec) ** 2
            if (ix, iy) in ((3, 3), (4, 3)):
                pair['pair_e%d%d' % (ix, iy)] = Ef
            used.append((ix, iy, os.path.basename(fn), sx, sy, W.shape[0]))
            print('e%d%d from em%d%d%s (crop %d)' % (ix, iy, jx, jy, ' mirrored' if (sx < 0 or sy < 0) else '',
                                                     W.shape[0]), flush=True)
    np.savez(out, fine_coh=Fc, coarse_coh=Cc, fine_inc=Fi, coarse_inc=Ci, centre_fine=np.array([cxf, cyf]),
             centre_coarse=np.array([cxc, cyc]), order=np.array([mx, my]), used=np.array(used, dtype=object), **pair)
    print('wrote', out, flush=True)


if __name__ == '__main__':
    main()
