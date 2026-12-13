"""Checks of the exact-reference fix (fit constant kept), before any coherent comparison (coordinator 12-07).

mode before_after <old_dir> <new_dir> <out.json> [file-glob]
    every reference present in both folders: intensity rel L2 (crop_design and crop_wide) and the phase of
    new x conj(old) over the support (|old| > 1e-3 of its peak): its weighted mean (the constant) and its
    weighted rms / max deviation from that constant (should be round-off).
mode ray <refs_dir> <ray_opl.json> <out.json> <mx,my> [emitters 'all' or 'ix,iy;...']
    each reference's phase at its ray-traced image point (sampled as production phase_check does: the peak
    within +-10 px of the image point on the 0.2 um frame grid) minus k x OPL of its beam-axis ray; the spread
    of that difference over emitters (circular rms / max about the circular mean) = the residual of the
    references' relative phases against the exact ray path.
mode chainray <SE> <ray_opl.json> <out.json> <mx,my>
    the same for the production tiles (mirror-made tiles flipped as the sum does).
mode grid <full_dir> <reduced_dir> <out.json>
    pair (4,4)/(5,4), order (0,0): full grid against reduced grid, absolute field rel L2 (no piston removed) on
    the common crops, and the relative phase arg(E44 conj E54) compared between grids where both exceed
    1e-6 of their peaks.
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from d_larch_ref_frame_sum import SFX, dft_on  # noqa: E402

N, DX = 1024, 2e-7


def circ(d):
    m = np.angle(np.mean(np.exp(1j * np.asarray(d))))
    dd = np.angle(np.exp(1j * (np.asarray(d) - m)))
    return float(m), float(np.sqrt(np.mean(dd ** 2))), float(np.abs(dd).max())


def phase_at_image(E_eval, xi, yi, cen):
    """E_eval(xs, ys) -> field; sample like phase_check: peak within +-10 px of the image point."""
    ii = int(round((xi - cen[0]) / DX))
    jj = int(round((yi - cen[1]) / DX))
    xs = cen[0] + (np.arange(ii - 10, ii + 11)) * DX
    ys = cen[1] + (np.arange(jj - 10, jj + 11)) * DX
    F = E_eval(xs, ys)
    j, i = np.unravel_index(int(np.argmax(np.abs(F))), F.shape)
    return float(np.angle(F[j, i]))


def main():
    mode = sys.argv[1]
    out = {}
    if mode == 'before_after':
        od, nd, outp = sys.argv[2:5]
        pat = sys.argv[5] if len(sys.argv) > 5 else '*.npz'
        for fn in sorted(glob.glob(os.path.join(nd, pat))):
            b = os.path.basename(fn)
            if not os.path.exists(os.path.join(od, b)):
                continue
            A, B = np.load(fn, allow_pickle=True), np.load(os.path.join(od, b), allow_pickle=True)
            rec = {}
            for k in ('crop_design', 'crop_wide'):
                a, o = np.asarray(A[k], complex), np.asarray(B[k], complex)
                if a.size == 0:
                    continue
                Ia, Io = np.abs(a) ** 2, np.abs(o) ** 2
                sup = Io > 1e-3 * Io.max()
                ph = np.angle(a[sup] * np.conj(o[sup]))
                w = Io[sup]
                c = np.angle(np.sum(w * np.exp(1j * ph)))
                dev = np.angle(np.exp(1j * (ph - c)))
                rec[k] = dict(intensity_relL2=float(np.linalg.norm(Ia - Io) / np.linalg.norm(Io)),
                              constant_phase_rad=float(c), phase_dev_wrms_rad=float(np.sqrt(np.sum(w * dev ** 2) / w.sum())),
                              phase_dev_max_rad=float(np.abs(dev).max()))
            rec['fit_constant_m'] = float(A['fit_constant_m']) if 'fit_constant_m' in A.files else None
            out[b] = rec
            print(b[:40], json.dumps(rec), flush=True)
    elif mode in ('ray', 'chainray'):
        src, rayj, outp, order = sys.argv[2:6]
        mx, my = (int(v) for v in order.split(','))
        RO = json.load(open(rayj))
        lam = RO['lam']
        k = 2 * np.pi / lam
        O = RO['orders']['%d,%d' % (mx, my)]
        cen = O['frame_centre']
        rows = {}
        if mode == 'ray':
            sel = sys.argv[6] if len(sys.argv) > 6 else 'all'
            ems = [tuple(int(v) for v in e.split(',')) for e in (O['emitters'] if sel == 'all' else sel.split(';'))]
            for ix, iy in ems:
                fn = os.path.join(src, 'exact_eikonal_ref_d_larch_em%d%d_m%+d%+d%s' % (ix, iy, mx, my, SFX))
                if not os.path.exists(fn):
                    continue
                ex = np.load(fn, allow_pickle=True)
                W = np.asarray(ex['crop_wide'], complex)
                e = O['emitters']['%d,%d' % (ix, iy)]
                ph = phase_at_image(lambda xs, ys: dft_on(W, float(ex['dx']), ex['crop_centre_xy'], xs, ys),
                                    e['x_img'], e['y_img'], cen)
                rows['%d,%d' % (ix, iy)] = dict(phase=ph, k_opl_mod=float(np.angle(np.exp(1j * k * e['opl_m']))),
                                                diff=float(np.angle(np.exp(1j * (ph - k * e['opl_m'])))))
        else:
            import d_larch_score_production as SP
            for key, e in O['emitters'].items():
                ix, iy = (int(v) for v in key.split(','))
                (jx, jy, kx, ky), fx, fy = SP.source_of(ix, iy, mx, my)
                f = np.asarray(np.load(os.path.join(src, 'tiles', 't_e%d%d_%s.npz' % (jx, jy, SP.tag(kx, ky))))['fine'], complex)
                f = SP.flip(f, fx, fy)
                xg = cen[0] + (np.arange(N) - N // 2) * DX

                def ev(xs, ys, f=f):
                    i0 = int(round((xs[0] - xg[0]) / DX))
                    j0 = int(round((ys[0] - xg[0] + cen[0] - cen[1]) / DX))
                    return f[j0:j0 + len(ys), i0:i0 + len(xs)]
                ph = phase_at_image(ev, e['x_img'], e['y_img'], cen)
                rows[key] = dict(phase=ph, diff=float(np.angle(np.exp(1j * (ph - k * e['opl_m'])))))
        m, rms, mxd = circ([v['diff'] for v in rows.values()])
        out = dict(order=[mx, my], n=len(rows), common=m, residual_rms_rad=rms, residual_max_rad=mxd, rows=rows)
        print('%s order (%d,%d): %d emitters, phase - k OPL: common %.4f rad, residual rms %.4f max %.4f rad'
              % (mode, mx, my, len(rows), m, rms, mxd), flush=True)
    elif mode == 'grid':
        fd, rd, outp = sys.argv[2:5]
        x = (np.arange(N) - N // 2) * DX
        F, R = {}, {}
        for e in ((4, 4), (5, 4)):
            for d, store in ((fd, F), (rd, R)):
                ex = np.load(os.path.join(d, 'exact_eikonal_ref_d_larch_em%d%d_m+0+0%s' % (e[0], e[1], SFX)), allow_pickle=True)
                store[e] = (ex, dft_on(np.asarray(ex['crop_wide'], complex), float(ex['dx']), ex['crop_centre_xy'], x, x))
        for e in ((4, 4), (5, 4)):
            a, b = np.asarray(F[e][0]['crop_design'], complex), np.asarray(R[e][0]['crop_design'], complex)
            out['e%d%d_crop_design_absolute_field_relL2' % e] = float(np.linalg.norm(a - b) / np.linalg.norm(a))
            A, B = F[e][1], R[e][1]
            out['e%d%d_frame_grid_absolute_field_relL2' % e] = float(np.linalg.norm(A - B) / np.linalg.norm(A))
        A, B = F[(4, 4)][1], F[(5, 4)][1]
        a, b = R[(4, 4)][1], R[(5, 4)][1]
        IA, IB = np.abs(A) ** 2, np.abs(B) ** 2
        both = (IA > 1e-6 * IA.max()) & (IB > 1e-6 * IB.max())
        r = np.angle((A * np.conj(B))[both] * np.conj((a * np.conj(b))[both]))
        w = np.minimum(IA[both] / IA.max(), IB[both] / IB.max())
        out.update(relphase_points=int(both.sum()), relphase_diff_wrms_rad=float(np.sqrt(np.sum(w * r ** 2) / w.sum())),
                   relphase_diff_wmean_rad=float(np.sum(w * r) / w.sum()), relphase_diff_max_rad=float(np.abs(r).max()))
        print(json.dumps(out, indent=1), flush=True)
    json.dump(out, open(outp, 'w'), indent=1)


if __name__ == '__main__':
    main()
