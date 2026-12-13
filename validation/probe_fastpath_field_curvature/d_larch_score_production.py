"""Score PRODUCTION tiles of study83e (frame-centred; mirror-made ones flipped
exactly as the sum does) against corrected references.

* Acceptance quantities on the fine tile (d_larch_score_corrected.field_numbers:
  intensity / field rel L2, tilt, centroid; +-12.8 um about the chief landing).
* Power outside r = 3 / 6 / 8 / 10 / 20 um as % of the power inside 80 um:
      outside(r) = P80(coarse tile, 2 um) - P_in(r)(fine tile, 0.2 um),
  both discs about the SAME absolute spot centre (intensity centroid within
  5 um of the fine-tile peak); the reference evaluated the same way on the same
  two grids (exact DFTs of its crops).  A radius whose disc does not fit in the
  fine tile is reported as None (and named).

usage: python d_larch_score_production.py <SE_dir> <out.json> <ix,iy,mx,my|ref.npz> ...
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import d_larch_score_corrected as SC  # noqa: E402

RAD = (3, 6, 8, 10, 20)


def tag(mx, my):
    return '%s%d_%s%d' % ('p' if mx >= 0 else 'm', abs(mx), 'p' if my >= 0 else 'm', abs(my))


def source_of(ix, iy, mx, my):
    fx = mx < 0 or (mx == 0 and ix < 4)
    fy = my < 0 or (my == 0 and iy < 4)
    jx, kx = (7 - ix, -mx) if fx else (ix, mx)
    jy, ky = (7 - iy, -my) if fy else (iy, my)
    return (jx, jy, kx, ky), fx, fy


def flip(a, fx, fy):
    if fx:
        a = np.roll(a[:, ::-1], 1, axis=1)
    if fy:
        a = np.roll(a[::-1, :], 1, axis=0)
    return a


def mirror_centre(c, fx, fy):
    return [-c[0] if fx else c[0], -c[1] if fy else c[1]]


def dft_on(Ec, dxe, cc, xs, ys):
    ne = Ec.shape[0]
    Af = np.fft.fft2(Ec)
    f = np.fft.fftfreq(ne, dxe)
    return (np.exp(2j * np.pi * np.outer(ys - (cc[1] - ne // 2 * dxe), f)) @ Af
            @ np.exp(2j * np.pi * np.outer(xs - (cc[0] - ne // 2 * dxe), f)).T) / (ne * ne)


def spot_centre(I, xs, ys):
    j, i = np.unravel_index(np.argmax(I), I.shape)
    X, Y = np.meshgrid(xs, ys)
    m = (X - xs[i]) ** 2 + (Y - ys[j]) ** 2 < (5e-6) ** 2
    return float((I[m] * X[m]).sum() / I[m].sum()), float((I[m] * Y[m]).sum() / I[m].sum())


def outside(If, xf, yf, Ic, xc, yc, c0, dxf, dxc):
    Xc, Yc = np.meshgrid(xc, yc)
    P80 = float(If.dtype.type(0) + Ic[np.hypot(Xc - c0[0], Yc - c0[1]) < 80e-6].sum()) * dxc * dxc
    Xf, Yf = np.meshgrid(xf, yf)
    R = np.hypot(Xf - c0[0], Yf - c0[1])
    room = min(c0[0] - xf[0], xf[-1] - c0[0], c0[1] - yf[0], yf[-1] - c0[1])
    out = {}
    for r in RAD:
        out[str(r)] = (100.0 * (P80 - float(If[R < r * 1e-6].sum()) * dxf * dxf) / P80) if r * 1e-6 <= room else None
    return out, room


def main():
    se, outp = sys.argv[1], sys.argv[2]
    rows = []
    for arg in sys.argv[3:]:
        case, ef = arg.split('|')
        if case.startswith('file='):           # any tile, taken as computed (no flip)
            p = case[5:]
            ix = iy = mx = my = 0
            fx = fy = False
        else:
            ix, iy, mx, my = (int(v) for v in case.split(','))
        if case.startswith('file='):
            pass
        elif ix < 0:
            p = os.path.join(se, 'tiles_onaxis', 't_e%d%d_%s.npz' % (ix, iy, tag(mx, my)))
            fx = fy = False
        else:
            (jx, jy, kx, ky), fx, fy = source_of(ix, iy, mx, my)
            p = os.path.join(se, 'tiles', 't_e%d%d_%s.npz' % (jx, jy, tag(kx, ky)))
        d = np.load(p)
        m = json.loads(str(d['meta']))
        F = flip(np.asarray(d['fine'], complex), fx, fy)
        Cc = flip(np.asarray(d['coarse'], complex), fx, fy)
        cf = mirror_centre(m['centre_fine'], fx, fy)
        cc = mirror_centre(m['centre_coarse'], fx, fy)
        ex = np.load(ef, allow_pickle=True)
        nf, ncc = F.shape[0], Cc.shape[0]
        dxf, dxc = 2e-7, 2e-6
        xf = cf[0] + (np.arange(nf) - nf // 2) * dxf
        yf = cf[1] + (np.arange(nf) - nf // 2) * dxf
        xc = cc[0] + (np.arange(ncc) - ncc // 2) * dxc
        yc = cc[1] + (np.arange(ncc) - ncc // 2) * dxc
        r = dict(case=[ix, iy, mx, my], tile=p, flipped=[bool(fx), bool(fy)], reference=ef)
        r.update(SC.field_numbers(F, xf, yf, ex))
        r['accept_pass'] = bool(r['intensity_rel_l2'] <= 0.03 and max(map(abs, r['tilt_rad_per_um'])) <= 0.005)
        Rf = dft_on(np.asarray(ex['crop_design'], complex), float(ex['dx']), ex['crop_centre_xy'], xf, yf)
        Rc = dft_on(np.asarray(ex['crop_wide'], complex), float(ex['dx']), ex['crop_centre_xy'], xc, yc)
        If, Ic = np.abs(F) ** 2, np.abs(Cc) ** 2
        Irf, Irc = np.abs(Rf) ** 2, np.abs(Rc) ** 2
        c_ch = spot_centre(If, xf, yf)
        c_rf = spot_centre(Irf, xf, yf)
        r['out80_chain'], room = outside(If, xf, yf, Ic, xc, yc, c_ch, dxf, dxc)
        r['out80_reference'], _ = outside(Irf, xf, yf, Irc, xc, yc, c_rf, dxf, dxc)
        r['room_um'] = room * 1e6
        r['chain_minus_reference_pct'] = {k: (100 * (r['out80_chain'][k] / r['out80_reference'][k] - 1)
                                              if r['out80_chain'][k] is not None and r['out80_reference'][k] is not None else None)
                                          for k in r['out80_chain']}
        rows.append(r)
        print('e%d%d (%+d,%+d)%s room %.1f um: I relL2 %.4f E relL2 %.4f tilt %.5f %s | out80 chain/ref/diff ' % (
            ix, iy, mx, my, ' [mirror-made]' if (fx or fy) else '', room * 1e6, r['intensity_rel_l2'], r['field_rel_l2'],
            max(map(abs, r['tilt_rad_per_um'])), 'PASS' if r['accept_pass'] else 'FAIL')
            + '  '.join(('r%d %.4f/%.4f/%+.2f%%' % (k, r['out80_chain'][str(k)], r['out80_reference'][str(k)],
                                                    r['chain_minus_reference_pct'][str(k)]))
                        if r['chain_minus_reference_pct'][str(k)] is not None else 'r%d n/a' % k for k in RAD), flush=True)
    json.dump(rows, open(outp, 'w'), indent=1, default=float)
    allv = [v for r in rows for k, v in r['chain_minus_reference_pct'].items() if k in ('6', '8', '10', '20') and v is not None]
    print('range of chain - reference, 6-20 um, over %d cases: %+.2f .. %+.2f %%' % (len(rows), min(allv), max(allv)))


if __name__ == '__main__':
    main()
