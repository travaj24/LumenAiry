"""Score design-larch single-emitter chain tiles against the (corrected) exact
reference and, where it exists, Zemax's Huygens PSF.

Per case:
  * field rel L2 (best complex scalar) and intensity rel L2 (both normalised
    to unit power) on the +-12.8 um window about the reference's chief
    landing, the reference evaluated on the tile grid by an exact DFT of its
    crop; best-fit linear phase (image-space tilt, rad/um) and centroid
    offset -- the acceptance quantities of accept_d_larch.py (thresholds:
    intensity rel L2 <= 0.03, |tilt| <= 0.005 rad/um);
  * power outside r = 3, 6, 8, 10, 20 um as % of the power inside 80 um
    (both on the tile's own 0.2 um grid: the reference by an exact DFT of its
    crop), and as %
    of the power inside 12.7 um for the comparison with Zemax's window;
  * FWHM (x and y cuts through the peak), power-normalised peak
    (I_max dx^2 / P(80 um)), and the peak-intensity plane (angular-spectrum
    refocus, dz in [-10, +10] um, step 0.25 um; the reference's central 64 x
    64 crop upsampled 4x, the tile on its own grid).

usage: python d_larch_score_corrected.py <out.json> <label>|<tile.npz>|<ref.npz>[|<zemax.npz>] ...
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import d_larch_ref_compare as RC  # noqa: E402

LAM = 1.31e-6
RAD = (3, 6, 8, 10, 20)


def asm(E, dz, dx):
    n = E.shape[0]
    f = np.fft.fftfreq(n, dx)
    F2 = f[None, :] ** 2 + f[:, None] ** 2
    H = np.where(F2 < 1 / LAM ** 2, np.exp(2j * np.pi * dz * np.sqrt(np.maximum(1 / LAM ** 2 - F2, 0))), 0)
    return np.fft.ifft2(np.fft.fft2(E) * H)


def fwhm(I, dx):
    j, i = np.unravel_index(np.argmax(I), I.shape)
    out = []
    for prof in (I[j, :], I[:, i]):
        p = prof / prof.max()
        k = int(np.argmax(p))
        lo = k
        while lo > 0 and p[lo] > 0.5:
            lo -= 1
        hi = k
        while hi < p.size - 1 and p[hi] > 0.5:
            hi += 1
        xl = lo + (0.5 - p[lo]) / (p[lo + 1] - p[lo])
        xh = hi - 1 + (p[hi - 1] - 0.5) / (p[hi - 1] - p[hi])
        out.append((xh - xl) * dx)
    return out


def peak_norm(I, dx):
    prof = RC.profile(I, dx)
    n = I.shape[0]
    c = np.arange(n) * dx
    j, i = np.unravel_index(np.argmax(I), I.shape)
    X, Y = np.meshgrid(c, c)
    P80 = I[np.hypot(X - c[i], Y - c[j]) < 80e-6].sum() * dx * dx
    return float(I.max() / P80 * 1e-12), prof            # per um^2


def best_plane_tile(T, dx):
    dzs = np.arange(-10e-6, 10e-6 + 1e-12, 0.25e-6)
    pk = [float(np.max(np.abs(asm(T, dz, dx)) ** 2)) for dz in dzs]
    return float(dzs[int(np.argmax(pk))])


def best_plane_ref(E, dx):
    dzs = np.arange(-10e-6, 10e-6 + 1e-12, 0.25e-6)
    n = E.shape[0]
    h = n // 2
    pk = []
    for dz in dzs:
        F = asm(E, dz, dx)
        pk.append(float(np.max(np.abs(RC.upsample(F[h - 32:h + 32, h - 32:h + 32], 4)) ** 2)))
    return float(dzs[int(np.argmax(pk))])


def field_numbers(T, xt, yt, ex):
    Ec = np.asarray(ex['crop_design'], complex)
    dxe = float(ex['dx'])
    cc = ex['crop_centre_xy']
    cl = ex['chief_landing_xy']
    ne = Ec.shape[0]
    Af = np.fft.fft2(Ec)
    f = np.fft.fftfreq(ne, dxe)
    si = np.nonzero(np.abs(xt - cl[0]) <= 12.8e-6)[0]
    sj = np.nonzero(np.abs(yt - cl[1]) <= 12.8e-6)[0]
    Tw = T[np.ix_(sj, si)]
    R = (np.exp(2j * np.pi * f[None, :] * (yt[sj][:, None] - (cc[1] - ne // 2 * dxe))) @ Af
         @ np.exp(2j * np.pi * f[:, None] * (xt[si][None, :] - (cc[0] - ne // 2 * dxe)))) / (ne * ne)
    a, b = Tw.ravel(), R.ravel()
    c = np.vdot(b, a) / np.vdot(b, b)
    rel = float(np.linalg.norm(a - c * b) / np.linalg.norm(a))
    It, Ir = np.abs(Tw) ** 2, np.abs(R) ** 2
    itl2 = float(np.linalg.norm(It / It.sum() - Ir / Ir.sum()) / np.linalg.norm(Ir / Ir.sum()))
    X, Y = np.meshgrid(xt[si] - cl[0], yt[sj] - cl[1])
    w = Ir
    q = Tw * np.conj(R)
    kx = ky = 0.0
    for _ in range(3):
        ph = np.angle(q * np.exp(-1j * (kx * X + ky * Y)))
        A = np.vstack([np.ones(w.size), X.ravel(), Y.ravel()]).T * np.sqrt(w.ravel())[:, None]
        sol, *_ = np.linalg.lstsq(A, ph.ravel() * np.sqrt(w.ravel()), rcond=None)
        kx += sol[1]
        ky += sol[2]
    ctx = float((It * X).sum() / It.sum() - (Ir * X).sum() / Ir.sum())
    cty = float((It * Y).sum() / It.sum() - (Ir * Y).sum() / Ir.sum())
    return dict(field_rel_l2=rel, intensity_rel_l2=itl2, tilt_rad_per_um=[kx * 1e-6, ky * 1e-6],
                centroid_offset_um=[ctx * 1e6, cty * 1e6])


def score(label, tf, ef, zf=None):
    d = np.load(tf)
    m = json.loads(str(d['meta']))
    T = np.asarray(d['fine'], complex)
    dxo = float(m.get('dxo', 2e-7))
    no = T.shape[0]
    xt = m['centre_fine'][0] + (np.arange(no) - no // 2) * dxo
    yt = m['centre_fine'][1] + (np.arange(no) - no // 2) * dxo
    ex = np.load(ef, allow_pickle=True)
    out = dict(label=label, tile=tf, reference=ef, zemax=zf, substrate=m.get('substrate', 'fold'),
               w0=m.get('w0'), t_chain_s=m.get('t_chain'), P_fine_over_P_doe=m['P_fine'] / m['P_doe'])
    out.update(field_numbers(T, xt, yt, ex))
    out['accept_pass'] = bool(out['intensity_rel_l2'] <= 0.03 and max(map(abs, out['tilt_rad_per_um'])) <= 0.005)
    It = np.abs(T) ** 2
    # the reference ON THE TILE'S OWN GRID (exact DFT of its crop), so both profiles share the pixels:
    # power-outside-r on different grids differs by the disc pixelisation (~1-3 % at 3 um)
    Ec = np.asarray(ex['crop_design'], complex)
    dxe = float(ex['dx'])
    cc = ex['crop_centre_xy']
    ne = Ec.shape[0]
    Af = np.fft.fft2(Ec)
    fr = np.fft.fftfreq(ne, dxe)
    Rt = (np.exp(2j * np.pi * np.outer(yt - (cc[1] - ne // 2 * dxe), fr)) @ Af
          @ np.exp(2j * np.pi * np.outer(xt - (cc[0] - ne // 2 * dxe), fr)).T) / (ne * ne)
    Ir, dr = np.abs(Rt) ** 2, dxo
    for name, I, dx in (('chain', It, dxo), ('reference', Ir, dr)):
        pk, prof = peak_norm(I, dx)
        out[name] = dict(peak_per_um2=pk, fwhm_um=[v * 1e6 for v in fwhm(I, dx)],
                         out80={str(r): prof['out_80'][r] for r in RAD} if 'out_80' in prof else None,
                         out12p7={str(r): prof['out_12.7'][r] for r in RAD if r < 12.7})
    out['chain']['best_peak_plane_um'] = best_plane_tile(T, dxo) * 1e6
    out['reference']['best_peak_plane_um'] = best_plane_ref(np.asarray(ex['crop_design'], complex), float(ex['dx'])) * 1e6
    if out['chain']['out80'] and out['reference']['out80']:
        out['wing_deficit_pct'] = {str(r): 100 * (out['chain']['out80'][str(r)] / out['reference']['out80'][str(r)] - 1)
                                   for r in RAD}
    if zf:
        Iz, dz_ = RC.load('zemax', zf)
        pz = RC.profile(Iz, dz_)
        out['zemax'] = dict(out12p7={str(r): pz['out_12.7'][r] for r in RAD if r < 12.7},
                            fwhm_um=[v * 1e6 for v in fwhm(Iz, dz_)], file=zf)
    return out


def main():
    res = [score(*a.split('|')) for a in sys.argv[2:]]
    json.dump(res, open(sys.argv[1], 'w'), indent=1, default=float)
    print('%-34s %8s %8s %8s %9s %s' % ('case', 'I relL2', 'E relL2', 'tilt', 'P/P_doe', 'accept'))
    for r in res:
        print('%-34s %8.4f %8.4f %8.5f %9.6f %s' % (r['label'], r['intensity_rel_l2'], r['field_rel_l2'],
              max(map(abs, r['tilt_rad_per_um'])), r['P_fine_over_P_doe'], 'PASS' if r['accept_pass'] else 'FAIL'))
    print('\npower outside r, % of power inside 80 um (chain / reference / deficit %)')
    for r in res:
        if r.get('wing_deficit_pct'):
            print('%-34s ' % r['label'] + '  '.join('r%-2d %.4f/%.4f/%+.1f' % (
                rr, r['chain']['out80'][str(rr)], r['reference']['out80'][str(rr)], r['wing_deficit_pct'][str(rr)])
                for rr in RAD))
    print('\nFWHM x/y um, peak per um^2, peak plane um (chain | reference)')
    for r in res:
        c, e = r['chain'], r['reference']
        print('%-34s %.3f/%.3f %.5f %+.2f | %.3f/%.3f %.5f %+.2f  peak ratio %.4f' % (
            r['label'], *c['fwhm_um'], c['peak_per_um2'], c['best_peak_plane_um'], *e['fwhm_um'],
            e['peak_per_um2'], e['best_peak_plane_um'], c['peak_per_um2'] / e['peak_per_um2']))
    zs = [r for r in res if r.get('zemax')]
    if zs:
        print('\npower outside r, % of power inside 12.7 um (chain / reference / Zemax)')
        for r in zs:
            print('%-34s ' % r['label'] + '  '.join('r%-2d %.4f/%.4f/%.4f' % (
                rr, r['chain']['out12p7'][str(rr)], r['reference']['out12p7'][str(rr)], r['zemax']['out12p7'][str(rr)])
                for rr in (3, 6, 8, 10)))


if __name__ == '__main__':
    main()
