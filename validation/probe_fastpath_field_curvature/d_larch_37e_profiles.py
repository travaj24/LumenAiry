"""study83e against study83d (and the reference) as PROFILES, one plot per figure.

For the centre frame (0,0) around emitter (3,3)'s spot and the corner frame
(-2,-4) around emitter (7,7)'s spot, from the summed frames (fine 1024 x 0.2 um):
  * x cut through the spot, linear (normalised to that run's spot peak);
  * the same cut in dB re peak;
  * enclosed energy against radius about the spot (normalised at 80 um where
    the frame tile allows, else at the largest radius that fits).
And for the single emitter (no neighbours): study83e's production tile, study83d's
tile and the corrected reference (W0 3.90) -- x cut in dB and enclosed energy.
Lines are lettered (A, B, C) in the legend and on the curves.

usage: python d_larch_37e_profiles.py <frames37e.npz> <frames37d.npz> <SE37e> <SE37d> <ref_e33.npz> <ref_e77m.npz> <outdir>
"""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import d_larch_score_production as SP  # noqa: E402

DX = 2e-7
MAG = -23.947 / 35.0
OFFS = (np.arange(8) - 3.5) * 35e-6


def spot_cut_ee(F, cx, cy, n=1024, rmax=80e-6):
    I = np.abs(F) ** 2
    x = (np.arange(n) - n // 2) * DX
    i0 = int(round(cx / DX)) + n // 2
    j0 = int(round(cy / DX)) + n // 2
    w = 40
    sub = I[j0 - w:j0 + w, i0 - w:i0 + w]
    jj, ii = np.unravel_index(np.argmax(sub), sub.shape)
    j0, i0 = j0 - w + jj, i0 - w + ii
    cut = I[j0, :] / I[j0, i0]
    cut = np.array(cut, float)
    cut[0] = np.nan      # index 0 = tile edge (zeroed in mirror-made tiles of the record sum)
    X, Y = np.meshgrid(x, x)
    R = np.hypot(X - x[i0], Y - x[j0])
    room = min(x[i0] - x[1], x[-1] - x[i0], x[j0] - x[1], x[-1] - x[j0])
    rr = np.linspace(0.2e-6, min(rmax, room), 400)
    Rs = np.sort(R.ravel())
    Is = I.ravel()[np.argsort(R.ravel())]
    cum = np.cumsum(Is)
    ee = np.interp(rr, Rs, cum) / np.interp(rr[-1], Rs, cum)
    return (x - x[i0]) * 1e6, cut, rr * 1e6, ee


def lettered(ax, curves, xlabel, ylabel, title, out, dB=False, xlim=None, ylim=None):
    letters = 'ABCD'
    for k, (xs, ys, lab) in enumerate(curves):
        yy = 10 * np.log10(np.maximum(ys, 1e-12)) if dB else ys
        ax.plot(xs, yy, lw=1.4, label=f'{letters[k]}  {lab}')
        if xlim:
            sel = (xs > xlim[0]) & (xs < xlim[1])
            kk = np.nonzero(sel)[0]
            if kk.size:
                pos = kk[int(len(kk) * (0.15 + 0.2 * k)) % len(kk)]
                ax.annotate(letters[k], (xs[pos], yy[pos]), fontsize=11, fontweight='bold')
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)
    if ylim:
        ax.set_ylim(*ylim)
    elif dB:
        ax.set_ylim(-80, 3)
    if xlim:
        ax.set_xlim(*xlim)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.figure.tight_layout()
    ax.figure.savefig(out, dpi=130)
    plt.close(ax.figure)


def main():
    f37e, f37d, se37e, se37d, ref33, ref77m, out = sys.argv[1:8]
    os.makedirs(out, exist_ok=True)
    Ze, Zd = np.load(f37e), np.load(f37d)
    for tag, (ix, iy), name in (('p0_p0', (3, 3), 'centre frame (0,0), emitter (3,3)'),
                                ('m2_m4', (7, 7), 'corner frame (-2,-4), emitter (7,7)')):
        cx, cy = MAG * OFFS[ix], MAG * OFFS[iy]
        # enclosed energy only to half the emitter-image pitch (11.9 um): further out the disc takes in
        # the neighbouring emitters' spots
        xe, ce, re_, ee_e = spot_cut_ee(np.asarray(Ze['f_' + tag]), cx, cy, rmax=11.9e-6)
        xd, cd, rd, ee_d = spot_cut_ee(np.asarray(Zd['f_' + tag]), cx, cy, rmax=11.9e-6)
        cur = [(xe, ce, 'study83e (substrate as glass, W0 3.90 um, exit-pupil stop)'),
               (xd, cd, 'study83d (substrate folded, W0 4.00 um, stop at the DOE plane)')]
        base = f'{out}/study83e_vs_study83d_{tag}_e{ix}{iy}'
        lettered(plt.subplots(figsize=(8, 5))[1], cur, 'x about the spot (um)', 'intensity / spot peak',
                 f'Design larch summed frame, {name}: x cut, linear', base + '_cut_linear.png', xlim=(-12, 12))
        lettered(plt.subplots(figsize=(8, 5))[1], cur, 'x about the spot (um)', 'intensity re spot peak (dB)',
                 f'Design larch summed frame, {name}: x cut, dB', base + '_cut_dB.png', dB=True, xlim=(-20, 20))
        lettered(plt.subplots(figsize=(8, 5))[1], [(re_, 1 - ee_e, cur[0][2]), (rd, 1 - ee_d, cur[1][2])],
                 'radius about the spot (um)', 'power outside r re power within 11.9 um (dB)',
                 f'Design larch summed frame, {name}: enclosed energy as power outside r', base + '_ee.png',
                 dB=True, xlim=(0, re_[-1]), ylim=(-40, 1))
    # single emitters: production tile (mirror-aware), study83d tile, reference
    for (ix, iy, mx, my), ref, name in (((3, 3, 0, 0), ref33, 'emitter (3,3), order (0,0)'),
                                        ((7, 7, -2, -4), ref77m, 'emitter (7,7), order (-2,-4)')):
        (jx, jy, kx, ky), fx, fy = SP.source_of(ix, iy, mx, my)
        d = np.load(os.path.join(se37e, 'tiles', 't_e%d%d_%s.npz' % (jx, jy, SP.tag(kx, ky))))
        m = json.loads(str(d['meta']))
        F = SP.flip(np.asarray(d['fine'], complex), fx, fy)
        cf = SP.mirror_centre(m['centre_fine'], fx, fy)
        d7 = np.load(os.path.join(se37d, 'tiles_accept', 't_e%d%d_%s.npz' % (ix, iy, SP.tag(mx, my))))
        m7 = json.loads(str(d7['meta']))
        F7 = np.asarray(d7['fine'], complex)
        ex = np.load(ref, allow_pickle=True)
        n = F.shape[0]
        xf = cf[0] + (np.arange(n) - n // 2) * DX
        Rf = SP.dft_on(np.asarray(ex['crop_design'], complex), float(ex['dx']), ex['crop_centre_xy'], xf,
                       cf[1] + (np.arange(n) - n // 2) * DX)
        land = ex['chief_landing_xy']
        c37e = (land[0] - cf[0], land[1] - cf[1])
        c37d = (land[0] - m7['centre_fine'][0], land[1] - m7['centre_fine'][1])
        a = spot_cut_ee(F, *c37e)
        b = spot_cut_ee(F7, *c37d)
        c = spot_cut_ee(Rf, *c37e)
        cur = [(a[0], a[1], 'study83e chain'), (b[0], b[1], 'study83d chain'), (c[0], c[1], 'reference (W0 3.90 um, glass substrate, exit-pupil stop)')]
        base = f'{out}/single_{ix}{iy}_{SP.tag(mx, my)}'
        lettered(plt.subplots(figsize=(8, 5))[1], cur, 'x about the spot (um)', 'intensity re spot peak (dB)',
                 f'Design larch single emitter, {name}: x cut, dB', base + '_cut_dB.png', dB=True, xlim=(-20, 20))
        rn = min(a[2][-1], b[2][-1], c[2][-1])
        # same normalisation radius for all three curves
        a = spot_cut_ee(F, *c37e, rmax=rn * 1e-6)
        b = spot_cut_ee(F7, *c37d, rmax=rn * 1e-6)
        c = spot_cut_ee(Rf, *c37e, rmax=rn * 1e-6)
        lettered(plt.subplots(figsize=(8, 5))[1],
                 [(a[2], 1 - a[3], cur[0][2]), (b[2], 1 - b[3], cur[1][2]), (c[2], 1 - c[3], cur[2][2])],
                 'radius about the spot (um)', 'power outside r re power within %.1f um (dB)' % rn,
                 f'Design larch single emitter, {name}: enclosed energy as power outside r', base + '_ee.png',
                 dB=True, xlim=(0, rn), ylim=(-40, 1))
        print(name, 'power outside 3 / 6 / 12 um (%% of power within %.1f um): ' % rn
              + '; '.join('%s %s' % (lab, ' / '.join('%.3f' % (100 * float(np.interp(r, q[2], 1 - q[3])))
                                                       for r in (3, 6, 12)))
                          for lab, q in (('37e', a), ('37d', b), ('ref', c))), flush=True)
    print('wrote', out)


if __name__ == '__main__':
    main()
