"""Plots for STUDY83 section 11.19 (one plot per figure): power outside r and the
azimuthal-mean dB cut, 3-40 um, chain / point-source reference / collimated
reference (/ Zemax inside its +-12.8 um window), for e33 (0,0) and
e77 (-2,-4).  Writes PNGs and a JSON of the plotted curves to <out_dir>.

usage: python d_larch_ref_plots.py <out_dir> <scratch_dir> <validation_out_dir>
"""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import d_larch_ref_compare as RC  # noqa: E402

OUT, SCR, VO = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
EX = os.path.join(VO, 'exact_eikonal_ref_debug')
CASES = {
    'e33_p0p0': dict(title='emitter (3,3), order (0,0)',
                     src=[('A', 'chain', 'tile', f'{SCR}/ww/se/tiles_spot/t_e33_p0_p0.npz'),
                          ('B', 'point-source reference (2401 rays)', 'exact',
                           f'{SCR}/refconv/refpoint2401_exact_eikonal_ref_d_larch_em33_m+0+0_stop19p444mm_pointsrc.npz'),
                          ('C', 'collimated reference', 'exact',
                           f'{EX}/exact_eikonal_ref_d_larch_em33_m+0+0_stop19p444mm.npz')]),
    'e77_m2m4': dict(title='emitter (7,7), order (-2,-4)',
                     src=[('A', 'chain', 'tile', f'{SCR}/ww/se/tiles_spot/t_e77_m2_m4.npz'),
                          ('B', 'point-source reference (2401 rays)', 'exact',
                           f'{SCR}/refconv/refpoint2401_em77_m-2-4.npz'),
                          ('C', 'collimated reference', 'exact',
                           f'{EX}/exact_eikonal_ref_d_larch_em77_m-2-4_stop19p444mm.npz'),
                          ('D', 'Zemax Huygens PSF (+-12.8 um window)', 'zemax',
                           f'{VO}/zos_psf/zos_huygens_cfg2_f4.npz')]),
}
RAD = np.linspace(3, 40, 75)


def curves(I, dx):
    n = I.shape[0]
    iy, ix = np.unravel_index(np.argmax(I), I.shape)
    c = np.arange(n) * dx
    X, Y = np.meshgrid(c, c)
    m0 = (X - c[ix]) ** 2 + (Y - c[iy]) ** 2 < (5e-6) ** 2
    x0 = (I[m0] * X[m0]).sum() / I[m0].sum()
    y0 = (I[m0] * Y[m0]).sum() / I[m0].sum()
    R = np.hypot(X - x0, Y - y0) * 1e6
    room = min(x0, y0, c[-1] - x0, c[-1] - y0) * 1e6
    rref = 80.0 if room >= 80.0 else 12.7
    P = I[R < rref].sum()
    rr = RAD[RAD < min(room, rref)]
    out_r = [100.0 * (1 - I[R < r].sum() / P) for r in rr]
    pk = I.max()
    db = [10 * np.log10(max(I[np.abs(R - r) <= 0.25].mean() / pk, 1e-30)) for r in rr]
    return rref, rr.tolist(), out_r, db


def main():
    store = {}
    for key, case in CASES.items():
        data = []
        for letter, label, kind, path in case['src']:
            rref, rr, out_r, db = curves(*RC.load(kind, path))
            data.append((letter, label, rref, rr, out_r, db))
        store[key] = [dict(letter=d[0], label=d[1], r_ref_um=d[2], r_um=d[3], outside_pct=d[4], dB=d[5])
                      for d in data]
        fig, ax = plt.subplots(figsize=(8, 5))
        for letter, label, rref, rr, out_r, _db in data:
            if rref < 80.0:
                continue
            ax.semilogy(rr, out_r, label=f'{letter}  {label}')
            ax.annotate(letter, (rr[len(rr) // 3], out_r[len(rr) // 3]))
        ax.set_xlabel('radius r about the spot (um)')
        ax.set_ylabel('power outside r (% of power inside 80 um)')
        ax.set_title(f'Design larch, {case["title"]}: power outside r')
        ax.grid(alpha=0.3, which='both')
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, f'outside_r_{key}.png'), dpi=130)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(8, 5))
        for letter, label, _rref, rr, _o, db in data:
            ax.plot(rr, db, label=f'{letter}  {label}')
            ax.annotate(letter, (rr[len(rr) // 4], db[len(rr) // 4]))
        ax.set_xlabel('radius r about the spot (um)')
        ax.set_ylabel('azimuthal-mean intensity (dB re peak)')
        ax.set_title(f'Design larch, {case["title"]}: radial cut')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, f'radial_dB_{key}.png'), dpi=130)
        plt.close(fig)
    json.dump(store, open(os.path.join(OUT, 'ref_compare_curves.json'), 'w'), indent=1)
    print('wrote', OUT)


if __name__ == '__main__':
    main()
