"""Interference term of a summed frame: exact references against study83e and study83d.

For one frame (order mx, my): the 64 emitters' fine-tile fields are summed COHERENTLY (in phase, as the
production sum does) and INCOHERENTLY, for
  * the exact references (d_larch_ref_frame_sum.py output),
  * study83e (production tiles, mirror-made tiles flipped, row/column 0 zeroed = the record's treatment),
  * study83d (its tiles, the same treatment),
and the haze (power outside the 64 discs of 6 um radius about the ideal sites, fraction of the tile power)
is given both ways; the interference term is coherent - incoherent.  The pair (3,3)/(4,3) (neighbours in
one row) is treated alone too: its interference power outside the discs, 2 Re sum(E_a conj E_b), over the
pair's power.  Figures (one plot each): x cut through the row of sites iy = 3 (linear and dB), the
difference map |I_chain - I_ref| / I_ref,peak in dB (tile powers normalised), and the pair's 2 Re(E_a
conj E_b) along the same row.

usage: python d_larch_frame_interference.py <ref_sum.npz> <SE37e> <SE37d> <mx> <my> <outdir>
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

MAG = -23.947 / 35.0
OFFS = (np.arange(8) - 3.5) * 35e-6
N, DX = 1024, 2e-7


def chain_frame(se, mx, my):
    Fc = np.zeros((N, N), complex)
    Fi = np.zeros((N, N))
    pair = {}
    for iy in range(8):
        for ix in range(8):
            (jx, jy, kx, ky), fx, fy = SP.source_of(ix, iy, mx, my)
            d = np.load(os.path.join(se, 'tiles', 't_e%d%d_%s.npz' % (jx, jy, SP.tag(kx, ky))))
            f = np.asarray(d['fine'], complex)
            if fx or fy:
                f = SP.flip(f, fx, fy)
                f[0, :] = 0
                f[:, 0] = 0
            Fc += f
            Fi += np.abs(f) ** 2
            if (ix, iy) in ((3, 3), (4, 3)):
                pair['pair_e%d%d' % (ix, iy)] = f
            if (ix, iy) == (0, 0):
                cf = SP.mirror_centre(json.loads(str(d['meta']))['centre_fine'], fx, fy)
    return Fc, Fi, pair, cf


def masks(cf):
    x = (np.arange(N) - N // 2) * DX
    X, Y = np.meshgrid(x, x)
    allm = np.zeros((N, N), bool)
    for iy in range(8):
        for ix in range(8):
            allm |= (X - MAG * OFFS[ix]) ** 2 + (Y - MAG * OFFS[iy]) ** 2 < (6e-6) ** 2
    return allm, x


def haze(I, allm):
    return 100.0 * float(I[~allm].sum() / I.sum())


def main():
    refp, se7e, se7d, mx, my, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
    os.makedirs(out, exist_ok=True)
    tag = SP.tag(mx, my)
    R = np.load(refp, allow_pickle=True)
    runs = {'reference': (np.asarray(R['fine_coh']), np.asarray(R['fine_inc']),
                          {k: np.asarray(R[k]) for k in ('pair_e33', 'pair_e43')})}
    for nm, se in (('study83e', se7e), ('study83d', se7d)):
        Fc, Fi, pair, cf = chain_frame(se, mx, my)
        assert np.allclose(cf, R['centre_fine'], atol=1e-9), (cf, R['centre_fine'])
        runs[nm] = (Fc, Fi, pair)
    allm, x = masks(R['centre_fine'])
    res = {}
    for nm, (Fc, Fi, pair) in runs.items():
        Ic = np.abs(Fc) ** 2
        hc, hi = haze(Ic, allm), haze(Fi, allm)
        Ea, Eb = pair['pair_e33'], pair['pair_e43']
        cross = 2 * np.real(Ea * np.conj(Eb))
        Pp = float((np.abs(Ea) ** 2 + np.abs(Eb) ** 2).sum())
        res[nm] = dict(haze_coherent_pct=hc, haze_incoherent_pct=hi, interference_pct_points=hc - hi,
                       interference_relative=(hc - hi) / hi,
                       pair_interference_outside_discs_over_pair_power=float(cross[~allm].sum()) / Pp,
                       pair_power_outside_discs_over_pair_power=float(
                           (np.abs(Ea) ** 2 + np.abs(Eb) ** 2)[~allm].sum()) / Pp)
        print(nm, json.dumps({k: round(v, 6) for k, v in res[nm].items()}), flush=True)
    # profiles: row of sites iy = 3, linear and dB, normalised to each frame's tile power and the ref peak
    yrow = MAG * OFFS[3]
    j = int(round(yrow / DX)) + N // 2
    Iref = np.abs(runs['reference'][0]) ** 2
    Pref = Iref.sum()
    pk = Iref.max() / Pref
    lab = {'reference': 'C  exact references, summed', 'study83e': 'A  study83e', 'study83d': 'B  study83d'}
    for kind in ('linear', 'dB'):
        fig, ax = plt.subplots(figsize=(9, 5))
        for nm in ('study83e', 'study83d', 'reference'):
            I = np.abs(runs[nm][0]) ** 2
            cut = I[j, 1:] / I.sum() / pk
            ax.plot(x[1:] * 1e6, cut if kind == 'linear' else 10 * np.log10(np.maximum(cut, 1e-12)), lw=1.1,
                    label=lab[nm])
        ax.set_xlabel('x (um, frame tile)')
        ax.set_ylabel('intensity / reference peak' + (' (dB)' if kind == 'dB' else ''))
        if kind == 'dB':
            ax.set_ylim(-70, 3)
        ax.set_title('Design larch frame %s, coherent sum: cut through the row of sites iy = 3, %s' % (tag, kind),
                     fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out, 'frame_%s_rowcut_%s.png' % (tag, kind)), dpi=130)
        plt.close(fig)
    for nm in ('study83e', 'study83d'):
        I = np.abs(runs[nm][0]) ** 2
        D = np.abs(I / I.sum() - Iref / Pref) / pk
        D[0, :] = np.nan
        D[:, 0] = np.nan
        res[nm]['diffmap_max_dB'] = float(10 * np.log10(np.nanmax(D)))
        res[nm]['diffmap_rms_over_haze_region_dB'] = float(10 * np.log10(np.sqrt(np.nanmean(D[~allm] ** 2))))
        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(10 * np.log10(np.maximum(D, 1e-9)), origin='lower', cmap='magma', vmin=-70, vmax=-10,
                       extent=[x[0] * 1e6, x[-1] * 1e6, x[0] * 1e6, x[-1] * 1e6])
        fig.colorbar(im, ax=ax, label='|I - I_ref| / I_ref,peak (dB)')
        ax.set_xlabel('x (um)')
        ax.set_ylabel('y (um)')
        ax.set_title('Frame %s: %s minus the exact-reference sum (tile powers normalised)' % (tag, nm), fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(out, 'frame_%s_diffmap_%s.png' % (tag, nm)), dpi=130)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 5))
    for nm in ('study83e', 'study83d', 'reference'):
        Ea, Eb = runs[nm][2]['pair_e33'], runs[nm][2]['pair_e43']
        Pp = float((np.abs(Ea) ** 2 + np.abs(Eb) ** 2).sum())
        cr = 2 * np.real(Ea * np.conj(Eb))[j, 1:] / Pp
        ax.plot(x[1:] * 1e6, cr / (np.abs(Ea[j]) ** 2).max() * Pp, lw=1.1, label=lab[nm])
    ax.set_xlabel('x (um, frame tile)')
    ax.set_ylabel('2 Re(E_33 conj E_43) / peak of |E_33|^2')
    ax.set_title('Frame %s: interference of the neighbours (3,3) and (4,3) along their row' % tag, fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'frame_%s_pair_interference.png' % tag), dpi=130)
    plt.close(fig)
    json.dump(res, open(os.path.join(out, 'frame_%s_interference.json' % tag), 'w'), indent=1)


if __name__ == '__main__':
    main()
