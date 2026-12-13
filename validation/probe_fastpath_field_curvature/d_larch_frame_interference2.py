"""Where the interference term of a summed frame comes from, and how well the haze PATTERN agrees.

(a) Centre frame (0,0) only: every emitter's fine-tile field over the haze region (outside the 64 discs of
    6 um radius) for the exact references (16 references + mirror symmetry), study83e and study83d (record
    treatment of mirror-made tiles).  G_ij = sum over the haze region of E_i conj(E_j); the haze power is
    sum_ij G_ij (coherent) and sum_i G_ii (incoherent); the interference term sum_{i != j} Re G_ij is
    grouped by the separation of the two emitters' sites (in units of the emitter-image pitch) and given
    as % points of haze (normalised by the incoherent tile power).
(b) Both frames: the coherent sums' INTENSITY over the haze region, each normalised to its own tile power,
    relative L2 against the reference sum -- whole haze region and binned by distance from the nearest site
    centre (6-10, 10-20, 20-40, > 40 um) -- with each bin's mean intensity in dB of the reference peak.

usage: python d_larch_frame_interference2.py <refs_dir_00> <refsum_p0_p0.npz> <refsum_m2_m4.npz> <SE37e> <SE37d> <out.json>
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import d_larch_score_production as SP  # noqa: E402
from d_larch_ref_frame_sum import SFX, dft_on  # noqa: E402

MAG = -23.947 / 35.0
OFFS = (np.arange(8) - 3.5) * 35e-6
N, DX = 1024, 2e-7
PITCH = 23.947e-6


def site_geometry():
    x = (np.arange(N) - N // 2) * DX
    X, Y = np.meshgrid(x, x)
    d = np.full((N, N), np.inf)
    for iy in range(8):
        for ix in range(8):
            d = np.minimum(d, np.hypot(X - MAG * OFFS[ix], Y - MAG * OFFS[iy]))
    return x, d


def chain_fields(se, mx, my):
    out = {}
    for iy in range(8):
        for ix in range(8):
            (jx, jy, kx, ky), fx, fy = SP.source_of(ix, iy, mx, my)
            f = np.asarray(np.load(os.path.join(se, 'tiles', 't_e%d%d_%s.npz' % (jx, jy, SP.tag(kx, ky))))['fine'],
                           complex)
            if fx or fy:
                f = SP.flip(f, fx, fy)
                f[0, :] = 0
                f[:, 0] = 0
            out[(ix, iy)] = f
    return out


def ref_fields(rdir, x):
    out = {}
    cache = {}
    for iy in range(8):
        for ix in range(8):
            sx = -1.0 if ix < 4 else 1.0
            sy = -1.0 if iy < 4 else 1.0
            jx, jy = (7 - ix if sx < 0 else ix), (7 - iy if sy < 0 else iy)
            if (jx, jy) not in cache:
                ex = np.load(os.path.join(rdir, 'exact_eikonal_ref_d_larch_em%d%d_m+0+0%s' % (jx, jy, SFX)), allow_pickle=True)
                cache[(jx, jy)] = (np.asarray(ex['crop_wide'], complex), float(ex['dx']), ex['crop_centre_xy'])
            W, dx, cc = cache[(jx, jy)]
            out[(ix, iy)] = dft_on(W, dx, cc, sx * x, sy * x)
    return out


def binned(Ic, Ir, d, pk):
    res = {}
    for lo, hi in ((6e-6, 10e-6), (10e-6, 20e-6), (20e-6, 40e-6), (40e-6, np.inf), (6e-6, np.inf)):
        m = (d >= lo) & (d < hi)
        m[0, :] = False
        m[:, 0] = False
        key = '%g-%s um' % (lo * 1e6, 'inf' if not np.isfinite(hi) else '%g' % (hi * 1e6))
        res[key] = dict(intensity_relL2=float(np.linalg.norm(Ic[m] - Ir[m]) / np.linalg.norm(Ir[m])),
                        mean_intensity_ref_dB_of_peak=float(10 * np.log10(Ir[m].mean() / pk)),
                        mean_intensity_chain_dB_of_peak=float(10 * np.log10(Ic[m].mean() / pk)),
                        pixels=int(m.sum()))
    return res


def main():
    rdir, rs00, rs24, se7e, se7d, outp = sys.argv[1:7]
    x, d = site_geometry()
    haze = d >= 6e-6
    out = {'a_separation': {}, 'b_pattern': {}}
    # ---- (b) both frames, coherent sums --------------------------------------------------------------
    for tag, (mx, my), rs in (('p0_p0', (0, 0), rs00), ('m2_m4', (-2, -4), rs24)):
        R = np.load(rs, allow_pickle=True)
        Ir = np.abs(np.asarray(R['fine_coh'])) ** 2
        Ir = Ir / Ir.sum()
        pk = Ir.max()
        out['b_pattern'][tag] = {}
        for nm, se in (('study83e', se7e), ('study83d', se7d)):
            F = chain_fields(se, mx, my)
            S = sum(F.values())
            Ic = np.abs(S) ** 2
            Ic = Ic / Ic.sum()
            out['b_pattern'][tag][nm] = binned(Ic, Ir, d, pk)
            print(tag, nm, json.dumps({k: {a: round(b, 4) for a, b in v.items() if a != 'pixels'}
                                       for k, v in out['b_pattern'][tag][nm].items()}), flush=True)
            if tag == 'p0_p0':
                out_fields = F if nm == 'study83e' else out_fields
                if nm == 'study83d':
                    F7d = F
    # ---- (a) centre frame: G matrix by separation -------------------------------------------------------
    runs = {'reference': ref_fields(rdir, x), 'study83e': out_fields, 'study83d': F7d}
    keys = [(ix, iy) for iy in range(8) for ix in range(8)]
    sep = np.array([[np.hypot(a[0] - b[0], a[1] - b[1]) for b in keys] for a in keys])
    hm = haze.copy()
    hm[0, :] = False
    hm[:, 0] = False
    for nm, F in runs.items():
        A = np.stack([F[k][hm] for k in keys]).astype(np.complex64)
        G = (A @ A.conj().T).astype(np.complex128)
        P_inc_tile = float(sum((np.abs(F[k]) ** 2).sum() for k in keys))
        S = sum(F[k] for k in keys)
        P_coh_tile = float((np.abs(S) ** 2).sum())
        inc = float(np.real(np.trace(G)))
        tot = float(np.real(G.sum()))
        rec = dict(haze_incoherent_pct=100 * inc / P_inc_tile, haze_coherent_pct=100 * tot / P_coh_tile,
                   interference_pct_points_of_inc_norm=100 * (tot - inc) / P_inc_tile, by_separation={})
        for s in sorted(set(np.round(sep[sep > 0], 6))):
            m = np.isclose(sep, s)
            rec['by_separation']['%.3f' % s] = dict(pairs=int(m.sum() // 2),
                                                    pct_points=100 * float(np.real(G[m].sum())) / P_inc_tile)
        cum = 0.0
        rec['cumulative_by_separation'] = {}
        for s, v in rec['by_separation'].items():
            cum += v['pct_points']
            rec['cumulative_by_separation'][s] = cum
        out['a_separation'][nm] = rec
        print(nm, 'haze inc %.4f coh %.4f interference %.4f %% points' % (
            rec['haze_incoherent_pct'], rec['haze_coherent_pct'], rec['interference_pct_points_of_inc_norm']), flush=True)
        print('   by separation (pitch units): ' + '  '.join(
            '%s:%+.4f' % (s, v['pct_points']) for s, v in list(rec['by_separation'].items())[:12]), flush=True)
    json.dump(out, open(outp, 'w'), indent=1)


if __name__ == '__main__':
    main()
