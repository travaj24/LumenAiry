"""Cross-emitter absolute-phase checks for the summed-frame references (coordinator 12-07).

mode 'chain' (box B): for the 16 directly computed emitters of the centre frame (ix, iy >= 4, order (0,0)),
  the phase of the production tile and of the reduced-grid reference at the tile's spot peak; their difference
  per emitter (a common value = consistent absolute phases; its spread = the inter-emitter phase discrepancy);
  and each emitter's wing-phase agreement over the haze region (rms of arg(E_chain conj E_ref) after the
  emitter's own piston, weighted by min(I_chain, I_ref), where both are above thr of their own peaks).
    python d_larch_ref_phase_checks.py chain <SE37e> <refs_dir_00> <out.json> [thr]
mode 'grid' (box-e): reference pair (4,4)/(5,4) on the full grid (N 8192, 2401^2) against the reduced grid
  (N 4096, 1201^2): the relative phase arg(E_44 conj E_54) at common points (both above thr of their peaks)
  compared between the two grids; and the pair's interference over the haze region for both; plus the
  reduced references' spot-peak phase differences for (6,6)/(7,7) and (7,4)/(6,4) (the production
  phase_check pairs; ray k dOPL +0.0006 and -0.0003 rad).
    python d_larch_ref_phase_checks.py grid <refs_full_dir> <refs_reduced_dir> <out.json> [thr]
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from d_larch_ref_frame_sum import SFX, dft_on  # noqa: E402

MAG = -23.947 / 35.0
OFFS = (np.arange(8) - 3.5) * 35e-6
N, DX = 1024, 2e-7
X1 = (np.arange(N) - N // 2) * DX


def ref_field(rdir, ix, iy):
    ex = np.load(os.path.join(rdir, 'exact_eikonal_ref_d_larch_em%d%d_m+0+0%s' % (ix, iy, SFX)), allow_pickle=True)
    W = np.asarray(ex['crop_wide'], complex)
    return dft_on(W, float(ex['dx']), ex['crop_centre_xy'], X1, X1)


def haze_mask():
    X, Y = np.meshgrid(X1, X1)
    m = np.zeros((N, N), bool)
    for iy in range(8):
        for ix in range(8):
            m |= np.hypot(X - MAG * OFFS[ix], Y - MAG * OFFS[iy]) < 6e-6
    m = ~m
    m[0, :] = False
    m[:, 0] = False
    return m


def main():
    mode = sys.argv[1]
    thr = float(sys.argv[5]) if len(sys.argv) > 5 else 1e-4
    hm = haze_mask()
    out = {'thr': thr}
    if mode == 'chain':
        se, rdir, outp = sys.argv[2:5]
        rows = {}
        for iy in range(4, 8):
            for ix in range(4, 8):
                C = np.asarray(np.load(os.path.join(se, 'tiles', 't_e%d%d_p0_p0.npz' % (ix, iy)))['fine'], complex)
                R = ref_field(rdir, ix, iy)
                Ic, Ir = np.abs(C) ** 2, np.abs(R) ** 2
                j, i = np.unravel_index(np.argmax(Ic), Ic.shape)
                dphi = float(np.angle(C[j, i] * np.conj(R[j, i])))
                both = hm & (Ic > thr * Ic.max()) & (Ir > thr * Ir.max())
                q = C[both] * np.conj(R[both])
                w = np.minimum(Ic[both] / Ic.max(), Ir[both] / Ir.max())
                pist = np.angle(np.sum(q * w))
                res = np.angle(q * np.exp(-1j * pist))
                rows['e%d%d' % (ix, iy)] = dict(spot_phase_chain_minus_ref=dphi,
                                                wing_phase_rms_rad=float(np.sqrt(np.sum(w * res ** 2) / np.sum(w))),
                                                wing_piston_minus_spot=float(np.angle(np.exp(1j * (pist - dphi)))),
                                                wing_pixels=int(both.sum()))
        d = np.array([v['spot_phase_chain_minus_ref'] for v in rows.values()])
        d0 = np.angle(np.mean(np.exp(1j * d)))
        dd = np.angle(np.exp(1j * (d - d0)))
        out.update(rows=rows, common_phase=float(d0), spread_rms_rad=float(np.sqrt(np.mean(dd ** 2))),
                   spread_max_abs_rad=float(np.abs(dd).max()),
                   wing_phase_rms_range=[min(v['wing_phase_rms_rad'] for v in rows.values()),
                                         max(v['wing_phase_rms_rad'] for v in rows.values())])
        print(json.dumps({k: v for k, v in out.items() if k != 'rows'}), flush=True)
        for k, v in rows.items():
            print(k, json.dumps({a: round(b, 4) if isinstance(b, float) else b for a, b in v.items()}), flush=True)
    else:
        fdir, rdir, outp = sys.argv[2:5]
        Ff = {k: ref_field(fdir, *k) for k in ((4, 4), (5, 4))}
        Fr = {k: ref_field(rdir, *k) for k in ((4, 4), (5, 4), (6, 6), (7, 7), (7, 4), (6, 4))}
        A, B = Ff[(4, 4)], Ff[(5, 4)]
        a, b = Fr[(4, 4)], Fr[(5, 4)]
        IA, IB = np.abs(A) ** 2, np.abs(B) ** 2
        both = (IA > thr * IA.max()) & (IB > thr * IB.max())
        rel_full = A[both] * np.conj(B[both])
        rel_red = a[both] * np.conj(b[both])
        r = np.angle(rel_full * np.conj(rel_red))
        w = np.minimum(IA[both] / IA.max(), IB[both] / IB.max())
        out['pair_44_54_full_vs_reduced'] = dict(
            common_points=int(both.sum()), relphase_diff_weighted_rms_rad=float(np.sqrt(np.sum(w * r ** 2) / np.sum(w))),
            relphase_diff_max_abs_rad=float(np.abs(r).max()), relphase_diff_weighted_mean_rad=float(np.sum(w * r) / np.sum(w)),
            field_relL2_44=float(np.linalg.norm(A - a) / np.linalg.norm(A)),
            field_relL2_54=float(np.linalg.norm(B - b) / np.linalg.norm(B)),
            pair_interference_haze_full=float(2 * np.real(np.sum((A * np.conj(B))[hm]))) / float(np.sum(IA + IB)),
            pair_interference_haze_reduced=float(2 * np.real(np.sum((a * np.conj(b))[hm]))) / float(np.sum(np.abs(a) ** 2 + np.abs(b) ** 2)))

        def peak_phase(E):
            I = np.abs(E) ** 2
            j, i = np.unravel_index(np.argmax(I), I.shape)
            return float(np.angle(E[j, i]))
        out['spot_peak_phase_differences_reduced'] = {
            '(6,6)-(7,7)': dict(reference=float(np.angle(np.exp(1j * (peak_phase(Fr[(6, 6)]) - peak_phase(Fr[(7, 7)]))))),
                                ray_k_dOPL=0.0006, chain_study83e=0.0122),
            '(7,4)-(6,4)': dict(reference=float(np.angle(np.exp(1j * (peak_phase(Fr[(7, 4)]) - peak_phase(Fr[(6, 4)]))))),
                                ray_k_dOPL=-0.0003, chain_study83e=-0.0048),
            '(4,4)-(5,4) full grid': float(np.angle(np.exp(1j * (peak_phase(A) - peak_phase(B))))),
            '(4,4)-(5,4) reduced grid': float(np.angle(np.exp(1j * (peak_phase(a) - peak_phase(b)))))}
        print(json.dumps(out, indent=1), flush=True)
    json.dump(out, open(outp, 'w'), indent=1)


if __name__ == '__main__':
    main()
