"""Profile comparison: per-order tangent-facet spot vs the exact-eikonal
reference (design larch), at the design plane and at the method's own best
plane.  One plot per figure.

Metrics (each spot about its own intensity centroid unless stated):
  * dB cuts through the peak, x and y, both spots on one axis (two figures)
  * enclosed energy within r = 3 / 5 / 8 um
  * mean level of the 6-10 um annulus, dB re own peak
  * relative L2 of the power-normalised intensity, (a) as delivered on the
    common absolute grid (includes landing error), (b) centroid-aligned
  * difference map of the power-normalised intensities, dB-scaled (figure)

usage: python compare_profiles_d_larch.py REF_DIR TF_DIR OUT_DIR "em;..." "mx,my;..."
  em as '33' or '00'
"""
import os
import sys

import numpy as np
from scipy.interpolate import RegularGridInterpolator

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

import rung_d_larch as R  # noqa: E402  (worktree lumenairy + upsample helper)
from rung_d_larch import la, LAM  # noqa: E402

HALF = 15e-6          # common window half-width
DXF = 0.125e-6        # common fine pitch


def fine_intensity(crop, dx, centre, sub_half, up, X, Y, shift=(0.0, 0.0)):
    n = crop.shape[0]
    c = n // 2
    sub = crop[c - sub_half:c + sub_half, c - sub_half:c + sub_half]
    Iu = np.abs(R.upsample(sub, up)) ** 2
    m = Iu.shape[0]
    ax = centre[0] + (np.arange(m) - m // 2) * dx / up
    ay = centre[1] + (np.arange(m) - m // 2) * dx / up
    f = RegularGridInterpolator((ay, ax), Iu, bounds_error=False, fill_value=0.0)
    return f(np.stack([Y.ravel() + shift[1], X.ravel() + shift[0]], -1)).reshape(X.shape)


def metrics(I, X, Y):
    pk = I.max()
    w = np.where(I > 1e-3 * pk, I, 0)
    cx = float((w * X).sum() / w.sum())
    cy = float((w * Y).sum() / w.sum())
    r = np.hypot(X - cx, Y - cy)
    tot = I.sum()
    out = dict(cx=cx, cy=cy)
    for rr in (3, 5, 8):
        out[f'ee{rr}'] = float(I[r <= rr * 1e-6].sum() / tot)
    ann = (r >= 6e-6) & (r <= 10e-6)
    out['ann_dB'] = float(10 * np.log10(I[ann].mean() / pk))
    return out


def main():
    ref_dir, tf_dir, out_dir = sys.argv[1:4]
    ems = sys.argv[4].split(';')
    orders = [tuple(int(v) for v in s.split(',')) for s in sys.argv[5].split(';')]
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for em in ems:
        for (mx, my) in orders:
            tag = f'em{em}_m{mx:+d}{my:+d}'
            ref = np.load(os.path.join(ref_dir, f'exact_eikonal_ref_d_larch_{tag}.npz'), allow_pickle=True)
            tf = np.load(os.path.join(tf_dir, f'tf_auto_d_larch_{tag}.npz'), allow_pickle=True)
            xl, yl = ref['chief_landing_xy']
            x = np.arange(-HALF, HALF + 1e-12, DXF)
            X, Y = np.meshgrid(x + xl, x + yl)
            for plane in ('design', 'own best'):
                cr = ref['crop_design']
                ct = tf['crop_design']
                if plane == 'own best':
                    cr = la.angular_spectrum_propagate(cr, float(ref['dz_best_peak']), LAM, float(ref['dx']))
                    ct = la.angular_spectrum_propagate(ct, float(tf['dz_best_peak']), LAM, float(tf['dx']))
                Ir = fine_intensity(cr, float(ref['dx']), ref['crop_centre_xy'], 32, 12, X, Y)
                It = fine_intensity(ct, float(tf['dx']), tf['crop_centre_xy'], 22, 18, X, Y)
                Ir /= Ir.sum()
                It /= It.sum()
                mr, mt = metrics(Ir, X, Y), metrics(It, X, Y)
                rel_abs = float(np.linalg.norm(It - Ir) / np.linalg.norm(Ir))
                Ita = fine_intensity(ct, float(tf['dx']), tf['crop_centre_xy'], 22, 18, X, Y,
                                     shift=(mt['cx'] - mr['cx'], mt['cy'] - mr['cy']))
                Ita /= Ita.sum()
                rel_al = float(np.linalg.norm(Ita - Ir) / np.linalg.norm(Ir))
                row = (tag, plane, mt, mr, rel_abs, rel_al)
                rows.append(row)
                print(f"{tag} {plane:8s}: EE3/5/8 tf {mt['ee3']:.4f}/{mt['ee5']:.4f}/{mt['ee8']:.4f} "
                      f"ref {mr['ee3']:.4f}/{mr['ee5']:.4f}/{mr['ee8']:.4f} | annulus 6-10 um tf "
                      f"{mt['ann_dB']:+.1f} dB ref {mr['ann_dB']:+.1f} dB | relL2(I) delivered {rel_abs:.3f}, "
                      f"centroid-aligned {rel_al:.3f} | centroid offset tf-ref "
                      f"({(mt['cx']-mr['cx'])*1e6:+.2f},{(mt['cy']-mr['cy'])*1e6:+.2f}) um", flush=True)
                if plane != 'design':
                    continue
                ptag = f'{tag}_design'
                # dB cuts through each spot's own peak (one plot per figure)
                for axis in ('x', 'y'):
                    fig, ax = plt.subplots(figsize=(6.4, 4.2))
                    for I_, lab, ls in ((Ir, 'exact-eikonal reference', '-'), (It, 'tangent_facet per order', '--')):
                        j, i = np.unravel_index(np.argmax(I_), I_.shape)
                        prof = I_[j, :] if axis == 'x' else I_[:, i]
                        ax.plot(x * 1e6, 10 * np.log10(np.maximum(prof / I_.max(), 1e-8)), ls, label=lab)
                    ax.set_xlabel(f'{axis} - chief-ray landing (um)')
                    ax.set_ylabel('intensity re own peak (dB)')
                    ax.set_ylim(-50, 1)
                    ax.grid(alpha=0.3)
                    ax.set_title(f'design larch {tag}: {axis}-cut through the peak, design plane')
                    ax.legend()
                    fig.tight_layout()
                    fig.savefig(os.path.join(out_dir, f'cut_{axis}_{ptag}.png'), dpi=130)
                    plt.close(fig)
                fig, ax = plt.subplots(figsize=(5.6, 4.8))
                D = It - Ir
                lim = float(np.abs(D).max())
                im = ax.imshow(D / Ir.max(), extent=[x[0] * 1e6, x[-1] * 1e6, x[0] * 1e6, x[-1] * 1e6],
                               origin='lower', cmap='RdBu_r', vmin=-lim / Ir.max(), vmax=lim / Ir.max())
                ax.set_xlabel('x - chief landing (um)')
                ax.set_ylabel('y - chief landing (um)')
                ax.set_title(f'{tag}: (I_tf - I_ref) / peak(I_ref), design plane')
                fig.colorbar(im, ax=ax)
                fig.tight_layout()
                fig.savefig(os.path.join(out_dir, f'diffmap_{ptag}.png'), dpi=130)
                plt.close(fig)
    with open(os.path.join(out_dir, 'profile_metrics.txt'), 'w') as fh:
        for tag, plane, mt, mr, ra, rl in rows:
            fh.write(f"{tag}\t{plane}\ttf EE3/5/8 {mt['ee3']:.4f}/{mt['ee5']:.4f}/{mt['ee8']:.4f}\t"
                     f"ref {mr['ee3']:.4f}/{mr['ee5']:.4f}/{mr['ee8']:.4f}\tann tf {mt['ann_dB']:+.1f} "
                     f"ref {mr['ann_dB']:+.1f} dB\trelL2 delivered {ra:.4f} aligned {rl:.4f}\n")


if __name__ == '__main__':
    main()
