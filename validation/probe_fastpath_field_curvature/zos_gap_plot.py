"""One plot per case: power outside r (% of power inside 12.7 um) for Zemax's
Huygens PSF (pupil 1024), Zemax's own pupil through our Debye sum, the
point-source reference (4 um Gaussian in angle) and the reference with
Zemax's source (Gaussian in tan, G 2.3).  usage: zos_gap_plot.py <out_dir>"""
import os
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import d_larch_ref_compare as RC  # noqa: E402
OUT = sys.argv[1]
Z = '<scratch>/dbg_zemax'
R = Z + '/refs'
CASES = {'onaxis_p0p0': ('on axis, order (0,0)', 'cfg1_f1', 'em-1-1_m+0+0'),
         'e77_m2m4': ('emitter (7,7), order (-2,-4)', 'cfg2_f4', 'em77_m-2-4')}
rr = np.linspace(3, 12.5, 39)
for key, (title, cfg, em) in CASES.items():
    srcs = [('A', 'Zemax Huygens PSF (pupil 1024)', RC.load('zemax', f'{Z}/p1024_i512/zos_huygens_{cfg}.npz')),
            ('B', "Zemax's pupil through our Debye integral", None),
            ('C', 'reference, 4 um Gaussian in angle', RC.load('exact', f'{R}/exact_eikonal_ref_d_larch_{em}_stop19p444mm_pointsrc.npz')),
            ('D', "reference, Zemax's source (Gaussian in tan, G 2.3)", RC.load('exact', f'{R}/exact_eikonal_ref_d_larch_{em}_stop19p444mm_pointsrc_zapodtan.npz'))]
    d = np.load(f'{Z}/compare257/psf_zemaxpupil_ourintegral_{key}.npz')
    srcs[1] = ('B', srcs[1][1], (d['I'].astype(float), float(d['delta_um']) * 1e-6))
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, (let, lab, (I, dx)) in enumerate(srcs):
        n = I.shape[0]
        iy, ix = np.unravel_index(np.argmax(I), I.shape)
        c = np.arange(n) * dx
        X, Y = np.meshgrid(c, c)
        m0 = (X - c[ix]) ** 2 + (Y - c[iy]) ** 2 < (5e-6) ** 2
        x0 = (I[m0] * X[m0]).sum() / I[m0].sum(); y0 = (I[m0] * Y[m0]).sum() / I[m0].sum()
        Rr = np.hypot(X - x0, Y - y0) * 1e6
        P = I[Rr < 12.7].sum()
        o = [100 * (1 - I[Rr < r].sum() / P) for r in rr]
        ax.semilogy(rr, o, label=f'{let}  {lab}')
        k = 8 + 7 * i
        ax.annotate(let, (rr[k], o[k]))
    ax.set_xlabel('radius r about the spot (um)')
    ax.set_ylabel('power outside r (% of power inside 12.7 um)')
    ax.set_title(f'Design larch, {title}: Zemax vs reference')
    ax.grid(alpha=0.3, which='both'); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, f'zemax_gap_{key}.png'), dpi=130); plt.close(fig)
print('ok')
