"""C6 launch on the two-group plate (item 1): what does the residual-eikonal
fit get wrong, and how does the plate's output error move with the launch?

Inputs (saved by plate_launch_diag.py / two_group_handoff_spy.py, chain lattice
dx = 1.4427 um, N = 2048, carrier R = -5.653 mm):
  exact : exact gap field (exact singlet + 2 mm angular spectrum)
  chain : the chain's own field handed to the plate

Part A, the launch model alone (no element call): the carrier-de-chirped
residual phase a(x, y) (metres; wrapped increments integrated from the beam
centre, no unwrap), the fitted a_fit at degree 4/6/8/10 (cap raised), and the
LEFTOVER a - a_fit (what the launch leaves to the transported phasor).
Reported per radial band in beam radii: max |leftover| (waves), its radial
slope (urad), and the input amplitude there; figures in out_c6/.

Part B, the plate's output against the exact slab of the SAME input
(rs 4, inverse map), per launch: C6 off and degree 4/6/8/10: field rel L2,
intensity rel L2, error-energy split by output band.

usage: python c6_item1_residual.py [A|B|AB]
"""
import os
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, '.')
import lumenairy as la  # noqa: E402
import lumenairy.elements._lens_traced as LT  # noqa: E402
from lumenairy.propagators.carrier import _exact_sphere_eikonal  # noqa: E402

LAM = 1.31e-6
DXC = 1.442706830990462e-06
CAR = -0.0056530386987987576
K0 = 2 * np.pi / LAM
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out_c6')
ORIG_FIT = LT._fit_residual_eikonal


def load():
    return {'exact': np.load('<scratch>/plate_ref_in.npy'),
            'chain': np.load('<scratch>/chain_plate_in.npy')}


def radial_residual(z, dx, n_dir=16, rmax=None):
    """Residual phase (rad) along n_dir radial lines from the grid centre,
    integrated from wrapped increments of bilinear samples (step dx/2)."""
    from scipy.ndimage import map_coordinates
    n = z.shape[0]
    rmax = rmax or 0.95 * (n // 2) * dx
    r = np.arange(0.0, rmax, 0.5 * dx)
    th = np.arange(n_dir) * 2 * np.pi / n_dir
    X = r[None, :] * np.cos(th)[:, None]
    Y = r[None, :] * np.sin(th)[:, None]
    col = X / dx + n // 2
    row = Y / dx + n // 2
    zr = (map_coordinates(z.real, [row, col], order=3)
          + 1j * map_coordinates(z.imag, [row, col], order=3))
    d = np.angle(zr[:, 1:] * np.conj(zr[:, :-1]))
    ph = np.concatenate([np.zeros((n_dir, 1)), np.cumsum(d, axis=1)], axis=1)
    return r, th, X, Y, ph, np.abs(zr)


def fit(E, W, w, deg):
    old = LT._REMAP_RESID_DEGREE_CAP
    LT._REMAP_RESID_DEGREE_CAP = max(old, deg)
    try:
        return ORIG_FIT(E, W, LAM, DXC, DXC, (0.0, 0.0), w, degree=deg, stride=4,
                        ray_fit_radius=2.0 * w, origin=(0.0, 0.0))
    finally:
        LT._REMAP_RESID_DEGREE_CAP = old


def part_a(fields):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    os.makedirs(OUT, exist_ok=True)
    n = fields['exact'].shape[0]
    W = _exact_sphere_eikonal((n, n), DXC, DXC, LAM, CAR)
    bands = [0, 0.5, 1.0, 1.5, 1.73, 2.0, 2.5, 3.0]
    fig, axes = plt.subplots(1, 1, figsize=(7, 4.5))
    for name, E in fields.items():
        w = float(LT._input_beam_amp_radius(E, DXC, DXC))
        z = E * np.exp(-1j * K0 * W)
        r, th, X, Y, ph, amp = radial_residual(z, DXC, rmax=3.2 * w)
        a = ph / K0                                    # metres
        pk = np.abs(E).max()
        print(f"== {name}: w {w*1e3:.4f} mm; residual a at r = w: rms over angle "
              f"{np.sqrt(np.mean(a[:, np.argmin(np.abs(r - w))]**2))/LAM:.4f} waves, "
              f"at 2 w {np.sqrt(np.mean(a[:, np.argmin(np.abs(r - 2*w))]**2))/LAM:.4f} waves",
              flush=True)
        for deg in (4, 6, 8, 10):
            e = fit(E, W, w, deg)
            if e is None:
                print(f"   deg {deg}: fit refused")
                continue
            af = e.value(X, Y)
            af = af - e.value(np.zeros(1), np.zeros(1))[0]
            lo = a - af
            slope = np.gradient(lo, r, axis=1)
            row = []
            for b0, b1 in zip(bands[:-1], bands[1:]):
                m = (r >= b0 * w) & (r < b1 * w)
                row.append(f"{b0:.2f}-{b1:.2f}w: {np.abs(lo[:, m]).max()/LAM:7.4f} wv "
                           f"{np.abs(slope[:, m]).max()*1e6:7.1f} urad "
                           f"|E| {amp[:, m].min()/pk:.1e}")
            print(f"   deg {e.diag['degree']} (r_freeze {e.r_fit/w:.2f} w, samples "
                  f"{e.diag['n_samples']}, grad res {e.diag['grad_a_residual_rms']*1e6:.2f} urad):")
            for s in row:
                print('      ' + s)
            axes.plot(r / w, np.sqrt(np.mean(lo ** 2, axis=0)) / LAM,
                      ('-' if name == 'chain' else ':'), label=f"{name} deg {e.diag['degree']}")
            if deg == 6:
                # 2-D leftover map on the coarse lattice (stride 4)
                s4 = 4
                xg = (np.arange(0, n, s4) - n // 2) * DXC
                XX, YY = np.meshgrid(xg, xg)
                zz = z[::s4, ::s4]
                # integrate wrapped increments: centre column along y, then rows along x
                c = zz.shape[1] // 2
                dcol = np.angle(zz[1:, c] * np.conj(zz[:-1, c]))
                pc = np.zeros(zz.shape[0])
                j0 = zz.shape[0] // 2
                pc[j0 + 1:] = np.cumsum(dcol[j0:])
                pc[:j0] = -np.cumsum(dcol[:j0][::-1])[::-1]
                drow = np.angle(zz[:, 1:] * np.conj(zz[:, :-1]))
                P = np.zeros(zz.shape)
                P[:, c + 1:] = np.cumsum(drow[:, c:], axis=1)
                P[:, :c] = -np.cumsum(drow[:, :c][:, ::-1], axis=1)[:, ::-1]
                P += pc[:, None]
                lo2 = P / K0 - (e.value(XX, YY) - e.value(np.zeros(1), np.zeros(1))[0])
                msk = (np.abs(zz) > 1e-4 * pk) & (np.hypot(XX, YY) < 3 * w)
                f2, ax2 = plt.subplots(figsize=(5.5, 4.5))
                im = ax2.imshow(np.where(msk, lo2 / LAM, np.nan), origin='lower',
                                extent=[xg[0]*1e3, xg[-1]*1e3, xg[0]*1e3, xg[-1]*1e3],
                                cmap='RdBu_r', vmin=-0.3, vmax=0.3)
                for rr_ in (1.73, 2.0, e.r_fit / w):
                    ax2.add_patch(plt.Circle((0, 0), rr_ * w * 1e3, fill=False, lw=0.7))
                ax2.set_xlim(-3.2 * w * 1e3, 3.2 * w * 1e3)
                ax2.set_ylim(-3.2 * w * 1e3, 3.2 * w * 1e3)
                ax2.set_xlabel('x (mm)')
                ax2.set_ylabel('y (mm)')
                ax2.set_title(f'{name} input: leftover a - a_fit (waves), degree 6\n'
                              f'circles: bright-sample edge 1.73 w, fit disc 2 w, freeze')
                f2.colorbar(im, ax=ax2)
                f2.tight_layout()
                f2.savefig(os.path.join(OUT, f'item1_leftover2d_{name}_deg6.png'), dpi=110)
                plt.close(f2)
    axes.set_yscale('log')
    axes.set_xlabel('r / w (entrance)')
    axes.set_ylabel('rms over angle of a - a_fit (waves)')
    axes.axvline(1.73, color='k', lw=0.6)
    axes.axvline(2.0, color='k', lw=0.6, ls='--')
    axes.set_xlim(0, 3.2)
    axes.legend(fontsize=7)
    axes.set_title('Item 1: launch leftover vs radius (solid chain, dotted exact)')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'item1_leftover_radial.png'), dpi=110)


def part_b(fields):
    nb = float(la.get_glass_index('N-BK7', LAM))
    plate = la.make_singlet(np.inf, np.inf, 3.2e-3, 'N-BK7', aperture=4e-3)
    n = fields['exact'].shape[0]
    x = (np.arange(n) - n // 2) * DXC
    rr = np.hypot(x[None, :], x[:, None])
    for name, E in fields.items():
        w = float(LT._input_beam_amp_radius(E, DXC, DXC))
        ref = np.asarray(la.angular_spectrum_propagate(E, 3.2e-3, LAM / nb, DXC))
        for lab, deg in (('C6 off', None), ('deg 4', 4), ('deg 6', 6), ('deg 8', 8),
                         ('deg 10', 10)):
            oldf, oldd, oldc = (LT.REMAP_STATIONARY_PHASE_LAUNCH,
                                LT._REMAP_RESID_EIKONAL_DEGREE, LT._REMAP_RESID_DEGREE_CAP)
            if deg is None:
                LT.REMAP_STATIONARY_PHASE_LAUNCH = False
            else:
                LT._REMAP_RESID_EIKONAL_DEGREE = deg
                LT._REMAP_RESID_DEGREE_CAP = max(oldc, deg)
            d = {}
            t0 = time.time()
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    Eo = np.asarray(la.apply_real_lens_traced(
                        E, prescription=plate, wavelength=LAM, dx=DXC, carrier=CAR,
                        ray_subsample=4, n_workers=1, amplitude_model='ray_density',
                        preserve_input_phase='remap', fit_radius_beam_factor=2.0,
                        remap_sampling='full', _remap_launch_out=d))
            finally:
                (LT.REMAP_STATIONARY_PHASE_LAUNCH, LT._REMAP_RESID_EIKONAL_DEGREE,
                 LT._REMAP_RESID_DEGREE_CAP) = oldf, oldd, oldc
            c = np.vdot(Eo, ref) / np.vdot(Eo, Eo)
            D = c * Eo - ref
            err = float(np.linalg.norm(D) / np.linalg.norm(ref))
            Io, Ir = np.abs(c * Eo) ** 2, np.abs(ref) ** 2
            ierr = float(np.linalg.norm(Io - Ir) / np.linalg.norm(Ir))
            ed = np.abs(D) ** 2
            edges = np.array([0, 0.5, 1.0, 1.5, 2.0, 99]) * w
            sp = [ed[(rr >= a0) & (rr < a1)].sum() / ed.sum() for a0, a1 in zip(edges[:-1], edges[1:])]
            print(f"{name:5s} {lab:7s} (fitted deg {d.get('degree')}): field {err:.3e} intensity "
                  f"{ierr:.3e} | error split (out, w_in units 0-.5-1-1.5-2-) "
                  + ' '.join(f'{s:.2f}' for s in sp) + f" | {time.time()-t0:.0f} s", flush=True)


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else 'AB'
    fields = load()
    if 'A' in what:
        part_a(fields)
    if 'B' in what:
        part_b(fields)


if __name__ == '__main__':
    main()
