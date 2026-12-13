"""Reproduce Zemax's Huygens PSF by doing what Zemax does (coordinator 12-06).

Zemax's own rays (zos_pupil_larch.py, a uniform grid in its normalised ENTRANCE
pupil, every ray with rho <= 1, edge ring included) are summed as one plane-
wave wavelet each on Zemax's Huygens window (Debye form: phase -2 pi OPD +
k ((L - Lc) x + (M - Mc) y), OPD plane removed), with four weightings:
  exact     sqrt(I J)  -- amplitude sqrt(power per unit exit-pupil direction
                         area) times the exit-pupil area the ray represents
                         (J = |d(L, M)/d(Px, Py)|, from a smooth polynomial fit
                         of Zemax's own (L, M) over (Px, Py));
  zemax     sqrt(I)    -- equal entrance-pupil area per ray, amplitude = the
                         apodization amplitude only (no Jacobian);
  zemax*N   sqrt(I) N  -- the same with the obliquity cos(theta);
  zemax*(1+N)/2;
  sqrt(I/J) per ray (and x N) -- the exit-pupil amplitude itself on every ray
                         with equal weight (a grid assumed uniform in the
                         EXIT pupil).
Also: the Jacobian itself at 0.5 / 0.9 / 1.0 of the pupil radius relative to
the centre, and the power each weighting puts through the exit pupil relative
to the power launched inside the NA cut (sum of I over the uniform entrance
grid): power = sum w^2 / J (the spectral density is w / J per unit direction
area), with every weighting scaled to agree at the pupil centre.

usage: python zos_huygens_weights.py <zos_pupil.npz> <zemax_huygens.npz> <label> [out.json]
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import d_larch_ref_compare as RC  # noqa: E402

LAM = 1.31e-6
K = 2 * np.pi / LAM
RADII = (3, 5, 6, 8, 10)


def poly_terms(deg):
    return [(i, d - i) for d in range(deg + 1) for i in range(d + 1)]


def fit_map(px, py, v, deg=11):
    T = poly_terms(deg)
    B = np.column_stack([px ** i * py ** j for i, j in T])
    cf, *_ = np.linalg.lstsq(B, v, rcond=None)
    res = B @ cf - v
    du = sum(c * i * px ** max(i - 1, 0) * py ** j for c, (i, j) in zip(cf, T) if i)
    dv = sum(c * j * px ** i * py ** max(j - 1, 0) for c, (i, j) in zip(cf, T) if j)
    return du, dv, float(np.max(np.abs(res)))


def main():
    zf, hf, label = sys.argv[1:4]
    z = np.load(zf)
    ok = (z['img_err'] == 0) & (z['img_vig'] == 0) & np.isfinite(z['img_opd'])
    px, py = z['px'][ok], z['py'][ok]
    L, M, N = z['img_L'][ok], z['img_M'][ok], z['img_N'][ok]
    I = z['img_I'][ok]
    W = z['img_opd'][ok]
    A_ = np.column_stack([np.ones(L.size), L, M])
    cp, *_ = np.linalg.lstsq(A_, W, rcond=None)
    W = W - A_ @ cp
    c = int(np.argmin(px ** 2 + py ** 2))
    Lc, Mc = L[c], M[c]
    Lx, Ly, eL = fit_map(px, py, L)
    Mx, My, eM = fit_map(px, py, M)
    J = np.abs(Lx * My - Ly * Mx)
    rho = np.hypot(px, py)
    Jc = float(np.median(J[rho < 0.02])) if np.any(rho < 0.02) else float(J[c])
    jac = {str(r): float(np.median(J[np.abs(rho - r) < 0.01]) / Jc) for r in (0.5, 0.9, 1.0) if np.any(np.abs(rho - r) < 0.01)}
    if not np.any(np.abs(rho - 1.0) < 0.01):
        jac['edge'] = float(np.median(J[rho > rho.max() - 0.01]) / Jc)
    weights = {'exact sqrt(I J)': np.sqrt(I * J / Jc),
               'zemax sqrt(I)': np.sqrt(I),
               'zemax sqrt(I) N': np.sqrt(I) * N / N[c],
               'zemax sqrt(I) (1+N)/2': np.sqrt(I) * (1 + N) / (1 + N[c]),
               'sqrt(I/J) per ray': np.sqrt(I / (J / Jc)),
               'sqrt(I/J) N per ray': np.sqrt(I / (J / Jc)) * N / N[c]}
    P_launch = float(I.sum())
    Ih, dh = RC.load('zemax', hf)
    nh = Ih.shape[0]
    xs = (np.arange(nh) - nh // 2) * dh
    ph = np.exp(-2j * np.pi * W)
    res = dict(label=label, n_rays=int(ok.sum()), grid=str(z['grid']) if 'grid' in z.files else 'edges',
               ng=int(z['ng']), fit_max_err_L=eL, fit_max_err_M=eM, jacobian_rel_centre=jac,
               zemax_huygens=RC.profile(Ih, dh)['out_12.7'], sums={}, power_over_launched={})
    for name, w in weights.items():
        E = np.zeros((nh, nh), complex)
        wc = w * ph
        for k0 in range(0, L.size, 40000):
            sl = slice(k0, k0 + 40000)
            ex = np.exp(1j * K * np.outer(L[sl] - Lc, xs))
            ey = np.exp(1j * K * np.outer(M[sl] - Mc, xs))
            E += (ey * wc[sl, None]).T @ ex
        res['sums'][name] = RC.profile(np.abs(E) ** 2, dh)['out_12.7']
        res['power_over_launched'][name] = float(np.sum(w ** 2 / (J / Jc)) / P_launch)
    zh = res['zemax_huygens']
    print(f"{label}: {res['n_rays']} rays ({res['grid']} grid, n {res['ng']}); map fit max err L {eL:.1e} M {eM:.1e}")
    print(f"   Jacobian d(L,M)/d(Px,Py) relative to the centre: {jac}")
    print('   power outside r, % of power inside 12.7 um  (and / Zemax Huygens - 1)')
    print('   ' + ' '.join(f'{zh[r]:8.4f}' for r in RADII) + '   Zemax Huygens')
    for name, q in res['sums'].items():
        print('   ' + ' '.join(f'{q[r]:8.4f}' for r in RADII) + f'   {name:24s} | ' +
              ' '.join(f'{100 * (q[r] / zh[r] - 1):+5.1f}' for r in RADII) +
              f' | power/launched {res["power_over_launched"][name]:.4f}')
    if len(sys.argv) > 4:
        json.dump(res, open(sys.argv[4], 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
