"""The corrected reference "as Zemax's Huygens computes it": its image-space
angular spectrum divided by sqrt(J / J_centre), J = |d(L, M)/d(Px, Py)| the
entrance-to-exit pupil Jacobian measured on Zemax's own rays (a smooth fit in
Px, Py) -- i.e. equal entrance-pupil area per wavelet with the apodization
amplitude only (zos_huygens_weights.py: reproduces Zemax's Huygens to <= 1.1 %
at pupil sampling 1024).  Power outside r on Zemax's window (512 x 0.1 um, both
rows on that grid, centred on the intensity peak).

usage: python zemaxstyle_ref.py <exact_ref.npz (with crop_wide) | chain tile.npz> <zos_pupil.npz> <zemax_huygens.npz|-> <label>
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import d_larch_ref_compare as RC  # noqa: E402
import zos_huygens_weights as ZW  # noqa: E402

LAM = 1.31e-6


def jac_model(zf):
    z = np.load(zf)
    ok = (z['img_err'] == 0) & (z['img_vig'] == 0)
    px, py, L, M = z['px'][ok], z['py'][ok], z['img_L'][ok], z['img_M'][ok]
    Lx, Ly, _ = ZW.fit_map(px, py, L)
    Mx, My, _ = ZW.fit_map(px, py, M)
    J = np.abs(Lx * My - Ly * Mx)
    c = int(np.argmin(px ** 2 + py ** 2))
    u, v = L - L[c], M - M[c]
    # J as a smooth function of the exit direction (u, v): degree-8 polynomial
    T = ZW.poly_terms(8)
    sc = 0.25
    B = np.column_stack([(u / sc) ** i * (v / sc) ** j for i, j in T])
    cf, *_ = np.linalg.lstsq(B, J / np.median(J[np.hypot(px, py) < 0.02]), rcond=None)
    return lambda U, V: sum(cc * (U / sc) ** i * (V / sc) ** j for cc, (i, j) in zip(cf, T)), float(np.hypot(u, v).max())


def main():
    ef, zf, hf, label = sys.argv[1:5]
    jm, rz = jac_model(zf)
    ex = np.load(ef, allow_pickle=True)
    if 'coarse' in ex.files:                      # a chain tile: its coarse tile (1024 x 2 um)
        E = np.asarray(ex['coarse'], complex)
        dx = 2e-6
    else:
        E = np.asarray(ex['crop_wide'], complex) if 'crop_wide' in ex.files else np.zeros(0)
        if E.size == 0:
            E = np.asarray(ex['crop_design'], complex)
        dx = float(ex['dx'])
    n = E.shape[0]
    A = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(E)))
    f = np.fft.fftshift(np.fft.fftfreq(n, dx)) * LAM
    FX, FY = np.meshgrid(f, f)
    P = np.abs(A) ** 2
    Lc = float((P * FX).sum() / P.sum())
    Mc = float((P * FY).sum() / P.sum())
    U, V = FX - Lc, FY - Mc
    inside = np.hypot(U, V) <= 1.02 * rz
    Jr = np.where(inside, jm(U, V), 1.0)
    Az = np.where(inside, A / np.sqrt(np.maximum(Jr, 1e-6)), A)
    out = {}
    nh, dh = 512, 1e-7
    xs = (np.arange(nh) - nh // 2) * dh
    for name, S in (('physical (energy-conserving)', A), ('as Zemax Huygens computes it', Az)):
        Ef = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(S)))
        gy, gx = np.unravel_index(np.argmax(np.abs(Ef)), Ef.shape)      # the spot (a tile need not be centred on it)
        gy = min(max(gy, 32), n - 32)
        gx = min(max(gx, 32), n - 32)
        Iu = np.abs(RC.upsample(Ef[gy - 32:gy + 32, gx - 32:gx + 32], 4)) ** 2
        jy, jx = np.unravel_index(np.argmax(Iu), Iu.shape)
        x0 = (gx - n // 2) * dx + (jx - 128) * dx / 4
        y0 = (gy - n // 2) * dx + (jy - 128) * dx / 4
        Sf = np.fft.ifftshift(S)
        fr = np.fft.fftfreq(n, dx)
        cx = (np.arange(n) - n // 2) * dx            # field grid (fftshift convention)
        Gx = np.exp(2j * np.pi * np.outer(xs + x0, fr))
        Gy = np.exp(2j * np.pi * np.outer(xs + y0, fr))
        Ew = Gy @ Sf @ Gx.T / (n * n)
        del cx
        out[name] = RC.profile(np.abs(Ew) ** 2, dh)['out_12.7']
    if hf != '-':
        Ih, d_ = RC.load('zemax', hf)
        out['Zemax Huygens (pupil 1024)'] = RC.profile(Ih, d_)['out_12.7']
    print(f'{label}: power outside r, % of power inside 12.7 um (Zemax window, 0.1 um grid)')
    for k, q in out.items():
        print('   ' + ' '.join(f'{q[r]:8.4f}' for r in (3, 5, 6, 8, 10)) + f'   {k}')


if __name__ == '__main__':
    main()
