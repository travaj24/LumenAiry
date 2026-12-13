"""Is the reference-vs-Zemax wavefront difference the folded substrate?

The reference (and the production chain) carry the 0.5 mm N-BK7 substrate in
front of the image as an air leg of t/n -- exact for the paraxial focus, but
it drops the plate's own aberration: per plane-wave component of direction
sine s (in air) the plate adds k t (sqrt(n^2 - s^2) - sqrt(1 - s^2) / n),
whose s^0 and s^2 parts the fold reproduces and whose s^4 ... part it drops.
Here that missing phase is applied to the reference's focus field (its
angular spectrum, absolute directions = crop frame + the chief direction) and
the result compared with Zemax: pupil phase difference and power outside r.

usage: python plate_fold_check.py <zos_pupil.npz> <exact_ref.npz> <zemax_huygens.npz> <label>
"""
import sys
import os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import d_larch_ref_compare as RC  # noqa: E402

LAM = 1.31e-6
K = 2 * np.pi / LAM
N_BK7 = 1.503582905
T = 0.5e-3


def main():
    zf, ef, hf, label = sys.argv[1:5]
    z = np.load(zf)
    ng = int(z['ng'])
    # chief direction at the image (Zemax)
    c = np.argmin(z['px'] ** 2 + z['py'] ** 2)
    Lc, Mc = float(z['img_L'][c]), float(z['img_M'][c])
    ex = np.load(ef, allow_pickle=True)
    Ec = np.asarray(ex['crop_design'], complex)
    dxe = float(ex['dx']); ne = Ec.shape[0]
    P = np.fft.fft2(Ec)
    f = np.fft.fftfreq(ne, dxe) * LAM
    FX, FY = np.meshgrid(f, f)
    s2 = (FX + Lc) ** 2 + (FY + Mc) ** 2
    ok = s2 < 1.0
    ph = np.where(ok, K * T * (np.sqrt(np.clip(N_BK7 ** 2 - s2, 0, None)) - np.sqrt(np.clip(1 - s2, 0, None)) / N_BK7), 0.0)
    # remove the s^0 and s^2 parts (what the fold already carries) about the chief direction
    s2c = Lc ** 2 + Mc ** 2
    ph0 = K * T * (np.sqrt(N_BK7 ** 2 - s2c) - np.sqrt(1 - s2c) / N_BK7)
    ph = ph - ph0
    a = np.abs(P); sel = a > 1e-3 * a.max()
    A = np.column_stack([np.ones(sel.sum()), FX[sel], FY[sel], FX[sel] ** 2 + FY[sel] ** 2])
    cf, *_ = np.linalg.lstsq(A * a[sel][:, None], ph[sel] * a[sel], rcond=None)
    ph_sph = ph - (A @ cf if False else (cf[0] + cf[1] * FX + cf[2] * FY))   # keep its defocus part
    print(f'{label}: chief direction ({Lc:+.5f}, {Mc:+.5f}); plate phase beyond the fold at the pupil edge s=0.234: '
          f'{K*T*(N_BK7**2-1)/(8*N_BK7**3)*0.234**4/(2*np.pi):.4f} wave (s^4 term)')
    Pc = P * np.exp(1j * ph_sph)
    E2 = np.fft.ifft2(Pc)
    rows = {'zemax_huygens': RC.profile(*RC.load('zemax', hf)),
            'reference (folded substrate)': RC.profile(np.abs(RC.upsample(Ec, 8)) ** 2, dxe / 8),
            'reference + plate phase': RC.profile(np.abs(RC.upsample(E2, 8)) ** 2, dxe / 8)}
    print('power outside r, % of power inside 12.7 um:')
    for k, p in rows.items():
        print('   ' + ' '.join(f"{p['out_12.7'][r]:8.4f}" for r in (3, 5, 6, 8, 10)) + f'   {k}')
    np.savez_compressed(f'<scratch>/dbg_zemax/compare257/ref_plated_{label}.npz', crop_design=E2.astype(np.complex64), dx=dxe)


if __name__ == '__main__':
    main()
