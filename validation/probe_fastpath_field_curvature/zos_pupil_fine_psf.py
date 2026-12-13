"""Zemax's pupil (its rays: amplitude sqrt(I/|J|), phase -2 pi OPD) put on a FINE
direction-cosine grid inside the exact pupil circle (area-weighted edge bins)
and integrated exactly (matrix DFT) onto Zemax's Huygens window; the corrected
reference evaluated on the same window by an exact DFT of its crop.  Separates
the pupil from the PSF integration and from the PSF-grid pixelisation.

usage: python zos_pupil_fine_psf.py <zos_pupil.npz> <zemax_huygens.npz> <exact_ref.npz> <label>
"""
import sys
import os
import numpy as np
from scipy.interpolate import griddata
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import d_larch_ref_compare as RC  # noqa: E402
import zos_pupil_compare as ZC  # noqa: E402

LAM = 1.31e-6
K = 2 * np.pi / LAM


def main():
    zf, hf, ef, label = sys.argv[1:5]
    z = np.load(zf)
    ng = int(z['ng'])
    h = 2.0 / (ng - 1)
    L, _ = ZC.grid2d(z, 'img_L', ng)
    M, _ = ZC.grid2d(z, 'img_M', ng)
    I, _ = ZC.grid2d(z, 'img_I', ng)
    W, _ = ZC.grid2d(z, 'img_opd', ng)
    J = ZC.jac(L, M, h)
    ok = np.isfinite(L) & np.isfinite(J) & (J > 0) & np.isfinite(W)
    c = ng // 2
    Lc, Mc = L[c, c], M[c, c]
    A_ = np.column_stack([np.ones(ok.sum()), L[ok], M[ok]])
    cp, *_ = np.linalg.lstsq(A_, W[ok], rcond=None)
    W = W - (cp[0] + cp[1] * L + cp[2] * M)
    rz = float(np.nanmax(np.hypot(L - Lc, M - Mc)))       # all rays, incl. the edge ring
    Ih, dh = RC.load('zemax', hf)
    nh = Ih.shape[0]
    xs = (np.arange(nh) - nh // 2) * dh
    df = 1.0e-4
    fg = np.arange(-rz - 2 * df, rz + 2 * df + 1e-12, df)
    FX, FY = np.meshgrid(fg, fg)
    r = np.hypot(FX, FY)
    wedge = np.clip(0.5 - (r - rz) / df, 0, 1)
    pts = np.column_stack([(L - Lc)[ok], (M - Mc)[ok]])
    sel = wedge > 0
    a = griddata(pts, np.sqrt(I[ok] / J[ok]), (FX[sel], FY[sel]), method='linear')
    w = griddata(pts, W[ok], (FX[sel], FY[sel]), method='linear')
    an = griddata(pts, np.sqrt(I[ok] / J[ok]), (FX[sel], FY[sel]), method='nearest')
    wn = griddata(pts, W[ok], (FX[sel], FY[sel]), method='nearest')
    a = np.where(np.isfinite(a), a, an)
    w = np.where(np.isfinite(w), w, wn)
    P = np.zeros(FX.shape, complex)
    P[sel] = wedge[sel] * a * np.exp(-2j * np.pi * w)
    Ex = np.exp(1j * K * np.outer(xs, fg))
    E = Ex @ P.T @ Ex.T                       # rows y, cols x  (E[y,x] = sum P[fy,fx] e^{ik(fx x + fy y)})
    E = (Ex @ P @ Ex.T)
    Iz = np.abs(E) ** 2
    # reference on the same window: exact DFT of its crop about its intensity centroid
    ex = np.load(ef, allow_pickle=True)
    Ec = np.asarray(ex['crop_design'], complex)
    dxe = float(ex['dx'])
    ne = Ec.shape[0]
    Ic = np.abs(RC.upsample(Ec, 4)) ** 2
    yy, xx = np.unravel_index(np.argmax(Ic), Ic.shape)
    x0 = (xx - 2 * ne) * dxe / 4
    y0 = (yy - 2 * ne) * dxe / 4
    f = np.fft.fftfreq(ne, dxe)
    Af = np.fft.fft2(np.fft.ifftshift(Ec))
    Gx = np.exp(2j * np.pi * np.outer(xs + x0, f))
    Gy = np.exp(2j * np.pi * np.outer(xs + y0, f))
    Er = Gy @ Af @ Gx.T / (ne * ne)
    Ir = np.abs(Er) ** 2
    rows = {'Zemax Huygens': RC.profile(Ih, dh), 'Zemax pupil, fine exact integral': RC.profile(Iz, dh),
            'reference, same window (DFT of crop)': RC.profile(Ir, dh)}
    print(f'{label}: pupil radius {rz:.5f} (all Zemax rays), fine df {df}; power outside r, % of power inside 12.7 um')
    for k, p in rows.items():
        q = p['out_12.7']
        print('   ' + ' '.join(f'{q[rr]:8.4f}' for rr in (3, 5, 6, 8, 10)) + f'   {k}')
    zr = rows['Zemax pupil, fine exact integral']['out_12.7']
    rr_ = rows['reference, same window (DFT of crop)']['out_12.7']
    print('   reference / Zemax pupil (fine) - 1, %: ' + ' '.join(f'r{k} {100*(rr_[k]/zr[k]-1):+.2f}' for k in (3, 5, 6, 8, 10)))
    np.savez_compressed(os.path.join(os.path.dirname(ef), f'psf_window_{label}.npz'), I_zemax_pupil_fine=Iz.astype(np.float32),
                        I_reference=Ir.astype(np.float32), dh=dh)


if __name__ == '__main__':
    main()
