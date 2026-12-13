"""Reference vs Zemax at the PUPIL (STUDY83 11.20).  Inputs: Zemax's own rays
(zos_pupil_larch.py: object directions, stop positions, image directions, OPD,
intensity on a uniform (Px, Py) grid), the exact-eikonal reference's focus
crop, and Zemax's Huygens PSF.

  (2) amplitude at the stop: Zemax's flux there = ray intensity / stop area
      per pupil-grid area (the Huygens weighting), on the x axis, against the
      launch models (launch_models_at_stop.json);
  (3) the pupil: the reference's angular spectrum (FFT of its focus crop) and
      Zemax's pupil (amplitude sqrt(I |d(L,M)/d(Px,Py)|^-1), phase 2 pi OPD)
      on the same image-space direction-cosine grid: amplitude ratio at 0.9
      / 1.0 of the pupil radius, phase difference rms / PV and its Zernike
      defocus / spherical (piston and tilt removed);
  (4) Zemax's pupil through OUR integral (Debye sum over its rays,
      weight sqrt(I |J|), exp(i 2 pi OPD + i k (L x + M y))) to Zemax's
      Huygens window, against Zemax's Huygens PSF and the reference.

SIGN (2026-12-06, zos_opd_vs_rays.py): Zemax's OPD satisfies x - x_chief =
+dW/dL at the image surface (checked on its own rays to 4e-4 wave), while the
FFT of a focus field has phase k Phi with x = -dPhi/dL.  So the field's pupil
phase is -2 pi OPD.  ZOS_OPD_SIGN (default -1, the correct one) multiplies
Zemax's OPD before every comparison and before the Debye sum; +1 reproduces
the earlier (wrong-signed) phase comparison.  Power-outside-r numbers of the
Debye sum do not depend on it (the conjugate pupil gives the point-inverted
PSF), the phase difference does.

usage: python zos_pupil_compare.py <zos_pupil.npz> <exact_ref.npz> <zemax_huygens.npz> <label> <out_dir> [launch_models.json]
"""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import d_larch_ref_compare as RC  # noqa: E402

LAM = 1.31e-6
K = 2 * np.pi / LAM
OPD_SIGN = float(os.environ.get('ZOS_OPD_SIGN', '-1'))


def grid2d(z, key, ng):
    px, py = z['px'], z['py']
    p = np.linspace(-1, 1, ng)
    ix = np.rint((px + 1) / 2 * (ng - 1)).astype(int)
    iy = np.rint((py + 1) / 2 * (ng - 1)).astype(int)
    A = np.full((ng, ng), np.nan)
    A[iy, ix] = z[key]
    return A, p


def jac(Ax, Ay, h):
    ay, ax = np.gradient(Ax, h, h)
    by, bx = np.gradient(Ay, h, h)
    return np.abs(ax * by - ay * bx)


def main():
    zf, ef, hf, label, out = sys.argv[1:6]
    os.makedirs(out, exist_ok=True)
    z = np.load(zf)
    ng = int(z['ng'])
    h = 2.0 / (ng - 1)
    res = {'label': label, 'zemax_opd_sign': OPD_SIGN}
    # (2) stop amplitude along +x (Py = 0 row)
    Sx, p = grid2d(z, 'stop_x', ng)
    Sy, _ = grid2d(z, 'stop_y', ng)
    Is, _ = grid2d(z, 'stop_I', ng)
    Js = jac(Sx, Sy, h)
    Fs = Is / Js
    row = ng // 2
    xr = Sx[row, row:]
    ar = np.sqrt(Fs[row, row:] / Fs[row, row])
    res['stop_amp_x_mm'] = xr.tolist()
    res['stop_amp'] = ar.tolist()
    rstop = 9.722
    res['stop_amp_at_0.9_1.0'] = [float(np.interp(0.9 * rstop, xr, ar)), float(np.interp(min(1.0 * rstop, xr[-1]), xr, ar))]
    # (3) Zemax pupil in image-space direction cosines
    L, _ = grid2d(z, 'img_L', ng)
    M, _ = grid2d(z, 'img_M', ng)
    I, _ = grid2d(z, 'img_I', ng)
    W, _ = grid2d(z, 'img_opd', ng)
    W = OPD_SIGN * W
    Ji = jac(L, M, h)
    ok = np.isfinite(L) & np.isfinite(Ji) & (Ji > 0) & np.isfinite(W)
    # Zemax's OPD for the DOE order carries a huge piston and a pure linear
    # term in (L, M) (the order's grating phase referenced to the zero order):
    # remove the plane -- it only moves the PSF centre
    Apl = np.column_stack([np.ones(ok.sum()), L[ok], M[ok]])
    cpl, *_ = np.linalg.lstsq(Apl, W[ok], rcond=None)
    W = W - (cpl[0] + cpl[1] * L + cpl[2] * M)
    res['opd_plane_removed_waves'] = [float(v) for v in cpl]
    Lc, Mc = float(L[row, row]), float(M[row, row])
    ampz = np.sqrt(I / Ji)
    # reference pupil: angular spectrum of the focus crop
    ex = np.load(ef, allow_pickle=True)
    Ec = np.asarray(ex['crop_design'], complex)
    dxe = float(ex['dx'])
    ne = Ec.shape[0]
    Pr = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(Ec)))
    f = np.fft.fftshift(np.fft.fftfreq(ne, dxe)) * LAM          # direction cosines relative to the crop's carrier
    # Zemax pupil relative to its chief direction; the reference crop is
    # centred on its chief landing with the carrier tilt removed (crop frame)
    from scipy.interpolate import griddata
    pts = np.column_stack([(L - Lc)[ok], (M - Mc)[ok]])
    FX, FY = np.meshgrid(f, f)
    rz = float(np.hypot((L - Lc)[ok], (M - Mc)[ok]).max())
    inside = np.hypot(FX, FY) <= 0.98 * rz
    az_g = griddata(pts, ampz[ok], (FX[inside], FY[inside]), method='linear')
    wz_g = griddata(pts, W[ok], (FX[inside], FY[inside]), method='linear')
    pr = Pr[inside]
    good = np.isfinite(az_g) & np.isfinite(wz_g) & (np.abs(pr) > 0)
    rho = np.hypot(FX[inside], FY[inside])[good] / rz
    ar_ = np.abs(pr[good]); azz = az_g[good]
    c0 = (ar_ * azz).sum() / (azz * azz).sum()
    ratio = ar_ / (c0 * azz)
    res['amp_ratio_ref_over_zemax_at_rho'] = {str(r): float(np.median(ratio[np.abs(rho - r) < 0.02])) for r in (0.5, 0.7, 0.9, 0.97)}
    dph = np.angle(pr[good] * np.exp(-1j * 2 * np.pi * wz_g[good]))
    w = ar_ ** 2
    dph = np.angle(np.exp(1j * (dph - np.angle(np.vdot(np.ones_like(w), w * np.exp(1j * dph))))))
    px_, py_ = FX[inside][good] / rz, FY[inside][good] / rz
    Z = np.column_stack([np.ones_like(rho), px_, py_, 2 * rho ** 2 - 1, 6 * rho ** 4 - 6 * rho ** 2 + 1])
    sw = np.sqrt(w)
    cf, *_ = np.linalg.lstsq(Z * sw[:, None], dph * sw, rcond=None)
    rem = dph - Z[:, :3] @ cf[:3]
    res['phase_diff_waves'] = {'rms_tilt_removed': float(np.sqrt((w * rem ** 2).sum() / w.sum()) / (2 * np.pi)),
                               'pv_tilt_removed': float(np.ptp(rem[w > 1e-3 * w.max()]) / (2 * np.pi)),
                               'defocus': float(cf[3] / (2 * np.pi)), 'spherical': float(cf[4] / (2 * np.pi))}
    # radial cuts for the plots
    bins = np.linspace(0, 1, 41)
    idx = np.digitize(rho, bins)
    rc = 0.5 * (bins[1:] + bins[:-1])
    a_cut_r = [float(np.median(ar_[idx == k] / ar_.max())) if np.any(idx == k) else np.nan for k in range(1, len(bins))]
    a_cut_z = [float(np.median(c0 * azz[idx == k] / ar_.max())) if np.any(idx == k) else np.nan for k in range(1, len(bins))]
    p_cut = [float(np.median(rem[idx == k]) / (2 * np.pi)) if np.any(idx == k) else np.nan for k in range(1, len(bins))]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.semilogy(rc, a_cut_r, label='A  reference (exact-eikonal) pupil amplitude')
    ax.semilogy(rc, a_cut_z, label='B  Zemax pupil amplitude (its rays)')
    ax.annotate('A', (rc[30], a_cut_r[30])); ax.annotate('B', (rc[34], a_cut_z[34]))
    ax.set_xlabel('pupil radius (direction cosine / pupil edge)'); ax.set_ylabel('amplitude (relative to reference peak)')
    ax.set_title(f'Design larch {label}: pupil amplitude, reference vs Zemax'); ax.grid(alpha=0.3, which='both'); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out, f'pupil_amp_{label}.png'), dpi=130); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(rc, p_cut, label='reference minus Zemax pupil phase (piston, tilt removed)')
    ax.set_xlabel('pupil radius (direction cosine / pupil edge)'); ax.set_ylabel('phase difference (waves)')
    ax.set_title(f'Design larch {label}: pupil phase difference'); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out, f'pupil_phase_{label}.png'), dpi=130); plt.close(fig)
    # (4) Zemax's pupil through our integral, on the Huygens window
    Ih, dh = RC.load('zemax', hf)
    nh = Ih.shape[0]
    xs = (np.arange(nh) - nh // 2) * dh
    a = np.sqrt(I[ok] * Ji[ok])
    ph = 2 * np.pi * W[ok]
    Lr, Mr = (L - Lc)[ok], (M - Mc)[ok]
    E = np.zeros((nh, nh), complex)
    ex_ = np.exp(1j * K * np.outer(Lr, xs))
    ey_ = np.exp(1j * K * np.outer(Mr, xs))
    wv = a * np.exp(1j * ph)
    E = (ey_ * wv[:, None]).T @ ex_
    Iz = np.abs(E) ** 2
    np.savez_compressed(os.path.join(out, f'psf_zemaxpupil_ourintegral_{label}.npz'), I=Iz.astype(np.float32), delta_um=dh * 1e6)
    pz = RC.profile(Iz, dh)
    ph_ = RC.profile(Ih, dh)
    prf = RC.profile(*RC.load('exact', ef))
    res['psf'] = {'zemax_huygens': ph_['out_12.7'], 'zemax_pupil_our_integral': pz['out_12.7'], 'reference': prf['out_12.7']}
    res['dB'] = {'zemax_huygens': ph_['dB'], 'zemax_pupil_our_integral': pz['dB'], 'reference': prf['dB']}
    # attribution in the RAY domain (Zemax's rays, our validated sum): the
    # reference pupil enters as a smooth correction on Zemax's rays -- its
    # amplitude ratio and its phase difference to Zemax, interpolated from the
    # reference's pupil grid to each ray
    gi = np.nonzero(inside)
    fxg, fyg = FX[gi][good], FY[gi][good]
    dgr = np.angle(pr[good] * np.exp(-1j * 2 * np.pi * wz_g[good]))
    dgr = dgr - np.angle(np.vdot(np.ones_like(w), w * np.exp(1j * dgr)))
    dgr = np.angle(np.exp(1j * dgr))
    rat = ar_ / (c0 * azz)
    d_ray = griddata(np.column_stack([fxg, fyg]), dgr, (Lr, Mr), method='linear')
    r_ray = griddata(np.column_stack([fxg, fyg]), rat, (Lr, Mr), method='linear')
    d_ray = np.where(np.isfinite(d_ray), d_ray, 0.0)
    r_ray = np.where(np.isfinite(r_ray), r_ray, np.nan)
    # outside the reference grid's interpolation hull (the last few % of the edge): nearest value
    if np.any(~np.isfinite(r_ray)):
        rn = griddata(np.column_stack([fxg, fyg]), rat, (Lr, Mr), method='nearest')
        r_ray = np.where(np.isfinite(r_ray), r_ray, rn)
    def psf(wvec):
        Eh = (ey_ * wvec[:, None]).T @ ex_
        return RC.profile(np.abs(Eh) ** 2, dh)['out_12.7']
    res['attribution_ray_domain'] = {
        'Zemax pupil (amp Z, phase Z)': psf(a * np.exp(1j * ph)),
        'amp ref, phase Z': psf(a * r_ray * np.exp(1j * ph)),
        'amp Z, phase ref': psf(a * np.exp(1j * (ph + d_ray))),
        'reference pupil (amp ref, phase ref)': psf(a * r_ray * np.exp(1j * (ph + d_ray))),
    }
    json.dump(res, open(os.path.join(out, f'pupil_compare_{label}.json'), 'w'), indent=1, default=float)
    print(json.dumps({k: v for k, v in res.items() if k not in ('stop_amp_x_mm', 'stop_amp')}, indent=1, default=float))


if __name__ == '__main__':
    main()
