"""Chain tile against the (corrected) exact reference AT THE PUPIL, the way the
reference was compared with Zemax: both focus fields on the tile's own grid
(the reference by an exact DFT of its crop), the same window, FFT -> image-
space angular spectrum; amplitude ratio (chain / reference, one scale fitted)
at 0.5 / 0.7 / 0.9 / 0.97 of the pupil radius, phase difference (power-
weighted, piston and tilt removed) rms, Zernike defocus and spherical.

CPC_COARSE=1: use the chain's COARSE tile (1024 x 2 um, 2.05 mm: ~360 pupil bins
per radius instead of ~37) and the reference's wide crop (crop_wide, from
D_LARCH_REF_WIDE_HALF), so the pupil EDGE is resolved.

usage: python chain_pupil_compare.py <out.json> <label>|<tile.npz>|<ref.npz> ...
"""
import json
import os
import sys

import numpy as np

LAM = 1.31e-6
NA = 0.23382


def one(label, tf, ef):
    d = np.load(tf)
    m = json.loads(str(d['meta']))
    coarse = os.environ.get('CPC_COARSE') == '1'
    T = np.asarray(d['coarse' if coarse else 'fine'], complex)
    dxo = 2e-6 if coarse else float(m.get('dxo', 2e-7))
    cen = m['centre_coarse' if coarse else 'centre_fine']
    no = T.shape[0]
    xt = cen[0] + (np.arange(no) - no // 2) * dxo
    yt = cen[1] + (np.arange(no) - no // 2) * dxo
    ex = np.load(ef, allow_pickle=True)
    Ec = np.asarray(ex['crop_wide' if coarse else 'crop_design'], complex)
    dxe = float(ex['dx'])
    cc = ex['crop_centre_xy']
    ne = Ec.shape[0]
    Af = np.fft.fft2(Ec)
    f = np.fft.fftfreq(ne, dxe)
    Gy = np.exp(2j * np.pi * np.outer(yt - (cc[1] - ne // 2 * dxe), f))
    Gx = np.exp(2j * np.pi * np.outer(xt - (cc[0] - ne // 2 * dxe), f))
    R = Gy @ Af @ Gx.T / (ne * ne)
    Pt = np.fft.fftshift(np.fft.fft2(T))
    Pr = np.fft.fftshift(np.fft.fft2(R))
    fs = np.fft.fftshift(np.fft.fftfreq(no, dxo)) * LAM
    FX, FY = np.meshgrid(fs, fs)
    a = np.abs(Pr)
    j, i = np.unravel_index(np.argmax(a), a.shape)
    w = a ** 2
    Lc = float((w * FX).sum() / w.sum())
    Mc = float((w * FY).sum() / w.sum())
    rho = np.hypot(FX - Lc, FY - Mc) / NA
    ins = (rho <= 0.97) & (a > 1e-3 * a.max())
    c0 = np.sum(np.abs(Pt[ins]) * a[ins]) / np.sum(a[ins] ** 2)
    ratio = np.abs(Pt) / (c0 * np.maximum(a, 1e-300))
    amp = {str(r): float(np.median(ratio[ins & (np.abs(rho - r) < 0.03)])) for r in (0.0, 0.5, 0.7, 0.9, 0.97)
           if np.any(ins & (np.abs(rho - r) < 0.03))}
    dph = np.angle(Pt[ins] * np.conj(Pr[ins]))
    ww = w[ins]
    dph = np.angle(np.exp(1j * (dph - np.angle(np.sum(ww * np.exp(1j * dph))))))
    px_, py_ = (FX[ins] - Lc) / NA, (FY[ins] - Mc) / NA
    rr = rho[ins]
    Z = np.column_stack([np.ones_like(rr), px_, py_, 2 * rr ** 2 - 1, 6 * rr ** 4 - 6 * rr ** 2 + 1])
    sw = np.sqrt(ww)
    cf, *_ = np.linalg.lstsq(Z * sw[:, None], dph * sw, rcond=None)
    rem = dph - Z[:, :3] @ cf[:3]
    out = dict(label=label, amp_ratio_chain_over_ref=amp,
               phase_rms_tilt_removed_waves=float(np.sqrt(np.sum(ww * rem ** 2) / ww.sum()) / (2 * np.pi)),
               defocus_waves=float(cf[3] / (2 * np.pi)), spherical_waves=float(cf[4] / (2 * np.pi)),
               pupil_bins_per_radius=float(NA / (LAM / (no * dxo))))
    print('%-28s amp ratio %s | phase rms %.4f defocus %+.4f spherical %+.4f wave (%.0f bins/radius)' % (
        label, {k: round(v, 4) for k, v in amp.items()}, out['phase_rms_tilt_removed_waves'], out['defocus_waves'],
        out['spherical_waves'], out['pupil_bins_per_radius']))
    return out


def main():
    res = [one(*a.split('|')) for a in sys.argv[2:]]
    json.dump(res, open(sys.argv[1], 'w'), indent=1)


if __name__ == '__main__':
    main()
