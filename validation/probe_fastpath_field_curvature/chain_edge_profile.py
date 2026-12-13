"""Pupil-edge profile of chain tiles (coarse tile: 1024 x 2 um, ~366 bins per
pupil radius): azimuthal-median amplitude of the image-space angular spectrum
at 0.90 ... 1.05 of the pupil radius (centre = 1) and the fraction of the
spectral power beyond 1.00 / 1.02 / 1.05 of the radius.  The pupil centre is
the spectrum's power centroid; the radius NA_EDGE (default 0.23391, the
aperture map's on-axis edge).  Optional: a reference (crop_wide) on the same
window for comparison.

usage: python chain_edge_profile.py <label>|<tile.npz>[|<ref.npz>] ...
"""
import json
import os
import sys

import numpy as np

LAM = 1.31e-6
NA = float(os.environ.get('NA_EDGE', '0.23391'))
RS = (0.90, 0.95, 0.97, 0.98, 0.99, 1.00, 1.01, 1.02, 1.03, 1.05)


def spectrum_tile(tf):
    d = np.load(tf)
    m = json.loads(str(d['meta']))
    T = np.asarray(d['coarse'], complex)
    no = T.shape[0]
    cen = m['centre_coarse']
    xt = cen[0] + (np.arange(no) - no // 2) * 2e-6
    yt = cen[1] + (np.arange(no) - no // 2) * 2e-6
    return np.abs(np.fft.fftshift(np.fft.fft2(T))) ** 2, xt, yt


def spectrum_ref(ef, xt, yt):
    ex = np.load(ef, allow_pickle=True)
    Ec = np.asarray(ex['crop_wide'], complex)
    dxe = float(ex['dx'])
    cc = ex['crop_centre_xy']
    ne = Ec.shape[0]
    Af = np.fft.fft2(Ec)
    f = np.fft.fftfreq(ne, dxe)
    R = (np.exp(2j * np.pi * np.outer(yt - (cc[1] - ne // 2 * dxe), f)) @ Af
         @ np.exp(2j * np.pi * np.outer(xt - (cc[0] - ne // 2 * dxe), f)).T) / (ne * ne)
    return np.abs(np.fft.fftshift(np.fft.fft2(R))) ** 2


def profile(P, no):
    fs = np.fft.fftshift(np.fft.fftfreq(no, 2e-6)) * LAM
    FX, FY = np.meshgrid(fs, fs)
    Lc = float((P * FX).sum() / P.sum())
    Mc = float((P * FY).sum() / P.sum())
    rho = np.hypot(FX - Lc, FY - Mc) / NA
    a = np.sqrt(P)
    a0 = np.median(a[rho < 0.03])
    amp = {r: float(np.median(a[np.abs(rho - r) < 0.004]) / a0) for r in RS}
    tot = P.sum()
    beyond = {b: float(P[rho > b].sum() / tot) for b in (1.00, 1.02, 1.05)}
    return amp, beyond


def main():
    for arg in sys.argv[1:]:
        parts = arg.split('|')
        P, xt, yt = spectrum_tile(parts[1])
        rows = [('chain', P)]
        if len(parts) > 2:
            rows.append(('reference', spectrum_ref(parts[2], xt, yt)))
        for nm, PP in rows:
            amp, beyond = profile(PP, PP.shape[0])
            print('%-30s %-9s amp ' % (parts[0], nm) + ' '.join('%.2f:%.4f' % (r, amp[r]) for r in RS)
                  + ' | beyond 1.00 %.2e 1.02 %.2e 1.05 %.2e' % (beyond[1.0], beyond[1.02], beyond[1.05]))


if __name__ == '__main__':
    main()
