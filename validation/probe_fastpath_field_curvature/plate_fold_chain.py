"""Consequence of the folded substrate for the production chain's focus tiles:
apply the plate's missing phase k t (sqrt(n^2 - s^2) - sqrt(1 - s^2)/n)
(minus its chief-ray constant) to a chain tile's angular spectrum and report
power outside r, FWHM and peak, at the design plane and through focus.

usage: python plate_fold_chain.py <label=tile.npz> ...
"""
import json
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import d_larch_ref_compare as RC  # noqa: E402

LAM = 1.31e-6; K = 2 * np.pi / LAM; N = 1.503582905; T = 0.5e-3


def fwhm(I, dx):
    iy, ix = np.unravel_index(np.argmax(I), I.shape)
    row = I[iy, :] / I[iy, ix]
    above = np.nonzero(row >= 0.5)[0]
    return (above[-1] - above[0] + 1) * dx * 1e6


for arg in sys.argv[1:]:
    lab, tf = arg.split('=', 1)
    d = np.load(tf); m = json.loads(str(d['meta']))
    F = np.asarray(d['fine'], complex); dxo = float(m.get('dxo', 2e-7)); n = F.shape[0]
    f = np.fft.fftfreq(n, dxo) * LAM
    FX, FY = np.meshgrid(f, f)
    Pp = np.fft.fft2(F)
    a = np.abs(Pp); w = a ** 2
    Lc = float((w * FX).sum() / w.sum()); Mc = float((w * FY).sum() / w.sum())   # tile carries the chief tilt? use centroid
    s2 = FX ** 2 + FY ** 2
    ph = K * T * (np.sqrt(np.clip(N ** 2 - s2, 0, None)) - np.sqrt(np.clip(1 - s2, 0, None)) / N)
    ph -= K * T * (np.sqrt(N ** 2 - (Lc ** 2 + Mc ** 2)) - np.sqrt(1 - (Lc ** 2 + Mc ** 2)) / N)
    out = {}
    for tag, P in (('folded (as run)', Pp), ('real plate', Pp * np.exp(1j * ph))):
        for dz in (0.0, -2e-6, -3.5e-6, -5e-6, +2e-6):
            prop = np.exp(1j * K * dz * np.sqrt(np.clip(1 - s2, 0, None)))
            E = np.fft.ifft2(P * prop)
            I = np.abs(E) ** 2
            p = RC.profile(I, dxo)
            key = p.get('out_80') or p.get('out_12.7')
            out[(tag, dz)] = (key[6], key[10], fwhm(I, dxo), I.max())
    pk0 = out[('folded (as run)', 0.0)][3]
    print(f'== {lab}  (tile centroid direction {Lc:+.4f}, {Mc:+.4f})')
    for (tag, dz), (o6, o10, fw, pk) in out.items():
        print(f'   {tag:16s} dz {dz*1e6:+5.1f} um: outside 6 um {o6:.4f} %  10 um {o10:.4f} %  FWHM {fw:.2f} um  peak {pk/pk0:.4f}')
