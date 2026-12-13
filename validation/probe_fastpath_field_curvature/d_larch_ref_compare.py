"""Design-larch single-emitter spot profiles from several sources on one footing:
the chain's spot-centred tile, the collimated-start and the point-source-start
stopped exact-eikonal references (any ray count / grid), and the Zemax
Huygens PSF (+-12.8 um window).  For each: power OUTSIDE r as a percentage of
the power inside R_ref (12.7 um -- the Zemax window -- and 80 um where the
source reaches it), and the azimuthal-mean intensity in dB re peak at
r = 3 ... 40 um.  Spot centre = intensity centroid within 5 um of the peak.

usage: python d_larch_ref_compare.py <label=kind:path> ...   kind in tile, exact, exact16, zemax
"""
import json
import sys

import numpy as np

RADII = (3, 5, 6, 8, 10, 12.7, 20, 30, 40)


def upsample(E, f):
    n = E.shape[0]
    F = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(E)))
    m = n * f
    G = np.zeros((m, m), complex)
    s = (m - n) // 2
    G[s:s + n, s:s + n] = F
    return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(G))) * f * f


def load(kind, path):
    z = np.load(path, allow_pickle=True)
    if kind == 'tile':
        meta = json.loads(str(z['meta']))
        return np.abs(z['fine'].astype(complex)) ** 2, float(meta.get('dxo', 2e-7))
    if kind in ('exact', 'exact16'):
        f = 16 if kind == 'exact16' else 8
        return np.abs(upsample(z['crop_design'], f)) ** 2, float(z['dx']) / f
    if kind == 'zemax':
        return np.asarray(z['I'], float), float(z['delta_um']) * 1e-6
    raise SystemExit(kind)


def profile(I, dx):
    n = I.shape[0]
    iy, ix = np.unravel_index(np.argmax(I), I.shape)
    c = np.arange(n) * dx
    X, Y = np.meshgrid(c, c)
    m0 = (X - c[ix]) ** 2 + (Y - c[iy]) ** 2 < (5e-6) ** 2
    x0 = (I[m0] * X[m0]).sum() / I[m0].sum()
    y0 = (I[m0] * Y[m0]).sum() / I[m0].sum()
    R = np.hypot(X - x0, Y - y0)
    room = min(x0, y0, c[-1] - x0, c[-1] - y0)
    pk = I.max()
    out = {'room_um': room * 1e6}
    for rref in (12.7, 80.0):
        if rref * 1e-6 > room:
            continue
        P = I[R < rref * 1e-6].sum()
        out['out_%g' % rref] = {r: 100.0 * (1 - I[R < r * 1e-6].sum() / P) for r in RADII if r < rref}
    out['dB'] = {r: float(10 * np.log10(max(I[np.abs(R - r * 1e-6) <= 0.25e-6].mean() / pk, 1e-30)))
                 for r in RADII if r * 1e-6 < room}
    return out


def main():
    rows = {}
    for arg in sys.argv[1:]:
        label, rest = arg.split('=', 1)
        kind, path = rest.split(':', 1)
        rows[label] = profile(*load(kind, path))
    for rref in (12.7, 80.0):
        print(f"\npower outside r, % of power inside {rref:g} um:")
        print('   ' + ' '.join(f"{'r' + format(r, 'g'):>8s}" for r in RADII if r < rref) + '   source')
        for label, p in rows.items():
            q = p.get('out_%g' % rref)
            if q:
                print('   ' + ' '.join(f"{q[r]:8.4f}" for r in RADII if r < rref) + f'   {label}')
    print("\nazimuthal-mean intensity, dB re peak:")
    print('   ' + ' '.join(f"{'r' + format(r, 'g'):>7s}" for r in RADII) + '   source')
    for label, p in rows.items():
        print('   ' + ' '.join(f"{p['dB'].get(r, float('nan')):7.2f}" for r in RADII) + f'   {label}')


if __name__ == '__main__':
    main()
