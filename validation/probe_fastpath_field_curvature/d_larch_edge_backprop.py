"""Edge walk, first two traced calls (the flat N-SF1 block g0 and the doublet
g1's input): each hooked field propagated EXACTLY back to the DOE plane (the
stop plane) -- air and the glass block as exact angular-spectrum slabs -- and
its edge width measured there.  An exact transport returns the stop's own edge
(~1 pixel after the runner's 2x decimation); a widening locates the leg or the
element that softens it.

usage: python d_larch_edge_backprop.py <edge_walk_fields_v3.npz>
"""
import json
import sys
import numpy as np
import d_larch_edge_walk as W


LAM = 1.31e-6
N_SF1 = 1.687219932          # N-SF1 at 1.31 um (runner table; equals Zemax to 1e-10, report 11.21)
z = np.load(sys.argv[1])
meta = json.loads(str(z['meta']))
kw = json.loads(str(z['kw01']))


def slab(E, dx, legs):
    n = E.shape[0]
    P = np.zeros((2 * n, 2 * n), complex)
    P[n // 2:n // 2 + n, n // 2:n // 2 + n] = E
    f = np.fft.fftfreq(2 * n, dx)
    F2 = f[None, :] ** 2 + f[:, None] ** 2
    ph = np.zeros_like(F2)
    for t, nn in legs:
        ph += t * np.sqrt(np.maximum(nn * nn / LAM ** 2 - F2, 0))
    return np.fft.ifft2(np.fft.fft2(P) * np.exp(2j * np.pi * ph))[n // 2:n // 2 + n, n // 2:n // 2 + n]


cases = [('call 0 input  (after air 11.5 mm)', 'cin0', 0, [(-0.0115, 1.0)]),
         ('call 0 output (after the 25.4 mm block)', 'cout0', 0, [(-0.0254, N_SF1), (-0.0115, 1.0)]),
         ('call 1 input  (after a further 11.5 mm air)', 'cin1', 1, [(-0.0115, 1.0), (-0.0254, N_SF1), (-0.0115, 1.0)])]
for lab, key, ci, legs in cases:
    E = np.asarray(z[key], complex)
    dx, org = meta[ci]['dx'], meta[ci]['origin']
    R = float(kw[ci]['carrier'])
    x = (np.arange(E.shape[0]) - E.shape[0] / 2) * dx + org[0]
    X, Y = np.meshgrid(x, x)
    for sgn in (0, +1, -1):
        Ef = E * np.exp(sgn * 1j * np.pi * (X ** 2 + Y ** 2) / (LAM * R)) if sgn else E
        Eb = slab(Ef, dx, legs)
        p = W.edge_profile(Eb, dx, org)
        print(f'{lab}: back at the DOE plane (carrier phase {sgn:+d}, R {R:.0f} m): edge r {p["edge_radius_um"]:.1f} um, '
              f'width {p["width_um"]:.1f} um ({100*p["width_frac"]:.2f} %)', flush=True)
        if not sgn:
            p0 = W.edge_profile(E, dx, org)
            print(f'      (at its own plane: width {p0["width_um"]:.1f} um)')
