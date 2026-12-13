"""Exact reference for the first free-space leg of the edge walk: the chain-A
field at the DOE plane, stopped exactly as the runner does (radius 9.722 mm,
area-weighted), [optionally Fourier-decimated 2x as the runner does],
propagated by the exact angular spectrum over the DOE -> g0 gap, edge width
measured with d_larch_edge_walk.edge_profile on the same 40.95 um grid as the
chain's first traced call.

usage: python d_larch_edge_first_leg.py <chainA.npz> <gap_m> <edge_walk_fields.npz>
"""
import json
import sys
import numpy as np
import d_larch_edge_walk as W

LAM = 1.31e-6
d = np.load(sys.argv[1])
env, dx = np.asarray(d['env'], complex), float(d['dx'])
gap = float(sys.argv[2])
n = env.shape[0]
xs = (np.arange(n) - n // 2) * dx
X, Y = np.meshgrid(xs, xs)
rr = np.hypot(X, Y)
STOP = 9.722e-3
A = (rr <= STOP).astype(float)
edge = np.abs(rr - STOP) <= 0.75 * dx
sub = (np.arange(16) + 0.5) / 16 - 0.5
SX, SY = np.meshgrid(sub, sub)
for j0, i0 in zip(*np.nonzero(edge)):
    A[j0, i0] = np.mean(np.hypot(xs[i0] + SX * dx, xs[j0] + SY * dx) <= STOP)
E0 = env * A
print('DOE plane, stopped (dx %.2f um):' % (dx * 1e6), W.edge_profile(E0, dx, (0, 0)))
for down in (1, 2):
    E = E0
    dd = dx
    if down == 2:
        m = n // 2
        Fk = np.fft.fftshift(np.fft.fft2(E))[n // 2 - m // 2:n // 2 + m // 2, n // 2 - m // 2:n // 2 + m // 2]
        E = np.fft.ifft2(np.fft.ifftshift(Fk)) / 4
        dd = 2 * dx
        print('  after 2x Fourier decimation:', W.edge_profile(E, dd, (0, 0)))
    N = E.shape[0]
    P = np.zeros((2 * N, 2 * N), complex)
    P[N // 2:N // 2 + N, N // 2:N // 2 + N] = E
    f = np.fft.fftfreq(2 * N, dd)
    F2 = f[None, :] ** 2 + f[:, None] ** 2
    H = np.exp(2j * np.pi * gap * np.sqrt(np.maximum(1 / LAM ** 2 - F2, 0)))
    Eg = np.fft.ifft2(np.fft.fft2(P) * H)[N // 2:N // 2 + N, N // 2:N // 2 + N]
    print('exact AS over %.3f mm (down %d, dx %.2f um):' % (gap * 1e3, down, dd * 1e6), W.edge_profile(Eg, dd, (0, 0)))
z = np.load(sys.argv[3])
meta = json.loads(str(z['meta']))
print('chain, first traced call input (dx %.2f um):' % (meta[0]['dx'] * 1e6), W.edge_profile(z['in0'], meta[0]['dx'], meta[0]['origin']))
