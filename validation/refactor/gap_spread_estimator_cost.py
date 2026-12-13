"""Gap guards: cost of the envelope-spread estimator (the 99.9 % spectral radius) at large grids, and agreement
of the banded implementation with the full-sort definition.

For each N: an aberrated Gaussian envelope (W40 waves of (r/w)^4) on N x N at pitch dx; the library's banded
estimator (carrier._gap_envelope_angular_spread) is timed and its PEAK allocation measured (tracemalloc), next to
the old full-sort definition (one argsort of the whole spectrum) where that is affordable, and next to a model
of the peak (one complex FFT output + band temporaries).  The run refuses any size whose estimated peak (input
envelope + estimator) exceeds the cap; such sizes are ESTIMATED from the model instead.

usage: python gap_spread_estimator_cost.py <out_json> [N list, default 1024,4096,4160,8192,16384,28672]
       [cap_GB, default 30]
"""
import json
import sys
import time
import tracemalloc

import numpy as np

from lumenairy.propagators import carrier as CR

OUT = sys.argv[1]
NS = [int(v) for v in (sys.argv[2].split(',') if len(sys.argv) > 2 else '1024,4096,4160,8192,16384,28672'.split(','))]
CAP = float(sys.argv[3]) if len(sys.argv) > 3 else 30.0
LAM, DX, W, W40 = 1.31e-6, 4e-6, 2e-3, 5.0


def full_sort(E, dx, wl):
    P = np.abs(np.fft.fft2(E)) ** 2
    ny, nx = E.shape
    fy, fx = np.fft.fftfreq(ny, d=dx), np.fft.fftfreq(nx, d=dx)
    s = wl * np.sqrt(fx[None, :] ** 2 + fy[:, None] ** 2)
    o = np.argsort(s.ravel())
    c = np.cumsum(P.ravel()[o]) / P.sum()
    return float(s.ravel()[o[min(int(np.searchsorted(c, 0.999)), o.size - 1)]])


def model_gb(n, itemsize=16, rows=128):
    """Peak extra memory of the banded estimator: the FFT output (ONE complex copy, built band by band) plus
    band-sized temporaries (two complex column bands during the in-place column pass; a few float64 row bands
    during the histogram passes)."""
    return (n * n * itemsize + 2 * rows * n * itemsize + 8 * rows * n * 8) / 2 ** 30


rows = []
for n in NS:
    env_gb = n * n * 16 / 2 ** 30
    est = model_gb(n)
    row = dict(N=n, envelope_GB=env_gb, model_extra_GB=est)
    if env_gb + est > CAP:
        row['skipped'] = 'estimated %.1f GB (envelope %.1f + estimator %.1f) above the %.0f GB cap' % (
            env_gb + est, env_gb, est, CAP)
        rows.append(row)
        print(n, row['skipped'], flush=True)
        continue
    x = (np.arange(n) - n // 2) * DX
    env = np.empty((n, n), dtype=np.complex128)     # built in row bands: no full-size temporaries
    for r0 in range(0, n, 256):
        r2 = x[None, :] ** 2 + x[r0:r0 + 256, None] ** 2
        env[r0:r0 + 256] = np.exp(-r2 / W ** 2) * np.exp(2j * np.pi * W40 * (r2 / W ** 2) ** 2)
    del r2
    tracemalloc.start()
    t0 = time.perf_counter()
    th, frac, spec = CR._gap_envelope_angular_spread(env, DX, LAM, return_kind=True)
    t = time.perf_counter() - t0
    peak = tracemalloc.get_traced_memory()[1] / 2 ** 30
    tracemalloc.stop()
    row.update(theta=th, frac=frac, spectral=spec, t_s=t, peak_GB=peak)
    if n <= 8192:
        tracemalloc.start()
        t0 = time.perf_counter()
        th_ref = full_sort(env, DX, LAM)
        row['full_sort_t_s'] = time.perf_counter() - t0
        row['full_sort_peak_GB'] = tracemalloc.get_traced_memory()[1] / 2 ** 30
        tracemalloc.stop()
        row['full_sort_theta'] = th_ref
        row['agree'] = bool(th == th_ref)
    rows.append(row)
    print('N %5d: theta %.6f frac %.4f | banded %.2f s, peak %.2f GB (model %.2f GB) | full sort %s' % (
        n, th, frac, t, peak, est,
        ('%.2f s, %.2f GB, theta %.6f, equal %s' % (row['full_sort_t_s'], row['full_sort_peak_GB'], row['full_sort_theta'],
                                                    row['agree'])) if 'full_sort_theta' in row else '-'), flush=True)
    del env
with open(OUT, 'w') as fh:
    json.dump(rows, fh, indent=1)
