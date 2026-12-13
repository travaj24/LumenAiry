"""Gap guards: the focus-in-gap W_rms estimator on its bounded sub-lattice against the full-grid fit.

For N = 1024 / 2048 / 4096 (one physical beam on one physical span, so the pitch halves as N doubles and the
sub-lattice step k = ceil(N / 1024) is 1 / 2 / 4): Gaussian envelopes carrying spherical aberration, coma,
astigmatism and a mixed high-order wavefront (waves, in units of the 1/e^2 radius), plus pure defocus + tilt
(which must read ~0).  For each: carrier._envelope_wrms_waves with the default lattice and with
lattice_max=None (the full-grid fit), the time of each, and the PEAK allocation (tracemalloc).

usage: python gap_wrms_lattice.py <out_json> [N list, default 1024,2048,4096]
"""
import json
import sys
import time
import tracemalloc

import numpy as np

from lumenairy.propagators import carrier as CR

OUT = sys.argv[1]
NS = [int(v) for v in (sys.argv[2].split(',') if len(sys.argv) > 2 else '1024,2048,4096'.split(','))]
LAM, SPAN, W = 1.31e-6, 8e-3, 1.5e-3

CASES = {
    'spherical 0.05': lambda u, v: 0.05 * (u * u + v * v) ** 2,
    'spherical 0.5': lambda u, v: 0.5 * (u * u + v * v) ** 2,
    'coma 0.2': lambda u, v: 0.2 * (u * u + v * v) * u,
    'astig 0.3': lambda u, v: 0.3 * (u * u - v * v),
    'mixed 0.1': lambda u, v: 0.1 * ((u * u + v * v) ** 3 - 0.5 * u ** 3 * v + 0.3 * v ** 5),
    'defocus+tilt': lambda u, v: 0.8 * (u * u + v * v) + 0.5 * u,
}


def envelope(n, fn):
    dx = SPAN / n
    x = (np.arange(n) - n / 2) * dx
    E = np.empty((n, n), dtype=np.complex128)
    for r0 in range(0, n, 256):
        u = x[None, :] / W
        v = x[r0:r0 + 256, None] / W
        E[r0:r0 + 256] = np.exp(-(u * u + v * v)) * np.exp(2j * np.pi * fn(u, v))
    return E, dx


def timed(E, dx, **kw):
    tracemalloc.start()
    t0 = time.perf_counter()
    w = CR._envelope_wrms_waves(E, dx, LAM, **kw)
    t = time.perf_counter() - t0
    peak = tracemalloc.get_traced_memory()[1] / 2 ** 30
    tracemalloc.stop()
    return w, t, peak


rows = []
for n in NS:
    for name, fn in CASES.items():
        E, dx = envelope(n, fn)
        wl, tl, pl = timed(E, dx)
        wf, tf, pf = timed(E, dx, lattice_max=None)
        rel = abs(wl - wf) / wf if wf > 0 else float('nan')
        rows.append(dict(N=n, case=name, k=max(1, int(np.ceil(n / CR._WRMS_LATTICE_MAX))), wrms_lattice=wl,
                         wrms_full=wf, rel_diff=rel, abs_diff=abs(wl - wf), t_lattice_s=tl, t_full_s=tf,
                         peak_lattice_GB=pl, peak_full_GB=pf))
        print('N %4d %-14s lattice %.6f (%.2f s, %.3f GB) | full %.6f (%.2f s, %.3f GB) | rel %.2e abs %.1e' % (
            n, name, wl, tl, pl, wf, tf, pf, rel, abs(wl - wf)), flush=True)
        del E
with open(OUT, 'w') as fh:
    json.dump(rows, fh, indent=1)
