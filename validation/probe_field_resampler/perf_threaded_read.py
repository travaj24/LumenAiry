"""Does the shared resampler's pointwise read scale across threads?

One order-5 read of N^2 random targets (N = 4096: 16.8M) from a prepared
field spline (the Maslov input read's configuration: 'linear' extension),
once as a single call and then split into contiguous target chunks run on
1 / 2 / 4 / 8 threads, each chunk a call of the same sampler on the shared
prefiltered coefficients.  Reports wall time, peak traced memory
(tracemalloc) and whether every split result is bitwise equal to the single
call.  The guard is not part of the timed read (it is judged once, before).

usage: python perf_threaded_read.py [N] [OUT_JSON]   (cwd = the tree)
"""
import json
import os
import sys
import time
import tracemalloc
from concurrent.futures import ThreadPoolExecutor

import numpy as np


def main():
    sys.path.insert(0, os.getcwd())
    from lumenairy._math import field_resample as FR
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 4096
    out_json = sys.argv[2] if len(sys.argv) > 2 else None
    dx = 6e-3 / n
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    E = (np.exp(-(X ** 2 + Y ** 2) / 1.2e-3 ** 2)
         * np.exp(1j * 4.8e4 * X)).astype(np.complex128)
    del X, Y
    fs = FR.prepare_field_spline(E, dx=dx, x0=x[0], y0=x[0], extend='linear',
                                 on_undersampled='ignore')
    rng = np.random.default_rng(1)
    rr = rng.uniform(0.0, n - 1.0, n * n)
    cc = rng.uniform(0.0, n - 1.0, n * n)
    FR.sample_field_spline_index(fs, rr[:1000], cc[:1000])   # judge once
    res = {'N': n, 'targets': n * n, 'runs': []}
    tracemalloc.start()
    t0 = time.perf_counter()
    ref = FR._sample_index_raw(fs, rr, cc)
    t1 = time.perf_counter()
    res['single'] = {'seconds': t1 - t0,
                     'peak_MB': tracemalloc.get_traced_memory()[1] / 1e6}
    tracemalloc.stop()
    print('single call: %.2f s, %.0f MB' % (t1 - t0,
                                           res['single']['peak_MB']),
          flush=True)
    for nt in (1, 2, 4, 8):
        edges = np.linspace(0, rr.size, nt + 1).astype(np.int64)
        out = np.empty_like(ref)

        def work(i):
            a, b = edges[i], edges[i + 1]
            out[a:b] = FR._sample_index_raw(fs, rr[a:b], cc[a:b])
        tracemalloc.start()
        t0 = time.perf_counter()
        with ThreadPoolExecutor(nt) as ex:
            list(ex.map(work, range(nt)))
        t1 = time.perf_counter()
        peak = tracemalloc.get_traced_memory()[1] / 1e6
        tracemalloc.stop()
        eq = bool(np.array_equal(out, ref))
        res['runs'].append({'threads': nt, 'seconds': t1 - t0,
                            'peak_MB': peak, 'bitwise_equal': eq})
        print('%d threads: %.2f s (x%.2f), %.0f MB, bitwise equal %s'
              % (nt, t1 - t0, res['single']['seconds'] / (t1 - t0), peak, eq),
              flush=True)
    if out_json:
        with open(out_json, 'w', encoding='ascii') as f:
            json.dump(res, f, indent=1)


if __name__ == '__main__':
    main()
