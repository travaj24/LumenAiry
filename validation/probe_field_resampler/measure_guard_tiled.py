"""The resampler guard's TILED prediction (the report of a box larger than
512 x 512 samples) against the whole-box prediction and against measurement.

The fields of measure_guard_prediction.py, scaled to an N x N grid (features
in pixels scale with N / 128; tones keep their phase step per pixel), at the
spline orders 5, 3 and 1.  Columns: predicted relative L2 (tiled, whole
box), measured relative L2 at 20000 uniformly random targets at least 12
samples inside the grid edge, predicted power deficit (tiled, whole box),
measured deficit at the same targets, and the report's time (tiled, whole).

usage: python measure_guard_tiled.py [N] [outdir]     (cwd = the tree)
"""
import json
import math
import os
import sys
import time
import warnings

import numpy as np


def fields(n):
    s = n / 128.0
    c = n / 2.0
    yield 'AM 1+0.9cos(2.55n)', lambda x, y: (1 + 0.9 * np.cos(2.55 * x)) + 0j
    yield 'slow + 0.3 tone 2.6', (lambda x, y: np.exp(0.3j * x)
                                  + 0.3 * np.exp(2.6j * x))
    yield 'standing cos(1.96n)', lambda x, y: np.cos(1.96 * x) + 0j
    for st in (0.055, 0.64, 1.0, 1.25, 1.5):
        yield 'tone %.3g' % st, (lambda st: lambda x, y: np.exp(1j * st * x)
                                 + 0 * y)(st)
    for st in (0.5, 1.0, 1.5):
        yield 'tilted gauss %.1f' % st, (
            lambda st: lambda x, y: np.exp(-((x - c) ** 2 + (y - c) ** 2)
                                           / (25.0 * s) ** 2)
            * np.exp(1j * st * x))(st)
    for st in (0.5, 1.0, 1.5):
        yield 'curved gauss %.1f' % st, (
            lambda st: lambda x, y: np.exp(-((x - c) ** 2 + (y - c) ** 2)
                                           / (25.0 * s) ** 2)
            * np.exp(0.5j * st * ((x - c) ** 2 + (y - c) ** 2) / (25.0 * s)))(st)
    yield 'hard disc r30', lambda x, y: (((x - c) ** 2 + (y - c) ** 2)
                                         <= (30.0 * s) ** 2).astype(float) + 0j


def main():
    sys.path.insert(0, os.getcwd())
    warnings.simplefilter('ignore')
    from lumenairy._math import field_resample as FR
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
    od = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else \
        os.path.dirname(os.path.abspath(__file__))
    rng = np.random.default_rng(3)
    k = np.arange(n, dtype=float)
    X, Y = np.meshgrid(k, k)
    m = 12
    tr = rng.uniform(m, n - 1 - m, 20000)
    tc = rng.uniform(m, n - 1 - m, 20000)
    rows = []
    for order in (5, 3, 1):
        for name, fn in fields(n):
            E = fn(X, Y)
            t0 = time.perf_counter()
            rep = FR.residual_step_report(E, order)
            t_tiled = time.perf_counter() - t0
            t0 = time.perf_counter()
            whole = FR._spectral_prediction(E, order, np)
            t_whole = time.perf_counter() - t0
            fs = FR.prepare_field_spline(E, dx=1.0, order=order,
                                         on_undersampled='ignore',
                                         record=False)
            z = FR.sample_field_spline_index(fs, tr, tc)
            ex = fn(tc, tr)
            meas = float(np.linalg.norm(z - ex) / np.linalg.norm(ex))
            kept = float(np.sum(np.abs(z) ** 2) / np.sum(np.abs(ex) ** 2))
            rows.append({'field': name, 'order': order, 'n': n,
                         'tiled': bool(rep['tiled']),
                         'pred_tiled': rep['rel_l2'],
                         'pred_whole': whole['rel_l2'], 'measured': meas,
                         'deficit_tiled': rep['deficit'],
                         'deficit_whole': whole['deficit'],
                         'deficit_measured': 1.0 - kept,
                         't_report_tiled': t_tiled, 't_whole': t_whole})
            print('%s | %d | %.3e | %.3e | %.3e | %.3g | %.3e | %.3e | %.3e | '
                  '%.2f s | %.2f s' % (
                      name, order, rep['rel_l2'], whole['rel_l2'], meas,
                      rep['rel_l2'] / meas if meas > 0 else math.inf,
                      rep['deficit'], whole['deficit'], 1.0 - kept,
                      t_tiled, t_whole), flush=True)
    with open(os.path.join(od, 'results_guard_tiled_%d.json' % n), 'w') as f:
        json.dump(rows, f, indent=0)


if __name__ == '__main__':
    main()
