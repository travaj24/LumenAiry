"""What the resampler's guard costs, now that every read is judged on its own
targets by the local estimator.

  kernel   N = 4096 (and 2048): prepare with and without the guard's state
           (``record=False``), one grid read of the whole N x N target grid
           and one pointwise read of N^2 random targets, each with and
           without its judgement; best of three wall times each, and the
           guard's share ``with / without - 1``.
  maslov   one apply_real_lens_maslov call (quadrature, N = 256 and 512):
           the number of reads of its input spline and the time spent in
           the guard (state build + every judgement) against the call.

usage: python measure_guard_cost.py [OUT_JSON]   (cwd = the tree)
"""
import json
import os
import sys
import time
import warnings

import numpy as np


def _field(n):
    x = (np.arange(n) - n / 2) / n
    X, Y = np.meshgrid(x, x)
    return (np.exp(-(X ** 2 + Y ** 2) / 0.12) * np.exp(1j * 40.0 * X)
            ).astype(np.complex128)


REPEATS = 3


def _best(fn):
    """Best of :data:`REPEATS` wall times of ``fn()`` (and its last result):
    the host is shared, so the minimum is the cost of the work itself."""
    best, r = float('inf'), None
    for _ in range(REPEATS):
        t = time.perf_counter()
        r = fn()
        best = min(best, time.perf_counter() - t)
    return best, r


def kernel(FR):
    out = []
    rng = np.random.default_rng(1)
    for n in (2048, 4096):
        F = _field(n)
        row = {'N': n}
        row['prepare_with_guard_s'], fs = _best(
            lambda: FR.prepare_field_spline(F, dx=1.0,
                                            on_undersampled='ignore'))
        row['prepare_without_s'], fs0 = _best(
            lambda: FR.prepare_field_spline(F, dx=1.0, record=False))
        ax = np.arange(n) * 0.997 + 0.37
        for name, f in (('grid_read_with_guard_s', fs),
                        ('grid_read_without_s', fs0)):
            row[name], _z = _best(
                lambda f=f: FR.sample_field_spline_grid(f, ax, ax))
            del _z
        rr = rng.uniform(0, n - 1, n * n)
        cc = rng.uniform(0, n - 1, n * n)
        for name, f in (('point_read_with_guard_s', fs),
                        ('point_read_without_s', fs0)):
            row[name], _z = _best(
                lambda f=f: FR.sample_field_spline_index(f, rr, cc))
            del _z
        for op in ('prepare', 'grid_read', 'point_read'):
            row[op + '_guard_share'] = (
                row[op + '_with_guard_s'] / row[op + '_without_s'] - 1.0)
        row['cells'] = fs.base.get('cells')
        out.append(row)
        print(row, flush=True)
    return out


def maslov(FR):
    import lumenairy as la
    out = []
    LAM = 1e-6
    for n in (256, 512):
        dx = 6e-6 * 256 / n
        x = (np.arange(n) - n / 2) * dx
        X, Y = np.meshgrid(x, x)
        E = np.exp(-(X ** 2 + Y ** 2) / (0.15 * n * dx) ** 2).astype(complex)
        presc = la.make_singlet(R1=0.03, R2=-0.03, d=2e-3, glass='N-BK7',
                                aperture=0.8 * n * dx)
        acc = {'judge_s': 0.0, 'reads': 0, 'state_s': 0.0}
        oj, ol = FR._judge_targets, FR._local_state

        def judge(fs, st):
            t = time.perf_counter()
            r = oj(fs, st)
            acc['judge_s'] += time.perf_counter() - t
            acc['reads'] += 1
            return r

        def state(*a, **k):
            t = time.perf_counter()
            r = ol(*a, **k)
            acc['state_s'] += time.perf_counter() - t
            return r
        FR._judge_targets, FR._local_state = judge, state
        try:
            t = time.perf_counter()
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                la.apply_real_lens_maslov(E, prescription=presc,
                                          wavelength=LAM, dx=dx,
                                          integration_method='quadrature',
                                          on_power_gain='ignore')
            total = time.perf_counter() - t
        finally:
            FR._judge_targets, FR._local_state = oj, ol
        row = {'N': n, 'call_s': total, **acc,
               'guard_share': (acc['judge_s'] + acc['state_s']) / total}
        out.append(row)
        print(row, flush=True)
    return out


def main(out_json):
    sys.path.insert(0, os.getcwd())
    from lumenairy._math import field_resample as FR
    res = {'kernel': kernel(FR), 'maslov': maslov(FR)}
    with open(out_json, 'w', encoding='ascii') as f:
        json.dump(res, f, indent=1)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        'results_guard_cost.json'))
