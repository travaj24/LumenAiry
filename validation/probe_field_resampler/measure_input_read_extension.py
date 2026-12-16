"""The input read's extension beyond the grid: 'zero' against 'linear', for
targets INSIDE the sampled extent, against the analytic field.

The element input read (order 5, no reference) is the kernel's spline of the
input grid.  With ``extend='zero'`` the prefilter sees a step at a grid edge
the field is bright at, and the quintic rings in the last intervals (1.12 of
the edge value half a sample in).  ``extend='linear'`` continues the field by
its odd reflection about the edge sample, which reproduces a locally linear
field exactly.  This script measures both on fields that are bright at the
grid edge:

  plane wave, tilt 0, 0.3 and 1.0 rad/px (along x and, at 0.6 of it, y);
  a Gaussian truncated at 0.3 of peak at the edge midpoints;
  a curved field (quadratic phase, 0.6 rad/px at the edge midpoints, under a
  Gaussian 0.5 of peak there).

Targets: uniform random over the sampled extent [0, n - 1] in both axes.
Reported per field and extension: relative L2 error and power deficit over
all targets and over the EDGE BAND (targets within 3 samples of an edge),
the guard's prediction (deficit over all targets; relative L2 and deficit
for the band targets alone, judged as their own sampling) and its verdict,
and the superposition residual of two of the fields.  Central-row cuts near the +x edge are kept in the JSON.

Usage:  python measure_input_read_extension.py [OUT_JSON]
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..')))

from lumenairy._math import field_resample as FR  # noqa: E402

N = 96
ORDER = 5
NT = 60000
BAND = 3.0


def fields(n):
    c = (n - 1) / 2.0

    def plane(t):
        return lambda x, y: np.exp(1j * t * (x + 0.6 * y))

    w_tr = c / math.sqrt(-math.log(0.3))
    w_cu = c / math.sqrt(-math.log(0.5))
    a_cu = 0.6 / (2.0 * c)

    def trunc(x, y):
        return np.exp(-((x - c) ** 2 + (y - c) ** 2) / w_tr ** 2) + 0j

    def curved(x, y):
        r2 = (x - c) ** 2 + (y - c) ** 2
        return np.exp(-r2 / w_cu ** 2) * np.exp(1j * a_cu * r2)
    return {'plane_0.0': plane(0.0), 'plane_0.3': plane(0.3),
            'plane_1.0': plane(1.0), 'gauss_trunc_0.3': trunc,
            'curved_0.6': curved}


def read(F, r, c, extend):
    fs = FR.prepare_field_spline(F, dx=1.0, order=ORDER, extend=extend,
                                 on_undersampled='ignore')
    z = FR.sample_field_spline_index(fs, r, c)
    return z, dict(fs.report)


def predicted(F, r, c, extend):
    # the guard's prediction for exactly these targets (its first sampling)
    return read(F, r, c, extend)[1]


def scores(z, ex, sel):
    p_t = float(np.sum(np.abs(ex[sel]) ** 2))
    return {'rel_l2': float(np.linalg.norm(z[sel] - ex[sel]) / math.sqrt(p_t)),
            'deficit': 1.0 - float(np.sum(np.abs(z[sel]) ** 2)) / p_t,
            'n': int(sel.sum())}


def main(out_json):
    n = N
    rng = np.random.default_rng(11)
    r = rng.uniform(0.0, n - 1.0, NT)
    c = rng.uniform(0.0, n - 1.0, NT)
    dist = np.minimum.reduce([r, n - 1.0 - r, c, n - 1.0 - c])
    band = dist <= BAND
    every = np.ones_like(band)
    k = np.arange(n, dtype=float)
    X, Y = np.meshgrid(k, k)
    cut_c = np.linspace(n - 1 - 6.0, n - 1.0, 121)
    cut_r = np.full_like(cut_c, (n - 1) / 2.0 + 0.37)
    res = {'n': n, 'order': ORDER, 'targets': NT, 'band': BAND, 'rows': []}
    fl = fields(n)
    for name, fn in fl.items():
        F = fn(X, Y)
        ex = fn(c, r)
        ex_cut = fn(cut_c, cut_r)
        row = {'field': name, 'edge_level': float(np.max(np.abs(F[:, -1])))}
        for extend in ('zero', 'linear'):
            z, rep = read(F, r, c, extend)
            zc, _ = read(F, cut_r, cut_c, extend)
            pb = predicted(F, r[band], c[band], extend)
            row[extend] = {'all': scores(z, ex, every),
                           'band': scores(z, ex, band),
                           'interior': scores(z, ex, ~band),
                           'predicted_deficit': rep.get('deficit'),
                           'predicted_rel_l2': rep.get('rel_l2'),
                           'predicted_band_deficit': pb.get('deficit'),
                           'predicted_band_rel_l2': pb.get('rel_l2'),
                           'refused_all': bool(rep.get('deficit', 0.0)
                                               > FR.DEFICIT_BAR),
                           'cut_abs': np.abs(zc).tolist(),
                           'cut_err': np.abs(zc - ex_cut).tolist()}
        row['cut_x'] = cut_c.tolist()
        row['cut_exact_abs'] = np.abs(ex_cut).tolist()
        res['rows'].append(row)
    F1 = fl['plane_1.0'](X, Y)
    F2 = 0.7 * fl['curved_0.6'](X, Y)
    for extend in ('zero', 'linear'):
        a = read(F1 + F2, r, c, extend)[0]
        b = read(F1, r, c, extend)[0]
        d = read(F2, r, c, extend)[0]
        res['superposition_' + extend] = float(np.linalg.norm(a - b - d)
                                               / np.linalg.norm(a))
    with open(out_json, 'w') as f:
        json.dump(res, f, indent=1)
    lines = [f"input read extension, order {ORDER}, n {n}, {NT} targets "
             f"inside the sampled extent; band = within {BAND:g} samples of "
             f"an edge",
             f"{'field':18s} {'ext':6s} {'relL2 all':>10s} {'relL2 band':>10s}"
             f" {'relL2 int':>10s} {'def all':>10s} {'def band':>10s}"
             f" {'def int':>10s} {'pred def':>10s} {'pred bandL2':>11s}"
             f" {'pred bandD':>10s} {'refused':>7s}"]
    for row in res['rows']:
        for extend in ('zero', 'linear'):
            q = row[extend]
            lines.append(
                f"{row['field']:18s} {extend:6s} {q['all']['rel_l2']:10.3e} "
                f"{q['band']['rel_l2']:10.3e} {q['interior']['rel_l2']:10.3e} "
                f"{q['all']['deficit']:10.3e} {q['band']['deficit']:10.3e} "
                f"{q['interior']['deficit']:10.3e} "
                f"{q['predicted_deficit']:10.3e} "
                f"{q['predicted_band_rel_l2']:11.3e} "
                f"{q['predicted_band_deficit']:10.3e} "
                f"{str(q['refused_all']):>7s}")
    for extend in ('zero', 'linear'):
        lines.append(f"superposition ({extend}): "
                     f"{res['superposition_' + extend]:.2e}")
    txt = '\n'.join(lines)
    print(txt)
    with open(os.path.splitext(out_json)[0].replace('results_', 'summary_')
              + '.txt', 'w') as f:
        f.write(txt + '\n')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else
         os.path.join(HERE, 'results_input_read_extension.json'))
