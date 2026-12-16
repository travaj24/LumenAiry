"""The resampler guard's PREDICTED relative L2 error against the MEASURED one.

For each field and spline order: the kernel's report ``rel_l2`` (the spectrum
of the residual weighted by the interpolant's tone error kernel), against the
interpolation error measured against the exact field at 20000 uniformly
random targets (offset-averaged, the quantity predicted) and on the
half-pixel lattice (the worst offset), both at least 12 samples from the grid
edge.  Fields (128 x 128, unit pitch): an amplitude-modulated grating, a strong
slow tone plus a weak fast one, a real standing wave, grid-filling tones,
tilted and curved Gaussians, a hard-edged disc, a flat field, and the coarse
output of the Maslov element on a grid-filling fixture (the exact reference
being the full-resolution call at the fine positions).

usage: python measure_guard_prediction.py [outdir]     (cwd = the tree)
"""
import json
import math
import os
import sys
import warnings

import numpy as np

N = 128


def fields():
    c = 64.0
    yield 'AM 1+0.9cos(2.55n)', lambda x, y: (1 + 0.9 * np.cos(2.55 * x)) + 0j
    yield 'slow + 0.3 tone 2.6', (lambda x, y: np.exp(0.3j * x)
                                  + 0.3 * np.exp(2.6j * x))
    yield 'standing cos(1.96n)', lambda x, y: np.cos(1.96 * x) + 0j
    # 0.055 / 0.64 / 1.25 rad per pixel: where a tone trips the relative L2
    # bar at orders 1 / 3 / 5
    for st in (0.055, 0.5, 0.64, 1.0, 1.25, 1.5, 2.0):
        yield 'tone %.3g' % st, (lambda st: lambda x, y: np.exp(1j * st * x)
                                 + 0 * y)(st)
    for st in (0.5, 1.0, 1.5, 2.0):
        yield 'tilted gauss %.1f' % st, (
            lambda st: lambda x, y: np.exp(-((x - c) ** 2 + (y - c) ** 2)
                                           / 25.0 ** 2)
            * np.exp(1j * st * x))(st)
    for st in (0.5, 1.0, 1.5):
        yield 'curved gauss %.1f' % st, (
            lambda st: lambda x, y: np.exp(-((x - c) ** 2 + (y - c) ** 2)
                                           / 25.0 ** 2)
            * np.exp(0.5j * st * ((x - c) ** 2 + (y - c) ** 2) / 25.0))(st)
    yield 'hard disc r30', lambda x, y: (((x - c) ** 2 + (y - c) ** 2)
                                         <= 30.0 ** 2).astype(float) + 0j
    yield 'flat', lambda x, y: np.ones(np.shape(x)) + 0j


def measure(FR, E, fn, order, rng):
    # the guard judges at the first sampling, for those targets: the
    # report after it is the prediction for these random targets
    fs = FR.prepare_field_spline(E, dx=1.0, order=order,
                                 on_undersampled='ignore')
    m = 12
    tr = rng.uniform(m, N - 1 - m, 20000)
    tc = rng.uniform(m, N - 1 - m, 20000)
    z = FR.sample_field_spline_index(fs, tr, tc)
    pred = fs.report
    ex = fn(tc, tr)
    avg = float(np.linalg.norm(z - ex) / np.linalg.norm(ex))
    kept = float(np.sum(np.abs(z) ** 2) / np.sum(np.abs(ex) ** 2))
    r = np.arange(m, N - 1 - m) + 0.5
    R, C = np.meshgrid(r, r, indexing='ij')
    z = FR.sample_field_spline_index(fs, R, C)
    ex = fn(C, R)
    half = float(np.linalg.norm(z - ex) / np.linalg.norm(ex))
    return pred, avg, half, kept


def maslov_rows(FR, la):
    lam = 1e-6
    n, dx, sub = 64, 8e-6, 4
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    E = np.exp(-(X ** 2 + Y ** 2) / (0.45 * n * dx) ** 2).astype(complex)
    presc = la.make_singlet(R1=0.05, R2=-0.05, d=2e-3, glass='N-BK7',
                            aperture=2.5 * n * dx)
    full = la.apply_real_lens_maslov(
        E, prescription=presc, wavelength=lam, dx=dx, output_subsample=1,
        on_power_gain='ignore', on_aperture_spill='ignore',
        on_resample='ignore')
    coarse = full[::sub, ::sub]
    out = []
    for order in (5, 3, 1):
        fs = FR.prepare_field_spline(coarse, dx=1.0, order=order,
                                     extend='edge', on_undersampled='ignore')
        ax = np.arange(n) / sub
        z = FR.sample_field_spline_grid(fs, ax, ax)     # judged here
        inner = np.zeros((n, n), bool)
        inner[:n - sub, :n - sub] = True       # covered by coarse nodes
        avg = float(np.linalg.norm((z - full)[inner])
                    / np.linalg.norm(full[inner]))
        kept = float(np.sum(np.abs(z[inner]) ** 2)
                     / np.sum(np.abs(full[inner]) ** 2))
        out.append({'field': 'Maslov coarse output, grid-filling, sub 4',
                    'order': order, 'predicted': fs.report['rel_l2'],
                    'deficit': fs.report['deficit'],
                    'hf_frac': fs.report['hf_frac'],
                    'measured_avg': avg, 'measured_half': None,
                    'measured_kept': kept})
    return out


def main():
    sys.path.insert(0, os.getcwd())
    warnings.simplefilter('ignore')
    import lumenairy as la
    from lumenairy._math import field_resample as FR
    od = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else \
        os.path.dirname(os.path.abspath(__file__))
    rng = np.random.default_rng(1)
    k = np.arange(N, dtype=float)
    X, Y = np.meshgrid(k, k)
    rows = []
    for order in (5, 3, 1, 0):
        for name, fn in fields():
            rep, avg, half, kept = measure(FR, fn(X, Y), fn, order, rng)
            rows.append({'field': name, 'order': order,
                         'predicted': rep['rel_l2'],
                         'deficit': rep['deficit'], 'hf_frac': rep['hf_frac'],
                         'measured_avg': avg, 'measured_half': half,
                         'measured_kept': kept})
    rows += maslov_rows(FR, la)
    discs = disc_rows(FR)
    lines = ['field | order | predicted relL2 | measured relL2 (random '
             'offsets) | measured (half pixel) | predicted / measured | '
             'predicted deficit | measured deficit | hf fraction']
    for r in rows:
        ratio = (r['predicted'] / r['measured_avg']
                 if r['measured_avg'] > 0 else math.inf)
        r['ratio'] = ratio
        lines.append('%s | %d | %.3e | %.3e | %s | %.3g | %.3e | %.3e | %.3f'
                     % (r['field'], r['order'], r['predicted'],
                        r['measured_avg'],
                        '%.3e' % r['measured_half']
                        if r['measured_half'] is not None else '-', ratio,
                        r['deficit'], 1.0 - r['measured_kept'],
                        r['hf_frac']))
    lines.append('bar (REL_L2_BAR) = %g' % FR.REL_L2_BAR)
    lines.append('measured deficit = 1 - (power of the interpolated samples) '
                 '/ (power of the exact field at the same targets)')
    lines.append('')
    lines.append('hard-edged disc, random targets over the grid: radius px | '
                 'order | predicted relL2 | predicted deficit (aliased / '
                 'interpolator / edge) | refused at the deficit bar | '
                 'measured relL2 | measured deficit')
    for d in discs:
        lines.append('%d | %d | %.3e | %.3e (%.2e / %.2e / %.2e) | %s | '
                     '%.3e | %.3e' % (
                         d['radius_px'], d['order'], d['rel_l2'],
                         d['deficit'], d['deficit_aliased'],
                         d['deficit_interpolator'], d['deficit_edge'],
                         d['refused'], d['measured_rel_l2'],
                         d['measured_deficit']))
    with open(os.path.join(od, 'results_guard_prediction.json'), 'w') as f:
        json.dump({'rows': rows, 'discs': discs}, f, indent=0)
    with open(os.path.join(od, 'summary_guard_prediction.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))



def disc_rows(FR):
    """A sampled hard-edged disc (flat phase) of radius 20 / 60 / 150 / 400
    samples, at random targets over the grid: predicted relative L2 and
    power deficit (the judged quantity, split aliased / interpolator /
    edge), the verdict, and the same two measured against the disc itself
    (the indicator of the continuous disc at the targets, as the r30 row of
    the main table)."""
    rng = np.random.default_rng(5)
    out = []
    for rpx in (20, 60, 150, 400):
        n = int(2 * rpx + 40)
        j, i = np.meshgrid(np.arange(n, dtype=float), np.arange(n, dtype=float),
                           indexing='ij')
        E = ((i - n / 2) ** 2 + (j - n / 2) ** 2 <= rpx ** 2).astype(complex)
        for order in (5, 3):
            fs = FR.prepare_field_spline(E, dx=1.0, order=order,
                                         on_undersampled='ignore')
            tr = rng.uniform(0, n - 1, 20000)
            tc = rng.uniform(0, n - 1, 20000)
            z = FR.sample_field_spline_index(fs, tr, tc)
            ex = (((tc - n / 2) ** 2 + (tr - n / 2) ** 2) <= rpx ** 2) + 0.0
            r = fs.report
            out.append({'radius_px': rpx, 'order': order,
                        'rel_l2': r['rel_l2'], 'deficit': r['deficit'],
                        'deficit_aliased': r['deficit_aliased'],
                        'deficit_interpolator': r['deficit_interpolator'],
                        'deficit_edge': r['deficit_edge'],
                        'refused': bool(r['fired']),
                        'measured_rel_l2': float(np.linalg.norm(z - ex)
                                                 / np.linalg.norm(ex)),
                        'measured_deficit': 1.0 - float(
                            np.sum(np.abs(z) ** 2) / np.sum(ex ** 2))})
    return out

if __name__ == '__main__':
    main()
