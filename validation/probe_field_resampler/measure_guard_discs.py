"""Hard-edged and rolled-off discs: what the resampler loses, what the guard
predicts.

A disc of radius 20 / 60 / 150 / 400 samples (flat phase), centred on a node
and 0.37 sample off it, with a hard edge and with the edge rolled off over 3
samples (raised cosine), read at order 5 at 200000 uniformly random targets
over the grid.  Measured two ways:

  profile       against the continuous disc (or rolled-off profile) at the
                targets -- includes how far the SAMPLES miss the continuous
                object (a hard disc's lattice count), which no interpolator
                can change;
  band-limited  against the band-limited field the samples carry (the grid
                is odd, so it has no Nyquist line; evaluated by an 8x
                zero-padded FFT upsample read with a quintic on the fine
                grid; it reproduces the samples to about 1e-15) -- the
                interpolator's own change, which is what the guard predicts.

The guard's prediction is recorded for the same read, with the local
estimator as shipped ('cells') and forced to one cell (the whole box).

usage: python measure_guard_discs.py [OUT_DIR]     (cwd = the tree)
"""
import json
import os
import sys
import warnings

import numpy as np
import scipy.ndimage as ndi

UP = 8
N_TARGETS = 200000


def profile(r, R, roll):
    if roll == 0:
        return (r <= R).astype(float)
    a = np.clip((r - (R - roll / 2.0)) / roll, 0.0, 1.0)
    return 0.5 * (1.0 + np.cos(np.pi * a))


def band_limited_reader(E):
    n = E.shape[0]
    S = np.fft.fftshift(np.fft.fft2(E))
    m = n * UP
    P = np.zeros((m, m), complex)
    o = m // 2 - n // 2
    P[o:o + n, o:o + n] = S
    F = np.fft.ifft2(np.fft.ifftshift(P)) * (UP * UP)
    cr = ndi.spline_filter(F.real, order=5, mode='grid-wrap')
    ci = ndi.spline_filter(F.imag, order=5, mode='grid-wrap')

    def read(tr, tc):
        c = np.stack([tr * UP, tc * UP])
        return (ndi.map_coordinates(cr, c, order=5, mode='grid-wrap',
                                    prefilter=False)
                + 1j * ndi.map_coordinates(ci, c, order=5, mode='grid-wrap',
                                           prefilter=False))
    return read


def rows(FR, mode):
    rng = np.random.default_rng(7)
    out = []
    for R, off in ((20, 0.0), (60, 0.0), (150, 0.0), (400, 0.0),
                   (20, 0.37), (60, 0.37), (150, 0.37), (400, 0.37)):
        n = int(2 * R + 41) | 1
        c = (n - 1) / 2.0 + off
        j, i = np.meshgrid(np.arange(n, dtype=float),
                           np.arange(n, dtype=float), indexing='ij')
        for roll in (0, 3):
            E = profile(np.hypot(i - c, j - c), R, roll).astype(complex)
            fs = FR.prepare_field_spline(E, dx=1.0, order=5,
                                         on_undersampled='ignore')
            tr = rng.uniform(0, n - 1, N_TARGETS)
            tc = rng.uniform(0, n - 1, N_TARGETS)
            z = FR.sample_field_spline_index(fs, tr, tc)
            rep = dict(fs.report)
            ex = profile(np.hypot(tc - c, tr - c), R, roll)
            rd = band_limited_reader(E)
            bl = rd(tr, tc)
            nodes = np.arange(5, n - 5, 7.0)
            I2, J2 = np.meshgrid(nodes, nodes, indexing='ij')
            node_err = float(np.max(np.abs(
                rd(I2.ravel(), J2.ravel())
                - E[I2.astype(int).ravel(), J2.astype(int).ravel()])))
            p_z = float(np.sum(np.abs(z) ** 2))
            out.append({
                'radius_px': R, 'centre_off_px': off, 'roll_px': roll,
                'n': n, 'estimator': mode,
                'predicted_deficit': rep['deficit'],
                'predicted_rel_l2': rep['rel_l2'],
                'refused': bool(rep['fired']), 'cells': rep.get('cells'),
                'samples_over_area': (float(np.sum(np.abs(E) ** 2))
                                      / (np.pi * R * R)) if roll == 0
                else None,
                'measured_deficit_profile': 1.0 - p_z / float(np.sum(ex ** 2)),
                'measured_rel_l2_profile': float(np.linalg.norm(z - ex)
                                                 / np.linalg.norm(ex)),
                'measured_deficit_band_limited':
                    1.0 - p_z / float(np.sum(np.abs(bl) ** 2)),
                'measured_rel_l2_band_limited': float(np.linalg.norm(z - bl)
                                                      / np.linalg.norm(bl)),
                'band_limited_node_error': node_err})
            print(json.dumps(out[-1]), flush=True)
    return out


def main(od):
    sys.path.insert(0, os.getcwd())
    warnings.simplefilter('ignore')
    from lumenairy._math import field_resample as FR
    res = rows(FR, 'cells')
    shipped = FR._local_cell_side
    FR._local_cell_side = lambda n_min: None       # one cell: the whole box
    try:
        res += rows(FR, 'one cell')
    finally:
        FR._local_cell_side = shipped
    with open(os.path.join(od, 'results_guard_discs.json'), 'w',
              encoding='ascii') as f:
        json.dump(res, f, indent=0)
    lines = ['radius px | centre off px | roll px | estimator | predicted '
             'deficit | measured deficit, band-limited | ratio | measured '
             'deficit, profile | samples / area | refused']
    for r in res:
        mb = r['measured_deficit_band_limited']
        lines.append('%d | %.2f | %d | %s | %+.2e | %+.2e | %.2f | %+.2e | %s '
                     '| %s' % (r['radius_px'], r['centre_off_px'],
                               r['roll_px'], r['estimator'],
                               r['predicted_deficit'], mb,
                               r['predicted_deficit'] / mb, r[
                                   'measured_deficit_profile'],
                               '%.5f' % r['samples_over_area']
                               if r['samples_over_area'] else '-',
                               r['refused']))
    with open(os.path.join(od, 'summary_guard_discs.txt'), 'w',
              encoding='ascii') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main(os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else
         os.path.dirname(os.path.abspath(__file__)))
