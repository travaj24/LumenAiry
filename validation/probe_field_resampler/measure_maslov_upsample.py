"""Maslov output upsample (``output_subsample > 1``) against the
full-resolution call, overall, interior and in the overhang band (the last
``sub`` rows and columns, which the stride grid's own nodes do not reach).

``base`` reproduces the former upsample exactly from the full-resolution
call: its coarse samples are that call's own samples at the stride pixels
(to 3e-16), and it interpolated ``|E|`` and the unit phasor separately with
a cubic ``affine_transform`` (mode 'nearest') on the same lattice.  ``now``
is the element itself at ``output_subsample = sub``.

Usage:  python measure_maslov_upsample.py [OUT_JSON]
"""
import json
import os
import sys
import warnings

import numpy as np
from scipy.ndimage import affine_transform

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..')))

import lumenairy as la  # noqa: E402

LAM = 1.0e-6
K0 = 2.0 * np.pi / LAM

FIXTURES = (
    # name, n, dx, waist fraction of the grid, lens radius, aperture fraction,
    # input tilt (direction cosine)
    ('grid-filling, n 64', 64, 8.0e-6, 0.45, 0.05, 2.5, 0.0),
    ('focusing singlet, n 96', 96, 6.0e-6, 0.12, 0.03, 0.8, 0.002),
)


def _base_upsample(c, n, sub):
    off = -((n - c.shape[0] * sub) / 2.0 / sub)

    def f(a):
        return affine_transform(a, [1.0 / sub, 1.0 / sub], offset=off,
                                output_shape=(n, n), order=3, mode='nearest')
    amp = f(np.abs(c))
    p = np.angle(c)
    return amp * f(np.cos(p)) + 1j * amp * f(np.sin(p))


def main():
    out_json = (sys.argv[1] if len(sys.argv) > 1 else
                os.path.join(HERE, 'results_maslov_upsample.json'))
    rows = []
    for name, n, dx, wf, R, apf, L in FIXTURES:
        x = (np.arange(n) - n / 2) * dx
        X, Y = np.meshgrid(x, x)
        w = wf * n * dx
        E = (np.exp(-(X * X + Y * Y) / (w * w))
             * np.exp(1j * K0 * L * X)).astype(complex)
        presc = la.make_singlet(R1=R, R2=-R, d=2e-3, glass='N-BK7',
                                aperture=apf * n * dx)
        kw = dict(prescription=presc, wavelength=LAM, dx=dx,
                  on_power_gain='ignore', on_aperture_spill='ignore')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            a1 = la.apply_real_lens_maslov(E, output_subsample=1, **kw)
            for sub in (2, 4):
                now = la.apply_real_lens_maslov(E, output_subsample=sub,
                                                on_resample='ignore', **kw)
                base = _base_upsample(a1[::sub, ::sub], n, sub)
                edge = np.zeros((n, n), bool)
                edge[:, -sub:] = True
                edge[-sub:, :] = True
                row = {'fixture': name, 'sub': sub}
                for tag, u in (('base', base), ('now', now)):
                    d = u - a1

                    def rl(m, d=d):
                        # a dark band is scored against the whole field
                        return float(np.linalg.norm(d[m]) / max(
                            np.linalg.norm(a1[m]),
                            1e-6 * np.linalg.norm(a1)))
                    row[tag] = {
                        'overall': rl(np.ones_like(edge)),
                        'interior': rl(~edge),
                        'edge_band': rl(edge),
                        'edge_max_over_peak': float(np.abs(d[edge]).max()
                                                    / np.abs(a1).max()),
                        'nodes_max_over_peak': float(
                            np.abs(d[::sub, ::sub]).max() / np.abs(a1).max()),
                        'cut_row': np.abs(u[n // 2]).tolist(),
                        'cut_col_last': np.abs(u[:, -1]).tolist(),
                    }
                row['cut_row_full'] = np.abs(a1[n // 2]).tolist()
                row['cut_col_last_full'] = np.abs(a1[:, -1]).tolist()
                rows.append(row)
    with open(out_json, 'w', encoding='ascii') as f:
        json.dump(rows, f, indent=1)
    print(f'{"fixture":>24} sub | {"overall base/now":>20} | '
          f'{"interior base/now":>20} | {"edge band base/now":>20} | '
          f'{"edge max/peak base/now":>22}')
    for r in rows:
        b, c = r['base'], r['now']
        print(f"{r['fixture']:>24} {r['sub']:>3} | "
              f"{b['overall']:.3e} {c['overall']:.3e} | "
              f"{b['interior']:.3e} {c['interior']:.3e} | "
              f"{b['edge_band']:.3e} {c['edge_band']:.3e} | "
              f"{b['edge_max_over_peak']:.3f} {c['edge_max_over_peak']:.3f}")


if __name__ == '__main__':
    main()
