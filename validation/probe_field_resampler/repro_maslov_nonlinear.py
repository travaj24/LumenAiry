"""Reproducer (finding, not fixed here): apply_real_lens_maslov is not linear in
the input field, even with output_subsample=1 (no resampling at all).

Two Gaussian inputs on a 64 x 64 grid (8 um pitch) through a symmetric N-BK7
singlet: relative L2 of M(E1 + 0.7j E2) - M(E1) - 0.7j M(E2) over M(E1 + 0.7j E2).
Measured on the stage-2 package head (the output_subsample=1 path it runs is
untouched by the package): 0.155 with a 2 mrad tilt on E2, 0.228 with E2 a
shifted, narrower untilted Gaussian.  A linear
propagation operator gives ~1e-16.  Likely cause (not investigated): a
field-dependent choice inside the integrator (input support, chart, or
normalisation).

usage: python repro_maslov_nonlinear.py      (cwd = the tree to measure)
"""
import os
import sys
import warnings

import numpy as np


def main():
    sys.path.insert(0, os.getcwd())
    warnings.simplefilter('ignore')
    import lumenairy as la
    lam = 1e-6
    k0 = 2 * np.pi / lam
    n, dx = 64, 8e-6
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    w = 0.12 * n * dx
    E1 = np.exp(-(X ** 2 + Y ** 2) / w ** 2).astype(complex)
    presc = la.make_singlet(R1=0.05, R2=-0.05, d=2e-3, glass='N-BK7',
                            aperture=0.8 * n * dx)

    def M(E):
        return la.apply_real_lens_maslov(E, prescription=presc, wavelength=lam,
                                         dx=dx, output_subsample=1,
                                         on_power_gain='ignore')
    for name, E2 in (
            ('tilted', np.exp(-((X - 0.3 * w) ** 2 + Y ** 2) / w ** 2)
             * np.exp(1j * k0 * 0.002 * X)),
            ('untilted', np.exp(-((X - 0.3 * w) ** 2 + (Y + 0.2 * w) ** 2)
                                / (0.7 * w) ** 2).astype(complex))):
        a, b, c = M(E1 + 0.7j * E2), M(E1), M(E2)
        print(name, 'nonlinearity', np.linalg.norm(a - (b + 0.7j * c))
              / np.linalg.norm(a))


if __name__ == '__main__':
    main()
