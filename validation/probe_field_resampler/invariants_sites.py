"""Invariants of the resampling sites, on whichever library tree is first on
sys.path (cwd = the tree): linearity in the field (two beams at +-tilt, sum
against per-beam) and power against residual tilt and pitch.

* remap1d -- the rotationally symmetric displaced remap on a synthetic uniform
  magnification map (exact answer known: power preserved).
* remap2d -- the 2-D displaced remap on the same synthetic map.
* tfremap -- apply_real_lens(surface_model='tangent_facet_remap') on a singlet.
* resample -- mft.resample_field at dx_out = 0.83 dx_in.
* traced -- apply_real_lens_traced(preserve_input_phase='remap',
  remap_sampling='full') with a collimated carrier.

usage: python invariants_sites.py > out.json      (cwd = the tree to measure)
"""
import json
import os
import sys
import warnings

import numpy as np

LAM = 1.0e-6
K0 = 2 * np.pi / LAM


def gauss(X, Y, w, L=0.0):
    return np.exp(-(X ** 2 + Y ** 2) / w ** 2) * np.exp(1j * K0 * L * X)


def site(name, E, dx):
    import lumenairy as la
    from lumenairy.elements import _lens_real as LR
    n = E.shape[0]
    if name == 'remap1d':
        h = np.linspace(1e-9, 0.5 * n * dx, 400)
        return LR._apply_displaced_remap(E, h, 0.8 * h, LAM, dx, dx,
                                         np.zeros_like(h)), 1.0
    if name == 'remap2d':
        r_ap = 0.40 * n * dx
        ax = np.linspace(-1.03 * r_ap, 1.03 * r_ap, 2 * (n // 2) + 1)
        X0, Y0 = np.meshgrid(ax, ax)
        rm = (X0, Y0, 0.8 * X0, 0.8 * Y0, np.zeros_like(X0),
              np.ones(X0.shape, bool), ax[1] - ax[0], r_ap)
        return LR._apply_displaced_remap_2d(E, rm, LAM, dx, dx), 1.0
    presc = la.make_singlet(R1=0.08, R2=-0.08, d=2e-3, glass='N-BK7',
                            aperture=0.8 * n * dx)
    if name == 'tfremap':
        return la.apply_real_lens(E, prescription=presc, wavelength=LAM,
                                  dx=dx, surface_model='tangent_facet_remap'), 1.0
    if name == 'resample':
        out, d2 = la.resample_field(E, dx, 0.83 * dx, N_out=n)
        return out, (d2 / dx) ** 2
    if name == 'traced':
        return la.apply_real_lens_traced(
            E, prescription=presc, wavelength=LAM, dx=dx,
            preserve_input_phase='remap', amplitude_model='ray_density',
            remap_sampling='full', ray_subsample=1,
            carrier=np.inf), 1.0
    raise ValueError(name)


def main():
    sys.path.insert(0, os.getcwd())
    warnings.simplefilter('ignore')
    import lumenairy as la
    res = {'lib': la.__file__}
    n = 128
    for name in ('remap1d', 'remap2d', 'tfremap', 'resample', 'traced'):
        r = res.setdefault(name, {})
        for dx in (4e-6, 8e-6):
            x = (np.arange(n) - n / 2) * dx
            X, Y = np.meshgrid(x, x)
            w = 0.12 * n * dx
            for step in (0.1, 0.5, 1.0, 1.5):
                L = step / (K0 * dx)
                E = gauss(X, Y, w, L)
                try:
                    o, a = site(name, E, dx)
                    p = float(a * (np.abs(o) ** 2).sum()
                              / (np.abs(E) ** 2).sum())
                except Exception as e:                 # noqa: BLE001
                    p = repr(e)[:120]
                r['power_dx%.0fum_step%.1f' % (dx * 1e6, step)] = p
            # linearity: two beams at +-0.5 rad/px, half a waist apart
            L = 0.5 / (K0 * dx)
            E1 = gauss(X - 0.25 * w, Y, w, L)
            E2 = gauss(X + 0.25 * w, Y, w, -L)
            try:
                o1, _ = site(name, E1, dx)
                o2, _ = site(name, E2, dx)
                o12, _ = site(name, E1 + 0.6j * E2, dx)
                lin = float(np.linalg.norm(o12 - o1 - 0.6j * o2)
                            / np.linalg.norm(o12))
            except Exception as e:                     # noqa: BLE001
                lin = repr(e)[:120]
            r['linearity_dx%.0fum' % (dx * 1e6)] = lin
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
