"""The 2-D displaced remap with the field read at the INVERTED launch
coordinate ('inverse', the default) against the former route ('bilinear':
the residual sampled at the launch points, the transported amplitude
resampled off the launch lattice).

Parts (each prints a table; everything goes to the JSON):

  affine   a tilted plane-parallel plate (an exactly affine exit map with a
           linear OPL): the exit field against the closed form
           E_in(M^-1 (r - b)) / sqrt|det M| exp(i k0 OPL), for a smooth input
           (Gaussian, waist 0.6 mm, plus a residual tilt of 0.1 - 1.5 rad
           per pixel): relative L2 over the lit core, power ratio, max error.
  lattice  the same, and the decentred singlet, at launch lattices 91 / 181
           / 361: the largest change of the answer with the lattice, of the
           peak, and where.
  mirror   decentred singlet at +d and -d: image-plane mirror residual.
  traced   decentred and tilted singlet against apply_real_lens_traced at
           the image plane: relative L2 of the intensity, enclosed energy in
           10 / 20 / 40 um, a central cut (kept in the JSON).
  cost     time and peak traced memory of one call at N = 2048 / 4096.

usage: python measure_remap2d_inverse.py PART [OUT_JSON]   (cwd = the tree)
"""
import json
import os
import sys
import time
import tracemalloc
import warnings

import numpy as np

WL = 1.31e-6
K0 = 2.0 * np.pi / WL
Z_IMG = 49.162e-3


def _setup():
    sys.path.insert(0, os.getcwd())
    warnings.simplefilter('ignore')
    import lumenairy as la
    import lumenairy.elements._lens_real as LR
    return la, LR


def _plate(tx=4e-3, t=5e-3):
    return {'wavelength': WL, 'aperture_diameter': 4e-3, 'surfaces': [
        {'radius': float('inf'), 'thickness': t, 'glass_before': 'air',
         'glass_after': 'N-BK7', 'semi_diameter': 3e-3, 'tilt': (tx, 0.0)},
        {'radius': float('inf'), 'thickness': 0.0, 'glass_before': 'N-BK7',
         'glass_after': 'air', 'semi_diameter': 3e-3}],
        'thicknesses': [t], 'stop_index': 0}


def _singlet(dec=(0.0, 0.0), tilt=(0.0, 0.0)):
    return {'wavelength': WL, 'aperture_diameter': 10e-3, 'surfaces': [
        {'radius': 51.68e-3, 'thickness': 5e-3, 'glass_before': 'air',
         'glass_after': 'N-BK7', 'semi_diameter': 6e-3, 'decenter': dec,
         'tilt': tilt},
        {'radius': -51.68e-3, 'thickness': 0.0, 'glass_before': 'N-BK7',
         'glass_after': 'air', 'semi_diameter': 6e-3}],
        'thicknesses': [5e-3], 'stop_index': 0}


def _axes(n, dx):
    x = (np.arange(n) - n / 2) * dx
    return np.meshgrid(x, x)


def _affine_fit(U, V, F):
    A = np.column_stack([U.ravel(), V.ravel(), np.ones(U.size)])
    c, *_ = np.linalg.lstsq(A, np.asarray(F).ravel(), rcond=None)
    return c


def _depiston(a, b):
    z = np.vdot(b, a)
    return a if z == 0 else a * np.conj(z / abs(z))


def _remap(LR, mode, E, presc, dx, n_side):
    LR.DISPLACED_REMAP_2D_INTERP = mode
    rm = LR._build_displaced_ray_map_2d(
        presc['surfaces'], presc['thicknesses'], WL,
        presc['aperture_diameter'] / 2.0, n_side=n_side)
    from lumenairy._math.field_resample import policy_scope
    with policy_scope('ignore'):
        return np.asarray(LR._apply_displaced_remap_2d(E.copy(), rm, WL, dx,
                                                       dx)), rm


def affine(la, LR):
    n, dx = 256, 16e-6
    p = _plate()
    X, Y = _axes(n, dx)
    w = 0.6e-3
    out = []
    for t in (0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5):
        def ein(x, y, t=t):
            return ((1.0 + 0.2 * x / w + 0.1 * y / w)
                    * np.exp(-(x * x + y * y) / w ** 2) * np.exp(1j * t * x / dx))
        E0 = ein(X, Y)
        row = {'tilt_rad_per_px': t}
        for mode in ('inverse', 'bilinear'):
            E, rm = _remap(LR, mode, E0, p, dx, 181)
            X0, Y0, XO, YO, OPL = rm[0], rm[1], rm[2], rm[3], rm[4]
            cx = _affine_fit(X0, Y0, XO)
            cy = _affine_fit(X0, Y0, YO)
            co = _affine_fit(X0, Y0, OPL)
            M = np.array([[cx[0], cx[1]], [cy[0], cy[1]]])
            Mi = np.linalg.inv(M)
            px, py = X - cx[2], Y - cy[2]
            U = Mi[0, 0] * px + Mi[0, 1] * py
            V = Mi[1, 0] * px + Mi[1, 1] * py
            want = (ein(U, V) / np.sqrt(abs(float(np.linalg.det(M))))
                    * np.exp(1j * K0 * (co[0] * U + co[1] * V)))
            core = np.hypot(U, V) < 0.7 * 2e-3
            got = _depiston(E[core], want[core])
            rel = float(np.linalg.norm(got - want[core])
                        / np.linalg.norm(want[core]))
            pw = float(np.sum(np.abs(got) ** 2) / np.sum(np.abs(want[core]) ** 2))
            row[mode] = {'rel_l2_core': rel, 'power_core': pw,
                         'max_err_over_peak': float(
                             np.max(np.abs(got - want[core]))
                             / np.max(np.abs(want[core]))),
                         'cut_abs': np.abs(E[n // 2]).tolist()}
        row['cut_abs_exact'] = np.abs(want[n // 2]).tolist()
        out.append(row)
        print('affine t=%.2f | inverse relL2 %.2e power %.6f | bilinear relL2 '
              '%.2e power %.6f' % (t, row['inverse']['rel_l2_core'],
                                    row['inverse']['power_core'],
                                    row['bilinear']['rel_l2_core'],
                                    row['bilinear']['power_core']), flush=True)
    return out


def lattice(la, LR):
    out = []
    for name, p, n, dx, E0f in (
            ('affine plate, input reaching the grid edge', _plate(), 256,
             16e-6, lambda X, Y: (1.0 + 0.3 * X / (256 * 16e-6)) + 0j),
            ('decentred singlet', _singlet(dec=(0.6e-3, 0.0)), 512, 8e-6,
             lambda X, Y: np.exp(-(X ** 2 + Y ** 2) / (3e-3) ** 2) + 0j)):
        X, Y = _axes(n, dx)
        E0 = E0f(X, Y).astype(complex)
        for mode in ('inverse', 'spline', 'bilinear'):
            ref, _ = _remap(LR, mode, E0, p, dx, 361)
            pk = float(np.max(np.abs(ref)))
            worst = 0.0
            for ns in (91, 181):
                got, _ = _remap(LR, mode, E0, p, dx, ns)
                both = (np.abs(ref) > 0) & (np.abs(got) > 0)
                d = np.abs(_depiston(got[both], ref[both]) - ref[both]) / pk
                worst = max(worst, float(d.max()))
            out.append({'fixture': name, 'mode': mode,
                        'max_change_over_peak': worst})
            print('lattice %s %s: max change 91/181 vs 361 = %.2e of peak'
                  % (name, mode, worst), flush=True)
    return out


def mirror(la, LR):
    out = []
    n, dx, d = 512, 8e-6, 0.6e-3
    X, Y = _axes(n, dx)
    E0 = np.exp(-(X ** 2 + Y ** 2) / (3e-3) ** 2).astype(complex)
    for mode in ('inverse', 'bilinear'):
        LR.DISPLACED_REMAP_2D_INTERP = mode
        Ip = np.abs(la.angular_spectrum_propagate(np.asarray(la.apply_real_lens(
            E0, prescription=_singlet(dec=(d, 0.0)), wavelength=WL, dx=dx,
            surface_model='displaced', on_resample='ignore')), Z_IMG, WL,
            dx)) ** 2
        Im = np.abs(la.angular_spectrum_propagate(np.asarray(la.apply_real_lens(
            E0, prescription=_singlet(dec=(-d, 0.0)), wavelength=WL, dx=dx,
            surface_model='displaced', on_resample='ignore')), Z_IMG, WL,
            dx)) ** 2
        r = float(np.linalg.norm(Ip - np.roll(Im[:, ::-1], 1, axis=1))
                  / np.linalg.norm(Ip))
        out.append({'mode': mode, 'mirror_residual': r})
        print('mirror %s: %.2e' % (mode, r), flush=True)
    return out


def traced(la, LR):
    out = []
    n, dx = 512, 8e-6
    X, Y = _axes(n, dx)
    E0 = np.exp(-(X ** 2 + Y ** 2) / (3e-3) ** 2).astype(complex)
    for name, p in (('decentred 0.6 mm', _singlet(dec=(0.6e-3, 0.0))),
                    ('tilted 2 deg', _singlet(tilt=(np.deg2rad(2.0), 0.0)))):
        Et = np.asarray(la.apply_real_lens_traced(
            E0, prescription=p, wavelength=WL, dx=dx, on_resample='ignore'))
        It = np.abs(la.angular_spectrum_propagate(Et, Z_IMG, WL, dx)) ** 2
        row = {'fixture': name}
        c = np.unravel_index(np.argmax(It), It.shape)
        rr = np.hypot(X - X[c], Y - Y[c])
        for mode in ('inverse', 'bilinear'):
            LR.DISPLACED_REMAP_2D_INTERP = mode
            E = np.asarray(la.apply_real_lens(
                E0, prescription=p, wavelength=WL, dx=dx,
                surface_model='displaced', on_resample='ignore'))
            I = np.abs(la.angular_spectrum_propagate(E, Z_IMG, WL, dx)) ** 2
            rel = float(np.linalg.norm(I / I.sum() - It / It.sum())
                        / np.linalg.norm(It / It.sum()))
            ee = {r: float(I[rr <= r * 1e-6].sum() / I.sum())
                  for r in (10, 20, 40)}
            row[mode] = {'intensity_rel_l2_vs_traced': rel, 'ee': ee,
                         'cut': (I[c[0]] / I.max()).tolist()}
        row['traced'] = {'ee': {r: float(It[rr <= r * 1e-6].sum() / It.sum())
                                for r in (10, 20, 40)},
                         'cut': (It[c[0]] / It.max()).tolist()}
        out.append(row)
        print('traced %s: intensity relL2 vs traced inverse %.3e bilinear %.3e;'
              ' EE20 inverse %.4f bilinear %.4f traced %.4f' % (
                  name, row['inverse']['intensity_rel_l2_vs_traced'],
                  row['bilinear']['intensity_rel_l2_vs_traced'],
                  row['inverse']['ee'][20], row['bilinear']['ee'][20],
                  row['traced']['ee'][20]), flush=True)
    return out


def cost(la, LR):
    out = []
    for n in (2048, 4096):
        dx = 16e-3 / n
        X, Y = _axes(n, dx)
        E0 = np.exp(-(X ** 2 + Y ** 2) / (3e-3) ** 2).astype(complex)
        p = _singlet(dec=(0.6e-3, 0.0))
        for mode in ('inverse', 'bilinear'):
            LR.DISPLACED_REMAP_2D_INTERP = mode
            tracemalloc.start()
            t0 = time.perf_counter()
            la.apply_real_lens(E0, prescription=p, wavelength=WL, dx=dx,
                               surface_model='displaced', on_resample='ignore')
            dt = time.perf_counter() - t0
            peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
            out.append({'n': n, 'mode': mode, 'seconds': dt,
                        'peak_MB': peak / 1e6})
            print('cost N=%d %s: %.1f s, %.0f MB' % (n, mode, dt, peak / 1e6),
                  flush=True)
    return out


def main():
    part = sys.argv[1]
    la, LR = _setup()
    res = {'affine': affine, 'lattice': lattice, 'mirror': mirror,
           'traced': traced, 'cost': cost}[part](la, LR)
    od = (sys.argv[2] if len(sys.argv) > 2 else os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        'results_remap2d_inverse_%s.json' % part))
    with open(od, 'w', encoding='ascii') as f:
        json.dump(res, f, indent=0)


if __name__ == '__main__':
    main()
