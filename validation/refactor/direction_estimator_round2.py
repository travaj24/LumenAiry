"""Round-2 measurements for the single local-direction estimator.

Each sub-command prints a plain-text table; run it on the tree before and
after a change (the tree is whatever ``lumenairy`` imports).

    python direction_estimator_round2.py nan
        every helper that reads a direction, fed a field with one NaN and
        one inf sample in its bright region: NaN / finite / exception;
    python direction_estimator_round2.py dispersion
        the FGA multi-valuedness score on its crossing-beam oracle, per-pair
        (as shipped) and with the node reading of the kernel in its place;
    python direction_estimator_round2.py sweep
        the curvature fit's default estimate versus pitch on several field
        families, with the fraction of the bright support whose phase step
        reaches f*pi for several f (the statistic its refusal reads);
    python direction_estimator_round2.py ladder <b1 test file> <b7 test file>
        the Maslov S6 gate's two statistics (k1 fit residual, k1 slope error)
        on the calibration rows of its comments, built with the test files'
        own fixtures;
    python direction_estimator_round2.py saddle
        the S6 flatness statistic (3-sigma local-direction NA) on
        deterministic tilts either side of its bar and on phase noise;
    python direction_estimator_round2.py m2
        M2 of a perfect curved Gaussian versus edge step;
    python direction_estimator_round2.py straddle
        the ray-angle reading at a pixel whose two steps straddle pi.
"""
from __future__ import annotations

import importlib.util
import math
import sys
import warnings

import numpy as np

WL = 1.31e-6
K = 2.0 * np.pi / WL


def _grid(n, dx, dy):
    x = (np.arange(n) - n / 2) * dx
    y = (np.arange(n) - n / 2) * dy
    return np.meshgrid(x, y)


def _show(tag, fn):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            with np.errstate(all='ignore'):
                v = fn()
        arr = np.atleast_1d(np.asarray(v, dtype=float))
        state = ('NaN' if np.any(np.isnan(arr)) else
                 ('inf' if np.any(np.isinf(arr)) else 'finite'))
        print('  %-46s %-6s %s' % (tag, state,
                                   np.array2string(arr[:4], precision=4)))
    except Exception as exc:   # report, do not stop
        print('  %-46s EXC    %s: %s' % (tag, type(exc).__name__,
                                         str(exc)[:70]))


def cmd_nan():
    n, dx = 64, 1e-6
    X, Y = _grid(n, dx, dx)
    base = (np.exp(-(X ** 2 + Y ** 2) / (12e-6) ** 2)
            * np.exp(1j * K * (0.02 * X + (X ** 2 + Y ** 2) / 4e-3)))
    from lumenairy.propagators import carrier as c, fga, gbd
    from lumenairy.elements import lenses_maslov as lm
    from lumenairy.elements import _lens_traced as t
    from lumenairy.raytrace import from_field as ff
    from lumenairy.analysis.beam_stats import M2
    for bad in (np.nan, np.inf):
        E = base.astype(complex).copy()
        E[32, 33] = bad
        print('sample %r at the beam centre' % bad)
        _show('gbd._local_wavevector (node at the pixel)',
              lambda: np.asarray(gbd._local_wavevector(E, dx, dx, np)[0])[32, 32:35])
        _show('gbd._mean_input_tilt', lambda: gbd._mean_input_tilt(E, dx, dx, WL))
        _show('gbd._input_angular_spread',
              lambda: gbd._input_angular_spread(E, dx, dx, WL))
        _show('gbd.recommend_gbd_sampling step',
              lambda: gbd.recommend_gbd_sampling(E, dx)['sample_step'])
        _show('fga._global_mean_tilt', lambda: fga._global_mean_tilt(E, dx, dx, WL))
        _show('fga._tilt_dispersion', lambda: fga._tilt_dispersion(E, dx, dx, WL, 0.1))
        a2 = np.abs(E) ** 2
        _show('fga._input_marginal_slope',
              lambda: fga._input_marginal_slope(E, a2, X, Y, dx, dx, WL, 1.0))
        _show('lenses_maslov._local_direction_cosines',
              lambda: lm._local_direction_cosines(E, dx, dx, WL)[0][32, 32:35])
        _show('lenses_maslov._wavefront_na',
              lambda: lm._wavefront_na(E, dx, dx, WL))
        _show('carrier._fit_carrier_inv', lambda: c._fit_carrier_inv(E, WL, dx, dx))
        _show('carrier_referenced_fit_radius',
              lambda: c.carrier_referenced_fit_radius(E, WL, dx, on_aliased='ignore'))
        _show('carrier._carrier_fit_alias_fraction',
              lambda: c._carrier_fit_alias_fraction(E))
        _show('carrier._ray_crossings (rays returned)',
              lambda: len(c._ray_crossings(E, -4e-3, WL, dx, False, dy=dx)[0])
              if 'dy' in c._ray_crossings.__code__.co_varnames
              else len(c._ray_crossings(E, -4e-3, WL, dx, False)[0]))
        _show('carrier._envelope_mean_direction',
              lambda: c._envelope_mean_direction(E, dx, WL, dy=dx)
              if 'dy' in c._envelope_mean_direction.__code__.co_varnames
              else c._envelope_mean_direction(E, dx, WL))
        _show('traced._carrier_residual_rms',
              lambda: t._carrier_residual_rms(E, None, WL, dx, dx))
        _show('traced._input_tilt_stats',
              lambda: t._input_tilt_stats(E, WL, dx, dy=dx)
              if 'dy' in t._input_tilt_stats.__code__.co_varnames
              else t._input_tilt_stats(E, WL, dx))
        _show('traced._compute_carrier(auto) grad at 0',
              lambda: t._compute_carrier('auto', E, WL, dx, X, Y, dy=dx)[1](
                  np.array([0.0]), np.array([0.0]))[0])
        ix = np.array([32, 33, 34])
        iy = np.array([32, 32, 32])
        _show('from_field._angle_complex_gradient (L)',
              lambda: ff._angle_complex_gradient(E, dx, dx, ix, iy, K, 1e-4)[0])
        _show('beam_stats.M2', lambda: M2(E, dx, WL))


def cmd_dispersion():
    from scipy.ndimage import gaussian_filter
    from lumenairy.propagators.fga import _tilt_dispersion
    try:
        from lumenairy._math.local_direction import local_direction_cosines
    except ImportError:
        local_direction_cosines = None
    n, dx, w = 512, 1e-6, 60e-6
    X, Y = _grid(n, dx, dx)
    G = np.exp(-(X ** 2 + Y ** 2) / w ** 2)
    print('  half-angle  per-pair score (shipped)   node-form score   ratio')
    for half in (0.010, 0.023, 0.046):
        E = G * np.exp(1j * K * half * X) + G * np.exp(-1j * K * half * X)
        raw = _tilt_dispersion(E, dx, dx, WL, 1.0)
        node = float('nan')
        if local_direction_cosines is not None:
            a2 = np.abs(E) ** 2
            tot = a2.sum()
            px, py = local_direction_cosines(E, dx, dx, WL, at='node')

            def wm(f):
                return (gaussian_filter(a2 * f, 2.0, mode='nearest')
                        / np.maximum(gaussian_filter(a2, 2.0, mode='nearest'),
                                     1e-300))
            dpx = px - wm(px)
            dpy = py - wm(py)
            node = float(np.sqrt(max((a2 * (dpx * dpx + dpy * dpy)).sum()
                                     / tot, 0.0)))
        print('  %9.3f  %.17g   %.6g   %.4f' % (half, raw, node, node / raw))


def _families():
    """(name, w, Rx, Ry, aspect, builder(dx) -> (E, dx, dy, (Rx, Ry),
    astig))."""
    def parab(w, Rx, Ry, tilt=0.0, aspect=1.0, span_w=8.0):
        def b(dx):
            dy = aspect * dx
            n = int(round(span_w * w / dx))
            n += n % 2
            X, Y = _grid(n, dx, dy)
            ph = K * (X ** 2 / (2 * Rx) + Y ** 2 / (2 * Ry)) + K * tilt * X
            E = np.exp(-(X ** 2 + Y ** 2) / w ** 2) * np.exp(1j * ph)
            return E, dx, dy, (Rx, Ry), Rx != Ry or aspect != 1.0
        return b
    rows = [('A: w 200 um, R -2 mm', 200e-6, -2e-3, -2e-3, 0.0, 1.0),
            ('B: w 100 um, R +5 mm', 100e-6, 5e-3, 5e-3, 0.0, 1.0),
            ('C: w 200 um, R -2 mm, tilt 20 mrad', 200e-6, -2e-3, -2e-3,
             0.02, 1.0),
            ('D: w 150 um, Rx -2 / Ry -4 mm, dy 1.5 dx', 150e-6, -2e-3,
             -4e-3, 0.0, 1.5),
            ('E: w 400 um, R -20 mm', 400e-6, -20e-3, -20e-3, 0.0, 1.0)]
    return [(nm, w, rx, ry, asp, parab(w, rx, ry, tilt=t, aspect=asp))
            for nm, w, rx, ry, t, asp in rows]


def _step_fractions(E, fracs, bright_frac=0.05):
    from lumenairy._math.local_direction import phase_steps
    mag = np.abs(E)
    bright = mag > bright_frac * mag.max()
    out = []
    gx = np.abs(phase_steps(E, -1, xp=np))
    gy = np.abs(phase_steps(E, -2, xp=np))
    mx = bright[:, 1:] & bright[:, :-1]
    my = bright[1:, :] & bright[:-1, :]
    n_tot = int(mx.sum() + my.sum())
    for f in fracs:
        thr = f * np.pi
        out.append((int((gx[mx] >= thr).sum()) + int((gy[my] >= thr).sum()))
                   / float(n_tot))
    return out


def cmd_sweep():
    from lumenairy.propagators.carrier import carrier_referenced_fit_radius
    fracs = (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9)
    print('  err = max over axes |R_fit/R - 1| (default estimator, centre auto,'
          ' on_aliased ignore);')
    print('  h = step per pixel at the 1/e radius on the coarser axis;'
          ' frac(f) = fraction of bright pairs with |step| >= f*pi')
    for name, w, Rx0, Ry0, aspect, build in _families():
        print(name)
        print('    dx_um      h        err   ' + ' '.join(
            'f%.2f' % f for f in fracs))
        for h_target in np.arange(0.6, 3.21, 0.1):
            # dx from the target step at the 1/e radius on the faster axis
            dx = h_target / (K * w * max(1.0 / abs(Rx0), aspect / abs(Ry0)))
            E, dx, dy, (Rx, Ry), astig = build(dx)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                if astig:
                    rx, ry = carrier_referenced_fit_radius(
                        E, WL, dx, dy, astigmatic=True, on_aliased='ignore')
                    err = max(abs(rx / Rx - 1.0), abs(ry / Ry - 1.0))
                else:
                    r = carrier_referenced_fit_radius(E, WL, dx, dy,
                                                      on_aliased='ignore')
                    err = abs(r / Rx - 1.0)
            fr = _step_fractions(E, fracs)
            print('  %7.3f  %6.3f  %9.2e  ' % (dx * 1e6, h_target, err)
                  + ' '.join('%5.3f' % v for v in fr))


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _stats_from_note(note):
    def grab(key, stop):
        if key not in note:
            return float('nan')
        return float(note.split(key)[1].split(stop)[0])
    return (grab('k1 fit residual', '('), grab('k1 slope error', ','),
            'engaged' in note)


def cmd_ladder(b1_path, b7_path):
    import lumenairy.elements.lenses_maslov as LM
    b1 = _load(b1_path, 'b1_fixture')
    b7 = _load(b7_path, 'b7_fixture')

    def run_b1(E):
        rec = []

        def prog(phase, frac, note=''):
            if 'S6 input-wavevector saddle' in str(note):
                rec.append(str(note))
        b1._maslov(E, 'stationary_phase', progress=prog)
        return _stats_from_note(rec[0]) if rec else (float('nan'),) * 2 + (None,)

    def run_b7(E):
        rec = []
        b7._maslov_a(E, progress=lambda _s, _f, m: rec.append(str(m)))
        line = [m for m in rec if 'k1 slope error' in m]
        return _stats_from_note(line[0]) if line else (float('nan'),) * 2 + (None,)

    na = b1._na_in_cached()
    X, Y = b1._grid()
    r2 = X * X + Y * Y
    wr = b1._W

    def ab(kind, waves):
        u = X / wr
        v = Y / wr
        rho2 = (u * u + v * v)
        z = {'coma': (3 * rho2 - 2) * u, 'astig': u * u - v * v,
             'trefoil': u ** 3 - 3 * u * v * v, 'spherical': rho2 * rho2}[kind]
        z = z / np.sqrt(np.mean(z[r2 <= (2 * wr) ** 2] ** 2))
        return b1._field(tilt_x=na) * np.exp(1j * 2 * np.pi * waves * z)

    rows_b1 = [
        ('pure tilt (1 x NA)', b1._field(tilt_x=na)),
        ('converging f +40 mm', b1._field(curv_f=40e-3)),
        ('diverging f -25 mm', b1._field(curv_f=-25e-3)),
        ('coma 10 waves + tilt', ab('coma', 10.0)),
        ('astigmatism 10 waves + tilt', ab('astig', 10.0)),
        ('trefoil 10 waves + tilt', ab('trefoil', 10.0)),
        ('spherical 10 waves + tilt', ab('spherical', 10.0)),
    ]
    for frac in (0.4, 0.6, 0.8, 0.95):
        rows_b1.append(('hard aperture %.2f + tilt' % frac,
                        b1._field(tilt_x=na, hard_aperture=frac)))
    for s in (0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.3):
        rows_b1.append(('speckle %.3f rad on tilt' % s,
                        b1._field(tilt_x=na, speckle=s)))
    rows_b1.append(('white-noise phase', b1._field(tilt_x=na, speckle=6.0,
                                                   seed=3)))
    print('  bars: k1 fit residual %g, k1 slope error %g' % (
        LM._K1_FIT_RESIDUAL_MAX, LM._K1_DERIV_RESIDUAL_MAX))
    print('  chart 1 (test_audit2609_b1 fixture)')
    print('    %-34s %10s %10s  %s' % ('row', 'k1 resid', 'slope err',
                                       'engaged'))
    for tag, E in rows_b1:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            res, slope, eng = run_b1(E)
        print('    %-34s %10.3e %10.3e  %s' % (tag, res, slope, eng))
    rows_b7 = [('clean tilt 30 mrad', b7._field_a(tilt_x=3.0e-2)),
               ('converging f +40 mm', b7._field_a(curv_f=40e-3)),
               ('diverging f -25 mm', b7._field_a(curv_f=-25e-3))]
    for frac in (0.6, 0.8, 0.95):
        rows_b7.append(('hard edge %.2f + tilt 30 mrad' % frac,
                        b7._field_a(tilt_x=3.0e-2, hard=frac)))
    for s, seed in ((0.002, 11), (0.01, 11), (0.05, 11), (0.1, 11)):
        rows_b7.append(('speckle %.3f on tilt' % s, b7._field_a(tilt_x=3.0e-2)
                        * np.exp(1j * s * np.random.default_rng(seed)
                                 .standard_normal((b7._N_A, b7._N_A)))))
    print('  chart 2 (test_audit2609_b7 fixture)')
    for tag, E in rows_b7:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            res, slope, eng = run_b7(E)
        print('    %-34s %10.3e %10.3e  %s' % (tag, res, slope, eng))


def cmd_saddle():
    from lumenairy.elements.lenses_maslov import _wavefront_na
    n, dx = 256, 2e-6
    X, Y = _grid(n, dx, dx)
    G = np.exp(-(X ** 2 + Y ** 2) / (150e-6) ** 2)
    print('  input                                    3-sigma NA    vs 1e-3 bar')
    for tilt in (3.0e-4, 3.2e-4, 3.4e-4, 3.6e-4):
        E = G * np.exp(1j * K * tilt * X)
        v = _wavefront_na(E, dx, dx, WL)
        print('  uniform tilt %.2e rad                 %.4e   %s' % (
            tilt, v, 'above' if v > 1e-3 else 'below'))
    for R in (-1.0, -0.6, -0.4):
        E = G * np.exp(-1j * K * (X ** 2 + Y ** 2) / (2 * R))
        v = _wavefront_na(E, dx, dx, WL)
        print('  converging R %.2f m                      %.4e   %s' % (
            R, v, 'above' if v > 1e-3 else 'below'))
    for s in (0.002, 0.004, 0.008):
        E = G * np.exp(1j * s * np.random.default_rng(7).standard_normal(
            (n, n)))
        v = _wavefront_na(E, dx, dx, WL)
        print('  white phase noise %.3f rad (no tilt)     %.4e   %s' % (
            s, v, 'above' if v > 1e-3 else 'below'))


def cmd_thresholds():
    """The statistic under each threshold a changed helper feeds, on fields
    either side of it (run on both trees and compare)."""
    from lumenairy.propagators import gbd, fga
    from lumenairy.propagators import carrier as c
    from lumenairy.elements import _lens_traced as t
    n, dx = 128, 1e-6
    X, Y = _grid(n, dx, dx)
    G = np.exp(-(X ** 2 + Y ** 2) / (20e-6) ** 2)
    print('GBD tilt warning (_GBD_TILT_WARN_COS = %g)' % gbd._GBD_TILT_WARN_COS)
    for tilt, step in ((0.015, 0.5), (0.025, 0.5), (0.025, 1.5), (0.04, 2.0)):
        d = step / (K * tilt)
        Xs, Ys = _grid(n, d, d)
        E = (np.exp(-(Xs ** 2 + Ys ** 2) / (30 * d) ** 2)
             * np.exp(1j * K * tilt * Xs))
        v = gbd._mean_input_tilt(E, d, d, WL)
        print('  tilt %.3f at %.1f rad/px: reads %.5f -> %s' % (
            tilt, step, v, 'warn' if v > gbd._GBD_TILT_WARN_COS else 'quiet'))
    thr = t._NONCOLLIMATED_RESID_THRESH
    print('FGA router collimation residual (threshold %g)' % thr)
    for tag, E, dd in (
            ('tilted plane 0.05 rad', G * np.exp(1j * K * 0.05 * X), dx),
            ('converging R 3 mm', G * np.exp(-1j * K * (X ** 2 + Y ** 2)
                                             / (2 * 3e-3)), dx),
            ('converging R 6 mm + tilt 0.03',
             G * np.exp(1j * K * (0.03 * X - (X ** 2 + Y ** 2) / 12e-3)), dx),
            ('converging R 12 mm', G * np.exp(-1j * K * (X ** 2 + Y ** 2)
                                              / (2 * 12e-3)), dx)):
        v = t._carrier_residual_rms(fga._remove_global_tilt(E, dd, dd, WL),
                                    None, WL, dd, dd)
        print('  %-34s %.5e -> %s' % (tag, v, 'non-collimated' if v > thr
                                       else 'collimated'))
    print('field-kind guard (expect full field; fires = judged an envelope)')
    for h in (0.5, 1.0, 1.5, 2.0, 2.5):
        R = -K * dx * 30e-6 / h
        env = np.exp(-(X ** 2 + Y ** 2) / (30e-6) ** 2)
        full = env * np.exp(1j * K * (X ** 2 + Y ** 2) / (2 * R))
        for tag, E in (('full', full), ('envelope', env)):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    c._check_field_kind(E.astype(complex), R, WL, dx,
                                        expect='full', fn='probe',
                                        action='error')
                verdict = 'accepted'
            except ValueError:
                verdict = 'refused'
            print('  h %.1f rad/px, %-8s -> %s' % (h, tag, verdict))
    print('recommend_gbd_sampling on a hard-apertured tilted beam')
    Eh = G * np.exp(1j * K * 0.1 * X) * ((X ** 2 + Y ** 2) <= (25e-6) ** 2)
    print('  ', gbd.recommend_gbd_sampling(Eh.astype(complex), dx))


def cmd_m2():
    from lumenairy.analysis.beam_stats import M2
    n, dx = 256, 1e-6
    w = n * dx / 8
    X, Y = _grid(n, dx, dx)
    for h in (0.5, 1.0, 1.5):
        R = K * dx * w * math.sqrt(math.log(20.0)) / h
        E = (np.exp(-(X ** 2 + Y ** 2) / w ** 2)
             * np.exp(1j * K * (X ** 2 + Y ** 2) / (2 * R)))
        mx, my = M2(E, dx, WL)
        print('  edge step %.1f rad/px: M2 - 1 = %.3e, %.3e' % (h, mx - 1,
                                                              my - 1))


def cmd_straddle():
    from lumenairy.raytrace import from_field as ff
    j = np.arange(7) - 3.0
    E = np.exp(1j * (3.05 * j + 0.15 * j * j))[None, :].repeat(3, axis=0)
    dx = 1e-6
    L, _, _, _ = ff._angle_complex_gradient(
        E.astype(complex), dx, dx, np.array([3]), np.array([1]), K, 1e-4)
    print('  node derivative 3.05 rad/px, steps 2.90 / 3.20: reads %.4f '
          'rad/px' % (float(L[0]) * K * dx))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'ladder':
        cmd_ladder(sys.argv[2], sys.argv[3])
    else:
        globals()['cmd_' + cmd]()
