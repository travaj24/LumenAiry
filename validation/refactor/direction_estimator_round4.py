"""Round-4 measurements for the single local-direction estimator.

Run with the tree under test first on ``sys.path`` (any tree: the released
one, an earlier head, this one).

    python direction_estimator_round4.py sites <out.csv>
        every whole-field reduction the package changed, on interference
        fields (two beams, a 3x3 beam array), flat and with a common
        curvature, and on single tilted beams; with the exact continuum value
        of each reduction (from the analytic field gradient) and the
        momentum-form candidate computed here from the neighbour products;
    python direction_estimator_round4.py table <csv> [<csv> ...]
        prints the per-site table from the csv files of several trees;
    python direction_estimator_round4.py fit
        the curvature fit on the same fields: on_aliased='ignore' and the
        default call;
    python direction_estimator_round4.py route
        apply_real_lens_auto's choice on the two-beam ladder and on the
        single-valued fixtures of the tests that exercise it (decision only,
        no propagation; trees without the routing helper are read through
        the same zone rule they implement);
    python direction_estimator_round4.py tol
        the sign-less tolerance: one value for every dtype against the
        dtype-based one, on fields real up to rounding (double, single,
        single upcast to double), and what it costs.
"""
from __future__ import annotations

import csv
import math
import sys
import warnings

import numpy as np

warnings.simplefilter('ignore')
np.seterr(all='ignore')

LAM = 1.31e-6
K = 2 * np.pi / LAM
N, DX, W = 512, 2e-6, 150e-6


def _grid(n=N, d=DX):
    x = (np.arange(n) - n // 2) * d
    return np.meshgrid(x, x)


def _families():
    """(name, E, dE/dx, dE/dy) with the exact (analytic) gradient."""
    X, Y = _grid()
    env = np.exp(-(X ** 2 + Y ** 2) / W ** 2)
    dlx, dly = -2 * X / W ** 2, -2 * Y / W ** 2
    rng = np.random.default_rng(5)
    arr = []
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            a = 1.0 + 0.1 * rng.standard_normal()
            ph = rng.uniform(0, 2 * np.pi)
            arr.append((a, 0.02 * i, 0.02 * j, ph))
    comps = []
    for th in (0.01, 0.05):
        for eps in (0.0, 1e-3, 0.1):
            comps.append(('two beams +-%g, amp 1+%g' % (th, eps),
                          [(1.0, th, 0.0, 0.0), (1.0 + eps, -th, 0.0, 0.0)]))
    comps.append(('3x3 array 20 mrad', arr))
    for h in (0.5, 1.0, 1.5):
        comps.append(('one beam h %.1f' % h, [(1.0, h / (K * DX), 0.0, 0.0)]))
    for Rc in (np.inf, -0.05, -0.005):
        if np.isfinite(Rc):
            C = np.exp(1j * K * (X ** 2 + Y ** 2) / (2 * Rc))
            cx, cy = 1j * K * X / Rc, 1j * K * Y / Rc
            tag = 'R %g mm' % (Rc * 1e3)
        else:
            C, cx, cy, tag = 1.0, 0.0, 0.0, 'flat'
        for name, cs in comps:
            S = 0
            Sx = 0
            Sy = 0
            for a, tx, ty, ph in cs:
                e = a * np.exp(1j * (K * (tx * X + ty * Y) + ph))
                S = S + e
                Sx = Sx + 1j * K * tx * e
                Sy = Sy + 1j * K * ty * e
            E = env * C * S
            dEx = env * C * (Sx + S * (dlx + cx))
            dEy = env * C * (Sy + S * (dly + cy))
            yield '%s | %s' % (name, tag), Rc, E, dEx, dEy


def _momentum_pairs(E):
    px = E[:, 1:] * np.conj(E[:, :-1])
    py = E[1:, :] * np.conj(E[:-1, :])
    return px, py


def cmd_sites(out_csv):
    import lumenairy
    from lumenairy.analysis.beam_stats import M2
    from lumenairy.elements import _lens_traced as tr
    from lumenairy.propagators import carrier, fga, gbd
    X, Y = _grid()
    xm = 0.5 * (X[:, 1:] + X[:, :-1])
    ym = 0.5 * (Y[1:, :] + Y[:-1, :])
    rows = []
    for name, Rc, E, dEx, dEy in _families():
        I = np.abs(E) ** 2
        P = I.sum()
        jx = np.imag(np.conj(E) * dEx)      # exact momentum density, rad/m
        jy = np.imag(np.conj(E) * dEy)
        # --- exact continuum values of each reduction
        t_true = (jx.sum() / (K * P), jy.sum() / (K * P))
        inv_true = (jx * X + jy * Y).sum() / (K * (I * (X ** 2 + Y ** 2)).sum())
        cxc = (X * I).sum() / P
        cross_true = ((X - cxc) * jx).sum() / P
        # M2 with the exact cross term (the other moments as M2 forms them)
        sx2 = ((X - cxc) ** 2 * I).sum() / P
        F = np.fft.fftshift(np.fft.fft2(E))
        kx = np.fft.fftshift(np.fft.fftfreq(N, DX)) * 2 * np.pi
        KX, _ = np.meshgrid(kx, kx)
        Ia = np.abs(F) ** 2
        ck = (KX * Ia).sum() / Ia.sum()
        skx2 = ((KX - ck) ** 2 * Ia).sum() / Ia.sum()
        m2_true = math.sqrt(max(4 * (sx2 * skx2 - cross_true ** 2), 0.0))
        # local slope at the nodes for the RMS readings (bright support)
        mag = np.abs(E)
        msk = mag > 0.05 * mag.max()
        lx_t = (jx / np.where(I > 0, I, np.inf) / K)[msk]
        ly_t = (jy / np.where(I > 0, I, np.inf) / K)[msk]
        rms_true = math.sqrt(np.mean(lx_t ** 2) + np.mean(ly_t ** 2))
        # --- momentum-form candidates from the neighbour products
        px, py = _momentum_pairs(E)
        pwx = 0.5 * (I[:, 1:] + I[:, :-1])
        pwy = 0.5 * (I[1:, :] + I[:-1, :])
        t_mom = (np.imag(px).sum() / (DX * pwx.sum() * K),
                 np.imag(py).sum() / (DX * pwy.sum() * K))
        inv_mom = ((np.imag(px) / DX * xm).sum() + (np.imag(py) / DX * ym).sum()
                   ) / (K * (I * (X ** 2 + Y ** 2)).sum())
        cross_mom = ((xm - cxc) * np.imag(px) / DX).sum() / P
        m2_mom = math.sqrt(max(4 * (sx2 * skx2 - cross_mom ** 2), 0.0))
        # --- the sites of the tree under test
        a2 = I
        vals = {}
        vals['gbd mean tilt |t|'] = (gbd._mean_input_tilt(E, DX, DX, LAM),
                                     math.hypot(*t_true), math.hypot(*t_mom))
        vals['fga mean tilt tx'] = (fga._global_mean_tilt(E, DX, DX, LAM)[0],
                                    t_true[0], t_mom[0])
        vals['fga marginal 1/R'] = (
            fga._input_marginal_slope(E, a2, X, Y, DX, DX, LAM, 1.0),
            inv_true, inv_mom)
        vals['M2x'] = (M2(E, DX, LAM)[0], m2_true, m2_mom)
        try:
            r = tr._carrier_residual_rms(E, None, LAM, DX, DX)
        except TypeError:
            r = tr._carrier_residual_rms(E, None, LAM, DX)
        vals['traced residual rms'] = (r, rms_true, float('nan'))
        try:
            st = tr._input_tilt_stats(E, LAM, DX, dy=DX)
        except TypeError:
            st = tr._input_tilt_stats(E, LAM, DX)
        # coherence ratio: |mean step| / rms step over the bright support
        lxm = (jx / np.where(I > 0, I, np.inf) / K)
        vals['traced coherence'] = (st[1], float('nan'), float('nan'))
        del lxm
        try:
            th = carrier._envelope_mean_direction(E, DX, LAM, dy=DX)
        except TypeError:
            th = carrier._envelope_mean_direction(E, DX, LAM)
        vals['envelope mean theta_x'] = (th[0], t_true[0], t_mom[0])
        # the screen check's reduction is the pair-weighted mean of its
        # output beamlet; read here through the formula the tree uses
        o = E
        gx = np.angle(o[:, 1:] * np.conj(o[:, :-1])) / (K * DX)
        wx = np.abs(o[:, 1:]) * np.abs(o[:, :-1])
        try:
            from lumenairy._math.local_direction import mean_wavevector
            sc = mean_wavevector(o, DX, DX, kind='weighted', xp=np)[0] / K
        except ImportError:
            sc = float((gx * wx).sum() / wx.sum())
        vals['screen-check mean tx'] = (sc, t_true[0], t_mom[0])
        for site, (v, t, m) in vals.items():
            rows.append([site, name, Rc, repr(float(v)), repr(float(t)),
                         repr(float(m))])
    with open(out_csv, 'w', newline='') as fh:
        wr = csv.writer(fh)
        wr.writerow(['site', 'field', 'R', 'value', 'truth', 'momentum'])
        wr.writerows(rows)
    print('done', out_csv, lumenairy.__file__)


def _err(v, t):
    if not (np.isfinite(v) and np.isfinite(t)):
        return '%10s' % ('nan' if not np.isfinite(v) else '-')
    if abs(t) < 1e-12:
        return '%+10.2e' % (v - t)
    return '%+10.2e' % (v / t - 1)


def cmd_table(*paths):
    data = []
    tags = []
    for p in paths:
        tag = p.replace('\\', '/').rsplit('/', 1)[-1].replace('.csv', '')
        tags.append(tag)
        with open(p) as fh:
            data.append({(r['site'], r['field']): r for r in csv.DictReader(fh)})
    sites = []
    fields = []
    for key in data[0]:
        if key[0] not in sites:
            sites.append(key[0])
        if key[1] not in fields:
            fields.append(key[1])
    print('relative error value/truth - 1 (absolute value - truth where the'
          ' truth is 0); truth = the reduction on the exact gradient;'
          ' "mom" = the momentum form from the neighbour products')
    for s in sites:
        print('\n== %s' % s)
        print('%-40s %12s ' % ('field', 'truth') + ''.join(
            '%11s' % t[-10:] for t in tags) + '%11s' % 'mom')
        for f in fields:
            r0 = data[0].get((s, f))
            if r0 is None:
                continue
            t = float(r0['truth'])
            if not np.isfinite(t):      # no exact value: the readings
                cells = ''.join(' %+10.3e' % float(d[(s, f)]['value'])
                                for d in data)
            else:
                cells = ''.join(' ' + _err(float(d[(s, f)]['value']), t)
                                for d in data)
            print('%-40s %+12.4e' % (f, t) + cells + ' '
                  + _err(float(r0['momentum']), t))


# --------------------------------------------------------------------------
def cmd_fit():
    from lumenairy.propagators import carrier
    X, Y = _grid()
    print('carrier_referenced_fit_radius: R_fit / R - 1 (on_aliased="ignore")'
          ' and what the DEFAULT call (guard on) returns; alias = the guard\'s'
          ' measure, bar 5 % (this tree: fraction of usable bright pairs at or'
          ' above 0.7 pi; the released tree: of every bright pair at or above'
          ' its own 0.5 pi)')
    for name, Rc, E, _, _ in _families():
        if not np.isfinite(Rc):
            continue
        try:
            r = carrier.carrier_referenced_fit_radius(E, LAM, DX, DX,
                                                      on_aliased='ignore')
            ign = '%+.3e' % (r / Rc - 1)
        except Exception as e:      # noqa: BLE001 -- reported, not hidden
            ign = 'ERR %s' % type(e).__name__
        try:
            r = carrier.carrier_referenced_fit_radius(E, LAM, DX, DX)
            dft = 'returns %+.3e' % (r / Rc - 1)
        except ValueError as e:
            dft = 'REFUSED (%s)' % str(e)[:40]
        try:
            al = carrier._carrier_fit_alias_fraction(E, step_frac=0.7,
                                                     usable_only=True)
        except TypeError:
            # the released guard: every bright pair, its own step bar
            al = carrier._carrier_fit_alias_fraction(E)
        print('  %-44s ignore %-12s default %-40s alias %.4f' % (
            name, ign, dft, al))


# --------------------------------------------------------------------------
def _route_of(fga, E, presc, lam, dx, opd):
    if hasattr(fga, '_auto_route'):
        return fga._auto_route(E, presc, lam, dx, dx, opd, 3.0, None, 0.06)
    # the released rule, as apply_real_lens_auto implements it there
    zone = fga._caustic_zone(E, dx, presc, lam)
    if zone is None:
        return 'gbd'
    na = max(fga._default_p_max(presc, lam) / 1.6, 1e-3)
    pad = 3.0 * lam / (na * na)
    return 'fga' if (zone[0] - pad) <= opd <= (zone[1] + pad) else 'gbd'


def cmd_route():
    import lumenairy as la
    from lumenairy.propagators import fga
    lam = 1.0e-6
    n, dx = 192, 2.0e-6
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    k0 = 2 * np.pi / lam
    fast = la.make_singlet(1.2e-3, -1.2e-3, 0.8e-3, 'N-BK7', aperture=0.30e-3)
    na = fga._system_na(fast, lam)

    def beam(t, amp=1.0, w=100e-6, x0=0.0):
        return (amp * np.exp(-((X - x0) ** 2 + Y ** 2) / w ** 2)
                * np.exp(1j * k0 * t * X)).astype(complex)
    two = beam(0.05) + beam(-0.05)
    ladder = [('exact symmetric', two)]
    for e in (1e-12, 1e-9, 1e-6, 1e-3):
        ladder.append(('one beam x (1+%g)' % e, beam(0.05, 1 + e) + beam(-0.05)))
    ladder.append(('fft round trip', np.fft.ifft2(np.fft.fft2(two))))
    planes = (0.5e-3, 0.9e-3, 1.027e-3, 1.2e-3, 2.0e-3, 3.0e-3)
    print('two-beam ladder (+-0.05 rad, w 100 um, N 192, dx 2 um, fast '
          'singlet); planes (mm): %s' % ', '.join('%.3f' % (p * 1e3)
                                                  for p in planes))
    for nm, E in ladder:
        sc = fga._tilt_dispersion(E, dx, dx, lam, na)
        ch = [_route_of(fga, E, fast, lam, dx, p) for p in planes]
        print('  %-22s dispersion %.4f (bar 0.06)  auto: %s' % (
            nm, sc, ' '.join(ch)))
    # single-valued fixtures of the tests that read the zone or the auto
    # router: tests/unit/test_audit2609_a4_fga_s10.py (fast and slow
    # singlets), tests/unit/test_fga.py (plano-convex f ~ 38.8 mm, 633 nm),
    # tests/unit/numerics_history_probe.py (f ~ 40 mm singlet, 1310 nm)
    print('single-valued fixtures (fast singlet, same planes)')
    single = [('a4 beam on axis w 100', beam(0.0)),
              ('a4 beam tilt 0.02', beam(0.02)),
              ('a4 beam tilt 0.05', beam(0.05)),
              ('a4 tilt 0.05 dec 80 w 60', beam(0.05, w=60e-6, x0=80e-6)),
              ('a4 beam dec 80 w 60', beam(0.0, w=60e-6, x0=80e-6))]
    for nm, E in single:
        sc = fga._tilt_dispersion(E, dx, dx, lam, na)
        ch = [_route_of(fga, E, fast, lam, dx, p) for p in planes]
        print('  %-26s dispersion %.4f  auto: %s' % (nm, sc, ' '.join(ch)))
    slow = la.make_singlet(100e-3, -100e-3, 3e-3, 'N-BK7', aperture=0.20e-3)
    E = beam(0.0, w=80e-6)
    sc = fga._tilt_dispersion(E, dx, dx, lam, fga._system_na(slow, lam))
    ch = [_route_of(fga, E, slow, lam, dx, p) for p in (0.0, 50e-3, 98e-3)]
    print('  %-26s dispersion %.4f  auto at 0 / 50 / 98 mm: %s' % (
        'a4 slow singlet w 80', sc, ' '.join(ch)))
    wl = 0.633e-6
    pcx = {'name': 'pcx', 'aperture_diameter': 2.8e-3,
           'surfaces': [
               {'radius': 20e-3, 'conic': 0.0, 'glass_before': 'air',
                'glass_after': 'N-BK7', 'semi_diameter': 1.4e-3},
               {'radius': np.inf, 'conic': 0.0, 'glass_before': 'N-BK7',
                'glass_after': 'air', 'semi_diameter': 1.4e-3}],
           'thicknesses': [2.5e-3]}
    nn, d2 = 128, 10e-6
    xs = (np.arange(nn) - nn / 2) * d2
    XX, YY = np.meshgrid(xs, xs)
    u0 = np.exp(-(XX ** 2 + YY ** 2) / (0.9e-3) ** 2).astype(complex)
    sc = fga._tilt_dispersion(u0, d2, d2, wl, fga._system_na(pcx, wl))
    ch = [_route_of(fga, u0, pcx, wl, d2, p) for p in (15e-3, 38e-3)]
    print('  %-26s dispersion %.4f  auto at 15 / 38 mm: %s' % (
        'test_fga collimated', sc, ' '.join(ch)))
    wl = 1.31e-6
    hp = la.make_singlet(R1=40e-3, R2=-40e-3, d=3e-3, glass='N-BK7',
                         aperture=1.2e-3)
    nn, d3 = 256, 6e-6
    xs = (np.arange(nn) - nn / 2) * d3
    XX, YY = np.meshgrid(xs, xs)
    for nm, E in (('history probe E', np.exp(-(XX ** 2 + YY ** 2)
                                             / (0.25e-3) ** 2)),
                  ('history probe E2', np.exp(-((XX - 0.2e-3) ** 2 + YY ** 2)
                                              / (0.2e-3) ** 2))):
        E = E.astype(complex)
        sc = fga._tilt_dispersion(E, d3, d3, wl, fga._system_na(hp, wl))
        ch = [_route_of(fga, E, hp, wl, d3, p) for p in (0.0, 36e-3)]
        print('  %-26s dispersion %.4f  auto at 0 / 36 mm: %s' % (
            nm, sc, ' '.join(ch)))


# --------------------------------------------------------------------------
def cmd_tol():
    from lumenairy._math import local_direction as ld
    from lumenairy.analysis.beam_stats import M2
    from lumenairy.propagators import carrier, fga, gbd

    def readings(E, n, d, X, Y):
        a2 = np.abs(E) ** 2
        R = carrier.carrier_referenced_fit_radius(E, LAM, d, d,
                                                  on_aliased='ignore')
        inv = 0.0 if not np.isfinite(R) else 1.0 / R
        ft = math.hypot(*fga._global_mean_tilt(E, d, d, LAM))
        fi = fga._input_marginal_slope(E, a2, X, Y, d, d, LAM, 1.0)
        m2 = M2(E, d, LAM)[0]
        return (gbd._mean_input_tilt(E, d, d, LAM), inv, ft, fi, m2)

    def fixtures():
        # (a) the round-3 fixtures: n 256, dx 2 um
        X, Y = _grid(256, 2e-6)
        w, x0 = 80e-6, 23e-6
        hg = (X - x0) * np.exp(-((X - x0) ** 2 + Y ** 2) / w ** 2)
        fr = np.cos(2 * np.pi * X / 37e-6) * np.exp(-(X ** 2 + Y ** 2) / w ** 2)
        yield 'HG10 decentred', hg.astype(complex), 256, 2e-6, X, Y
        yield 'cos fringe', fr.astype(complex), 256, 2e-6, X, Y
        # (b) the review's fixture: n 128, dx 1 um, HG10 at 7.3 um
        X, Y = _grid(128, 1e-6)
        hg2 = ((X - 7.3e-6) * np.exp(-((X - 7.3e-6) ** 2 + (Y + 3e-6) ** 2)
                                     / (20e-6) ** 2)).astype(complex)
        yield 'HG10 (review)', hg2, 128, 1e-6, X, Y

    def variants(a):
        yield 'c128 exact', a
        yield 'c128 global phase', a * np.exp(0.7j)
        yield 'c128 fft round trip', np.fft.ifft2(np.fft.fft2(a))
        yield 'c128 both', np.fft.ifft2(np.fft.fft2(a * np.exp(0.7j)))
        yield 'c64 global phase', (a * np.exp(0.7j)).astype(np.complex64)
        yield 'c64 both', np.fft.ifft2(np.fft.fft2(a * np.exp(0.7j))).astype(
            np.complex64)
        yield 'c64 -> c128 upcast', (a * np.exp(0.7j)).astype(
            np.complex64).astype(np.complex128)
        yield 'c64 both -> c128', np.fft.ifft2(np.fft.fft2(
            a * np.exp(0.7j))).astype(np.complex64).astype(np.complex128)

    real_tol = ld._signless_tol
    rules = (('dtype sqrt(eps) (04c0e37b)',
              lambda p, xp: math.sqrt(float(np.finfo(np.real(p).dtype).eps))),
             ('one value 3.45e-4', real_tol))
    print('readings of fields real up to rounding (exact answer: 0, 0, 0, 0;'
          ' M2 as the exactly-real field); columns: gbd tilt, fit 1/R (1/m),'
          ' fga tilt, fga 1/R (1/m), M2x')
    try:
        for rname, rule in rules:
            ld._signless_tol = rule
            print('rule: %s' % rname)
            for fname, a, n, d, X, Y in fixtures():
                for vname, E in variants(a):
                    t, inv, ft, fi, m2 = readings(E, n, d, X, Y)
                    print('  %-15s %-20s %9.2e %10.2e %9.2e %10.2e %10.6f' % (
                        fname, vname, t, inv, ft, fi, m2))
        ld._signless_tol = real_tol
        print('cost 1: complex noise of relative size s on the review HG10'
              ' (c128): read as direction once above the tolerance')
        X, Y = _grid(128, 1e-6)
        hg2 = ((X - 7.3e-6) * np.exp(-((X - 7.3e-6) ** 2 + (Y + 3e-6) ** 2)
                                     / (20e-6) ** 2)).astype(complex)
        rng = np.random.default_rng(0)
        nz = (rng.standard_normal(hg2.shape)
              + 1j * rng.standard_normal(hg2.shape)) / np.sqrt(2)
        for s in (1e-12, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3):
            E = hg2 + s * np.abs(hg2).max() * nz
            t, inv, ft, fi, m2 = readings(E, 128, 1e-6, X, Y)
            print('  noise %7.0e  %9.2e %10.2e %9.2e %10.2e %10.6f' % (
                s, t, inv, ft, fi, m2))
        print('cost 2: plane wave of step pi - delta, node reading / pi'
              ' (1.000 = read; 0.000 = sign-less)')
        j = np.arange(32)
        for dt in (np.complex128, np.complex64):
            cells = []
            for dl in (1e-8, 1e-6, 1e-4, 3e-4, 3.4e-4, 3.6e-4, 4e-4, 1e-3,
                       1e-2):
                E = np.exp(1j * (np.pi - dl) * j)[None, :].repeat(3, 0)
                E = E.astype(dt)
                v = float(ld.local_phase_slope(E, 1.0, -1)[1, 10]) / np.pi
                cells.append('%.1e:%+.3f' % (dl, v))
            print('  %-11s %s' % (dt.__name__, ' '.join(cells)))
    finally:
        ld._signless_tol = real_tol


if __name__ == '__main__':
    c = sys.argv[1]
    if c == 'sites':
        cmd_sites(sys.argv[2])
    elif c == 'table':
        cmd_table(*sys.argv[2:])
    else:
        globals()['cmd_' + c]()
