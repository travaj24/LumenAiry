"""Round-3 measurements for the single local-direction estimator.

    python direction_estimator_round3.py tol
        the sign-less rule's tolerance: readings of fields that are real up
        to rounding, for several tolerances (the kernel's _signless_tol is
        replaced for the measurement);
    python direction_estimator_round3.py refuse <out.csv>
        the curvature fit's error and its refusal measures versus pitch on
        eleven field families (written as a csv for the bar selection);
    python direction_estimator_round3.py fgamean
        forms of the FGA whole-grid mean tilt against the exact mean;
    python direction_estimator_round3.py zone
        the caustic zone and the routing that reads it on a symmetric
        two-beam field and perturbations of it (runs on either tree);
    python direction_estimator_round3.py misc
        grid-limit constructions, a step just under pi, M2 on a 1.5:1 grid.
"""
from __future__ import annotations

import csv
import math
import sys
import warnings

import numpy as np

warnings.simplefilter('ignore')
np.seterr(all='ignore')


def _grid(n, dx, dy, ny=None):
    ny = n if ny is None else ny
    x = (np.arange(n) - n / 2) * dx
    y = (np.arange(ny) - ny / 2) * dy
    return np.meshgrid(x, y)


# --------------------------------------------------------------------------
def cmd_tol():
    from lumenairy._math import local_direction as ld
    from lumenairy.propagators import carrier, fga, gbd
    lam = 1.31e-6
    k = 2 * np.pi / lam
    n, dx = 256, 2e-6
    X, Y = _grid(n, dx, dx)
    w, x0 = 80e-6, 23e-6
    hg = (X - x0) * np.exp(-((X - x0) ** 2 + Y ** 2) / w ** 2)
    fr = np.cos(2 * np.pi * X / 37e-6) * np.exp(-(X ** 2 + Y ** 2) / w ** 2)
    rng = np.random.default_rng(4)

    def variants(a):
        a = a.astype(complex)
        pk = float(np.abs(a).max())
        yield 'exact real', a
        yield 'x exp(0.3i)', a * np.exp(0.3j)
        yield 'fft round trip', np.fft.ifft2(np.fft.fft2(a))
        yield 'both', np.fft.ifft2(np.fft.fft2(a * np.exp(0.3j)))
        yield '1e-12 noise', a + 1e-12 * pk * (rng.standard_normal(a.shape)
                                               + 1j * rng.standard_normal(a.shape))
    eps = np.finfo(np.float64).eps
    tols = (('exact only (round 2)', 0.0), ('64 eps', 64 * eps),
            ('1e4 eps', 1e4 * eps), ('sqrt(eps)', math.sqrt(eps)))
    real_tol = ld._signless_tol
    print('readings of real-up-to-rounding fields (exactly-real answer: 0 for'
          ' all; 1/R in 1/m, tilts as direction cosines)')
    print('%-20s %-14s %-15s %10s %10s %10s %10s %10s %10s %10s' % (
        'tolerance', 'fixture', 'variant', 'gbd tilt', 'fit 1/R', 'fga tilt',
        'fga 1/R', 'M2 cross', 'node max', 'node max*'))
    try:
        for tname, tval in tols:
            ld._signless_tol = (lambda p, xp, _v=tval: _v)
            for fname, a in (('HG10 decentred', hg), ('cos fringe', fr)):
                for vname, E in variants(a):
                    t = gbd._mean_input_tilt(E, dx, dx, lam)
                    R = carrier.carrier_referenced_fit_radius(
                        E, lam, dx, dx, on_aliased='ignore')
                    inv = 0.0 if not np.isfinite(R) else 1.0 / R
                    ft = math.hypot(*fga._global_mean_tilt(E, dx, dx, lam))
                    a2 = np.abs(E) ** 2
                    fi = fga._input_marginal_slope(E, a2, X, Y, dx, dx, lam, 1.0)
                    kx, ky = ld.local_wavevector(E, dx, dx)
                    I = a2
                    P = I.sum()
                    cx = (X * I).sum() / P
                    cross = float(((X - cx) * I * kx).sum() / P)
                    L = np.hypot(kx, ky) / k
                    amp = np.abs(E)
                    nm_all = float(np.nanmax(L))
                    nm_lit = float(np.nanmax(L[amp > 1e-6 * amp.max()]))
                    print('%-20s %-14s %-15s %10.2e %10.2e %10.2e %10.2e %10.2e'
                          ' %10.2e %10.2e' % (tname, fname, vname, t, inv, ft,
                                              fi, cross, nm_lit, nm_all))
    finally:
        ld._signless_tol = real_tol
    print('node max = largest direction cosine of the node map where |E| >'
          ' 1e-6 peak; node max* = over every pixel')


# --------------------------------------------------------------------------
def _fams():
    """name -> (build(dx) -> (E, dx, dy, R_truth or (Rx, Ry) or inf),
    dx_of(h), h grid)."""
    lam = 1.31e-6
    k = 2 * np.pi / lam

    def gauss(w, R, span, tilt=0.0, aspect=1.0, x0=0.0):
        def b(dx):
            dy = aspect * dx
            n = int(round(span / dx)); n += n % 2
            ny = int(round(span / dy)); ny += ny % 2
            X, Y = _grid(n, dx, dy, ny)
            Rx, Ry = (R, R) if not isinstance(R, tuple) else R
            ph = k * (X ** 2 / (2 * Rx) + Y ** 2 / (2 * Ry) + tilt * X)
            A = np.exp(-((X - x0) ** 2 + Y ** 2) / w ** 2)
            return A * np.exp(1j * ph), dx, dy, R
        return b

    def other(kind, R, span, w, a=0.0):
        def b(dx):
            n = int(round(span / dx)); n += n % 2
            X, Y = _grid(n, dx, dx)
            r2 = X ** 2 + Y ** 2
            if kind == 'supergauss':
                A = np.exp(-(r2 / w ** 2) ** 2)
            elif kind == 'disc':
                A = (r2 <= w * w).astype(float)
            elif kind == 'pedestal':
                A = np.exp(-r2 / w ** 2) + 0.03
            else:   # two lobes
                A = (np.exp(-((X - a) ** 2 + Y ** 2) / w ** 2)
                     + np.exp(-((X + a) ** 2 + Y ** 2) / w ** 2))
            return A * np.exp(1j * k * r2 / (2 * R)), dx, dx, R
        return b

    def twobeam(dx):
        n = int(round(0.384e-3 / dx)); n += n % 2
        X, Y = _grid(n, dx, dx)
        G = np.exp(-(X ** 2 + Y ** 2) / (100e-6) ** 2)
        t = 0.05 * 1.31 / 1.0         # same step per pixel as 50 mrad at 1 um
        return (G * np.exp(1j * k * t * X) + G * np.exp(-1j * k * t * X),
                dx, dx, np.inf)

    hs = np.round(np.arange(0.3, 3.51, 0.1), 3)
    rows = [
        ('A gauss w200 R-2mm', gauss(200e-6, -2e-3, 1.6e-3), 200e-6 / 2e-3),
        ('B gauss w100 R+5mm', gauss(100e-6, 5e-3, 0.8e-3), 100e-6 / 5e-3),
        ('C A + tilt 20 mrad', gauss(200e-6, -2e-3, 1.6e-3, tilt=0.02),
         200e-6 / 2e-3 + 0.02),
        ('D astig 1.5:1', gauss(150e-6, (-2e-3, -4e-3), 1.2e-3, aspect=1.5),
         max(150e-6 / 2e-3, 1.5 * 150e-6 / 4e-3)),
        ('E gauss w400 R-20mm', gauss(400e-6, -20e-3, 3.2e-3), 400e-6 / 20e-3),
        ('F supergauss2 w120', other('supergauss', -2e-3, 1.2e-3, 120e-6),
         120e-6 / 2e-3),
        ('G hard disc a300', other('disc', -2e-3, 0.8e-3, 300e-6),
         300e-6 / 2e-3),
        ('H gauss + 3% pedestal', other('pedestal', -2e-3, 1.2e-3, 100e-6),
         100e-6 / 2e-3),
        ('I two lobes +-200um', other('lobes', -2e-3, 1.0e-3, 60e-6, 200e-6),
         260e-6 / 2e-3),
        ('J astig+tilt 1.5:1', gauss(120e-6, (-2e-3, -4e-3), 1.2e-3,
                                     tilt=0.02, aspect=1.5),
         max(120e-6 / 2e-3 + 0.02, 1.5 * 120e-6 / 4e-3)),
    ]
    out = []
    for name, b, slope in rows:
        out.append((name, b, [(h, h / (k * slope)) for h in hs]))
    out.append(('K real two beams', twobeam,
                [(h, h / (k * 0.05 * 1.31)) for h in (0.3, 0.5, 0.63, 0.8,
                                                      1.0, 1.5, 2.0)]))
    return out


def fit_weight_fraction(E, dx, dy, centre, step_frac, axis=None):
    """Fraction of the curvature fit's OWN weight that sits on pairs whose
    wrapped phase step is at or above ``step_frac * pi``.

    The weight of a pair is what :func:`_fit_carrier_inv` sums into its
    denominator: the pair weight ``|E[i+1]| |E[i]|`` of a usable pair
    (:func:`lumenairy._math.local_direction.pair_usable`) times the squared
    moment arm about ``centre`` -- over EVERY pair of the field, with no
    bright mask, so a dim pedestal that carries the moment is counted.
    ``axis=None`` pools both axes, ``1`` / ``0`` reads x / y alone.  Returns
    0.0 on a field with no usable weight, NaN when the field is not finite.
    """
    from lumenairy._math.local_direction import pair_usable, phase_steps
    E = np.asarray(E)
    ny, nx = E.shape[-2], E.shape[-1]
    x = (np.arange(nx, dtype=np.float64) - nx / 2) * dx - float(centre[0])
    y = (np.arange(ny, dtype=np.float64) - ny / 2) * dy - float(centre[1])
    thr = float(step_frac) * np.pi
    tot = 0.0
    bad = 0.0
    for ax, coord in ((1, x), (0, y)):
        if axis is not None and axis != ax:
            continue
        a = -1 if ax == 1 else -2
        s = np.abs(phase_steps(E, a, xp=np))
        if ax == 1:
            w = np.abs(E[:, 1:]) * np.abs(E[:, :-1])
            arm = (0.5 * (coord[1:] + coord[:-1]))[None, :] ** 2
        else:
            w = np.abs(E[1:, :]) * np.abs(E[:-1, :])
            arm = (0.5 * (coord[1:] + coord[:-1]))[:, None] ** 2
        w = np.where(pair_usable(E, a, xp=np), w, 0.0) * arm
        tot += float(w.sum())
        bad += float(w[s >= thr].sum())
    if not (np.isfinite(tot) and np.isfinite(bad)):
        return float('nan')
    return bad / tot if tot > 0.0 else 0.0


def cmd_refuse(out_csv):
    from lumenairy.propagators import carrier as c
    lam = 1.31e-6
    fracs = (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.975)
    fields = ['family', 'h', 'dx_um', 'err', 'inf', 'old_alias07']
    fields += ['pool_%g' % s for s in fracs] + ['axmax_%g' % s for s in fracs]
    with open(out_csv, 'w', newline='') as fh:
        wr = csv.writer(fh)
        wr.writerow(fields)
        for name, build, grid in _fams():
            for h, dx in grid:
                E, ddx, ddy, R = build(dx)
                astig = isinstance(R, tuple)
                if astig:
                    rx, ry = c.carrier_referenced_fit_radius(
                        E, lam, ddx, ddy, astigmatic=True, on_aliased='ignore')
                    err = max(abs(rx / R[0] - 1), abs(ry / R[1] - 1))
                    isinf = False
                else:
                    r = c.carrier_referenced_fit_radius(E, lam, ddx, ddy,
                                                        on_aliased='ignore')
                    isinf = not np.isfinite(r)
                    # truth inf (the real two-beam field): the error is the
                    # false direction at the 100 um beam radius, 100 um / R
                    err = (0.0 if (isinf and not np.isfinite(R)) else
                           (abs(100e-6 / r) if not np.isfinite(R)
                            else abs(r / R - 1)))
                cen = c._envelope_amp_centroid(E, ddx, ddy)
                old = c._carrier_fit_alias_fraction(E, step_frac=0.7)
                pool = [fit_weight_fraction(E, ddx, ddy, cen, s)
                        for s in fracs]
                axm = [max(fit_weight_fraction(E, ddx, ddy, cen, s, 1),
                           fit_weight_fraction(E, ddx, ddy, cen, s, 0))
                       for s in fracs]
                wr.writerow([name, h, round(ddx * 1e6, 5), '%.4e' % err,
                             int(isinf), '%.4f' % old]
                            + ['%.5e' % v for v in pool]
                            + ['%.5e' % v for v in axm])
                fh.flush()
    print('done', out_csv)


# --------------------------------------------------------------------------
def cmd_fgamean():
    from lumenairy._math.local_direction import (local_direction_cosines,
                                                 mean_wavevector, phase_steps)
    wl = 1.0e-6
    k = 2 * np.pi / wl
    n, dx, w, tx, ty = 256, 1e-6, 40e-6, 0.02, -0.01

    def field(h, kind):
        R = w / (h / (k * dx) - tx)
        X, Y = _grid(n, dx, dx)
        r2 = X ** 2 + Y ** 2
        if kind == 'centred':
            A = np.exp(-r2 / w ** 2)
        elif kind == 'decentred':
            A = np.exp(-((X - 30e-6) ** 2 + Y ** 2) / w ** 2)
        else:
            A = (np.exp(-((X - 40e-6) ** 2 + Y ** 2) / (25e-6) ** 2)
                 + 0.5 * np.exp(-((X + 40e-6) ** 2 + Y ** 2) / (25e-6) ** 2))
        E = A * np.exp(1j * k * (tx * X + ty * Y + r2 / (2 * R)))
        return E, X, Y, tx + X / R, ty + Y / R

    def base_form(E):
        a2 = np.abs(E) ** 2
        px = np.zeros_like(a2)
        py = np.zeros_like(a2)
        px[:, :-1] = phase_steps(E, -1, xp=np) / (k * dx)
        py[:-1, :] = phase_steps(E, -2, xp=np) / (k * dx)
        return (a2 * px).sum() / a2.sum(), (a2 * py).sum() / a2.sum()

    def node_form(E):
        a2 = np.abs(E) ** 2
        px, py = local_direction_cosines(E, dx, dx, wl, at='node', xp=np)
        return (a2 * px).sum() / a2.sum(), (a2 * py).sum() / a2.sum()

    def mw(kind):
        def f(E):
            gx, gy = mean_wavevector(E, dx, dx, kind=kind, xp=np)
            return gx / k, gy / k
        return f
    forms = (('base (fwd, a2)', base_form), ('node (round 2)', node_form),
             ('weighted pairs', mw('weighted')),
             ('circular pairs', mw('circular')))
    print('relative error of the x mean tilt | absolute error of the y mean'
          ' tilt, against the |E|^2-weighted mean of the exact directions')
    for kind in ('centred', 'decentred', 'two unequal lobes'):
        print(kind)
        print('   h   ' + ''.join('%-30s' % nm for nm, _ in forms))
        for h in (0.5, 1.0, 1.5, 2.0, 2.25, 2.5, 2.75, 3.0):
            E, X, Y, Lx, My = field(h, kind)
            a2 = np.abs(E) ** 2
            rx = (a2 * Lx).sum() / a2.sum()
            ry = (a2 * My).sum() / a2.sum()
            cells = []
            for _, f in forms:
                gx, gy = f(E)
                cells.append('%9.3e | %9.3e         ' % (abs(gx / rx - 1),
                                                       abs(gy - ry)))
            print('  %4.2f ' % h + ''.join(cells))


# --------------------------------------------------------------------------
def cmd_zone():
    import lumenairy as la
    from lumenairy.propagators import fga
    lam = 1.0e-6
    n, dx = 192, 2.0e-6
    X, Y = _grid(n, dx, dx)
    k0 = 2 * np.pi / lam
    fast = la.make_singlet(1.2e-3, -1.2e-3, 0.8e-3, 'N-BK7', aperture=0.30e-3)

    def beam(t, amp=1.0):
        return (amp * np.exp(-(X ** 2 + Y ** 2) / (100e-6) ** 2)
                * np.exp(1j * k0 * t * X))
    two = beam(0.05) + beam(-0.05)
    variants = [('exact symmetric', two)]
    for e in (1e-12, 1e-9, 1e-6, 1e-3):
        variants.append(('one beam x (1+%g)' % e,
                         beam(0.05, 1 + e) + beam(-0.05)))
    variants.append(('fft round trip', np.fft.ifft2(np.fft.fft2(two))))
    na = max(fga._default_p_max(fast, lam) / 1.6, 1e-3)
    pad = 3.0 * lam / (na * na)
    planes = (0.5e-3, 0.9e-3, 1.027e-3, 1.2e-3, 2.0e-3, 3.0e-3)
    print('apply_real_lens_auto(method="auto") chooses fga when the output '
          'plane is inside zone +- %.3f mm; planes (mm): %s' % (
              pad * 1e3, ', '.join('%.3f' % (p * 1e3) for p in planes)))
    for nm, E in variants:
        z = fga._caustic_zone(E.astype(complex), dx, fast, lam)
        if z is None:
            ch = ['gbd'] * len(planes)
            zs = 'None'
        else:
            ch = ['fga' if (z[0] - pad) <= p <= (z[1] + pad) else 'gbd'
                  for p in planes]
            zs = '%.4f..%.4f' % (z[0] * 1e3, z[1] * 1e3)
        rt = fga._universal_route(E.astype(complex), fast, lam, dx, dx,
                                  1.027e-3, 0.12, 3.0, None, 0.06,
                                  fga._ABERRATION_MAX_RAD,
                                  fga._SEIDEL_SA_MAX_RAD)
        print('  %-22s max|imag| %8.1e zone(mm) %-16s auto: %s  universal '
              'route at focus: %s' % (nm, np.abs(E.imag).max(), zs,
                                      ' '.join(ch), rt))


# --------------------------------------------------------------------------
def cmd_misc():
    from lumenairy._math import local_direction as ld
    from lumenairy.analysis.beam_stats import M2
    j = np.arange(16)
    a = np.exp(1j * np.pi * j)[None, :].repeat(3, 0)
    b = ((-1.0) ** j)[None, :].repeat(3, 0).astype(complex)
    print('grid limit exp(i pi j): node', ld.local_phase_slope(a, 1.0)[1, 5],
          ' (-1)**j: node', ld.local_phase_slope(b, 1.0)[1, 5])
    c = np.exp(1j * (np.pi - 1e-6) * j)[None, :].repeat(3, 0)
    print('plane wave at pi - 1e-6: node - (pi - 1e-6) =',
          ld.local_phase_slope(c, 1.0)[1, 5] - (np.pi - 1e-6))
    wl = 1.31e-6
    k = 2 * np.pi / wl
    dx, dy, n, w = 1e-6, 1.5e-6, 256, 40e-6
    X, Y = _grid(n, dx, dy)
    r2 = X ** 2 + Y ** 2
    E = np.exp(-r2 / w ** 2) * np.exp(1j * k * r2 / (2 * 1.5e-3))
    m = M2(E, dx, wl, dy=dy)
    print('M2 on 1.5:1 grid: M2-1 = %.3e, %.3e' % (m[0] - 1, m[1] - 1))
    n, dx = 256, 1e-6
    ww = n * dx / 8
    X, Y = _grid(n, dx, dx)
    for h in (0.5, 1.0, 1.5):
        R = k * dx * ww * math.sqrt(math.log(20.0)) / h
        E = np.exp(-(X ** 2 + Y ** 2) / ww ** 2) * np.exp(
            1j * k * (X ** 2 + Y ** 2) / (2 * R))
        m = M2(E, dx, wl)
        print('M2 square, edge step %.1f: M2-1 = %.3e' % (h, m[0] - 1))


if __name__ == '__main__':
    c = sys.argv[1]
    if c == 'refuse':
        cmd_refuse(sys.argv[2])
    else:
        globals()['cmd_' + c]()
