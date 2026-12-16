"""Error table of every local-direction estimator in the library.

Measures each copy of "local direction / local wavevector / local curvature
from a sampled complex field" against an EXACT reference, as a function of
the phase step per pixel, on a square and on a non-square pitch, with and
without amplitude taper and with and without a noise floor.  Run it on the
tree before and after the single-kernel change; the two outputs are the
before / after tables.

    python validation/refactor/direction_estimator_table.py <out_dir> [label]

Writes ``<out_dir>/direction_table_<label>.csv`` (every cell) and
``<out_dir>/direction_summary_<label>.txt`` (condensed), and, for the
curvature fit, ``<out_dir>/fit_vs_pitch_<label>.txt`` (error versus pitch on
one fixed physical field for the 'gradient' and 'increment' estimators and
for the single kernel's own midpoint reading).

Fields (lambda = 1.31 um, N = 128, x pitch 1 um; non-square: y pitch 1.5 um):
  plane  -- uniform-amplitude tilted plane wave (no taper);
  gauss  -- tilted Gaussian, waist N dx / 6 (taper);
  parab  -- Gaussian with a parabolic wavefront ``k r^2 / (2 R)`` (exact
            reference for curvature fits);
  sphere -- Gaussian with the exact spherical wavefront
            ``k (sqrt(r^2 + R^2) - R)`` (exact reference for local maps).
Noise floor: complex white noise of 1e-3 of the peak amplitude (fixed seed).
Phase step per pixel h: for plane / gauss, ``k L dx = k M dy = h``; for
parab / sphere, h is the step at the edge of the bright support
(|E| = 0.05 peak) along the axis with the larger pitch.

Error metrics, over the bright support (|E| > 0.05 peak of the exact
amplitude at the reading's own position):
  map copies   -- err_mrad = max |direction cosine error| x 1e3;
                  err_pct  = 100 rms(error) / rms(true);
  mean copies  -- err_mrad = |mean error| x 1e3; err_pct relative to |true|;
  rms copies   -- the same statistic of the exact directions at the same
                  positions is the reference;
  curvature    -- err_pct = 100 (1/R_read - 1/R) / (1/R); err_mrad = the
                  error of the marginal slope at the support edge x 1e3;
  M2           -- err_pct = 100 (M2 - 1) on a parabolic Gaussian (truth 1).
"""
from __future__ import annotations

import csv
import inspect
import math
import os
import sys
import warnings

import numpy as np

WL = 1.31e-6
K = 2.0 * np.pi / WL
N = 128
DX = 1.0e-6
STEPS = (0.05, 0.1, 0.2, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
SUPPORT = 0.05
NOISE = 1e-3


def _grid(dx, dy):
    x = (np.arange(N) - N / 2) * dx
    y = (np.arange(N) - N / 2) * dy
    return x, y


def _amp_fn(kind, dx, dy):
    w = N * DX / 6.0
    if kind == 'plane':
        return lambda X, Y: np.ones(np.broadcast(X, Y).shape)
    return lambda X, Y: np.exp(-(X ** 2 + Y ** 2) / w ** 2)


def make_field(kind, h, dx, dy, noise):
    """(E, dir_fn(X, Y) -> (L, M) exact, amp_fn, extra dict)."""
    x, y = _grid(dx, dy)
    X, Y = np.meshgrid(x, y)
    amp = _amp_fn(kind, dx, dy)
    extra = {}
    if kind in ('plane', 'gauss'):
        L = h / (K * dx)
        M = h / (K * dy)
        E = amp(X, Y) * np.exp(1j * K * (L * X + M * Y))

        def dir_fn(Xq, Yq, L=L, M=M):
            s = np.broadcast(Xq, Yq).shape
            return np.full(s, L), np.full(s, M)
        extra['L'] = L
        extra['M'] = M
    else:
        w = N * DX / 6.0
        r_edge = w * math.sqrt(math.log(1.0 / SUPPORT))
        R = K * max(dx, dy) * r_edge / h
        extra['R'] = R
        extra['r_edge'] = r_edge
        r2 = X ** 2 + Y ** 2
        if kind == 'parab':
            E = amp(X, Y) * np.exp(1j * K * r2 / (2.0 * R))

            def dir_fn(Xq, Yq, R=R):
                return Xq / R, Yq / R
        else:
            E = amp(X, Y) * np.exp(1j * K * (np.sqrt(r2 + R * R) - R))

            def dir_fn(Xq, Yq, R=R):
                d = np.sqrt(Xq ** 2 + Yq ** 2 + R * R)
                return Xq / d, Yq / d
    if noise:
        rng = np.random.default_rng(12345)
        pk = float(np.abs(E).max())
        E = E + NOISE * pk * (rng.standard_normal(E.shape)
                              + 1j * rng.standard_normal(E.shape)) / np.sqrt(2)
    return E.astype(np.complex128), dir_fn, amp, extra, X, Y


def _accepts(fn, name):
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


# --------------------------------------------------------------------------
# adapters: each returns ('map', Lv, Mv, xL, yL, xM, yM) or ('mean', L, M)
# or ('rms', value, ref_fn) or ('curv', inv_R) or ('m2', m2x, m2y)
# --------------------------------------------------------------------------
def _nodes(X, Y, L, M):
    return ('map', L.ravel(), M.ravel(), X.ravel(), Y.ravel(), X.ravel(),
            Y.ravel())


def a_gbd_local_wavevector(E, dx, dy, X, Y):
    from lumenairy.propagators import gbd
    kx, ky = gbd._local_wavevector(E, dx, dy, np)
    return _nodes(X, Y, np.asarray(kx) / K, np.asarray(ky) / K)


def a_maslov_local_cosines(E, dx, dy, X, Y):
    from lumenairy.elements import lenses_maslov as m
    L, M = m._local_direction_cosines(E, dx, dy, WL)
    return _nodes(X, Y, L, M)


def a_maslov_jax_twin(E, dx, dy, X, Y):
    try:
        import jax
        jax.config.update('jax_enable_x64', True)
        import jax.numpy as jnp
    except Exception:
        return None
    from lumenairy.elements import _lens_jax as lj
    L, M = lj._local_direction_cosines_jax(jnp.asarray(E), dx, dy, WL, jnp)
    return _nodes(X, Y, np.asarray(L), np.asarray(M))


def _all_pixels():
    iy, ix = np.meshgrid(np.arange(N), np.arange(N), indexing='ij')
    return ix.ravel(), iy.ravel()


def a_fromfield_complex(E, dx, dy, X, Y):
    from lumenairy.raytrace import from_field as ff
    ix, iy = _all_pixels()
    L, M, _, _ = ff._angle_complex_gradient(E, dx, dy, ix, iy, K, 1e-6)
    return ('map', L, M, X.ravel(), Y.ravel(), X.ravel(), Y.ravel())


def a_fromfield_unwrap(E, dx, dy, X, Y):
    from lumenairy.raytrace import from_field as ff
    ix, iy = _all_pixels()
    L, M, _, _ = ff._angle_unwrap_gradient(E, dx, dy, ix, iy, K)
    return ('map', L, M, X.ravel(), Y.ravel(), X.ravel(), Y.ravel())


def a_traced_sample_local_tilts(E, dx, dy, X, Y):
    from lumenairy.elements import _lens_traced as t
    kw = dict(smooth_sigma_px=0.0, max_sin=0.99)
    if _accepts(t._sample_local_tilts, 'dy'):
        kw['dy'] = dy
    # interior nodes only (the launch lattice is inside the grid)
    sl = (slice(2, -2), slice(2, -2))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        L, M = t._sample_local_tilts(E, WL, dx, X[sl], Y[sl], **kw)
    return _nodes(X[sl], Y[sl], np.asarray(L), np.asarray(M))


def a_carrier_ray_crossings(E, dx, dy, X, Y):
    from lumenairy.propagators import carrier as c
    kw = {}
    if _accepts(c._ray_crossings, 'dy'):
        kw['dy'] = dy
    x0, y0, tx, ty, zs, I, na, wz = c._ray_crossings(E, np.inf, WL, dx,
                                                     False, **kw)
    s = np.sqrt(1.0 + tx * tx + ty * ty)
    # the TRUE pixel positions of the returned rays: rebuilt from the
    # returned x0 (x pitch is right on every version) and from the pixel
    # order (bright pixels in C order); compare at the true positions.
    ok = np.abs(E) ** 2 > 1e-6 * float((np.abs(E) ** 2).max())
    ok[:, 0] = ok[:, -1] = ok[0, :] = ok[-1, :] = False
    return ('map', tx / s, ty / s, X[ok], Y[ok], X[ok], Y[ok])


def formula_gradient(E, dx, dy, X, Y):
    """The gradient form the census flagged: Im(conj(E) dE) / (k |E|^2)."""
    gx = np.gradient(E, dx, axis=1)
    gy = np.gradient(E, dy, axis=0)
    I = np.abs(E) ** 2
    with np.errstate(all='ignore'):
        L = np.imag(np.conj(E) * gx) / (K * I)
        M = np.imag(np.conj(E) * gy) / (K * I)
    return _nodes(X, Y, L, M)


def formula_unwrap_row(E, dx, dy, X, Y):
    """The centre-row slope expression of the FGA caustic-zone fan
    (np.unwrap of the row phase, then np.gradient), x only."""
    cy = E.shape[0] // 2
    row = E[cy, :]
    amp = np.abs(row)
    phase = np.unwrap(np.angle(np.where(amp > 1e-6 * amp.max(), row, 1.0)))
    slope = np.gradient(phase, dx) / K
    return ('map', slope, np.array([]), X[cy, :], Y[cy, :], np.array([]),
            np.array([]))


def kernel_node(E, dx, dy, X, Y):
    from lumenairy._math.local_direction import local_direction_cosines
    L, M = local_direction_cosines(E, dx, dy, WL, at='node')
    return _nodes(X, Y, L, M)


def kernel_midpoint(E, dx, dy, X, Y):
    from lumenairy._math.local_direction import local_direction_cosines
    L, M = local_direction_cosines(E, dx, dy, WL, at='midpoint')
    xLm = 0.5 * (X[:, 1:] + X[:, :-1])
    yMm = 0.5 * (Y[1:, :] + Y[:-1, :])
    return ('map', L.ravel(), M.ravel(), xLm.ravel(), Y[:, 1:].ravel(),
            X[1:, :].ravel(), yMm.ravel())


# ---- means -------------------------------------------------------------
def a_gbd_mean_input_tilt(E, dx, dy, X, Y):
    from lumenairy.propagators import gbd
    return ('mag', gbd._mean_input_tilt(E, dx, dy, WL))


def a_fga_global_mean_tilt(E, dx, dy, X, Y):
    from lumenairy.propagators import fga
    return ('mean',) + tuple(fga._global_mean_tilt(E, dx, dy, WL))


def a_carrier_envelope_mean_direction(E, dx, dy, X, Y):
    from lumenairy.propagators import carrier as c
    if _accepts(c._envelope_mean_direction, 'dy'):
        return ('mean',) + tuple(c._envelope_mean_direction(E, dx, WL, dy=dy))
    return ('mean',) + tuple(c._envelope_mean_direction(E, dx, WL))


def kernel_mean_weighted(E, dx, dy, X, Y):
    from lumenairy._math.local_direction import mean_wavevector
    kx, ky = mean_wavevector(E, dx, dy, kind='weighted')
    return ('mean', kx / K, ky / K)


def kernel_mean_circular(E, dx, dy, X, Y):
    from lumenairy._math.local_direction import mean_wavevector
    kx, ky = mean_wavevector(E, dx, dy, kind='circular')
    return ('mean', kx / K, ky / K)


# ---- rms ---------------------------------------------------------------
def a_gbd_input_angular_spread(E, dx, dy, X, Y):
    from lumenairy.propagators import gbd
    return ('rms_concat', gbd._input_angular_spread(E, dx, dy, WL))


def a_traced_input_tilt_stats(E, dx, dy, X, Y):
    from lumenairy.elements import _lens_traced as t
    if _accepts(t._input_tilt_stats, 'dy'):
        r = t._input_tilt_stats(E, WL, dx, dy=dy)
    else:
        r = t._input_tilt_stats(E, WL, dx)
    return ('rms_sum', r[0] if r is not None else float('nan'))


def a_traced_carrier_residual_rms(E, dx, dy, X, Y):
    from lumenairy.elements import _lens_traced as t
    return ('rms_sum', t._carrier_residual_rms(E, None, WL, dx, dy))


# ---- curvature ---------------------------------------------------------
def a_fit_inv(estimator):
    def f(E, dx, dy, X, Y):
        from lumenairy.propagators import carrier as c
        return ('curv', c._fit_carrier_inv(E, WL, dx, dy, axis=None,
                                           estimator=estimator))
    f.__name__ = 'carrier_fit_inv_' + estimator
    return f


def a_fit_radius_default(E, dx, dy, X, Y):
    from lumenairy.propagators import carrier as c
    R = c.carrier_referenced_fit_radius(E, WL, dx, dy, on_aliased='ignore',
                                        centre='origin')
    return ('curv', 0.0 if not np.isfinite(R) else 1.0 / R)


def a_fga_marginal_slope(E, dx, dy, X, Y):
    from lumenairy.propagators import fga
    a2 = np.abs(E) ** 2
    return ('curv', fga._input_marginal_slope(E, a2, X, Y, dx, dy, WL, 1.0))


def a_traced_compute_carrier_auto(E, dx, dy, X, Y):
    from lumenairy.elements import _lens_traced as t
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        _, grad_fn, _ = t._compute_carrier('auto', E, WL, dx, X, Y, dy=dy)
    L, M = grad_fn(X, Y)
    return _nodes(X, Y, np.asarray(L), np.asarray(M))


def a_beam_stats_m2(E, dx, dy, X, Y):
    from lumenairy.analysis.beam_stats import M2
    return ('m2',) + tuple(M2(E, dx, WL, dy=dy))


MAP_COPIES = [a_gbd_local_wavevector, a_maslov_local_cosines,
              a_maslov_jax_twin, a_fromfield_complex, a_fromfield_unwrap,
              a_traced_sample_local_tilts, a_carrier_ray_crossings,
              a_traced_compute_carrier_auto, formula_gradient,
              formula_unwrap_row, kernel_node, kernel_midpoint]
MEAN_COPIES = [a_gbd_mean_input_tilt, a_fga_global_mean_tilt,
               a_carrier_envelope_mean_direction, kernel_mean_weighted,
               kernel_mean_circular, a_gbd_input_angular_spread,
               a_traced_input_tilt_stats, a_traced_carrier_residual_rms]
CURV_COPIES = [a_fit_inv('gradient'), a_fit_inv('increment'),
               a_fit_radius_default, a_fga_marginal_slope, a_beam_stats_m2]


def _support(amp, x, y):
    return amp(x, y) > SUPPORT


def score(res, E, dir_fn, amp, extra, X, Y, dx, dy, kind):
    """(err_mrad, err_pct) of one adapter result."""
    tag = res[0]
    if tag == 'map':
        _, Lv, Mv, xL, yL, xM, yM = res
        errs, trues = [], []
        if np.size(Lv):
            mL = _support(amp, xL, yL) & np.isfinite(Lv)
            tL, _ = dir_fn(xL[mL], yL[mL])
            errs.append(Lv[mL] - tL)
            trues.append(tL)
        if np.size(Mv):
            mM = _support(amp, xM, yM) & np.isfinite(Mv)
            _, tM = dir_fn(xM[mM], yM[mM])
            errs.append(Mv[mM] - tM)
            trues.append(tM)
        e = np.concatenate(errs)
        t = np.concatenate(trues)
        if e.size == 0:
            return float('nan'), float('nan')
        rms_t = float(np.sqrt(np.mean(t * t)))
        return (1e3 * float(np.max(np.abs(e))),
                100.0 * float(np.sqrt(np.mean(e * e))) / rms_t
                if rms_t > 0 else float('nan'))
    if tag in ('mean', 'mag'):
        if kind in ('plane', 'gauss'):
            tL, tM = extra['L'], extra['M']
        else:
            # intensity-weighted mean of the exact directions (0 by symmetry
            # up to the even-N half-pixel offset of the grid)
            I = amp(X, Y) ** 2
            Lx, My = dir_fn(X, Y)
            tL = float((I * Lx).sum() / I.sum())
            tM = float((I * My).sum() / I.sum())
        if tag == 'mag':
            t = math.hypot(tL, tM)
            e = res[1] - t
            return 1e3 * abs(e), (100.0 * abs(e) / t if t > 0 else float('nan'))
        eL = res[1] - tL
        eM = res[2] - tM
        t = math.hypot(tL, tM)
        e = math.hypot(eL, eM)
        return 1e3 * e, (100.0 * e / t if t > 1e-12 else float('nan'))
    if tag in ('rms_concat', 'rms_sum'):
        # exact directions at the pair midpoints over the 0.05 support
        xLm = 0.5 * (X[:, 1:] + X[:, :-1])
        yMm = 0.5 * (Y[1:, :] + Y[:-1, :])
        mag = np.abs(E)
        mask = mag > SUPPORT * mag.max()
        mx = mask[:, 1:] & mask[:, :-1]
        my = mask[1:, :] & mask[:-1, :]
        tL, _ = dir_fn(xLm[mx], Y[:, 1:][mx])
        _, tM = dir_fn(X[1:, :][my], yMm[my])
        if tag == 'rms_concat':
            t = float(np.sqrt(np.mean(np.concatenate([tL, tM]) ** 2)))
        else:
            t = float(np.sqrt(np.mean(tL ** 2) + np.mean(tM ** 2)))
        e = res[1] - t
        return 1e3 * abs(e), (100.0 * abs(e) / t if t > 0 else float('nan'))
    if tag == 'curv':
        if kind != 'parab':
            return float('nan'), float('nan')
        inv_t = 1.0 / extra['R']
        e = res[1] - inv_t
        return (1e3 * abs(e) * extra['r_edge'], 100.0 * e / inv_t)
    if tag == 'm2':
        if kind not in ('parab', 'gauss'):
            return float('nan'), float('nan')
        m = max(abs(res[1] - 1.0), abs(res[2] - 1.0))
        return float('nan'), 100.0 * m
    raise ValueError(tag)


def run_table(out_dir, label):
    rows = []
    pitches = (('square', DX, DX), ('nonsquare', DX, 1.5 * DX))
    for copy_list, kinds in ((MAP_COPIES, ('plane', 'gauss', 'sphere')),
                             (MEAN_COPIES, ('plane', 'gauss', 'sphere')),
                             (CURV_COPIES, ('parab', 'gauss'))):
        for fn in copy_list:
            for kind in kinds:
                for pname, dx, dy in pitches:
                    for noise in (False, True):
                        for h in STEPS:
                            E, dir_fn, amp, extra, X, Y = make_field(
                                kind, h, dx, dy, noise)
                            try:
                                with warnings.catch_warnings():
                                    warnings.simplefilter('ignore')
                                    res = fn(E, dx, dy, X, Y)
                                if res is None:
                                    continue
                                em, ep = score(res, E, dir_fn, amp, extra,
                                               X, Y, dx, dy, kind)
                                note = ''
                            except Exception as exc:   # record, do not stop
                                em = ep = float('nan')
                                note = type(exc).__name__ + ': ' + str(exc)[:80]
                            rows.append(dict(copy=fn.__name__, field=kind,
                                             pitch=pname,
                                             noise=int(noise), step=h,
                                             err_mrad=em, err_pct=ep,
                                             note=note.replace(',', ';')))
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, 'direction_table_%s.csv' % label)
    with open(p, 'w', newline='', encoding='ascii') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)
    # condensed: per copy, err_pct at a few steps, for the main cells
    cells = [('plane', 'square', 0), ('plane', 'nonsquare', 0),
             ('gauss', 'square', 1), ('gauss', 'nonsquare', 1),
             ('sphere', 'square', 0), ('sphere', 'nonsquare', 1),
             ('parab', 'square', 0), ('parab', 'nonsquare', 1)]
    show = (0.1, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
    lines = ['label %s  (err_pct; err_mrad in brackets; nan = not '
             'applicable or failed, see the csv note)' % label, '']
    by = {}
    for r in rows:
        by[(r['copy'], r['field'], r['pitch'], r['noise'], r['step'])] = r
    names = []
    for r in rows:
        if r['copy'] not in names:
            names.append(r['copy'])
    for nm in names:
        lines.append(nm)
        for kind, pn, nz in cells:
            if (nm, kind, pn, nz, show[0]) not in by:
                continue
            vals = []
            for h in show:
                r = by.get((nm, kind, pn, nz, h))
                if r is None:
                    vals.append('      -     ')
                else:
                    vals.append('%7.3g[%7.3g]' % (r['err_pct'], r['err_mrad']))
            lines.append('  %-6s %-9s noise%d  ' % (kind, pn, nz)
                         + ' '.join(vals))
            notes = sorted({by[(nm, kind, pn, nz, h)]['note'] for h in show
                            if by.get((nm, kind, pn, nz, h))
                            and by[(nm, kind, pn, nz, h)]['note']})
            for n_ in notes:
                lines.append('      note: ' + n_)
        lines.append('')
    hdr = '  steps (rad/px): ' + ' '.join('%12g' % h for h in show)
    lines.insert(1, hdr)
    with open(os.path.join(out_dir, 'direction_summary_%s.txt' % label), 'w',
              encoding='ascii') as f:
        f.write('\n'.join(lines) + '\n')


def run_fit_vs_pitch(out_dir, label):
    """Error versus pitch of the curvature fit on ONE fixed physical field
    (Gaussian w 200 um, parabolic R -2 mm, 1.6 mm window, lambda 1.31 um),
    for the 'gradient' and 'increment' estimators and the single kernel's
    own midpoint reading inside the same moment."""
    from lumenairy.propagators import carrier as c
    from lumenairy._math.local_direction import local_wavevector
    w, R, span, lam = 200e-6, -2e-3, 1.6e-3, 1.31e-6
    k = 2.0 * np.pi / lam
    out = ['label %s  fixed field: Gaussian w 200 um, parabolic R -2 mm, '
           'window 1.6 mm, lambda 1.31 um' % label,
           '  h = k dx w / |R| (step at the 1/e radius); values are '
           'R_fit / R (1 = exact) and the error in percent of 1/R', '',
           '  %8s %7s %14s %10s %14s %10s %14s %10s' % (
               'dx_um', 'h', 'gradient', 'err%', 'increment', 'err%',
               'kernel', 'err%')]
    for dx in (0.390625e-6, 0.78125e-6, 1.5625e-6, 2.5e-6, 3.125e-6,
               4.0e-6, 5.0e-6, 6.25e-6):
        n = int(round(span / dx))
        n += n % 2
        x = (np.arange(n) - n / 2) * dx
        r2 = x[None, :] ** 2 + x[:, None] ** 2
        E = np.exp(-r2 / w ** 2) * np.exp(1j * k * r2 / (2.0 * R))
        h = k * dx * w / abs(R)
        vals = []
        for est in ('gradient', 'increment'):
            inv = c._fit_carrier_inv(E, lam, dx, dx, axis=None, estimator=est)
            vals.append(inv)
        # the kernel's midpoint reading in the same weighted moment
        kx, ky = local_wavevector(E, dx, dx, at='midpoint')
        wx = np.abs(E[:, 1:]) * np.abs(E[:, :-1])
        wy = np.abs(E[1:, :]) * np.abs(E[:-1, :])
        xm = 0.5 * (x[1:] + x[:-1])
        num = float((wx * xm[None, :] * kx).sum() + (wy * xm[:, None] * ky).sum())
        den = k * float((wx * xm[None, :] ** 2).sum() + (wy * xm[:, None] ** 2).sum())
        vals.append(num / den)
        cols = []
        for inv in vals:
            ratio = (1.0 / inv) / R if inv != 0 else float('inf')
            cols.append('%14.6f %10.3f' % (ratio, 100.0 * (inv * R - 1.0)))
        out.append('  %8.4f %7.3f %s' % (dx * 1e6, h, ' '.join(cols)))
    with open(os.path.join(out_dir, 'fit_vs_pitch_%s.txt' % label), 'w',
              encoding='ascii') as f:
        f.write('\n'.join(out) + '\n')


if __name__ == '__main__':
    od = sys.argv[1]
    lab = sys.argv[2] if len(sys.argv) > 2 else 'run'
    run_table(od, lab)
    run_fit_vs_pitch(od, lab)
    print('done', od, lab)
