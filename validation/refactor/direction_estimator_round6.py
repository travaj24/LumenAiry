"""Round-6 measurements: the curvature fit's pair selection (ruling V2).

Run with the tree under test first on ``sys.path``.

    python direction_estimator_round6.py fit <out.csv>
        carrier_referenced_fit_radius, the DEFAULT public call (value or
        refusal) and on_aliased='ignore', on every row below;
    python direction_estimator_round6.py table <csv> [<csv> ...]
        the table over several trees;
    python direction_estimator_round6.py callers
        the other readers of the fit, each on a balanced beam pair under a
        curvature and on an aberrated beam: the carrier_referenced_aperture
        refit, the field-kind guard's fitted radius and its decision, and
        the focus readout's envelope curvature (its own call: the envelope
        centroid and the diagnostic stride);
    python direction_estimator_round6.py routen1
        a single Gaussian with two waves of spherical aberration through a
        fast singlet, at the planes whose apply_real_lens_auto route the
        multi-valuedness detector changed: 'gbd' and 'fga' against the
        traced member (and the phase screen), whole field and profiles.

Rows: the 323 rows of round 5 (direction_estimator_round5.py); single beams
with spherical aberration (a ladder in R and in the r^4 coefficient c),
decentred, tilted and coma-like (x r^2) aberrated beams; aberrated beams
under beam pairs and crossed beams (truth: the single beam's); interference and
odd fields (crossed beams, a 2x2 product, LG01, HG11, an HG20-like beam,
off-centre and astigmatic pairs, pairs on a pedestal, single precision,
pairs with steps h and h - pi, random 3x3 / 5x5 beam arrays with and
without a common curvature); and complex noise at 1e-3 / 1e-2 of the peak
on four of them.

Errors.  A row whose truth is a radius R reads R_fit / R - 1 (a wrong sign
is R_fit / R < 0).  An aberrated single beam has no single radius: its
truth is the fit's own definition evaluated on the EXACT phase gradient --
the pair-weighted moment sum w x' (g - <g>) / sum w x'^2 about the
amplitude centroid, over the pairs whose true step is under pi -- and it
reads (1/R_fit) / (1/R_ref) - 1.  A flat row (truth inf) reads the
wavefront error k w^2 / (2 |R_fit|) at the beam's 1/e radius w, in rad.
"""
from __future__ import annotations

import csv
import math
import os
import sys
import warnings

import numpy as np

warnings.simplefilter('ignore')
np.seterr(all='ignore')
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

LAM = 1.31e-6
K = 2 * np.pi / LAM


def _grid(n, dx):
    x = (np.arange(n) - n / 2) * dx
    return np.meshgrid(x, x)


def _moment_ref(E, gx, gy, dx, dy):
    """The fit's moment on the exact gradient (direction cosines gx, gy):
    pair weights |E|^2 at the samples, about the amplitude centroid, tilt
    projected, over |true step| < pi."""
    A = np.abs(E)
    I = A * A
    ny, nx = E.shape
    x = (np.arange(nx) - nx / 2) * dx
    y = (np.arange(ny) - ny / 2) * dy
    X, Y = np.meshgrid(x, y)
    xc = float((A * X).sum() / A.sum())
    yc = float((A * Y).sum() / A.sum())
    num = den = 0.0
    for g, C, d in ((gx, X - xc, dx), (gy, Y - yc, dy)):
        m = np.abs(K * g * d) < np.pi
        w = I * m
        gm = float((w * g).sum() / w.sum())
        num += float((w * C * (g - gm)).sum())
        den += float((w * C * C).sum())
    return num / den


def _w_e(E, dx):
    I = np.abs(E) ** 2
    n = E.shape[-1]
    X, Y = _grid(n, dx)
    P = I.sum()
    xc, yc = (I * X).sum() / P, (I * Y).sum() / P
    return math.sqrt(2 * float((I * ((X - xc) ** 2 + (Y - yc) ** 2)).sum()
                               / P))


def _rows():
    """(group, name, E, dx, kind, truth): kind 'R' (truth a radius, inf =
    flat), 'M' (truth 1/R of the moment definition), 'A' (astigmatic,
    truth (Rx, Ry))."""
    import direction_estimator_round5 as r5
    for grp, name, E, dx, dy, R in r5._rows():
        yield grp, name, E, dx, 'R', R
    n, dx, w = 512, 2e-6, 150e-6
    X, Y = _grid(n, dx)

    def gauss(x0=0.0, y0=0.0):
        return np.exp(-((X - x0) ** 2 + (Y - y0) ** 2) / w ** 2)

    # aberrated single beams: phi = k (r'^2 / 2R + c r'^4 + c3 x' r'^2
    # + t x), r' about (x0, 0)
    def aber(R, c, x0=0.0, t=0.0, c3=0.0):
        xs = X - x0
        rr = xs ** 2 + Y ** 2
        E = gauss(x0) * np.exp(1j * K * (rr / (2 * R) + c * rr ** 2
                                         + c3 * xs * rr + t * X))
        gx = xs / R + 4 * c * rr * xs + c3 * (rr + 2 * xs * xs) + t
        gy = Y / R + 4 * c * rr * Y + c3 * 2 * xs * Y
        return E, _moment_ref(E, gx, gy, dx, dx)
    for R in (-5e-3, -3e-3, -2e-3):
        for c in (0.0, 1e9, 2e9, 3e9, 5e9):
            E, ref = aber(R, c)
            yield ('E', 'aberrated R %g mm c %.0e' % (R * 1e3, c), E, dx, 'M',
                   ref)
    for nm, kw in (('c 2e9 decentred 60 um', dict(c=2e9, x0=60e-6)),
                   ('c 2e9 tilted 0.03', dict(c=2e9, t=0.03)),
                   ('coma-like x r^2 8e5', dict(c=0.0, c3=8e5)),
                   ('c 2e9 + coma-like 8e5', dict(c=2e9, c3=8e5))):
        E, ref = aber(-3e-3, **kw)
        yield ('E', 'aberrated R -3 mm %s' % nm, E, dx, 'M', ref)

    # aberration and interference together: beam pairs and crossed beams
    # under an aberrated beam's phase; truth: the single beam's moment
    for R, c in ((-5e-3, 2e9), (-3e-3, 5e9), (-2e-3, 3e9)):
        E1, ref = aber(R, c)
        for nm, M in (('pair +-0.05', np.cos(K * 0.05 * X)),
                      ('pair +-0.05 e 1e-3', np.exp(1j * K * 0.05 * X)
                       + 1.001 * np.exp(-1j * K * 0.05 * X)),
                      ('pair +-0.02', np.cos(K * 0.02 * X)),
                      ('crossed 4', np.cos(K * 0.05 * X)
                       + np.cos(K * 0.05 * Y))):
            yield ('X', 'aberrated R %g mm c %.0e x %s' % (R * 1e3, c, nm),
                   E1 * M, dx, 'M', ref)

    # interference and odd fields (common curvature R0 unless stated)
    R0 = -50e-3

    def curv(R, x0=0.0, Ry=None):
        Ry = R if Ry is None else Ry
        return np.exp(1j * K * ((X - x0) ** 2 / (2 * R) + Y ** 2 / (2 * Ry)))

    def pw(tx, ty=0.0, a=1.0):
        return a * np.exp(1j * K * (tx * X + ty * Y))

    def step(h, a=1.0):
        return a * np.exp(1j * h * X / dx)
    rng = np.random.default_rng(7)
    nz = (rng.standard_normal(X.shape) + 1j * rng.standard_normal(X.shape)
          ) / np.sqrt(2)
    G, C0 = gauss(), curv(R0)
    F = [
        ('three beams 0, +-0.05', G * C0 * (pw(0) + pw(0.05) + pw(-0.05)), R0),
        ('beams +0.05 / -0.02', G * C0 * (pw(0.05) + pw(-0.02)), R0),
        ('pair on common tilt 0.03', G * C0 * (pw(0.08) + pw(-0.02)), R0),
        ('crossed 4 beams x, y', G * C0 * (pw(0.05) + pw(-0.05)
                                          + pw(0, 0.05) + pw(0, -0.05)), R0),
        ('crossed 2x2 product', G * C0 * (pw(0.05) + pw(-0.05))
         * (pw(0, 0.04) + pw(0, -0.04)), R0),
        ('pair +-0.15', G * C0 * (pw(0.15) + pw(-0.15)), R0),
        ('pair +-0.164 (step ~pi/2)', G * C0 * (pw(0.164) + pw(-0.164)), R0),
        ('pair +-0.18', G * C0 * (pw(0.18) + pw(-0.18)), R0),
        ('LG01', G * C0 * (X + 1j * Y) / w, R0),
        ('HG11', G * C0 * (X * Y) / w ** 2, R0),
        ('HG10 decentred 13 um', G * C0 * (X - 13e-6) / w, R0),
        ('HG20-like', G * C0 * ((X / w) ** 2 - 0.25), R0),
        ('pair complex64', (G * C0 * (pw(0.05) + pw(-0.05))).astype(
            np.complex64), R0),
        ('pair off-centre 100 um', gauss(100e-6) * curv(R0, 100e-6)
         * (pw(0.05) + pw(-0.05)), R0),
        ('pair x (env + 3 % pedestal)', (G * (pw(0.05) + pw(-0.05)) + 0.03)
         * C0, R0),
        ('pair + 3 % flat pedestal', G * C0 * (pw(0.05) + pw(-0.05)) + 0.03,
         R0),
        ('pair R -5 mm', G * curv(-5e-3) * (pw(0.05) + pw(-0.05)), -5e-3),
        ('pair R +20 mm', G * curv(20e-3) * (pw(0.05) + pw(-0.05)), 20e-3),
        ('flat pair', G * (pw(0.05) + pw(-0.05)), np.inf),
        ('flat imbalanced pair 1.1', G * (pw(0.05) + pw(-0.05, a=1.1)),
         np.inf),
    ]
    for h1, a2 in ((1.0, 1.0), (1.0, 1.05), (1.0, 0.95), (0.8, 1.0),
                   (1.2, 1.0), (1.5, 1.0)):
        F.append(('steps %+.2f / %+.2f amp2 %g' % (h1, h1 - np.pi, a2),
                  G * C0 * (step(h1) + step(h1 - np.pi, a2)), R0))
    for seed in range(4):
        r = np.random.default_rng(seed)
        for N_, spread in ((3, 0.1), (3, 0.5), (5, 0.3)):
            S = 0
            for i in range(-(N_ // 2), N_ // 2 + 1):
                for j in range(-(N_ // 2), N_ // 2 + 1):
                    S = S + (1 + spread * r.standard_normal()) * np.exp(
                        1j * (K * 0.02 * (i * X + j * Y)
                              + r.uniform(0, 2 * np.pi)))
            tag = 'array %dx%d spread %g seed %d' % (N_, N_, spread, seed)
            F.append((tag + ' R -50 mm', G * C0 * S, R0))
            F.append((tag + ' flat', G * S, np.inf))
    for nm, E, R in F:
        yield 'F', nm, E, dx, 'R', R
    for nm, E in (('astig pair Rx -50 Ry -100',
                   G * curv(-50e-3, Ry=-100e-3) * (pw(0.05) + pw(-0.05))),
                  ('astig crossed', G * curv(-50e-3, Ry=-100e-3)
                   * (pw(0.05) + pw(-0.05)) * (pw(0, 0.04) + pw(0, -0.04)))):
        yield 'F', nm, E, dx, 'A', (-50e-3, -100e-3)
    # noise
    Ea, ref_a = aber(-3e-3, 2e9)
    rngs = np.random.default_rng(3)
    S = 0
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            S = S + (1 + 0.1 * rngs.standard_normal()) * np.exp(
                1j * (K * 0.02 * (i * X + j * Y) + rngs.uniform(0, 2 * np.pi)))
    base = [('pair +-0.05 R -50 mm', G * C0 * (pw(0.05) + pw(-0.05)), 'R', R0),
            ('single Gaussian R -5 mm', G * curv(-5e-3), 'R', -5e-3),
            ('aberrated R -3 mm c 2e9', Ea, 'M', ref_a),
            ('3x3 array R -50 mm', G * C0 * S, 'R', R0)]
    for s in (1e-3, 1e-2):
        for nm, E, kind, tr in base:
            pk = float(np.abs(E).max())
            yield ('N', '%s + noise %g' % (nm, s), E + s * pk * nz, dx, kind,
                   tr)


def _err(kind, val, truth, E, dx):
    if isinstance(val, str):
        return val
    if kind == 'A':
        return max(abs(val[0] / truth[0] - 1), abs(val[1] / truth[1] - 1)) \
            * (1 if (val[0] / truth[0] > 0 and val[1] / truth[1] > 0) else -1)
    if kind == 'M':
        inv = 0.0 if not np.isfinite(val) else 1.0 / val
        return inv / truth - 1.0
    if not np.isfinite(truth):
        if not np.isfinite(val):
            return 0.0
        return K * _w_e(E, dx) ** 2 / (2 * abs(val))
    if not np.isfinite(val):
        return float('inf')
    return val / truth - 1.0


def cmd_fit(out_csv):
    import lumenairy
    from lumenairy.propagators import carrier as c
    rows = []
    for grp, name, E, dx, kind, truth in _rows():
        kw = dict(astigmatic=True) if kind == 'A' else {}
        try:
            d = _err(kind, c.carrier_referenced_fit_radius(E, LAM, dx, dx,
                                                           **kw),
                     truth, E, dx)
        except ValueError as exc:
            d = ('REFUSED' if ('may be unreliable' in str(exc)
                               or 'NOT' in str(exc)) else 'ERROR')
        ig = _err(kind, c.carrier_referenced_fit_radius(
            E, LAM, dx, dx, on_aliased='ignore', **kw), truth, E, dx)
        rows.append([grp, name, kind, repr(truth), d if isinstance(d, str)
                     else repr(d), repr(ig)])
    with open(out_csv, 'w', newline='') as fh:
        wr = csv.writer(fh)
        wr.writerow(['group', 'field', 'kind', 'truth', 'default', 'ignore'])
        wr.writerows(rows)
    print('done', out_csv, len(rows), lumenairy.__file__)


def _f(v):
    try:
        return float(v)
    except ValueError:
        return None


def cmd_table(*paths):
    tags = [os.path.basename(p).replace('.csv', '') for p in paths]
    data = [list(csv.DictReader(open(p))) for p in paths]
    print('errors: R rows R_fit / R - 1; M rows (aberrated) (1/R_fit) /'
          ' (1/R_ref) - 1 against the fit\'s own moment on the exact'
          ' gradient; A rows the larger axis error, negative when a sign is'
          ' wrong; flat rows (truth inf) the wavefront error at the 1/e'
          ' radius in rad.  def = the default call (REFUSED: refused);'
          ' ign = on_aliased="ignore".  Trees: ' + ', '.join(tags))
    hdr = '%-3s %-46s %-2s' % ('grp', 'field', 'k')
    for t in tags:
        hdr += ' %10s %10s' % (t[:6] + ':def', 'ign')
    print(hdr)
    for i, r in enumerate(data[0]):
        k = ('fl' if (r['kind'] == 'R' and r['truth'] == 'inf')
             else r['kind'])
        line = '%-3s %-46s %-2s' % (r['group'], r['field'][:46], k)
        for d in data:
            q = d[i]
            assert q['field'] == r['field']
            for k in ('default', 'ignore'):
                v = _f(q[k])
                line += ' %10s' % (q[k][:10] if v is None else
                                   '%+10.2e' % v)
        print(line)


def cmd_callers():
    from lumenairy.propagators import carrier as c
    n, dx, w = 512, 2e-6, 150e-6
    X, Y = _grid(n, dx)
    r2 = X ** 2 + Y ** 2
    G = np.exp(-r2 / w ** 2)

    def pair(R):
        return G * np.exp(1j * K * r2 / (2 * R)) * (
            np.exp(1j * K * 0.05 * X) + np.exp(-1j * K * 0.05 * X))
    aber = G * np.exp(1j * K * (r2 / (2 * -3e-3) + 5e9 * r2 ** 2))
    print('aperture refit: carrier_referenced_aperture(E, R_given, refit_carrier'
          '=True, radius 1 m).R')
    for nm, E, Rg, Rt in (('pair +-0.05, R -5 mm, given -6 mm', pair(-5e-3),
                           -6e-3, -5e-3),
                          ('aberrated R -3 mm c 5e9, given -3 mm', aber, -3e-3,
                           None)):
        env = c.carrier_referenced_envelope(E, Rg, LAM, dx)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            try:
                out = c.carrier_referenced_aperture(env, Rg, LAM, dx,
                                                    radius=1.0,
                                                    refit_carrier=True)
                R = float(out.R)
                s = 'R %+.6e m' % R + ('  (R / truth - 1 = %+.2e)' % (
                    R / Rt - 1) if Rt else '  (1/R %+.4f /m)' % (1 / R))
            except Exception as exc:      # noqa: BLE001 -- reported
                s = 'raised %s: %s' % (type(exc).__name__, str(exc)[:60])
        print('  %-40s %s' % (nm, s))
    print('field-kind guard (expect the FULL field, carrier given = the '
          'field\'s own R): fitted 1/R and the decision')
    for nm, E, Rc in (('pair +-0.05, R -5 mm', pair(-5e-3), -5e-3),
                      ('pair +-0.05, R -50 mm', pair(-50e-3), -50e-3),
                      ('aberrated R -3 mm c 5e9', aber, -3e-3)):
        R = c.carrier_referenced_fit_radius(E, LAM, dx, on_aliased='ignore')
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                c._check_field_kind(E, Rc, LAM, dx, expect='full', fn='probe',
                                    action='error')
            dec = 'accepted as a full field'
        except ValueError as exc:
            dec = 'REFUSED: ' + str(exc)[:70]
        print('  %-40s 1/R_fit %+.4f /m (carrier %+.1f)  %s' % (
            nm, 1.0 / R, 1.0 / Rc, dec))
    print('focus readout envelope curvature (centroid, diagnostic stride), '
          '1/R in /m')
    for nm, env, inv_t in (('envelope = pair +-0.05 x R -50 mm', pair(-50e-3),
                            -20.0),
                           ('envelope = aberrated R -3 mm c 5e9', aber, None)):
        cen = c._envelope_amp_centroid(env, dx, dx)
        inv = c._fit_carrier_inv(env, LAM, dx, dx, axis=None,
                                 estimator='increment', centre=cen,
                                 stride=c._fit_carrier_diag_stride(env.shape))
        print('  %-40s 1/R_env %+.6f' % (nm, inv)
              + ('  (truth %+.1f)' % inv_t if inv_t else ''))


def cmd_routen1():
    import lumenairy as la
    from lumenairy.elements import apply_real_lens_gbd
    from lumenairy.propagators import fga
    lam, n, d = 1.0e-6, 192, 2.0e-6
    X, Y = _grid(n, d)
    r2 = X ** 2 + Y ** 2
    w = 100e-6
    E = (np.exp(-r2 / w ** 2)
         * np.exp(1j * 2 * np.pi * 2 * (r2 / w ** 2) ** 2)).astype(complex)
    fast = la.make_singlet(1.2e-3, -1.2e-3, 0.8e-3, 'N-BK7', aperture=0.30e-3)
    na = fga._system_na(fast, lam)
    print('field: Gaussian w 100 um x exp(i 2 pi 2 (r/w)^4), N 192, dx 2 um,'
          ' 1 um; multi-valuedness score %.4f (bar 0.06)' % fga._tilt_dispersion(
              E, d, d, lam, na))
    kw = dict(prescription=fast, wavelength=lam, dx=d)
    # the traced member refuses this input by default: 1.2 % of its power
    # steps by 0.5 pi or more once the carrier is out (limit 1 %; its own
    # table: about 1.5 % relative L2 on the exit field at 1.2 %); it is run
    # with on_input_sampling='warn', and ray_subsample 4 (8 leaves 19
    # coarse samples across the aperture, under its own 32)

    def rel(a, b):
        return float(np.linalg.norm(a - b) / np.linalg.norm(b))

    def ov(a, b):
        return float(abs(np.vdot(a, b)) ** 2
                     / (np.vdot(a, a).real * np.vdot(b, b).real))

    def cut(a):
        i = np.abs(a[n // 2]) ** 2
        return i / i.sum()

    def ee(a):
        I = np.abs(a) ** 2
        rr = np.sqrt(r2).ravel()
        o = np.argsort(rr)
        c = np.cumsum(I.ravel()[o]) / I.sum()
        return np.interp([10e-6, 20e-6, 40e-6, 80e-6], rr[o], c)
    for z in (0.5e-3, 0.9e-3):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            g = np.asarray(apply_real_lens_gbd(E, output_plane_distance=z,
                                               **kw))
            f = np.asarray(fga.apply_real_lens_fga(E, output_plane_distance=z,
                                                   **kw))
            t = np.asarray(fga.apply_real_lens_universal(
                E, output_plane_distance=z, method='traced',
                method_kwargs={'traced': {'tilt_aware_rays': True,
                                          'on_input_sampling': 'warn',
                                          'ray_subsample': 4}},
                **kw))
            ps = np.asarray(fga.apply_real_lens_universal(
                E, output_plane_distance=z, method='phase_screen', **kw))
            route = fga._auto_route(E, fast, lam, d, d, z, 3.0, None, 0.06)
        print('z %.1f mm (auto now: %s)' % (z * 1e3, route))
        for ref_nm, ref in (('traced', t), ('phase_screen', ps)):
            for nm, a in (('gbd', g), ('fga', f)):
                print('  %s vs %-12s relL2 %.3e  overlap %.5f  centre-row '
                      'intensity profile relL2 %.3e  EE(10/20/40/80 um) '
                      'diff %s' % (nm, ref_nm, rel(a, ref), ov(a, ref),
                                   rel(cut(a), cut(ref)),
                                   ' '.join('%+.3f' % v
                                            for v in ee(a) - ee(ref))))
        print('  traced vs phase_screen relL2 %.3e  overlap %.5f' % (
            rel(t, ps), ov(t, ps)))


if __name__ == '__main__':
    c = sys.argv[1]
    if c == 'fit':
        cmd_fit(sys.argv[2])
    elif c == 'callers':
        cmd_callers()
    elif c == 'routen1':
        cmd_routen1()
    else:
        cmd_table(*sys.argv[2:])
