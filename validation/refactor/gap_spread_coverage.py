"""Gap-guard calibration, coverage cases the first calibration did not test (envelope-spread bound
warn 0.65 / refuse 0.80).  Uses the helpers of gap_spread_calibration.py (same step, same reference
conventions, same metrics).

part 'coma'  An off-axis (corner-order) beam with COMA at design-like parameters of the gap with the
             highest recorded spread (gap start R -17.61 mm, w 3.0 mm, leg 1.0 mm, envelope spread 0.01176
             rad): envelope phase 2 pi s [0.3 rho^4 + 1.0 rho^3 cos(phi - phi0)], phi0 along the (+2,+4)
             order, s tuned to the spread.  Non-radial, so the exact reference is the library's exact
             sphere-frame leg (_exact_sphere_leg: band-limited fine-grid angular spectrum) run on the
             envelope sampled FINELY (3.71 um, fraction 0.07, no aliasing); the coarse chain grids are exact
             sub-lattices of that grid (pitch j x 3.71 um, j = 5, 8, 10, 12 -> fractions 0.33, 0.53, 0.67,
             0.80), so the reference is read on the chain's own output samples with no interpolation.
             The exact leg has no tilted carrier; the production carrier tilt at that gap (direction cosines
             0.0356, 0.0683 from the corner anchor's stage record) is applied to the chain step separately
             and its effect on the output is reported (tilted vs untilted step on the same envelope).
part 'check' Validates that reference route: a radially symmetric low-NA beam through the same fine-grid
             exact leg + sub-lattice read, against the QDHT reference.
part 'long'  Long legs (radial, QDHT reference): (L1) the longest inter-group gap of the production design
             (gap start R -137.46 mm, w 5.71 mm, leg 36.4 mm, z_eff 49.5 mm); (L2) a collimated 49.6 mm leg
             (the longest production free-space leg, R 1.69 km, w 3.0 mm).  Envelope spread 0.004 rad
             (Q_eff small), pitch swept for true fractions 0.30 / 0.53 / 0.65 / 0.80.
part 'D'     Stop-edged family D (as calibrated, leg 0.25 mm; and on the design leg 1.0 mm) at fractions
             0.30 / 0.53 / 0.65 / 0.80, with the ring-averaged wing-region figures.

usage: python gap_spread_coverage.py <out_dir> [parts, default coma,check,long,D]
"""
import json
import os
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gap_spread_calibration as G  # noqa: E402

from lumenairy.propagators import carrier as CR  # noqa: E402

OUT = sys.argv[1]
PARTS = (sys.argv[2] if len(sys.argv) > 2 else 'coma,check,long,D').split(',')
os.makedirs(OUT, exist_ok=True)
LAM, K = G.LAM, G.K
WING_KEYS = ('core_rel_L1', 'core_rel_max', 'core_abs_pk', 'wing_rel_L1', 'wing_rel_max', 'wing_abs_pk',
             'wing_P_ratio')


def spec999(env, dx):
    """The library's spectral-route definition (99.9 % power radius of |FFT|^2, as a direction cosine), for
    grids above its 4096 spectral limit."""
    n = env.shape[-1]
    P = np.abs(np.fft.fft2(env)) ** 2
    f = np.fft.fftfreq(n, d=dx)
    s = LAM * np.sqrt(f[None, :] ** 2 + f[:, None] ** 2)
    o = np.argsort(s.ravel())
    c = np.cumsum(P.ravel()[o])
    c /= c[-1]
    return float(s.ravel()[o[min(int(np.searchsorted(c, 0.999)), o.size - 1)]])


def coma_env(X, Y, w, scale, phi0):
    r = np.hypot(X, Y)
    rho = r / w
    ph = np.arctan2(Y, X)
    return (G.amp(r, w) * np.exp(1j * 2 * np.pi * scale * (0.3 * rho ** 4 + rho ** 3 * np.cos(ph - phi0)))
            ).astype(complex)


def step(env, R, z, dx, tilt=(0.0, 0.0)):
    diag = {}
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        cr = CR._collins_carrier_leg(env, R, z, LAM, dx, dx, gap_kernel='auto', on_collins_sampling='warn',
                                     diag=diag, tilt=tilt)
    return (np.asarray(cr.env), float(cr.R), float(cr.dx), diag,
            sorted({'%s: %s' % (m.category.__name__, str(m.message)[:160]) for m in wl}))


def fine_ref_rows(tag, env_f, dx_f, R, z, js, tilt=None, qdht_ref=None):
    """Chain step on every j-th sample vs the exact leg on the fine envelope read on the same samples."""
    t0 = time.perf_counter()
    ee, Re, dxe, info = CR._exact_sphere_leg(env_f, R, z, LAM, dx_f, support_frac=1e-10)
    ee = np.asarray(ee)
    print('%s exact leg on the fine grid: %.1f s, %s' % (tag, time.perf_counter() - t0, info), flush=True)
    th_f = spec999(env_f, dx_f)
    rows = []
    for j in js:
        env = np.ascontiguousarray(env_f[::j, ::j])
        dx = j * dx_f
        n = env.shape[-1]
        th, frac, spc = CR._gap_envelope_angular_spread(env, dx, LAM, return_kind=True)
        w_gap = CR._gap_amp_radius(env, dx)
        na = w_gap / abs(R)
        z_eff = z * R / (R + z)
        eo, Ro, dxo, diag, wl = step(env, R, z, dx)
        assert abs(dxo - j * dxe) < 1e-9 * dxo and abs(Ro - Re) < 1e-9 * abs(Re), (dxo, j * dxe, Ro, Re)
        Er = ee[::j, ::j]
        xo = (np.arange(n) - n // 2) * dxo
        ro = np.hypot(xo[None, :], xo[:, None])
        res = G.compare(eo, Er, ro, dxo)
        row = dict(case=tag, j=j, dx_um=dx * 1e6, N=n, frac_reading=float(frac), frac_true=th_f / (LAM / (2 * dx)),
                   theta_reading=float(th), theta_true=th_f, spectral=bool(spc), gap_na=na, z_eff_mm=z_eff * 1e3,
                   Q_eff=K * abs(z_eff) * na ** 2 * th ** 2, collins_form=diag.get('collins_form'), warnings=wl)
        row.update({k: v for k, v in res.items() if k != '_profile'})
        if tilt is not None:
            et, _, _, _, wlt = step(env, R, z, dx, tilt=tilt)
            c = np.vdot(eo.ravel(), et.ravel()) / np.vdot(eo.ravel(), eo.ravel())
            row['tilted_vs_untilted_step_field_relL2'] = float(np.linalg.norm(et - c * eo) / np.linalg.norm(c * eo))
            row['tilt'] = list(tilt)
        if qdht_ref is not None:
            q, fieldfn = qdht_ref
            ex = q.prop(fieldfn(q.r) * G.sphere(q.r, R), z) * np.conj(G.sphere(q.r, Ro))
            Eq = G.spline_c(q.r, ex, ro)
            row['fine_exact_leg_vs_qdht_field_relL2'] = G.compare(Er, Eq, ro)['field_relL2']
            row['chain_vs_qdht_field_relL2'] = G.compare(eo, Eq, ro)['field_relL2']
        rows.append(row)
        print_row(row)
    return rows


def print_row(r):
    extra = ''
    if 'tilted_vs_untilted_step_field_relL2' in r:
        extra += ' | tilted-vs-untilted step %.2e' % r['tilted_vs_untilted_step_field_relL2']
    if 'fine_exact_leg_vs_qdht_field_relL2' in r:
        extra += ' | REF CHECK exact-leg vs QDHT %.2e, chain vs QDHT %.4f' % (
            r['fine_exact_leg_vs_qdht_field_relL2'], r['chain_vs_qdht_field_relL2'])
    print('%-10s true %.3f read %.3f dx %.2f um Qeff %.2e | field %.4f int %.1e dEE %.4f | core L1 %.4f '
          'max %.3f pk %.1e | wing L1 %.4f max %.3f pk %.1e P %.3f | r30 %.0f r45 %.0f um%s%s' % (
              r.get('case', r.get('family')), r['frac_true'], r['frac_reading'], r['dx_um'], r['Q_eff'],
              r['field_relL2'], r['intensity_relL2'], r['dEE_points_max'], r['core_rel_L1'], r['core_rel_max'],
              r['core_abs_pk'], r['wing_rel_L1'], r['wing_rel_max'], r['wing_abs_pk'], r['wing_P_ratio'],
              r['r_m30dB_um'], r['r_m45dB_um'], extra, (' | WARN ' + '; '.join(r['warnings'])) if r['warnings'] else ''),
          flush=True)


rows = []
t_all = time.perf_counter()
NF, JS = 5760, (5, 8, 10, 12)
DXF = 0.80 * LAM / (2 * G.THETA_DESIGN) / 12          # j = 12 -> true fraction 0.80
if 'check' in PARTS:
    W, R, z = 2.8e-3, -70e-3, 1.0e-3
    qC = G.QDHT(3.6 * W, 4000)
    W40 = G.tune_W40(qC, W, G.THETA_DESIGN)
    x = (np.arange(NF) - NF // 2) * DXF
    rr = np.hypot(x[None, :], x[:, None])
    env_f = G.env_fn(rr, W, W40).astype(complex)
    del rr
    rows += fine_ref_rows('check', env_f, DXF, R, z, (8, 12), qdht_ref=(qC, lambda r: G.env_fn(r, W, W40)))
    del env_f, qC
if 'coma' in PARTS:
    W, R, z = 3.0e-3, -17.61e-3, 1.0e-3
    phi0 = np.arctan2(4.0, 2.0)
    tilt = (0.035601, 0.068333)
    # tune the coma scale on a 2x coarser copy of the fine grid (fraction 0.13 there: no aliasing)
    x2 = (np.arange(NF // 2) - NF // 4) * (2 * DXF)
    X2, Y2 = np.meshgrid(x2, x2)
    lo, hi = 0.0, 0.5
    while spec999(coma_env(X2, Y2, W, hi, phi0), 2 * DXF) < G.THETA_DESIGN:
        hi *= 2
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if spec999(coma_env(X2, Y2, W, mid, phi0), 2 * DXF) < G.THETA_DESIGN:
            lo = mid
        else:
            hi = mid
    scale = 0.5 * (lo + hi)
    del X2, Y2
    print('coma: scale %.4f waves (rho^3 cos term), spherical 0.3 x that' % scale, flush=True)
    x = (np.arange(NF) - NF // 2) * DXF
    X, Y = np.meshgrid(x, x)
    env_f = coma_env(X, Y, W, scale, phi0)
    del X, Y
    rr_ = fine_ref_rows('coma', env_f, DXF, R, z, JS, tilt=tilt)
    for r in rr_:
        r['coma_scale_waves'] = scale
    rows += rr_
    del env_f
if 'long' in PARTS:
    TH = 0.004
    for tag, W, R, z, nq in (('long_L1', 5.71e-3, -137.46e-3, 36.4e-3, 6200),
                             ('long_L2', 3.0e-3, 1690.0, 49.6e-3, 2000)):
        q = G.QDHT(3.6 * W, nq)
        W40 = G.tune_W40(q, W, TH)
        for f in (0.30, 0.53, 0.65, 0.80):
            dx = f * LAM / (2 * TH)
            r = G.run_case(q, tag, W, R, z, W40, dx, G.n_for(W, dx), False)
            r['case'] = tag
            r.pop('_profile', None)
            rows.append(r)
            print_row(r)
        del q
if 'D' in PARTS:
    W = 2.8e-3
    qD = G.QDHT(3.6 * W, 9500)
    G.EDGE.update(a=W * np.sqrt(np.log(1 / 0.0065) / 2), s=30e-6)
    W40D = G.tune_W40(qD, W, G.THETA_DESIGN)
    thD = qD.theta999(G.env_fn(qD.r, W, W40D))
    for tag, z in (('D_z0.25', 0.25e-3), ('D_z1.0', 1.0e-3)):
        for f in (0.30, 0.53, 0.65, 0.80):
            dx = f * LAM / (2 * thD)
            r = G.run_case(qD, tag, W, -16.6e-3, z, W40D, dx, G.n_for(W, dx), False)
            r['case'] = tag
            r.pop('_profile', None)
            rows.append(r)
            print_row(r)
    G.EDGE.clear()
    del qD
if 'Dwide' in PARTS:
    # the same stop (0.65 % clipped) with its edge DIFFRACTED as it would be at a gap well downstream of the
    # stop: erfc width 200 um (~ sqrt(lambda L) for L ~ 30 mm), so the -30..-45 dB skirt spans several pixels
    W = 2.8e-3
    qD = G.QDHT(3.6 * W, 9500)
    G.EDGE.update(a=W * np.sqrt(np.log(1 / 0.0065) / 2), s=200e-6)
    W40D = G.tune_W40(qD, W, G.THETA_DESIGN)
    thD = qD.theta999(G.env_fn(qD.r, W, W40D))
    for tag, z in (('Dw_z0.25', 0.25e-3), ('Dw_z1.0', 1.0e-3)):
        for f in (0.30, 0.53, 0.65, 0.80):
            dx = f * LAM / (2 * thD)
            r = G.run_case(qD, tag, W, -16.6e-3, z, W40D, dx, G.n_for(W, dx), False)
            r['case'] = tag
            r.pop('_profile', None)
            rows.append(r)
            print_row(r)
    G.EDGE.clear()
    del qD
print('total %.1f s' % (time.perf_counter() - t_all))
with open(os.path.join(OUT, 'gap_spread_coverage_%s.json' % '_'.join(PARTS)), 'w') as fh:
    json.dump(rows, fh, indent=1, default=float)
