"""Gap-guard calibration, envelope-spread axis: error of the chain's gap step against the envelope-spread
fraction (gap_env_nyq_frac), with Q_eff held small so the co-moving step's own fault (fault A) does not
confound it.

THE TEST.  A radially symmetric field E(r) = A(r) exp(i 2 pi W40 (r/w)^4) exp(i k S(r; R)) -- a Gaussian of
1/e^2 radius w (smoothly tapered to zero beyond ~2.6 w), spherical aberration W40 waves in the ENVELOPE, on the
exact converging sphere S of radius R -- is sampled as the chain holds it (envelope = E / sphere on an N x N grid
of pitch dx) and carried a distance z by the chain's own gap leg (_collins_carrier_leg with the chain's defaults:
gap_kernel 'auto', on_collins_sampling 'warn').  The output is compared on EVERY output pixel with:
  (a) the EXACT reference: the non-paraxial angular-spectrum (Hankel / QDHT) propagation of the same continuous
      input field, re-referenced to the leg's output carrier;
  (b) [family C only] the library's exact sphere-frame leg (_exact_sphere_leg) run on the SAME SAMPLED input
      envelope (band-limited upsampling + exact angular spectrum) -- this separates what the step does from what
      the sampled input already lacks.
The fraction is varied either by the grid pitch at a fixed physical beam (families A, C: theta and Q_eff fixed)
or by the beam's aberration at the design pitch (family B: short leg so Q_eff stays small).

Recorded per row: the estimator's fraction (the chain's _gap_envelope_angular_spread on the sampled envelope, the
number the guard reads), the TRUE fraction (99.9 % power radius of the continuous envelope's angular spectrum, from
the QDHT, over the same Nyquist tilt), Q_eff = k |z_eff| (w/|R|)^2 theta^2 exactly as the chain forms it (w from
_gap_amp_radius, theta the estimator reading, z_eff = z R/(R+z)), field rel L2 (after the best complex constant),
intensity rel L2 (both normalised to unit power), encircled-energy deviation (points) at the reference's
50/90/99/99.9 % radii, the wing ratio (chain / reference power beyond the reference's 99 % and 99.9 % radii), the
largest dB deviation of the azimuthally averaged profile inside the reference's -30 dB radius, and the Collins
diagnostics + any warning text.

usage: python gap_spread_calibration.py <out_dir> [families, default ABC]
"""
import json
import os
import sys
import time
import warnings

import matplotlib
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import erfc, j0, j1, jn_zeros

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from lumenairy.propagators import carrier as CR  # noqa: E402

LAM = 1.31e-6
K = 2 * np.pi / LAM
FRACS = (0.3, 0.4, 0.5, 0.526, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0, 3.0)   # TRUE fractions
DX_DESIGN = 29.31e-6      # production design's gap-start pitch on its widest-spread gap (theta / frac of the stage records)
THETA_DESIGN = 0.01176    # production design's largest recorded envelope spread (same gap)


class QDHT:
    """Radial quasi-discrete Hankel transform (Guizar-Sicairos & Gutierrez-Vega), self-inverse matrix T; exact
    (non-paraxial) angular-spectrum propagation; spectral power per sample = |T (E / J1a)|^2 (Parseval)."""

    def __init__(self, rmax, nq):
        a = jn_zeros(0, nq + 1)
        self.S = a[-1]
        self.a = a[:-1]
        self.r = self.a * rmax / self.S
        self.nu = self.a / (2 * np.pi * rmax)
        self.J1a = np.abs(j1(self.a))
        T = np.empty((nq, nq))
        for i0 in range(0, nq, 1000):
            i1 = min(i0 + 1000, nq)
            T[i0:i1] = (2.0 / self.S) * j0(np.outer(self.a[i0:i1], self.a) / self.S) / np.outer(
                self.J1a[i0:i1], self.J1a)
        self.T = T
        kz = 2 * np.pi * np.sqrt((1 / LAM ** 2 - self.nu ** 2).astype(complex))
        self.kz = kz
        self.prop_ok = self.nu < 1 / LAM

    def spec(self, E):
        return self.T @ (E / self.J1a)

    def prop(self, E, z):
        F = self.spec(E) * np.where(self.prop_ok, np.exp(1j * self.kz * z), 0)
        return (self.T @ F) * self.J1a

    def theta999(self, env):
        P = np.abs(self.spec(env)) ** 2
        c = np.cumsum(P) / P.sum()
        return float(LAM * self.nu[min(int(np.searchsorted(c, 0.999)), c.size - 1)])


def sphere(r, Rc):
    return np.exp(1j * K * np.sign(Rc) * (np.sqrt(r * r + Rc * Rc) - abs(Rc)))


EDGE = {}   # family D: a stop-like edge (radius a, erfc width s) instead of the smooth 2.6 w taper


def amp(r, w):
    if EDGE:
        return np.exp(-(r / w) ** 2) * 0.5 * erfc((r - EDGE['a']) / EDGE['s'])
    return np.exp(-(r / w) ** 2) * 0.5 * erfc((r - 2.6 * w) / (0.25 * w))


def env_fn(r, w, W40):
    return amp(r, w) * np.exp(1j * 2 * np.pi * W40 * (r / w) ** 4)


def spline_c(r, E, rq):
    """Complex radial interpolation by amplitude + unwrapped phase over the support (> 1e-7 of peak)."""
    i = np.where(np.abs(E) > 1e-7 * np.abs(E).max())[0]
    rf, Ef = r[i[0]:i[-1] + 1], E[i[0]:i[-1] + 1]
    A, P = CubicSpline(rf, np.abs(Ef)), CubicSpline(rf, np.unwrap(np.angle(Ef)))
    o = np.zeros(rq.shape, complex)
    ins = (rq >= rf[0]) & (rq <= rf[-1])
    o[ins] = A(rq[ins]) * np.exp(1j * P(rq[ins]))
    if rf[0] > 0:            # inside the first QDHT node: hold the value
        o[rq < rf[0]] = Ef[0]
    return o


def compare(Ec, Er, rpix, dr=None):
    """Field / intensity rel L2 over every pixel, EE deviation, wings, profile dB deviation."""
    Ec, Er, rp = Ec.ravel(), Er.ravel(), rpix.ravel()
    c = np.vdot(Er, Ec) / np.vdot(Er, Er)
    f_err = float(np.linalg.norm(Ec - c * Er) / np.linalg.norm(c * Er))
    Ic, Ir = np.abs(Ec) ** 2, np.abs(Er) ** 2
    Icn, Irn = Ic / Ic.sum(), Ir / Ir.sum()
    i_err = float(np.linalg.norm(Icn - Irn) / np.linalg.norm(Irn))
    o = np.argsort(rp)
    rs, eec, eer = rp[o], np.cumsum(Icn[o]), np.cumsum(Irn[o])
    out = dict(field_relL2=f_err, intensity_relL2=i_err)
    dee = []
    for q in (0.5, 0.9, 0.99, 0.999):
        j = min(int(np.searchsorted(eer, q)), rs.size - 1)
        dee.append(100 * (eec[j] - eer[j]))
        out['r%g_um' % (q * 100)] = float(rs[j] * 1e6)
        if q in (0.99, 0.999):
            out['wing_beyond_r%g_chain_over_ref' % (q * 100)] = float((1 - eec[j]) / max(1 - eer[j], 1e-300))
    out['dEE_points_at_r50_r90_r99_r999'] = [float(v) for v in dee]
    out['dEE_points_max'] = float(np.max(np.abs(dee)))
    # azimuthally averaged profile, dB deviation inside the reference's -30 dB radius
    nb = 200
    rmax = rs[min(int(np.searchsorted(eer, 0.99999)), rs.size - 1)]
    edges = np.linspace(0, rmax, nb + 1)
    idx = np.clip(np.digitize(rp, edges) - 1, 0, nb)
    pc = np.bincount(idx, Icn, nb + 1)[:nb]
    pr = np.bincount(idx, Irn, nb + 1)[:nb]
    cnt = np.bincount(idx, None, nb + 1)[:nb]
    ok = cnt > 0
    pc, pr = pc[ok] / cnt[ok], pr[ok] / cnt[ok]
    rc = 0.5 * (edges[:-1] + edges[1:])[ok]
    m30 = pr > pr.max() * 1e-3
    dB = 10 * np.log10(np.maximum(pc[m30], 1e-300) / pr[m30])
    out['profile_maxdB_inside_m30dB'] = float(np.max(np.abs(dB)))
    out['_profile'] = dict(r_um=(rc * 1e6).tolist(), chain=(pc / pr.max()).tolist(), ref=(pr / pr.max()).tolist())
    if dr:
        out.update(wing_regions(Icn, Irn, rp, dr))
    return out


def wing_regions(Icn, Irn, rp, dr):
    """Wing deviation by REGION, on RING-AVERAGED intensities (rings one output pixel wide), so isolated nulls
    of either field cannot dominate.  Regions from the reference's ring-averaged profile: 'core' = inside the
    outermost ring at >= -30 dB of the reference peak ring; 'wing' = from there to the outermost ring at
    >= -45 dB.  Per region:
      rel_L1   sum_rings |<Ic> - <Ir>| A / sum_rings <Ir> A   (A = ring pixel count; the fraction of the
               region's reference power that is misplaced, ring by ring) -- the PRIMARY figure;
      rel_max  max over rings of |<Ic> - <Ir>| / <Ir>;
      abs_pk   max over rings of |<Ic> - <Ir>| / reference peak ring;
      P_ratio  chain power / reference power in the region."""
    nb = int(np.ceil(rp.max() / dr)) + 1
    idx = np.minimum((rp / dr).astype(np.int64), nb - 1)
    cnt = np.bincount(idx, None, nb)
    sc = np.bincount(idx, Icn, nb)
    sr = np.bincount(idx, Irn, nb)
    ok = cnt > 0
    mc = np.where(ok, sc / np.maximum(cnt, 1), 0.0)
    mr = np.where(ok, sr / np.maximum(cnt, 1), 0.0)
    pk = mr.max()
    rings = np.arange(nb)
    i30 = rings[ok & (mr >= pk * 10 ** -3.0)].max()
    i45 = rings[ok & (mr >= pk * 10 ** -4.5)].max()
    out = {'r_m30dB_um': float((i30 + 1) * dr * 1e6), 'r_m45dB_um': float((i45 + 1) * dr * 1e6)}
    for name, sel in (('core', ok & (rings <= i30)), ('wing', ok & (rings > i30) & (rings <= i45))):
        if not sel.any():
            out.update({name + '_rel_L1': np.nan, name + '_rel_max': np.nan, name + '_abs_pk': np.nan,
                        name + '_P_ratio': np.nan})
            continue
        d = np.abs(mc[sel] - mr[sel])
        out[name + '_rel_L1'] = float((d * cnt[sel]).sum() / (mr[sel] * cnt[sel]).sum())
        out[name + '_rel_max'] = float((d / np.maximum(mr[sel], 1e-300)).max())
        out[name + '_abs_pk'] = float(d.max() / pk)
        out[name + '_P_ratio'] = float(sc[sel].sum() / sr[sel].sum())
    return out


def run_case(q, fam, w, R, z, W40, dx, N, do_exact):
    x = (np.arange(N) - N // 2) * dx
    X, Y = np.meshgrid(x, x)
    RR = np.hypot(X, Y)
    env = env_fn(RR, w, W40).astype(complex)
    del X, Y
    th, frac, spec = CR._gap_envelope_angular_spread(env, dx, LAM, return_kind=True)
    th_true = q.theta999(env_fn(q.r, w, W40))
    nyq = LAM / (2 * dx)
    w_gap = CR._gap_amp_radius(env, dx)
    na = w_gap / abs(R)
    z_eff = z * R / (R + z)
    Qeff = K * abs(z_eff) * na ** 2 * th ** 2
    diag = {}
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        cr = CR._collins_carrier_leg(env, R, z, LAM, dx, dx, gap_kernel='auto', on_collins_sampling='warn',
                                     diag=diag)
    t_leg = time.perf_counter() - t0
    eo, Ro, dxo = np.asarray(cr.env), float(cr.R), float(cr.dx)
    xo = (np.arange(N) - N // 2) * dxo
    Xo, Yo = np.meshgrid(xo, xo)
    ro = np.hypot(Xo, Yo)
    del Xo, Yo
    ex = q.prop(env_fn(q.r, w, W40) * sphere(q.r, R), z)
    ref_env_r = ex * (np.conj(sphere(q.r, Ro)) if np.isfinite(Ro) else 1.0)
    Er = spline_c(q.r, ref_env_r, ro)
    res = compare(eo, Er, ro, dxo)
    row = dict(family=fam, w_mm=w * 1e3, R_mm=R * 1e3, z_mm=z * 1e3, W40=W40, dx_um=dx * 1e6, N=N,
               frac_reading=float(frac), frac_true=th_true / nyq, theta_reading=float(th), theta_true=th_true,
               spectral=bool(spec), gap_na=na, z_eff_mm=z_eff * 1e3, Q_eff=Qeff, R_out_mm=Ro * 1e3,
               dx_out_um=dxo * 1e6, t_leg_s=t_leg,
               collins={k: (list(v) if isinstance(v, tuple) else v) for k, v in diag.items()},
               warnings=sorted({'%s: %s' % (m.category.__name__, str(m.message)[:200]) for m in wl}))
    row.update(res)
    if do_exact:
        t0 = time.perf_counter()
        ee, Re, dxe, info = CR._exact_sphere_leg(env, R, z, LAM, dx)
        row['t_exact_s'] = time.perf_counter() - t0
        ee = np.asarray(ee)
        if abs(dxe - dxo) < 1e-9 * dxo and abs(Re - Ro) < 1e-9 * abs(Ro):
            rb = compare(eo, ee, ro)          # step vs exact leg on the same sampled input
            row['vs_exact_leg_field_relL2'] = rb['field_relL2']
            row['vs_exact_leg_intensity_relL2'] = rb['intensity_relL2']
            ra = compare(ee, Er, ro)          # exact leg (sampled input) vs continuous reference
            row['exact_leg_vs_ref_field_relL2'] = ra['field_relL2']
            row['exact_leg_vs_ref_intensity_relL2'] = ra['intensity_relL2']
        else:
            row['exact_leg_grid_mismatch'] = [dxe, dxo, Re, Ro]
        row['exact_leg_info'] = {k: (float(v) if np.isscalar(v) else str(v)) for k, v in dict(info).items()}
    print('%s f_true %.3f reading %.3f (spec %s) theta %.5f dx %.2f um N %d W40 %.3f | Qeff %.2e | field %.4f '
          'int %.4f dEE %.3f pts wing99 %.3f wing99.9 %.3f prof %.2f dB | form %s%s%s' % (
              fam, row['frac_true'], frac, spec, th, dx * 1e6, N, W40, Qeff, res['field_relL2'],
              res['intensity_relL2'], res['dEE_points_max'], res['wing_beyond_r99_chain_over_ref'],
              res['wing_beyond_r99.9_chain_over_ref'], res['profile_maxdB_inside_m30dB'], diag.get('collins_form'),
              (' | vs exact leg %.4f, exact leg vs ref %.4f' % (row.get('vs_exact_leg_field_relL2', np.nan),
                                                                 row.get('exact_leg_vs_ref_field_relL2', np.nan)))
              if do_exact else '', ' | WARN %d' % len(row['warnings']) if row['warnings'] else ''), flush=True)
    return row


def tune_W40(q, w, theta_target):
    """W40 (waves) giving the continuous envelope's 99.9 % spectral radius = theta_target (bisection)."""
    lo, hi = 0.0, 0.05
    while q.theta999(env_fn(q.r, w, hi)) < theta_target:
        hi *= 2
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if q.theta999(env_fn(q.r, w, mid)) < theta_target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def n_for(w, dx, nmin=512):
    n = int(np.ceil(2 * 3.4 * w / dx / 32.0)) * 32
    return max(n, nmin)


def main():
    OUT = sys.argv[1]
    FAMS = sys.argv[2] if len(sys.argv) > 2 else 'ABC'
    os.makedirs(OUT, exist_ok=True)
    rows = []
    W = 2.8e-3
    t_all = time.perf_counter()
    if 'A' in FAMS or 'B' in FAMS:
        qA = QDHT(3.6 * W, 9500)
        RA = -16.6e-3
        if 'A' in FAMS:   # design-scale beam, fixed theta, pitch swept; z 1 mm (design z_eff ~1.06 mm)
            W40A = tune_W40(qA, W, THETA_DESIGN)
            for f in FRACS:
                dx = f * LAM / (2 * THETA_DESIGN)
                rows.append(run_case(qA, 'A', W, RA, 1.0e-3, W40A, dx, n_for(W, dx), False))
        if 'B' in FAMS:   # design pitch 29.31 um, aberration swept; short leg 0.25 mm to hold Q_eff down
            for f in FRACS[:-1]:   # true 3.0 would need ~7 waves: beyond this QDHT's angular band
                thB = f * LAM / (2 * DX_DESIGN)
                rows.append(run_case(qA, 'B', W, RA, 0.25e-3, tune_W40(qA, W, thB), DX_DESIGN, 1024, False))
        del qA
    if 'C' in FAMS:       # low carrier NA (R -70 mm): Q_eff ~1e-3; pitch swept; + exact sphere leg on same samples
        qC = QDHT(3.6 * W, 4000)
        W40C = tune_W40(qC, W, THETA_DESIGN)
        for f in FRACS:
            dx = f * LAM / (2 * THETA_DESIGN)
            rows.append(run_case(qC, 'C', W, -70e-3, 1.0e-3, W40C, dx, n_for(W, dx), True))
        del qC
    if 'D' in FAMS:       # stop-like beam: Gaussian clipped at the radius that removes 0.65 % of its power (the
        # design anchor's stop clips 0.65 %), edge width 30 um; design carrier NA; short leg; pitch swept
        qD = QDHT(3.6 * W, 9500)
        EDGE.update(a=W * np.sqrt(np.log(1 / 0.0065) / 2), s=30e-6)
        th0 = qD.theta999(env_fn(qD.r, W, 0.0))
        W40D = tune_W40(qD, W, THETA_DESIGN) if th0 < THETA_DESIGN else 0.0
        thD = qD.theta999(env_fn(qD.r, W, W40D))
        print('family D: edge a %.3f mm s %.0f um; edge-only theta %.5f; W40 %.3f -> theta %.5f' % (
            EDGE['a'] * 1e3, EDGE['s'] * 1e6, th0, W40D, thD), flush=True)
        for f in FRACS:
            dx = f * LAM / (2 * thD)
            rows.append(run_case(qD, 'D', W, -16.6e-3, 0.25e-3, W40D, dx, n_for(W, dx), False))
        EDGE.clear()
        del qD
    print('total %.1f s' % (time.perf_counter() - t_all))

    tag = FAMS
    with open(os.path.join(OUT, 'gap_spread_calibration_%s.json' % tag), 'w') as fh:
        json.dump(rows, fh, indent=1)

    # ---- figures: one plot per figure ----
    mk = {'A': ('o', 'A: design beam, pitch swept'), 'B': ('s', 'B: design pitch, aberration swept'),
          'C': ('^', 'C: low NA, pitch swept'), 'D': ('d', 'D: stop-edged beam, pitch swept')}
    for key, lab in (('field_relL2', 'field rel L2 vs exact reference'),
                     ('intensity_relL2', 'intensity rel L2 vs exact reference'),
                     ('dEE_points_max', 'max |encircled-energy deviation| (points)')):
        fig, ax = plt.subplots(figsize=(7.5, 5))
        for fam in sorted({r['family'] for r in rows}):
            rr = [r for r in rows if r['family'] == fam]
            ax.plot([r['frac_reading'] for r in rr], [r[key] for r in rr], mk[fam][0] + '-', mfc='none',
                    label=mk[fam][1])
        ax.axvline(0.526, color='k', lw=0.7, ls=':')
        ax.set_xlabel('envelope-spread fraction read by the chain (gap_env_nyq_frac)')
        ax.set_ylabel(lab)
        ax.set_yscale('log')
        ax.grid(alpha=0.3, which='both')
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, 'spread_%s_%s.png' % (key, tag)), dpi=120)
        plt.close(fig)
    for r in rows:
        if r['family'] == 'A' and r['frac_reading'] and abs(r['frac_true'] - 0.526) < 0.01 or (
                r['family'] == 'A' and round(r['frac_true'], 2) in (0.9, 1.0, 1.1)):
            p = r['_profile']
            fig, ax = plt.subplots(figsize=(7.5, 5))
            ax.plot(p['r_um'], 10 * np.log10(np.maximum(p['ref'], 1e-12)), 'k-', label='exact reference')
            ax.plot(p['r_um'], 10 * np.log10(np.maximum(p['chain'], 1e-12)), 'r--', label='chain gap step')
            ax.set_ylim(-80, 3)
            ax.set_xlabel('radius at the leg end (um)')
            ax.set_ylabel('azimuthal mean intensity (dB, ref peak = 0)')
            ax.set_title('family A, spread fraction %.3f (reading %.3f)' % (r['frac_true'], r['frac_reading']),
                         fontsize=10)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(os.path.join(OUT, 'profile_A_f%.3f.png' % r['frac_true']), dpi=120)
            plt.close(fig)


if __name__ == '__main__':
    main()
