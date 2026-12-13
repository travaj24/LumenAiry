"""Gap guards: every measured gap-step error against Q_eff on ONE table and ONE plot, by beam class, and the
same against an rms-angle variant of Q_eff.

Points:
  calibration  the GAP-FOCUS sweep (reports/gap_focus_figs/q_sweep.json, 41 points: smooth Gaussian, spherical
               aberration W40, hard aperture far outside the beam, exact Hankel reference) with Q_eff = Q |R|/|R+z|;
               its rms angle is recomputed from the same analytic envelope on the sweep's grid (N 1024, 10 um);
  measured     gap_refusal_measure.py output (step vs the exact sphere-frame leg on the same envelope), classed
               by the case: clipped (the singlet-led relays at their apertures), smooth (collapsed fit /
               unclipped), tilt (an untilted carrier carrying a 46 mrad envelope), parabola (a parabola-frame
               chain: the dropped quartic sag, not the step's envelope law), spread (legs whose step error is set by
               the folded spectrum, Q_eff negligible);
  e_slow       the final leg past its focus (test_final_leg_focus_guard, the test's own exact comparison; rms
               angle not available).

Q_eff_rms = k |z_eff| NA^2 theta_rms^2, theta_rms the power-weighted rms angle of the envelope's angular spectrum
(theta_env, the chain's reading, is its 99.9 % power radius).

usage: python gap_qeff_collapse.py <q_sweep.json> <measured.json> <out_prefix>
"""
import json
import sys

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

SWEEP, MEAS, OUT = sys.argv[1:4]
LAM = 1.31e-6
K = 2 * np.pi / LAM


def thetas_sweep(w, W40, N=1024, dx=10e-6, ap=4e-3):
    """(rms, 99 %, 95 %) angular radii of the sweep's analytic envelope on its own grid."""
    x = (np.arange(N) - N / 2) * dx
    X, Y = np.meshgrid(x, x)
    r = np.hypot(X, Y)
    env = np.exp(-(r / w) ** 2) * (r <= ap) * np.exp(1j * 2 * np.pi * W40 * (r / w) ** 4)
    P = np.abs(np.fft.fft2(env)) ** 2
    f = np.fft.fftfreq(N, d=dx)
    f2 = f[None, :] ** 2 + f[:, None] ** 2
    s = LAM * np.sqrt(f2).ravel()
    o = np.argsort(s)
    c = np.cumsum(P.ravel()[o])
    c /= c[-1]
    pct = [float(s[o[min(int(np.searchsorted(c, q)), o.size - 1)]]) for q in (0.99, 0.95)]
    return float(LAM * np.sqrt((P * f2).sum() / P.sum())), pct[0], pct[1]


rows = []
for r in json.load(open(SWEEP)):
    R, z = r['R_mm'] * 1e-3, r['z_mm'] * 1e-3
    ze = z * abs(R) / abs(R + z)
    th, t99, t95 = thetas_sweep(r['w_mm'] * 1e-3, r['W40'])
    rows.append(dict(cls='calibration (smooth)', case='%s R%.1f w%.2f W40 %.2f z%.2f' % (
        r['sweep'], r['R_mm'], r['w_mm'], r['W40'], r['z_mm']), q_eff=r['Q'] * ze / z,
        q_eff_rms=K * ze * r['na'] ** 2 * th ** 2, q_eff_99=K * ze * r['na'] ** 2 * t99 ** 2,
        q_eff_95=K * ze * r['na'] ** 2 * t95 ** 2, field=r['err'], frac=r['nyq_frac']))
CLS = {'e4_4mm': 'clipped', 'relay_w2_ap1.2_1310': 'clipped', 'relay_w2_ap2.5_1310': 'clipped',
       'relay_w2_ap1.2_633': 'clipped', 'e4_10mm': 'clipped', 'e4_10mm_unguarded': 'smooth (collapsed fit)',
       'relay_w2_ap2.5_1310_unguarded': 'smooth (collapsed fit)', 'd1_scalar_arm': 'tilt',
       'd5_parabola_512': 'parabola frame', 'd5_parabola_1024': 'parabola frame', 'd5_sphere_1024': 'long slow leg',
       'p_c3_fixture': 'spread', 'p_b4_fixture_phasor': 'spread', 'p_ordinary_relay': 'spread',
       'triplet_w1.6_ap1.2_1310': 'traced triplet', 'triplet_w1.6_ap1.2_633': 'traced triplet'}
# Answered (pitch-halved runs): the triplet's t3 gaps read ABOVE the law (0.08 % against 0.03-0.04 %) because of
# a sampling floor -- with the gap pitch halved they read 0.05 % (1310 nm) / 0.02 % (633 nm).
NOTES = {('triplet_w1.6_ap1.2_1310', 'groups[2] (t3)'): 'above the law: sampling floor (0.05 % at half pitch)',
         ('triplet_w1.6_ap1.2_633', 'groups[2] (t3)'): 'above the law: sampling floor (0.02 % at half pitch)',
         ('triplet_w1.6_ap1.2_633', 'groups[1] (t2)'): 'half pitch: 0.18 % field, 5.2e-4 intensity',
         ('triplet_w1.6_ap1.2_1310', 'groups[1] (t2)'): 'half pitch: 0.25 % field, 1.3e-3 intensity'}
for r in json.load(open(MEAS)):
    if 'field_relL2' not in r:
        continue
    cls = CLS.get(r['case'], 'other')
    if cls == 'parabola frame' and r['where'].startswith('groups[3]'):
        cls = 'spread'
    try:
        q = float(r['q_eff'])
    except (TypeError, ValueError):
        continue
    rows.append(dict(cls=cls, case='%s %s' % (r['case'], r['where']), note=NOTES.get((r['case'], r['where'])),
                     q_eff=q, q_eff_rms=r.get('q_eff_rms'),
                     q_eff_99=r.get('q_eff_99'), q_eff_95=r.get('q_eff_95'),
                     field=r['field_relL2'], intensity=r['intensity_relL2'], dEE=r['dEE_points_max'],
                     wing=r['wing_rel_L1'], frac=r['frac'], n_walk=r['n_walk']))
rows.append(dict(cls='final leg past focus', case='e_slow (final_leg_focus_guard)', q_eff=0.189, q_eff_rms=None,
                 field=0.0148, frac=None))

for r in rows:
    r['ratio_law'] = r['field'] / (0.2 * r['q_eff']) if r['q_eff'] > 0 else None
    r['c_rms'] = r['field'] / r['q_eff_rms'] if r.get('q_eff_rms') else None
json.dump(rows, open(OUT + '.json', 'w'), indent=1)

print('%-24s %-52s %8s %8s %8s %7s %6s %6s %6s' % ('class', 'case', 'Q_eff', 'Q_99', 'Q_95', 'field', 'f/Q', 'f/Q99',
                                                    'f/Q95'))
for r in rows:
    if r['cls'].startswith('calibration'):
        continue
    q99, q95 = r.get('q_eff_99'), r.get('q_eff_95')
    print('%-24s %-52s %8.4g %8s %8s %7.4f %6.3f %6s %6s' % (
        r['cls'], r['case'][:52], r['q_eff'], '%.3g' % q99 if q99 else '-', '%.3g' % q95 if q95 else '-',
        r['field'], r['field'] / r['q_eff'] if r['q_eff'] else 0, '%.2f' % (r['field'] / q99) if q99 else '-',
        '%.2f' % (r['field'] / q95) if q95 else '-'))
for cls in sorted({r['cls'] for r in rows}):
    rr = [r for r in rows if r['cls'] == cls and r['q_eff'] > 0.03]
    if not rr:
        continue
    c = np.array([r['field'] / r['q_eff'] for r in rr])
    out = []
    for key in ('q_eff_99', 'q_eff_95'):
        cc = np.array([r['field'] / r[key] for r in rr if r.get(key)])
        out.append(('median %.2f [%.2f .. %.2f]' % (np.median(cc), cc.min(), cc.max())) if cc.size else '-')
    print('%-24s n %2d  field/Q_eff median %.3f [%.3f .. %.3f] | field/Q_99 %s | field/Q_95 %s' % (
        cls, len(rr), np.median(c), c.min(), c.max(), out[0], out[1]))

mk = {'calibration (smooth)': ('o', 'C0'), 'traced triplet': ('p', 'C9'), 'clipped': ('s', 'C3'), 'smooth (collapsed fit)': ('D', 'C2'),
      'tilt': ('^', 'C4'), 'parabola frame': ('x', 'C7'), 'long slow leg': ('v', 'C5'), 'spread': ('+', 'C8'),
      'final leg past focus': ('*', 'C1')}
for key, lab, fname in (('q_eff', 'Q_eff = k |z_eff| NA^2 theta_env^2 (theta_env = 99.9 % angular radius, rad)',
                         'field_vs_qeff'),
                        ('q_eff_99', 'Q_eff with the 99 % angular radius (rad)', 'field_vs_qeff99')):
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for cls, (m, col) in mk.items():
        rr = [r for r in rows if r['cls'] == cls and r.get(key) and r[key] > 0]
        if rr:
            ax.loglog([r[key] for r in rr], [r['field'] for r in rr], m, color=col, mfc='none' if m in 'osD^v' else None,
                      label=cls)
    q = np.logspace(-4, 1, 50)
    if key == 'q_eff':
        ax.loglog(q, 0.2 * q, 'k--', lw=0.8, label='0.2 x Q_eff (the law)')
    for y in (0.01, 0.03):
        ax.axhline(y, color='k', lw=0.5, ls=':')
    for x in (0.05, 0.15):
        ax.axvline(x, color='0.5', lw=0.5, ls=':')
    ax.set_xlabel(lab)
    ax.set_ylabel('measured field rel L2 of the gap step vs exact')
    ax.grid(alpha=0.3, which='both')
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig('%s_%s.png' % (OUT, fname), dpi=120)
    plt.close(fig)
