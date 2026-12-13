"""The gap guards under the final rule, on the must-refuse and must-not-refuse lists: ONE table, each row
with which guard catches it (or would warn) and by what margin.

Guards (lumenairy.propagators.carrier): spread REFUSE env_nyq_frac > F(N_w) = min(0.80, 0.65 N_w^-0.11),
WARN > 0.85 F; Q_eff WARN > 0.05, REFUSE > 0.15; focus in an inter-group gap REFUSE W_rms > 0.03 waves.

Relay rows: the chain itself, run with every gap guard at 'warn' so all verdicts are read from the numerics
record (resolved['gap_legs']); 'caught by' is what the DEFAULT ('error') would do.
Production-design rows: the stage records of the production tiles (largest fraction per gap from the run of
record, the box-B scan maximum 0.5262 on the gap into the last fast group, and the local anchors), with each
gap's walk number from its stage geometry (gap-start pitch = lambda / (2 theta / frac), z_eff), judged with the
library's own bound functions.  The final legs of that design take the exact focus readout (stage record
final_leg_route 'exact'), where the co-moving-step guards do not apply.

usage: python gap_guard_table.py <tile_scan.json> <out_json>
"""
import json
import sys
import warnings

import numpy as np

import lumenairy as la
from lumenairy.propagators import carrier as C

LAM = 1.31e-6
K = 2 * np.pi / LAM
SCAN, OUT = sys.argv[1], sys.argv[2]


def singlet(R, ap, name):
    def s(r, gb, ga):
        return {'radius': r, 'glass_before': gb, 'glass_after': ga, 'conic': 0.0, 'radius_y': None,
                'conic_y': None, 'aspheric_coeffs': None, 'aspheric_coeffs_y': None}
    return {'name': name, 'aperture_diameter': ap, 'surfaces': [s(R, 'air', 'N-BK7'), s(-R, 'N-BK7', 'air')],
            'thicknesses': [3e-3]}


def verdict(frac, nw, q, crossing, wrms):
    F = C._gap_spread_bound(nw)
    caught, warns = [], []
    if frac > F:
        caught.append('spread (%.3f > F %.3f, x%.2f)' % (frac, F, frac / F))
    elif frac > C._GAP_SPREAD_WARN_FACTOR * F:
        warns.append('spread (%.3f > 0.85F %.3f)' % (frac, C._GAP_SPREAD_WARN_FACTOR * F))
    if q > C._GAP_Q_EFF_REFUSE:
        caught.append('Q_eff (%.4g > 0.15, x%.1f)' % (q, q / C._GAP_Q_EFF_REFUSE))
    elif q > C._GAP_Q_EFF_WARN:
        warns.append('Q_eff (%.4g > 0.05)' % q)
    if crossing and wrms is not None and wrms > C._GAP_FOCUS_WRMS_TOL:
        caught.append('focus (W_rms %.4g > 0.03, x%.1f)' % (wrms, wrms / C._GAP_FOCUS_WRMS_TOL))
    margins = {'spread_refuse': F / frac if frac > 0 else np.inf,
               'spread_warn': C._GAP_SPREAD_WARN_FACTOR * F / frac if frac > 0 else np.inf,
               'q_eff_warn': C._GAP_Q_EFF_WARN / q if q > 0 else np.inf,
               'focus': (C._GAP_FOCUS_WRMS_TOL / wrms if (crossing and wrms) else None)}
    return F, caught, warns, margins


rows = []
RELAYS = [('must refuse', 'R12 w2.25', 12e-3, 2.25e-3, 26e-3, 8e-3, 10e-6, 0.0),
          ('must refuse', 'R12 w2.00', 12e-3, 2.00e-3, 26e-3, 8e-3, 10e-6, 0.0),
          ('must refuse', 'R12 w1.75', 12e-3, 1.75e-3, 26e-3, 8e-3, 10e-6, 0.0),
          ('must refuse', 'R25 w3.00', 25e-3, 3.00e-3, 52e-3, 8e-3, 10e-6, 0.0),
          ('must refuse', 'R25 w2.00', 25e-3, 2.00e-3, 52e-3, 8e-3, 10e-6, 0.0),
          ('must not refuse', 'good relay R100 w1.00', 100e-3, 1.0e-3, 200e-3, 8e-3, 10e-6, 0.0),
          ('must not refuse', 'D1 relay R60 gap 25 (tilted 46 mrad)', 60e-3, 1.0e-3, 25e-3, 10e-3, 12e-6, 0.046),
          ('must not refuse', 'D1 relay R60 gap 25 (on axis)', 60e-3, 1.0e-3, 25e-3, 10e-3, 12e-6, 0.0)]
for lst, lab, RS, w, gap, ap, dx, tilt in RELAYS:
    n = 1024
    x = (np.arange(n) - n // 2) * dx
    X, Y = np.meshgrid(x, x)
    E0 = np.exp(-(X ** 2 + Y ** 2) / w ** 2).astype(complex)
    groups = [{'prescription': singlet(RS, ap, 'g1'), 'gap_before': 0.0},
              {'prescription': singlet(RS, ap, 'g2'), 'gap_before': gap}]
    r_in = la.TiltedCarrier(np.inf, tilt, 0.0) if tilt else np.inf
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res = la.propagate_traced_carrier_chain(E0, groups, LAM, dx, r_in=r_in, ray_subsample=4, n_workers=1,
                                                final_distance=0.0, on_multi_congruence='warn',
                                                on_gap_spread='warn', on_gap_q_eff='warn', on_gap_focus='warn')
    g = la.numerics_fingerprint(res)['resolved']['gap_legs'][0]
    F, caught, warns, m = verdict(g['env_nyq_frac'], g['n_walk'], g['q_eff'], g['crosses_focus'],
                                  g['w_rms_waves'])
    rows.append(dict(list=lst, case=lab, leg='gap', frac=g['env_nyq_frac'], N_w=g['n_walk'], F=F,
                     extrapolated=g['spread_extrapolated'], Q_eff=g['q_eff'], crosses_focus=g['crosses_focus'],
                     W_rms=g['w_rms_waves'], caught=caught, warns=warns, margins=m))

# production design: per-gap geometry from the local anchor stage records, fraction = largest known
scan = json.load(open(SCAN))
geo = {}
for key in scan:
    for r in scan[key]['rows']:
        st = r['stage']
        nw = abs(r['z_eff']) * LAM / (4 * (r['dx_in_um'] * 1e-6) ** 2)
        e = geo.setdefault(st, dict(N_w=nw, frac=0.0, q=0.0))
        e['frac'] = max(e['frac'], r['frac'])
        e['q'] = max(e['q'], r['q_eff'])
# the run of record (box-B scan + debug report table): largest fraction / Q_eff per gap
PROD = {'Lens S26-S28': (0.5262, 0.0204), 'Lens S24-S25': (0.254, None), 'Lens S22-S23': (0.119, None),
        'Lens S29-S30': (0.079, None), 'Lens S15-S16': (0.010, None), 'Lens S18-S20': (0.010, None)}
for st, e in sorted(geo.items(), key=lambda kv: -kv[1]['frac']):
    pf, pq = PROD.get(st, (0.0, None))
    frac = max(e['frac'], pf)
    q = max(e['q'], pq or 0.0)
    F, caught, warns, m = verdict(frac, e['N_w'], q, False, None)
    rows.append(dict(list='must not refuse (production design)', case='gap into ' + st.replace('Lens ', ''),
                     leg='gap', frac=frac, N_w=e['N_w'], F=F, extrapolated=e['N_w'] > 20, Q_eff=q,
                     crosses_focus=False, W_rms=None, caught=caught, warns=warns, margins=m))
rows.append(dict(list='must not refuse (production design)', case='final leg (exact focus readout)', leg='final',
                 frac=None, N_w=None, F=None, extrapolated=False, Q_eff=None, crosses_focus=False, W_rms=None,
                 caught=[], warns=[], margins={}, note='co-moving-step guards not applied (exact route)'))
for r in rows:
    if r['frac'] is None:
        print('%-36s %-44s %s' % (r['list'], r['case'], r['note']))
        continue
    m = r['margins']
    print('%-36s %-38s frac %.4f N_w %8.3g F %.3f%s Q_eff %.3g W_rms %s | caught: %s | warns: %s | margin '
          'refuse x%.2f warn x%.2f' % (
              r['list'], r['case'], r['frac'], r['N_w'], r['F'], ' (extrap.)' if r['extrapolated'] else '',
              r['Q_eff'], ('%.3g' % r['W_rms']) if r['W_rms'] is not None else '-',
              '; '.join(r['caught']) or 'none', '; '.join(r['warns']) or 'none', m['spread_refuse'],
              m['spread_warn']))
json.dump(rows, open(OUT, 'w'), indent=1, default=float)
