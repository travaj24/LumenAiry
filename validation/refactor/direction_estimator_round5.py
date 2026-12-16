"""Round-5 measurements: the curvature fit on interference fields.

Written for the round-5 fit (a half-plane about the field's mean step,
selected by a private keyword of the fit helper); on later trees, which no
longer have that keyword, it measures the public call only.  Round 6
replaced the rule: see direction_estimator_round6.py.

Run with the tree under test first on ``sys.path``.

    python direction_estimator_round5.py fit <out.csv>
        carrier_referenced_fit_radius on every row of the table below: the
        DEFAULT public call (value or refusal) and the call with
        on_aliased='ignore'; on a tree whose private fit helper takes the
        half_plane keyword also the fit with each of its three values (the
        default call's centre and tilt projection), and the candidate
        refusal measures;
    python direction_estimator_round5.py table <csv> [<csv> ...]
        prints the table from the csv files of several trees.

Rows: (A) two Gaussian beams at +-theta with amplitudes 1 and 1 + e and a
common curvature R (w 150 um, 2 um pitch, 1310 nm, 512 x 512), the review's
rows; (B) the 30 fields of round 4 (direction_estimator_round4.py); (C) the
eleven field families of round 3 over their pitch ladders
(direction_estimator_round3.py); (D) single tilted beams at a step of
0.5 / 1.0 / 1.5 / 2.0 rad per pixel, flat and with a common curvature.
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


def _grid(n, dx, dy=None):
    dy = dx if dy is None else dy
    x = (np.arange(n) - n / 2) * dx
    y = (np.arange(n) - n / 2) * dy
    return np.meshgrid(x, y)


def _rows():
    """(group, name, E, dx, dy, R_truth) -- R_truth inf for a flat field."""
    n, dx, w = 512, 2e-6, 150e-6
    X, Y = _grid(n, dx)
    env = np.exp(-(X ** 2 + Y ** 2) / w ** 2)
    A = [(-50e-3, 0.01, 0.0), (-50e-3, 0.02, 0.0), (-50e-3, 0.02, 1e-3),
         (-50e-3, 0.05, 0.0), (-50e-3, 0.05, 1e-3), (-50e-3, 0.05, 1e-2),
         (-50e-3, 0.05, 0.1), (-5e-3, 0.05, 0.0), (-5e-3, 0.05, 1e-2),
         (-5e-3, 0.02, 0.0)]
    for R, th, e in A:
        C = np.exp(1j * K * (X ** 2 + Y ** 2) / (2 * R))
        E = env * C * (np.exp(1j * K * th * X)
                       + (1 + e) * np.exp(-1j * K * th * X))
        yield ('A', 'pair +-%g e %g R %g mm' % (th, e, R * 1e3), E, dx, dx, R)
    import direction_estimator_round4 as r4
    for name, R, E, _, _ in r4._families():
        yield ('B', name, E, r4.DX, r4.DX, R)
    import direction_estimator_round3 as r3
    for name, build, grid in r3._fams():
        for h, d in grid:
            E, ddx, ddy, R = build(d)
            if isinstance(R, tuple):
                continue          # astigmatic: the isotropic fit has no truth
            yield ('C', '%s | h %.2f' % (name, h), E, ddx, ddy, R)
    for h in (0.5, 1.0, 1.5, 2.0):
        t = h / (K * dx)
        for R in (np.inf, -50e-3, -5e-3):
            C = (1.0 if not np.isfinite(R)
                 else np.exp(1j * K * (X ** 2 + Y ** 2) / (2 * R)))
            E = env * C * np.exp(1j * K * t * X)
            tag = 'flat' if not np.isfinite(R) else 'R %g mm' % (R * 1e3)
            yield ('D', 'one beam h %.1f | %s' % (h, tag), E, dx, dx, R)


def _err(r, R):
    """R_fit / R - 1, or for a flat truth the false direction at 100 um."""
    if isinstance(r, str):
        return r
    if not np.isfinite(R):
        return 0.0 if not np.isfinite(r) else 100e-6 / r
    if not np.isfinite(r):
        return float('inf')
    return r / R - 1.0


def _removed_fraction(c, E, dx, dy):
    """Fraction of the fit's own weight (pair weight times the squared
    moment arm about the fit centre, usable pairs) that the half-plane mask
    leaves out; and the same without the moment arm."""
    from lumenairy._math.local_direction import pair_usable
    cen = c._envelope_amp_centroid(E, dx, dy)
    ny, nx = E.shape
    x = (np.arange(nx) - nx / 2) * dx - cen[0]
    y = (np.arange(ny) - ny / 2) * dy - cen[1]
    tot_m = rem_m = tot = rem = 0.0
    for ax in (-1, -2):
        if ax == -1:
            w = np.abs(E[:, 1:]) * np.abs(E[:, :-1])
            arm = (0.5 * (x[1:] + x[:-1]))[None, :] ** 2
        else:
            w = np.abs(E[1:, :]) * np.abs(E[:-1, :])
            arm = (0.5 * (y[1:] + y[:-1]))[:, None] ** 2
        ok = pair_usable(E, ax, xp=np)
        hp = pair_usable(E, ax, xp=np, half_plane=c._fit_half_plane(E, ax))
        tot_m += float((w * arm)[ok].sum())
        rem_m += float((w * arm)[ok & ~hp].sum())
        tot += float(w[ok].sum())
        rem += float(w[ok & ~hp].sum())
    return (rem_m / tot_m if tot_m > 0 else 0.0,
            rem / tot if tot > 0 else 0.0)


def cmd_fit(out_csv):
    import inspect

    import lumenairy
    from lumenairy.propagators import carrier as c
    has = 'half_plane' in inspect.signature(c._fit_carrier_inv).parameters
    rows = []
    for grp, name, E, dx, dy, R in _rows():
        rec = {'group': grp, 'field': name, 'R': R}
        try:
            rec['default'] = _err(c.carrier_referenced_fit_radius(
                E, LAM, dx, dy), R)
        except ValueError as exc:
            rec['default'] = ('REFUSED' if 'may be unreliable' in str(exc)
                              else 'ERROR ' + str(exc)[:30])
        rec['ignore'] = _err(c.carrier_referenced_fit_radius(
            E, LAM, dx, dy, on_aliased='ignore'), R)
        try:
            rec['guard07'] = c._carrier_fit_alias_fraction(
                E, step_frac=0.7, usable_only=True)
        except TypeError:
            rec['guard07'] = c._carrier_fit_alias_fraction(E)
        if has:
            cen = c._envelope_amp_centroid(E, dx, dy)
            for mode in (None, 'raw', 'reference'):
                inv = c._fit_carrier_inv(E, LAM, dx, dy, axis=None,
                                         centre=cen, project_tilt=True,
                                         half_plane=mode)
                rec['mode_%s' % mode] = _err(
                    np.inf if inv == 0.0 else 1.0 / inv, R)
            # the library's own setting is the public call's reading
            assert rec['mode_reference'] == rec['ignore'], name
            rec['removed_m'], rec['removed'] = _removed_fraction(
                c, E, dx, dy)
        rows.append(rec)
    keys = ['group', 'field', 'R', 'default', 'ignore', 'guard07',
            'mode_None', 'mode_raw', 'mode_reference', 'removed_m', 'removed']
    with open(out_csv, 'w', newline='') as fh:
        wr = csv.writer(fh)
        wr.writerow(keys)
        for r in rows:
            wr.writerow([r[k] if isinstance(r.get(k), str)
                         else repr(r.get(k, float('nan'))) for k in keys])
    print('done', out_csv, len(rows), lumenairy.__file__)


def _cell(v):
    try:
        f = float(v)
    except ValueError:
        return '%10s' % v[:10]
    if math.isnan(f):
        return '%10s' % '-'
    return '%+10.2e' % f


def cmd_table(*paths):
    data = []
    tags = []
    for p in paths:
        tags.append(os.path.basename(p).replace('.csv', ''))
        with open(p) as fh:
            data.append(list(csv.DictReader(fh)))
    print('R_fit / R - 1 (flat truth: 100 um / R_fit, the false direction at'
          ' 100 um); REFUSED = the default call refuses ("may be'
          ' unreliable").  default = the public call with no keyword;'
          ' ign = on_aliased="ignore"; on the last tree also the fit with'
          ' every usable pair (all), pairs within pi/2 of 0 (raw) and within'
          ' pi/2 of the mean step (ref); g07 = the current guard measure;'
          ' rm_m / rm = fraction of the fit weight (with / without the'
          ' moment arm) that the reference half-plane leaves out')
    hdr = '%-5s %-44s' % ('grp', 'field')
    for t in tags:
        hdr += ' %10s %10s' % (t[:10] + ':def', 'ign')
    hdr += ' %10s %10s %10s %10s %10s %10s' % ('all', 'raw', 'ref', 'g07',
                                              'rm_m', 'rm')
    print(hdr)
    last = data[-1]
    for i, r in enumerate(last):
        line = '%-5s %-44s' % (r['group'], r['field'][:44])
        for d in data:
            q = d[i]
            assert q['field'] == r['field']
            line += ' ' + _cell(q['default']) + ' ' + _cell(q['ignore'])
        for k in ('mode_None', 'mode_raw', 'mode_reference', 'guard07',
                  'removed_m', 'removed'):
            line += ' ' + _cell(r.get(k) or 'nan')
        print(line)


if __name__ == '__main__':
    c = sys.argv[1]
    if c == 'fit':
        cmd_fit(sys.argv[2])
    else:
        cmd_table(*sys.argv[2:])
