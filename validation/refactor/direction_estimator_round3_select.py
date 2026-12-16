"""Select the curvature-fit refusal bar from the 'refuse' csv of
direction_estimator_round3.py.

    python direction_estimator_round3_select.py <refuse csv>

For every (measure, step fraction s, bar) it decides refuse = fraction > bar
and checks the target on every family: no accepted pitch with error above
3e-3, no refused pitch with error below 1e-4, and the real two-beam field
(truth: no curvature) accepted at every pitch.  Prints the feasible choices
(best margin first) and the per-family table for the chosen one and for the
round-2 guard (bright-support fraction at 0.7 pi above 5 %).
"""
import csv
import math
import sys
from collections import defaultdict

ACC_MAX, REF_MIN = 3e-3, 1e-4


def load(p):
    rows = list(csv.DictReader(open(p)))
    for r in rows:
        r['h'] = float(r['h'])
        r['err'] = float(r['err'])
    return rows


def evaluate(rows, decide):
    fam = defaultdict(lambda: {'acc': 0.0, 'ref': math.inf, 'first': None,
                               'bad_acc': [], 'bad_ref': [], 'n_ref': 0})
    for r in rows:
        f = fam[r['family']]
        ref = decide(r)
        e = r['err']
        if f['first'] is None and e > 1e-3:
            f['first'] = (r['h'], r['dx_um'], e)
        if ref:
            f['n_ref'] += 1
            f['ref'] = min(f['ref'], e)
            if e < REF_MIN:
                f['bad_ref'].append(r['h'])
        else:
            f['acc'] = max(f['acc'], e)
            if e > ACC_MAX:
                f['bad_acc'].append(r['h'])
    return fam


def feasible(fam):
    ok = True
    for name, f in fam.items():
        if name.startswith('K'):
            ok &= f['n_ref'] == 0
        ok &= not f['bad_acc'] and not f['bad_ref']
    return ok


def show(fam, title):
    print(title)
    print('  %-24s %12s %12s  %s' % ('family', 'worst acc', 'least ref',
                                     'first err > 1e-3 (h, dx um, err)'))
    for name in sorted(fam):
        f = fam[name]
        fb = f['first']
        print('  %-24s %12.3e %12.3e  %s%s' % (
            name, f['acc'], f['ref'],
            ('h %.2f dx %s err %.2e' % fb) if fb else 'never',
            ('   ACCEPTED>3e-3 at h %s' % f['bad_acc'] if f['bad_acc'] else '')
            + ('   REFUSED<1e-4 at h %s' % f['bad_ref'] if f['bad_ref'] else '')))


def main(p):
    rows = load(p)
    keys = [k for k in rows[0] if k.startswith(('pool_', 'axmax_'))]
    bars = [10 ** (e / 8.0) for e in range(-56, -3)]   # 1e-7 .. 0.42
    found = []
    for k in keys:
        for b in bars:
            fam = evaluate(rows, lambda r, k=k, b=b: float(r[k]) > b)
            if feasible(fam):
                # margin: how far the worst accepted / least refused errors
                # sit inside the target
                m = min(min(ACC_MAX / max(f['acc'], 1e-300),
                            f['ref'] / REF_MIN) for n, f in fam.items()
                        if not n.startswith('K'))
                found.append((m, k, b))
    found.sort(reverse=True)
    print('feasible (measure, bar) choices: %d' % len(found))
    for m, k, b in found[:15]:
        print('  margin %6.2f  %-12s bar %.3e' % (m, k, b))
    show(evaluate(rows, lambda r: float(r['old_alias07']) > 0.05),
         'round-2 guard (bright pairs >= 0.7 pi above 5 %)')
    if found:
        m, k, b = found[0]
        show(evaluate(rows, lambda r: float(r[k]) > b),
             'best: %s > %.3e (margin %.2f)' % (k, b, m))
    else:
        # closest miss for the record
        best = None
        for k in keys:
            for b in bars:
                fam = evaluate(rows, lambda r, k=k, b=b: float(r[k]) > b)
                nbad = sum(len(f['bad_acc']) + len(f['bad_ref'])
                           + (f['n_ref'] if n.startswith('K') else 0)
                           for n, f in fam.items())
                if best is None or nbad < best[0]:
                    best = (nbad, k, b, fam)
        show(best[3], 'closest: %s > %.3e (%d violating pitches)'
             % (best[1], best[2], best[0]))


if __name__ == '__main__':
    main(sys.argv[1])
