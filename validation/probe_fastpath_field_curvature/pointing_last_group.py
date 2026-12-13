"""Isolate the tangent-facet pointing error in design willow's last group.

The group S25-27 (R +19.6 / -27.4 / +12.65 mm, N-SK2 8.63 mm / N-SF57 5 mm)
is replaced by one curved face + a flat face, with the real or a thin glass
thickness, and fed the EXACT incoming field of order (4,0) (rung_groups_willow
harness).  If the pointing error follows the thickness it is the accumulator
transport across the glass; if it stays with a thin element it is the
per-surface screen."""
import copy
import sys

import rung_relay_willow as rr
import rung_groups_willow as rg

orig = copy.deepcopy(rr.post[5]['prescription'])
S1, S2, S3 = orig['surfaces']


def flat(gb, ga):
    d = dict(S1)
    d.update(radius=float('inf'), glass_before=gb, glass_after=ga)
    return d


VARIANTS = {
    'R1+flat t=8.63mm': ([S1, flat('N-SK2', 'air')], [orig['thicknesses'][0]]),
    'R1+flat t=0.10mm': ([S1, flat('N-SK2', 'air')], [1e-4]),
    'flat+R3 t=5.00mm': ([flat('air', 'N-SF57'), S3], [orig['thicknesses'][1]]),
    'flat+R3 t=0.10mm': ([flat('air', 'N-SF57'), S3], [1e-4]),
}
for name, (surfs, th) in VARIANTS.items():
    p = copy.deepcopy(orig)
    p['surfaces'] = copy.deepcopy(surfs)
    p['thicknesses'] = list(th)
    rr.post[5]['prescription'] = p
    print(f"\n######## variant {name}", flush=True)
    sys.argv = ['rung_groups_willow.py', '8192', '1.5', '4,0', '5', 'tf_exact,tf_none']
    rg.main()
