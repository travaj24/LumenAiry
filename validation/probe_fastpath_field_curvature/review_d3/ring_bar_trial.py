"""Ring-bar trial (author): the reviewer's 40 verdict cases (d3_verdicts.py
groups miss/single/aberr/ctrl) plus the ring attacks (d3_ring.py ring1/ring2)
and extra vortices, verdict only, at C6_RING_RATIO_MAX = <bar>.

usage: python ring_bar_trial.py <tree> <bar>
"""
import os
import sys

tree, bar = sys.argv[1], float(sys.argv[2])
HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = [sys.argv[0], tree, '']
sys.path.insert(0, HERE)
src = open(os.path.join(HERE, 'd3_verdicts.py')).read()
src = src.split("for g in groups:")[0]
g = {'__name__': 'd3v', '__file__': os.path.join(HERE, 'd3_verdicts.py')}
exec(compile(src, 'd3_verdicts.py', 'exec'), g)
D, LT, np = g['D'], g['LT'], g['np']
LT.C6_RING_RATIO_MAX = bar
print(f'C6_RING_RATIO_MAX = {LT.C6_RING_RATIO_MAX}', flush=True)
D.run_case = g['verdict_case']
sys.argv = [sys.argv[0], tree, 'ring1']
src2 = open(os.path.join(HERE, 'd3_ring.py')).read().split("{'ring1': ring1")[0]
g2 = {'__name__': 'd3r', '__file__': os.path.join(HERE, 'd3_ring.py')}
exec(compile(src2, 'd3_ring.py', 'exec'), g2)
X, Y, G, w = D.X, D.Y, D.G, 0.7e-3
for grp in ('miss', 'single', 'aberr'):
    {'miss': D.main_miss, 'single': D.main_single, 'aberr': D.main_aberr}[grp]()
g['ctrl']()
g2['ring1']()
g2['ring2']()
# extra vortices: centred LG01, off-centre charge 1 / 2 / 3, cores 0.15 / 0.3 / 0.5 mm
D.run_case('vortex LG charge 1', g2['LG'](1))
for l in (1, 2, 3):
    for x0 in (0.15e-3, 0.3e-3, 0.5e-3):
        D.run_case(f'off-centre vortex charge {l}, core x {x0*1e3:.2f} mm',
                   G(w) * (((X - x0) + 1j * Y) / w) ** l)
for dth in (1.4e-3, 1.6e-3, 1.8e-3, 2.0e-3, 2.2e-3):
    D.run_case(f'equal pair sep {dth*1e3:.1f} mrad', G(w, L=0.5 * dth) + G(w, L=-0.5 * dth))
