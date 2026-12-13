import os, sys
tree = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = [sys.argv[0], tree, '']
sys.path.insert(0, HERE)
src = open(os.path.join(HERE, 'd3_verdicts.py')).read().split("for g in groups:")[0]
g = {'__name__': 'd3v', '__file__': os.path.join(HERE, 'd3_verdicts.py')}
exec(compile(src, 'd3_verdicts.py', 'exec'), g)
D, LT = g['D'], g['LT']
Eg = D.lens_exit(D.G(0.5e-3, x0=1.9e-3))
for rng in (64.0, 96.0, 128.0, 256.0, 1e9):
    LT.C6_CHECK_RANGE_THD = rng
    print('range', rng, end=' : ', flush=True)
    g['verdict_case']('beam at the grid edge (x0 +1.9 mm, truncated)', Eg=Eg)
