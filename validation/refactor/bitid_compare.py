"""Compare two bitid_probe.py outputs array by array.

    python bitid_compare.py <a.npz> <b.npz>

Prints, per case: bitwise equal or not, max |a-b| / max |a|, relative L2 of
the field, relative L2 of the intensity, and the power ratio.
"""
import sys

import numpy as np

a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
allsame = True
for k in sorted(a.files):
    x, y = a[k], b[k]
    same = x.shape == y.shape and np.array_equal(x, y)
    allsame &= same
    if x.shape != y.shape:
        print(f'{k:22s} SHAPE {x.shape} vs {y.shape}')
        continue
    d = np.abs(x - y).max() / max(np.abs(x).max(), 1e-300)
    l2 = np.linalg.norm(x - y) / max(np.linalg.norm(x), 1e-300)
    Ix, Iy = np.abs(x) ** 2, np.abs(y) ** 2
    l2i = np.linalg.norm(Ix - Iy) / max(np.linalg.norm(Ix), 1e-300)
    pr = Iy.sum() / max(Ix.sum(), 1e-300)
    print(f'{k:22s} bitwise={same!s:5s} max|d|/max={d:.3e} relL2(E)={l2:.3e} '
          f'relL2(I)={l2i:.3e} P_b/P_a={pr:.12f}')
print('ALL BITWISE EQUAL' if allsame else 'DIFFERENCES PRESENT')
