"""Two fine tiles of the same chain read out on different windows (frame-centred
production tile vs the spot-centred step-1 tile): compare them on their
overlapping pixels (both on the 0.2 um lattice).  Prints the pixel offset, the
overlap size, bit identity and the rel L2 of the field there.

usage: python d_larch_tile_overlap.py <label>|<tileA.npz>|<tileB.npz> ...
"""
import json
import sys

import numpy as np

for arg in sys.argv[1:]:
    lab, fa, fb = arg.split('|')
    A, B = np.load(fa), np.load(fb)
    ma, mb = json.loads(str(A['meta'])), json.loads(str(B['meta']))
    dx = float(ma.get('dxo', 2e-7))
    ca, cb = np.array(ma['centre_fine']), np.array(mb['centre_fine'])
    off = (cb - ca) / dx
    oi = np.rint(off).astype(int)
    Fa, Fb = np.asarray(A['fine']), np.asarray(B['fine'])
    n = Fa.shape[0]
    # pixel (j, i) of B is at A's pixel (j + oy, i + ox)
    ox, oy = int(oi[0]), int(oi[1])
    ia0, ia1 = max(0, ox), min(n, n + ox)
    ja0, ja1 = max(0, oy), min(n, n + oy)
    a = Fa[ja0:ja1, ia0:ia1]
    b = Fb[ja0 - oy:ja1 - oy, ia0 - ox:ia1 - ox]
    rel = float(np.linalg.norm(a.astype(complex) - b) / np.linalg.norm(b.astype(complex)))
    print(f'{lab}: offset {off[0]:+.4f}, {off[1]:+.4f} px; overlap {a.shape}; bit identical {np.array_equal(a, b)}; '
          f'field rel L2 {rel:.2e}; settings A {ma.get("stop_plane")}/{ma.get("w0")}/{ma.get("substrate")} '
          f'B {mb.get("stop_plane")}/{mb.get("w0")}/{mb.get("substrate")}')
