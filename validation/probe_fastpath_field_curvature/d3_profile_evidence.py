"""Profile evidence for the D3 detector: one refused and one passed case from
d3_twobeam_onoff.py --profiles (out_d3/profile_*.npz).  For each: the x cut
and y cut through the reference peak of |E|^2 (C6 on, C6 off, exact slab),
listed at fixed offsets in units of the beam radius, in dB re the reference
peak, plus the cut rel L2 and the enclosed-energy fractions at 0.5 / 1 / 1.5 w.

usage: python d3_profile_evidence.py
"""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out_d3')


def ee(I, x, xc, yc, r):
    X, Y = np.meshgrid(x - xc, x - yc)
    return float(I[np.hypot(X, Y) <= r].sum() / I.sum())


for tag in ('passed_gaussian', 'refused_r03_8mrad'):
    if not os.path.exists(os.path.join(OUT, f'profile_{tag}.npz')):
        print(f'== {tag}: not yet written')
        continue
    d = np.load(os.path.join(OUT, f'profile_{tag}.npz'))
    x, ref, on, off = d['x'], d['ref'], d['on'], d['off']
    j, i = int(d['j']), int(d['i'])
    Ir, Ion, Ioff = np.abs(ref) ** 2, np.abs(on) ** 2, np.abs(off) ** 2
    pk = Ir.max()
    xc, yc = x[i], x[j]
    w = np.sqrt(2 * (Ir * ((x[None, :] - xc) ** 2 + (x[:, None] - yc) ** 2)).sum() / Ir.sum())
    print(f"== {tag}: beam radius w {w*1e3:.3f} mm; detector {str(d['cong'])[:160]}")
    rl = lambda a, b: float(np.linalg.norm(a - b) / np.linalg.norm(b))  # noqa: E731
    print(f"   x cut rel L2: on {rl(Ion[j], Ir[j]):.3e} off {rl(Ioff[j], Ir[j]):.3e}; "
          f"y cut rel L2: on {rl(Ion[:, i], Ir[:, i]):.3e} off {rl(Ioff[:, i], Ir[:, i]):.3e}")
    print("   x cut, dB re reference peak (exact / C6 on / C6 off):")
    for f in (-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0):
        q = int(np.argmin(np.abs(x - (xc + f * w))))
        db = lambda v: 10 * np.log10(max(v / pk, 1e-30))  # noqa: E731
        print(f"     x = {f:+.1f} w: {db(Ir[j, q]):7.2f} / {db(Ion[j, q]):7.2f} / {db(Ioff[j, q]):7.2f}")
    for r in (0.5, 1.0, 1.5):
        print(f"   EE({r} w): exact {ee(Ir, x, xc, yc, r * w):.4f} on {ee(Ion, x, xc, yc, r * w):.4f} "
              f"off {ee(Ioff, x, xc, yc, r * w):.4f}")
