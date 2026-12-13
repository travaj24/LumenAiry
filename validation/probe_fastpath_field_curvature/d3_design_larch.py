"""D3 detector on design larch's chain A (record mode): the metric at every
element call for
  * two emitters 245 um apart (array corners 0 and 7 along x) on ONE common
    carrier (the midpoint sphere);
  * the full 8 x 8 array on one common carrier;
  * single emitters on their own TiltedCarrier, as production chain A runs
    them: the on-axis emitter and the acceptance emitters (3,3), (7,7), (0,0).
Production chain settings (rs 1, the chain's own kwargs), Z1 = 10 mm.

usage: python d3_design_larch.py [n]
"""
import os
import sys
import time
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, TREE)
os.environ['D_LARCH_Z1_MM'] = '10'
import numpy as np  # noqa: E402

import lumenairy as la  # noqa: E402
import lumenairy.elements as LE  # noqa: E402
import lumenairy.elements._lens_traced as LT  # noqa: E402

sys.path.insert(1, os.path.join(TREE, 'validation', 'repro_traced_carrier_larch'))  # this tree's runner
import _d_larch_common as C  # noqa: E402

assert os.path.dirname(la.__file__).startswith(TREE), la.__file__
LT.C6_CONGRUENCE_CHECK = 'record'


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
    pre, _post, _g, _p = C.geometry()
    zR = np.pi * C.W0 ** 2 / C.LAM
    w_z1 = C.W0 * np.sqrt(1 + (C.Z1 / zR) ** 2)
    R1 = C.Z1 * (1 + (zR / C.Z1) ** 2)
    dx0 = 1.0e-6 * 2048 / n
    x = (np.arange(n) - n // 2) * dx0
    X, Y = np.meshgrid(x, x)
    k = 2 * np.pi / C.LAM
    off = (np.arange(C.NTX) - (C.NTX - 1) / 2.0) * C.TX_PITCH
    S = lambda xc, yc: np.sign(R1) * (np.sqrt((X - xc) ** 2 + (Y - yc) ** 2 + R1 ** 2) - abs(R1))  # noqa: E731

    def em(xc, yc):     # one emitter written against the common (on-axis) carrier
        return (np.exp(-((X - xc) ** 2 + (Y - yc) ** 2) / w_z1 ** 2)
                * np.exp(1j * k * (S(xc, yc) - S(0.0, 0.0)))).astype(complex)

    orig = LE.apply_real_lens_traced
    rec = []

    def spy(E, **kw):
        d = kw.pop('_remap_launch_out', None)
        d = {} if d is None else d
        out = orig(E, _remap_launch_out=d, **kw)
        rec.append(dict(d.get('c6_congruence') or {'action': 'C6 not engaged'}))
        return out
    LE.apply_real_lens_traced = spy
    runs = [('two emitters 245 um apart, common carrier', em(off[7], 0.0) + em(off[0], 0.0),
             la.TiltedCarrier(R1, 0.0, 0.0, 0.0, 0.0)),
            ('full 8 x 8, common carrier', sum(em(a, b) for a in off for b in off),
             la.TiltedCarrier(R1, 0.0, 0.0, 0.0, 0.0))]
    env1 = np.exp(-(X ** 2 + Y ** 2) / w_z1 ** 2).astype(complex)
    runs.append(('single on-axis emitter', env1, la.TiltedCarrier(R1, 0.0, 0.0, 0.0, 0.0)))
    for (ix, iy) in ((3, 3), (7, 7), (0, 0)):
        runs.append((f'single emitter ({ix},{iy}), own carrier', env1,
                     la.TiltedCarrier(R1, 0.0, 0.0, float(off[ix]), float(off[iy]))))
    try:
        for name, env, car in runs:
            rec.clear()
            t0 = time.time()
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                la.propagate_traced_carrier_chain(env, pre, C.LAM, dx0, r_in=car, ray_subsample=1,
                                                  n_workers=1, final_distance=0.0,
                                                  final_leg='exact')
            print(f"{name} ({time.time()-t0:.0f} s):", flush=True)
            for gi, r in enumerate(rec):
                if 'second_lobe_frac' in r:
                    print(f"   group {gi}: second lobe {r['second_lobe_frac']:.4f} (/main "
                      f"{r['second_to_main']:.4f}, main {r['main_lobe_frac']:.3f}, lobes "
                      f"{r['n_resolved_lobes']}) at "
                          f"{r['second_lobe_sep_thd']:.1f} theta_d (theta_d "
                          f"{r['theta_d']*1e3:.3f} mrad), out of core {r['out_of_core_frac']:.4f}"
                          f" -> {r['action']}", flush=True)
                else:
                    print(f"   group {gi}: {r.get('action')}", flush=True)
    finally:
        LE.apply_real_lens_traced = orig


if __name__ == '__main__':
    main()
