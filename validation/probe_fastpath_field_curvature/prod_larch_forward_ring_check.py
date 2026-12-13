"""Does the forward-ring fill touch the design-larch production chain A?

Runs THIS tree's ``_d_larch_common.chain_a`` (read-only consumer) on THIS
worktree's library, one emitter at a time, at the production settings
(rs = 1, default chain kwargs), with REMAP_FORWARD_RING_FILL on and off.
Records, per element call, whether the ring engaged and how many pixels it
filled / darkened, and compares the DOE-plane envelopes (complex field, best
complex scale, and the peak-normalised max |E| difference).

usage: python prod_larch_forward_ring_check.py [n] [emitters e.g. 3:3,0:0]
"""
import os
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.abspath(os.path.join(HERE, '..', '..'))
MAIN_VAL = os.path.join(TREE, 'validation', 'repro_traced_carrier_larch')  # this tree's runner
sys.path.insert(0, TREE)
sys.path.insert(1, MAIN_VAL)
import lumenairy as la  # noqa: E402
import lumenairy.elements as LE  # noqa: E402
import lumenairy.elements._lens_traced as LT  # noqa: E402

assert os.path.dirname(la.__file__).startswith(TREE), la.__file__
import _d_larch_common as C  # noqa: E402


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
    ems = [tuple(int(v) for v in e.split(':'))
           for e in (sys.argv[2].split(',') if len(sys.argv) > 2 else ['3:3', '0:0'])]
    orig = LE.apply_real_lens_traced
    log = []

    def spy(E, **kw):
        d = kw.pop('_remap_launch_out', None)
        d = {} if d is None else d
        out = orig(E, _remap_launch_out=d, **kw)
        log.append(dict(d.get('forward_ring', {})))
        return out
    LE.apply_real_lens_traced = spy
    try:
        for em in ems:
            res = {}
            for fill in (True, False):
                LT.REMAP_FORWARD_RING_FILL = fill
                log.clear()
                t0 = time.time()
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    env, R, dx, P = C.chain_a(n=n, rs=1, nw=1, emitters=[em], progress=False)
                res[fill] = np.asarray(env)
                print(f"emitter {em} ring {'ON ' if fill else 'off'}: {time.time()-t0:.0f} s; "
                      f"per element: {log}", flush=True)
            a, b = res[True], res[False]
            c = np.vdot(b, a) / np.vdot(b, b)
            rel = float(np.linalg.norm(c * b - a) / np.linalg.norm(a))
            dmax = float(np.max(np.abs(np.abs(a) - np.abs(c * b))) / np.abs(a).max())
            print(f"emitter {em}: DOE-plane envelope ring on vs off: field {rel:.3e}, "
                  f"max ||E_on|-|E_off|| {dmax:.3e} of peak, identical {np.array_equal(a, b)}",
                  flush=True)
    finally:
        LE.apply_real_lens_traced = orig
        LT.REMAP_FORWARD_RING_FILL = True


if __name__ == '__main__':
    main()
