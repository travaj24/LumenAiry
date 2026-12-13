"""Design-larch two-corner-emitter chain: does refactor 1b refuse it, and is the
'warn' route (stationary-phase launch disengaged per element) power-correct?

    python probe_c6_refusal_larch.py <relay grid N> [policy ...]

Same call as the coordinator's probe_stage_power.py (chain A from the cache,
emitters (0,0) and (7,7) of the 8x8 array, order (0,0), exact final leg,
n_fine_cap 4096, window 4), with ``on_multi_congruence`` set per run.
Reference numbers (FASTPATH report 7.4, debug branch, C6 on): final retrace
+0.80 % at N = 1024 and +5.3 % at N = 2048; C6 off: 0.99955 at N = 2048.
env: D_LARCH_CACHE_DIR (chain-A cache), D_WILLOW_ROOT (design-data folder only).
The design runner is THIS tree's copy, which binds this tree's library and
refuses any other.
"""
import os
import sys
import time
import warnings

import numpy as np

REPRO = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     'repro_traced_carrier_larch')
sys.path.insert(1, REPRO)
os.environ.setdefault('D_LARCH_PROBE_EMITTERS', '0,0;7,7')
warnings.filterwarnings('ignore')
import _d_larch_common as C                                     # noqa: E402
import lumenairy as la                                       # noqa: E402
import lumenairy.propagators.carrier as CAR                  # noqa: E402


def main():
    print(f"lumenairy from {la.__file__}", flush=True)
    C.force_scipy_fft()
    n_a = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
    policies = sys.argv[2:] or ['error', 'warn']
    em = [tuple(int(v) for v in e.split(','))
          for e in os.environ['D_LARCH_PROBE_EMITTERS'].split(';')]
    env, R_doe, dx_doe, P_in = C.chain_a(n=n_a, ntx=8, progress=False,
                                         emitters=em)
    P_doe = float(np.sum(np.abs(env) ** 2)) * dx_doe ** 2
    _pre, post, _g, period = C.geometry()
    groups, trailing = C.relay_split(post)
    car = la.TiltedCarrier(R_doe, 0.0, 0.0)
    fr = dict(dx_out=2e-7, N_out=1024, centre_out=(0.0, 0.0), n_fine_cap=4096,
              window_factor=4.0, ram_budget=float('inf'))
    for pol in policies:
        t0 = time.time()
        try:
            res = CAR.propagate_traced_carrier_chain(
                env, groups, C.LAM, dx_doe, r_in=car, ray_subsample=1,
                n_workers=1, final_distance=trailing, focus_readout=fr,
                final_leg='auto', on_multi_congruence=pol)
        except Exception as exc:                          # noqa: BLE001
            fp = getattr(exc, 'numerics_fingerprint', None) or {}
            m = [g for g in fp.get('guards', [])
                 if g['guard'] == 'on_multi_congruence:measurement']
            print(f"policy {pol!r}: REFUSED in {time.time()-t0:.1f} s: "
                  f"{type(exc).__name__}: {str(exc)[:160]}", flush=True)
            if m:
                print(f"   measured {m[0]['value']}  threshold "
                      f"{m[0]['threshold']}", flush=True)
            continue
        fp = la.numerics_fingerprint(res)
        dis = [c['resolved'].get('stationary_phase_launch_disengaged')
               for c in fp['children']
               if c['entry'].endswith('apply_real_lens_traced')]
        print(f"policy {pol!r}: ran in {time.time()-t0:.0f} s; C6 disengaged "
              f"per element {dis}", flush=True)
        for s in res.stages:
            p = s.get('power')
            if isinstance(p, float):
                print(f"   {s.get('name')}: power {p / P_doe:.6f} of P_doe",
                      flush=True)


if __name__ == '__main__':
    main()
