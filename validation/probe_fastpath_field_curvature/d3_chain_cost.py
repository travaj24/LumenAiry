"""Cost of the one-congruence check inside one production design-larch chain
(study83d environment, as accept_larch_run.py): every check call timed (grid,
padding, bins per theta_d, seconds) and every traced element call timed, then
the totals and the share of the chain.

usage: python d3_chain_cost.py <out_root> ix iy mx my
"""
import atexit
import json
import os
import runpy
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import accept_larch_run as A  # noqa: E402

root = os.path.abspath(sys.argv[1])
ix, iy, mx, my = sys.argv[2:6]
os.environ.update(A.env_for('on', root))
sys.path.insert(0, A.TREE)
import lumenairy  # noqa: E402,F401
import lumenairy.elements._lens_traced as LT  # noqa: E402
assert os.path.dirname(lumenairy.__file__).startswith(A.TREE), lumenairy.__file__

REC = {'check': [], 'element': [], 't0': time.perf_counter()}
_chk = LT._congruence_spectrum_check
_el = LT.apply_real_lens_traced


def chk(E, *a, **k):
    t = time.perf_counter()
    c = _chk(E, *a, **k)
    REC['check'].append(dict(shape=list(E.shape[-2:]), s=time.perf_counter() - t,
                             pad=(c or {}).get('pad'), bins=(c or {}).get('bins_per_theta_d')))
    return c


def el(E, *a, **k):
    t = time.perf_counter()
    try:
        return _el(E, *a, **k)
    finally:
        REC['element'].append(dict(shape=list(getattr(E, 'shape', (0, 0))[-2:]), s=time.perf_counter() - t))


LT._congruence_spectrum_check = chk
LT.apply_real_lens_traced = el
import lumenairy.elements as ELM  # noqa: E402
ELM.apply_real_lens_traced = el
import lumenairy as LA  # noqa: E402
LA.apply_real_lens_traced = el


@atexit.register
def report():
    tot = time.perf_counter() - REC['t0']
    tc = sum(r['s'] for r in REC['check'])
    te = sum(r['s'] for r in REC['element'])
    for r in REC['check']:
        print(f"[cost] check N {r['shape']} pad {r['pad']} bins/thd {r['bins'] if r['bins'] is None else round(r['bins'], 2)} "
              f"{r['s']:.2f} s", flush=True)
    print(f"[cost] {len(REC['check'])} checks {tc:.1f} s; {len(REC['element'])} traced element calls {te:.1f} s; "
          f"process wall {tot:.1f} s; check share of element calls {100*tc/max(te,1e-9):.2f} %, of wall "
          f"{100*tc/max(tot,1e-9):.2f} %", flush=True)
    json.dump(dict(REC, total=tot), open(os.path.join(root, f'cost_e{ix}{iy}_{mx}_{my}.json'), 'w'), indent=1)


os.chdir(A.MAIN)
sys.path.insert(1, A.MAIN)
sys.argv = ['superpose_larch.py', 'one', ix, iy, mx, my, 'accept']
runpy.run_path(os.path.join(A.MAIN, 'superpose_larch.py'), run_name='__main__')
