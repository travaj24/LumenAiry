"""Run the coordinator's read-only probe_stage_power.py (main tree,
validation/repro_traced_carrier_larch) against THIS worktree's library.

usage: python run_probe_stage_power_wt.py <probe args...>
env: D_LARCH_PROBE_EMITTERS, D_LARCH_PROBE_N as for the probe; TRACED_KW='k=v,...'
     adds traced_kwargs-style overrides by monkeypatching the chain default.
"""
import os
import runpy
import sys

import _probe_common  # noqa: F401  (puts the worktree lumenairy in sys.modules)
import lumenairy as la

PROBE = os.path.join(r'<workspace>',
                     'Lumenairy', 'validation', 'repro_traced_carrier_larch',
                     'probe_stage_power.py')
print(f"[wt] lumenairy from {la.__file__}", flush=True)
kw = os.environ.get('TRACED_KW', '').strip()
if kw:
    import lumenairy.propagators.carrier as CAR
    extra = dict(p.split('=') for p in kw.split(','))
    _orig = CAR.propagate_traced_carrier_chain

    def _patched(*a, **k):
        tk = dict(k.get('traced_kwargs') or {})
        tk.update(extra)
        k['traced_kwargs'] = tk
        return _orig(*a, **k)
    CAR.propagate_traced_carrier_chain = _patched
    la.propagate_traced_carrier_chain = _patched
    print(f"[wt] traced_kwargs override {extra}", flush=True)
flags = os.environ.get('LT_FLAGS', '').strip()
if flags:
    from lumenairy.elements import _lens_traced as LT
    for p in flags.split(','):
        k, v = p.split('=')
        old = getattr(LT, k)
        setattr(LT, k, type(old)(int(v)) if isinstance(old, (bool, int)) else type(old)(v))
        print(f"[wt] _lens_traced.{k}: {old!r} -> {getattr(LT, k)!r}", flush=True)
sys.argv = [PROBE] + sys.argv[1:]
runpy.run_path(PROBE, run_name='__main__')
