"""Why does C6 hurt the traced element on design larch's g4 corner order (the
method audit's section 6b: profile error 3.9e-2 C6 on vs 8.4e-3 C6 off)?
Hypothesis: the same mechanism as the window flare (report 7.6) -- the C6
launch follows the residual between the beam and its (on-axis-paraxial-radius)
carrier, and the default order-6 polynomial forward fit cannot hold the
resulting ray map; the spline (or acting on the fit-residual guard) can.

Runs the audit's own harness (validation/method_matrix/mm_d_larch.py on the audit
branch) with extra methods registered:
  tr_remapF_own            chain settings, own carrier, C6 on (audit row)
  tr_remapF_own_noC6       the same, C6 off (audit row)
  tr_remapF_own_spline     C6 on, newton_fit='spline'
  tr_remapF_own_guard      C6 on, POLY_FIT_RESIDUAL_ACTION='spline'
and prints the polynomial fit residual each call measured.

usage: MM_TREE=<this tree> python c6_g4_corner_fit.py "mx,my;..." N dx_um W_DOE_mm [out.jsonl]
"""
import os
import sys

MM = r'<repo>\validation\method_matrix'
sys.path.insert(0, MM)
os.chdir(MM)
import mm_methods as MMM  # noqa: E402
from mm_methods import M, reg  # noqa: E402

_base = M['tr_remapF_own']['fn']
_rec = []


def _with(name, value, fn, newton_fit=None):
    def run(E, c):
        from lumenairy.elements import _lens_traced as T
        old = getattr(T, name) if name else None
        if name:
            setattr(T, name, value)
        orig = T.apply_real_lens_traced
        diag = {}

        def wrapped(*a, **k):
            k.setdefault('_remap_launch_out', diag)
            if newton_fit:
                k['newton_fit'] = newton_fit
            return orig(*a, **k)
        MMM.la.apply_real_lens_traced = wrapped
        try:
            return fn(E, c)
        finally:
            MMM.la.apply_real_lens_traced = orig
            if name:
                setattr(T, name, old)
            pf = diag.get('poly_fit_residual')
            print(f"    [{name}={value} newton_fit={newton_fit}] poly fit residual: {pf}", flush=True)
    return run


reg('tr_remapF_own_spline', _with(None, None, _base, newton_fit='spline'), own=True)
reg('tr_remapF_own_guard', _with('POLY_FIT_RESIDUAL_ACTION', 'spline', _base), own=True)
reg('tr_remapF_own_probe', _with('POLY_FIT_RESIDUAL_ACTION', 'off', _base), own=True)
reg('tr_remapF_own_noC6_probe', _with('REMAP_STATIONARY_PHASE_LAUNCH', False, _base), own=True)

sys.argv = ['mm_d_larch.py', 'run', 'g4', sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4],
            'tr_remapF_own_probe,tr_remapF_own_noC6_probe,tr_remapF_own_spline,tr_remapF_own_guard'] \
    + sys.argv[5:]
import runpy  # noqa: E402
runpy.run_path(os.path.join(MM, 'mm_d_larch.py'), run_name='__main__')
