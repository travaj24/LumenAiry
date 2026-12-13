"""Peak working set of the design-battery doublet chain (test_audit2609_a25's
_through_focus) on the paraxial route vs the exact route (the support-phase
switch on).  usage: python route_memory.py <paraxial|exact>"""
import os
import sys
import time
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, TREE)
sys.path.insert(0, os.path.join(TREE, 'tests', 'unit'))
import psutil  # noqa: E402, I001
import lumenairy.propagators.carrier as C  # noqa: E402
import test_audit2609_a25_carrier_focus_readout as T  # noqa: E402

C.FINAL_LEG_PARAXIAL_PHASE_ROUTE = (sys.argv[1] == 'exact')
B = T._battery()
t0 = time.time()
with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    out = B._through_focus(B._d_doublet, 2.0e-3, 2.5)
p = psutil.Process().memory_info()
print(f"{sys.argv[1]}: peak working set {getattr(p, 'peak_wset', p.rss)/1e9:.2f} GB, "
      f"wall {time.time()-t0:.0f} s, result fwhm {out[0]*1e6:.3f} um ee {out[2]}")
