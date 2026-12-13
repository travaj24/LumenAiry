"""Where does remap_interp='field' put light on the C8 GHOST fixture that the
legacy 'phasor' arithmetic does not?"""
import importlib.util
import sys

import numpy as np

import _probe_common  # noqa: F401
spec = importlib.util.spec_from_file_location(
    'c8', r'<workspace>\Lumenairy_wt'
          r'\dbg_fastpath\tests\unit\test_niche_c8_inverse_support_bound.py')
c8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c8)
G = c8._GHOST
R = c8._radii(G)
r3w = 3 * G['w']
for interp in ('phasor', 'field'):
    for bound in (False, True):
        F, wl = c8._call(G, bound=bound, guard=True, remap_interp=interp)
        a = np.abs(F)
        pk = a.max()
        m = R > r3w
        j = np.unravel_index(np.argmax(np.where(m, a, 0)), a.shape)
        print(f"{interp:6s} bound={bound}: halo {a[m].max()/pk:.3e} at r={R[j]*1e3:.3f} mm "
              f"(pixel {j}); P_out beyond 3w / P_out {np.sum(a[m]**2)/np.sum(a**2):.3e}; "
              f"total P {np.sum(a**2):.6e}", flush=True)
        np.save(f'c8dbg_{interp}_{int(bound)}.npy', F)
