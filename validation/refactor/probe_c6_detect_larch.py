"""Where does detector C see the two corner emitters of design larch, and where
not?  Wraps ``_congruence.spectral_impurity`` and prints every reading the
chain gate and the element's launch check make during one 'warn' run.

    python probe_c6_detect_larch.py <relay grid N>
"""
import os
import runpy
import sys

import numpy as np

import lumenairy.elements._congruence as CG

_orig = CG.spectral_impurity
CALLS = []


def _spy(env, dx, dy=None, wavelength=None, W=None):
    imp, info = _orig(env, dx, dy, wavelength, W)
    E = np.asarray(env)
    I = np.abs(E) ** 2
    from scipy.ndimage import label
    pk = I.max()
    lab, n = label(I > 0.05 * pk)
    fr = sorted((float(I[lab == i].sum() / I.sum()) for i in range(1, n + 1)),
                reverse=True)[:4]
    print(f"[C] shape {E.shape} dx {dx*1e6:.3f} um W={'yes' if W is not None else 'no'}"
          f" impurity {imp:.3f} raw {info.get('impurity_raw', float('nan')):.3f}"
          f" dechirped {info.get('impurity_dechirped', float('nan')):.3f}"
          f" tile {info.get('tile_m', float('nan'))*1e3:.3f} mm D={info.get('decimation')}"
          f" rms {info.get('rms_radius_m', float('nan'))*1e3:.3f} mm"
          f" bright comps(>5%pk) {n} power fr {['%.3f' % f for f in fr]}",
          flush=True)
    return imp, info


CG.spectral_impurity = _spy
sys.argv = [os.path.join(os.path.dirname(__file__), 'probe_c6_refusal_larch.py'),
            sys.argv[1] if len(sys.argv) > 1 else '1024', 'warn']
runpy.run_path(sys.argv[0], run_name='__main__')
