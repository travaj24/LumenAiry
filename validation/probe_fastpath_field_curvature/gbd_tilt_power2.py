"""GBD tilt-energy loss, isolating variables: plate thickness, grid pitch,
window, and the per_surface path.  Flat N-BK7 plate, collimated Gaussian."""
import sys
import warnings

import numpy as np

from _probe_common import la, gauss_beam

warnings.filterwarnings('ignore')
LAM = 1.31e-6
W = 1.5e-3


def run(N, dx, t, th, **kw):
    plate = la.make_singlet(np.inf, np.inf, t, 'N-BK7', aperture=25.4e-3)
    E0 = gauss_beam(N, dx, W, th, 0.0, LAM)
    P0 = np.sum(np.abs(E0) ** 2)
    E1 = la.apply_real_lens_gbd(E0, prescription=plate, wavelength=LAM, dx=dx,
                                **kw)
    return float(np.sum(np.abs(E1) ** 2) / P0)


th = 34.5e-3
print('thickness scan (N=1024 dx=8um, 34.5 mrad):')
for t in (0.1e-3, 1e-3, 5e-3, 20e-3):
    print(f'  t={t*1e3:5.1f} mm  P/P0={run(1024, 8e-6, t, th):.4f}', flush=True)
print('pitch scan (t=5 mm, 34.5 mrad, same 8.2 mm span):')
for N, dx in ((512, 16e-6), (1024, 8e-6), (2048, 4e-6)):
    print(f'  N={N} dx={dx*1e6:.0f}um  P/P0={run(N, dx, 5e-3, th):.4f}', flush=True)
print('window scan (N=1024 dx=8um t=5mm 34.5 mrad):')
for win in (5.0, 10.0, None):
    print(f'  window={win}  P/P0={run(1024, 8e-6, 5e-3, th, window=win):.4f}', flush=True)
print('per_surface=False:')
print(f'  P/P0={run(1024, 8e-6, 5e-3, th, per_surface=False):.4f}', flush=True)
print('sample_step scan:')
for ss in (2, 4, 8, 16):
    print(f'  sample_step={ss} P/P0={run(1024, 8e-6, 5e-3, th, sample_step=ss):.4f}', flush=True)
