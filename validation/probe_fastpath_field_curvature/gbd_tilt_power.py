"""GBD energy vs input tilt: a collimated tilted Gaussian through a weak
singlet (and a flat plate).  apply_real_lens_gbd should conserve power for a
clean single tilted congruence at any modest tilt."""
import sys
import warnings

import numpy as np

from _probe_common import la, gauss_beam

warnings.filterwarnings('ignore')
LAM = 1.31e-6
N = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
dx = float(sys.argv[2]) * 1e-6 if len(sys.argv) > 2 else 8e-6
W = 1.5e-3
n = la.get_glass_index('N-BK7', LAM)
R = 2 * (n - 1) * 0.1
lens = la.make_singlet(R, -R, 5e-3, 'N-BK7', aperture=25.4e-3)
plate = la.make_singlet(np.inf, np.inf, 5e-3, 'N-BK7', aperture=25.4e-3)
for name, presc in (('plate', plate), ('singlet f100', lens)):
    for th_mrad in (0, 5, 11.5, 23, 34.5, 46):
        L = th_mrad * 1e-3
        E0 = gauss_beam(N, dx, W, L, 0.0, LAM)
        P0 = np.sum(np.abs(E0) ** 2)
        for ds in ('auto', True, False):
            diag = {}
            try:
                E1 = la.apply_real_lens_gbd(E0, prescription=presc,
                                            wavelength=LAM, dx=dx,
                                            direction_sampling=ds,
                                            diagnostics=diag)
            except Exception as e:  # noqa: BLE001
                print(name, th_mrad, ds, 'FAILED', e)
                continue
            P1 = np.sum(np.abs(E1) ** 2)
            print(f"{name:13s} tilt {th_mrad:5.1f} mrad dirsamp={str(ds):5s} "
                  f"P/P0={P1/P0:.4f} completeness={diag.get('frame_completeness', float('nan')):.4f} "
                  f"n_beamlets={diag.get('n_beamlets')}", flush=True)
