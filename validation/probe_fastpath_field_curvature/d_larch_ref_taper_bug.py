"""Reproducer of the v1 reference bug (D references, 2026-12-06): the exit-field
taper of make_exact_ref_d_larch.py (D_LARCH_REF_STOP_PLANE=pupil) was placed below the
first loss in the optics read as q = r_DOE / R_stop of the DEAD rays -- but a
ray stopped by a rim keeps the coordinates where it was stopped: rays stopped by
the collimator's first surface (semi-diameter 10.25 mm, from launch tan 0.218)
read as q = 10.25 / 9.722 = 1.055 and the taper went to q 1.025-1.050, just outside the stop, on the
window-exit plane (a near-edge, wrong-plane edge).  v2 maps each dead ray's
LAUNCH tan-radius to q through the live rays: the first loss is at q = 1.155
(launch tan 0.188, the DOE substrate's entrance face, semi-diameter 11.228 mm).

Prints, for the on-axis emitter, the first lost ray's q both ways, and the taper
each gives.  usage: python d_larch_ref_taper_bug.py
"""
import numpy as np

import rung_d_larch as R
from rung_d_larch import trace, LAM
from lumenairy.raytrace.surface import RayBundle

STOP = 9.722e-3
t = np.linspace(0.0, 0.23, 2001)
Ls = t / np.sqrt(1 + t * t)
n = Ls.size
b0 = RayBundle(x=np.zeros(n), y=np.zeros(n), z=np.zeros(n), L=Ls, M=np.zeros(n), N=np.sqrt(1 - Ls ** 2),
               wavelength=LAM, alive=np.ones(n, bool), opd=np.zeros(n))
b1 = trace(b0, R.pre_surfaces(), LAM, output_filter='last').image_rays
alive = np.asarray(b1.alive, bool)
q = np.abs(np.asarray(b1.x)) / STOP
q_frozen = float(q[~alive].min())
q_launch = float(np.interp(t[~alive].min(), t[alive], q[alive]))
print(f'first ray lost at launch tan {t[~alive].min():.5f} (the DOE substrate entrance, semi-diameter 11.228 mm; '
      f'the collimator first surface, 10.25 mm, stops from tan 0.218)')
print(f'v1: q of the dead rays from their FROZEN DOE coordinates: {q_frozen:.4f} -> taper '
      f'{0.5 * (1 + min(q_frozen, 1.25) - 0.005):.4f} - {min(q_frozen, 1.25) - 0.005:.4f}')
print(f'v2: q from the launch direction via the live rays:        {q_launch:.4f} -> taper '
      f'{0.5 * (1 + min(q_launch, 1.25) - 0.005):.4f} - {min(q_launch, 1.25) - 0.005:.4f}')
