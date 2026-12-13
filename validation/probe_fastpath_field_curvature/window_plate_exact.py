"""Is a plane-parallel plate a case that needs no ray-map fit at all?  The
design-larch WINDOW (flat N-BK7 plate), order (-2,-4), emitter (3,3), exact
incoming field (as window_fit_test.py): the plate carried by
(a) apply_real_lens (analytic; flat surfaces -> no screen, the in-glass leg
    is an angular-spectrum propagation, i.e. exact for a slab), and
(b) an explicit slab ASM: free space in the glass of the plate thickness,
then scored at the design plane against the exact-eikonal reference.

usage: python window_plate_exact.py [N] [dx_um]
"""
import os
import sys
import time

import numpy as np

import groups_larch_support as GS
from groups_larch_support import R, la, pc, LAM, PERIOD, groups

BASE = r'<repo>\validation\repro_traced_carrier_larch\validation_out'


def main():
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 6144
    dx = float(sys.argv[2]) * 1e-6 if len(sys.argv) > 2 else 2.5e-6
    mx, my = -2, -4
    j = 5
    k = 2 * np.pi / LAM
    x = pc.grid(N, dx)
    X, Y = np.meshgrid(x, x)
    xe, ye, Le, Me, w = R.emitter_at_doe(3, 3)
    L = Le + mx * LAM / PERIOD
    M = Me + my * LAM / PERIOD
    E_in, orc, Rfit = GS.exact_input(j, xe, ye, L, M, w, X, Y, N, dx, k)
    presc = groups[j]['prescription']
    print('window prescription surfaces:',
          [(s.get('radius'), s.get('glass_after')) for s in presc['surfaces']],
          'thicknesses', presc.get('thicknesses'), flush=True)
    ref = np.load(os.path.join(BASE, 'exact_eikonal_ref_debug',
                               'exact_eikonal_ref_d_larch_em33_m-2-4.npz'), allow_pickle=True)
    xl, yl = ref['chief_landing_xy']
    t0 = time.time()
    E1 = np.asarray(la.apply_real_lens(E_in, prescription=presc, wavelength=LAM, dx=dx))
    t_a = time.time() - t0
    glass = presc['surfaces'][0]['glass_after']
    n = la.get_glass_index(glass, LAM)
    t = float(presc['thicknesses'][0])
    t0 = time.time()
    E2 = np.asarray(la.angular_spectrum_propagate(E_in, t, LAM / n, dx))
    t_s = time.time() - t0
    for lab, E, tt in (('apply_real_lens (analytic)', E1, t_a), ('explicit slab ASM', E2, t_s)):
        md = pc.residual_modes(E, dx, LAM, orc)
        Ed = GS.to_design(E, j, dx)
        mt, mr, relf, reli = GS.score(Ed, dx, ref, xl, yl)
        print(f"  {lab:28s} ({tt:.1f} s): exit residual defocus {md['defocus']:+.4f} coma "
              f"{md['coma_x']:+.4f}/{md['coma_y']:+.4f} rms_ptf {md['rms_ptf_waves']:.4f} waves | "
              f"design plane: annulus {mt['ann']:+.1f} dB (ref {mr['ann']:+.1f}), EE3/5/8 "
              f"{mt['ee3']:.4f}/{mt['ee5']:.4f}/{mt['ee8']:.4f} (ref {mr['ee3']:.4f}/{mr['ee5']:.4f}/"
              f"{mr['ee8']:.4f}), relL2 field {relf:.4f} intensity {reli:.4f}", flush=True)


if __name__ == '__main__':
    main()
