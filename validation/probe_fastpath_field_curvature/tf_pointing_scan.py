"""tangent_facet pointing on design-larch's last group (g4): model limit or bug?

Scan of the beam size at the DOE (sets the exit NA) and the order (sets the
field angle), each case fed the EXACT incoming field and scored against the
exact exit oracle (method-audit harness, MM_TREE = this tree).  Methods:
  tf_own   apply_real_lens(surface_model='tangent_facet', carrier = the
           order's own TiltedCarrier) -- the audit's best fast model
  tr_spl   apply_real_lens_traced, chain settings, C6 on, inversion on the
           spline of the full traced map (control; lands on the oracle)
Per case: exit NA (rms ray-direction spread of the oracle exit rays), chief
angle, the focal LANDING error (intensity centroid of the method's focal
profile minus the oracle's, um) and the pointing error = landing / focal
distance (mrad), focal intensity rel L2, EE1 vs the oracle.

usage: python tf_pointing_scan.py [N] [dx_um] [orders e.g. -2,-4;-1,-2] [w list mm]
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.abspath(os.path.join(HERE, '..', '..'))
os.environ.setdefault('MM_TREE', TREE)
sys.path.insert(0, os.path.abspath(os.path.join(TREE, '..', 'audit_methods', 'validation',
                                                'method_matrix')))
import numpy as np  # noqa: E402

import mm_common as C  # noqa: E402
import mm_d_larch as D  # noqa: E402
from mm_common import la  # noqa: E402

C.quiet()
PI = C.PI


def case(N, dx, mx, my, w):
    gj = 4
    presc = D.groups[gj]['prescription']
    ent = D.entrance_rays(gj, mx, my, w)
    E, _ = D.exact_field(ent, N, dx)
    latx = D.oracle_exit_lattice(ent, gj)
    O = C.oracle_field(latx, N, dx)
    orc = C.oracle_rays_from_lattice(latx)
    x0, y0, Lc, Mc = D.chief(gj, mx, my)
    car = la.TiltedCarrier(D.paraxial_R(gj), Lc, Mc, x0, y0)
    return presc, E, O, orc, car


def na_exit(orc):
    wt = orc['wt'] / orc['wt'].sum()
    Nz = np.sqrt(np.maximum(1 - orc['L'] ** 2 - orc['M'] ** 2, 1e-12))
    u, v = orc['L'] / Nz, orc['M'] / Nz
    su = np.sum(wt * (u - np.sum(wt * u)) ** 2) + np.sum(wt * (v - np.sum(wt * v)) ** 2)
    return float(np.sqrt(su)), float(np.hypot(np.sum(wt * u), np.sum(wt * v)))


def centroid(F, dxf):
    I = np.abs(F) ** 2
    g = (np.arange(F.shape[0]) - F.shape[0] // 2) * dxf
    return float((I * g[None, :]).sum() / I.sum()), float((I * g[:, None]).sum() / I.sum())


def main():
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 3072
    dx = float(sys.argv[2]) * 1e-6 if len(sys.argv) > 2 else 2.67e-6
    orders = [tuple(int(v) for v in o.split(',')) for o in
              (sys.argv[3].split(';') if len(sys.argv) > 3 else ['-2,-4', '-1,-2'])]
    ws = [float(v) * 1e-3 for v in (sys.argv[4].split(',') if len(sys.argv) > 4
                                    else ['0.25', '0.5', '0.75', '1.0'])]
    print(f"[{C.TREE}] N {N} dx {dx*1e6} um", flush=True)
    for (mx, my) in orders:
        for w in ws:
            presc, E, O, orc, car = case(N, dx, mx, my, w)
            na, ang = na_exit(orc)
            Pin = PI.power(E, dx)
            for lab in ('tf_own', 'tr_spl'):
                t0 = time.time()
                if lab == 'tf_own':
                    o = la.apply_real_lens(E.copy(), prescription=presc, wavelength=C.LAM, dx=dx,
                                           surface_model='tangent_facet', carrier=car,
                                           on_screen_obliquity='silent')
                else:
                    o = la.apply_real_lens_traced(
                        E.copy(), prescription=presc, wavelength=C.LAM, dx=dx, carrier=car,
                        preserve_input_phase='remap', amplitude_model='ray_density',
                        remap_sampling='full', ray_subsample=4, newton_fit='spline',
                        inverse_map=False)
                o = np.asarray(o)
                Ef, Of, dxf, rs, zf = PI.focal_profiles(o, O, dx, orc, w)
                pm = PI.profile_metrics(Ef, Of, dxf, rs, Pin)
                ce, co = centroid(Ef, dxf), centroid(Of, dxf)
                land = (ce[0] - co[0], ce[1] - co[1])
                lmag = float(np.hypot(*land))
                print(f"order ({mx:+d},{my:+d}) w_DOE {w*1e3:.2f} mm | exit NA(rms) {na:.4f} "
                      f"chief {ang*1e3:.1f} mrad z_f {zf*1e3:.2f} mm r_spot {rs*1e6:.2f} um | "
                      f"{lab:6s} landing ({land[0]*1e6:+.2f}, {land[1]*1e6:+.2f}) um = "
                      f"{lmag/rs:.2f} spot radii, pointing {lmag/abs(zf)*1e3:.3f} mrad | focal I "
                      f"{pm['I_err']:.2e} EE1 {pm['EE1']:.3f}/{pm['EE1_ref']:.3f} | "
                      f"{time.time()-t0:.0f} s", flush=True)


if __name__ == '__main__':
    main()
