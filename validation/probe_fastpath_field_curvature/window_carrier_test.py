"""Is the traced element's defocus on the WINDOW (a flat plate) a carrier
mismatch effect?  Design larch, emitter (3,3), order given, group g5, exact
incoming field; carrier sphere R = paraxial (marginal ray), the quadratic
fit of the field's eikonal, and that fit x 0.98 / 1.02; C6 on and off."""
import sys

import numpy as np

import groups_larch_support as GS
from groups_larch_support import R, la, pc, LAM, PERIOD, trace, groups
import groups_larch_traced as G
import lumenairy.elements._lens_traced as LT


def main():
    N, dx = 6144, 2.5e-6
    mx, my = (int(v) for v in (sys.argv[1] if len(sys.argv) > 1 else '0,0').split(','))
    j = 5
    k = 2 * np.pi / LAM
    x = pc.grid(N, dx)
    X, Y = np.meshgrid(x, x)
    xe, ye, Le, Me, w = R.emitter_at_doe(3, 3)
    L = Le + mx * LAM / PERIOD
    M = Me + my * LAM / PERIOD
    E_in, orc, Rfit = GS.exact_input(j, xe, ye, L, M, w, X, Y, N, dx, k)
    cb = trace(pc._bundle(np.array([xe]), np.array([ye]), L, M, LAM), G.to_entrance(j), LAM,
               output_filter='last').image_rays
    h = 1e-5
    mb = trace(pc._bundle(np.array([float(cb.x[0]) * 0 + xe + h]), np.array([ye]), L, M, LAM),
               G.to_entrance(j), LAM, output_filter='last').image_rays
    dxo = float(mb.x[0] - cb.x[0])
    dL = float(mb.L[0] - cb.L[0])
    Rpar = dxo / dL if dL else np.inf          # sphere centre along x: R = dx / dL (>0 diverging)
    print(f"order ({mx},{my}) window: R_fit {Rfit*1e3:+.4f} mm, R_paraxial(chief-neighbour) "
          f"{Rpar*1e3:+.4f} mm", flush=True)
    for lab, Rc in (('paraxial', Rpar), ('fit', Rfit), ('fit x0.98', 0.98 * Rfit), ('fit x1.02', 1.02 * Rfit)):
        car = la.TiltedCarrier(float(Rc), float(cb.L[0]), float(cb.M[0]), float(cb.x[0]), float(cb.y[0]))
        for c6 in (True, False):
            old = LT.REMAP_STATIONARY_PHASE_LAUNCH
            LT.REMAP_STATIONARY_PHASE_LAUNCH = c6
            try:
                E1 = np.asarray(la.apply_real_lens_traced(
                    E_in, prescription=groups[j]['prescription'], wavelength=LAM, dx=dx,
                    ray_subsample=4, carrier=car, remap_interp='field', **G.CHAIN_KW))
            finally:
                LT.REMAP_STATIONARY_PHASE_LAUNCH = old
            md = pc.residual_modes(E1, dx, LAM, orc)
            r0 = md['r0']
            print(f"  carrier {lab:10s} R={Rc*1e3:+.4f} mm C6={'on ' if c6 else 'off'}: defocus "
                  f"{md['defocus']:+.4f} pointing {md['tilt_x']*LAM/r0*1e3:+.4f}/{md['tilt_y']*LAM/r0*1e3:+.4f}"
                  f" mrad coma {md['coma_x']:+.4f}/{md['coma_y']:+.4f} rms_ptf {md['rms_ptf_waves']:.4f}",
                  flush=True)


if __name__ == '__main__':
    main()
