"""Self-consistency of the exact-eikonal reference phase S = OPL + L x_in + M y_in.

For each emitter / order: trace a small ray grid, fit S(x_out, y_out) at the
exit plane, and compare grad S at the chief ray's exit point with the chief
ray's own exit direction cosines times the exit index (they must be equal
if the eikonal is right).  Also prints the launch medium and the emitter's
(L, M).

usage: python ref_eikonal_tilt_check.py
"""
import os

os.environ.setdefault('D_LARCH_REF_NRAY', '121')
import numpy as np  # noqa: E402

import make_exact_ref_d_larch as MR  # noqa: E402
import rung_d_larch as R  # noqa: E402
from rung_d_larch import la, pc, LAM, PERIOD, trace  # noqa: E402


def main():
    sf = R.exit_surfaces()
    print('launch medium (glass_before of first surface):', sf[0].glass_before,
          ' exit medium:', sf[-1].glass_after, flush=True)
    for (ix, iy) in ((-1, -1), (3, 3), (0, 0), (7, 7)):
        xe, ye, Le, Me, w = R.emitter_at_doe(ix, iy)
        for (mx, my) in ((0, 0), (-2, -4)):
            L = Le + mx * LAM / PERIOD
            M = Me + my * LAM / PERIOD
            xo, yo, S, Iout, nd = MR.ray_grid_exit(xe, ye, L, M, w, n=121)
            ch = trace(pc._bundle(np.array([xe]), np.array([ye]), L, M, LAM), sf, LAM,
                       output_filter='last').image_rays
            xc, yc = float(ch.x[0]), float(ch.y[0])
            # local quadratic fit of S about the chief exit point
            r2 = (xo - xc) ** 2 + (yo - yc) ** 2
            m = r2 < np.percentile(r2, 20)
            dxo, dyo = xo[m] - xc, yo[m] - yc
            B = np.column_stack([np.ones_like(dxo), dxo, dyo, dxo * dxo, dxo * dyo, dyo * dyo])
            cf, *_ = np.linalg.lstsq(B, S[m], rcond=None)
            print(f"em({ix:+d},{iy:+d}) order ({mx:+d},{my:+d}): emitter L,M = {Le:+.6f},{Me:+.6f}; "
                  f"chief exit ({xc*1e3:+.4f},{yc*1e3:+.4f}) mm, chief exit L,M = {float(ch.L[0]):+.6f},"
                  f"{float(ch.M[0]):+.6f}; grad S at chief = {cf[1]:+.6f},{cf[2]:+.6f}; "
                  f"mismatch {cf[1]-float(ch.L[0]):+.2e},{cf[2]-float(ch.M[0]):+.2e}", flush=True)


if __name__ == '__main__':
    main()
