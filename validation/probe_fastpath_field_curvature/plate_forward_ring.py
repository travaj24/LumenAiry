"""Forward-path ring fill on the plate of the two-group f/5 chain, fed the
EXACT gap field (saved by plate_launch_diag.py to <scratch>): ring fill on vs
off (REMAP_FORWARD_RING_FILL), ray_subsample 4 with inverse_map=False and
ray_subsample 1, scored on the complex field and the off-beam ghost against
the exact slab.

usage: python plate_forward_ring.py [rs_list]
"""
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, '.')
import lumenairy as la  # noqa: E402
import lumenairy.elements._lens_traced as LT  # noqa: E402

LAM = 1.31e-6
DXC = 1.442706830990462e-06
CAR = -0.0056530386987987576


def main():
    rs_list = [int(a) for a in (sys.argv[1].split(',') if len(sys.argv) > 1 else ['4', '1'])]
    ri = np.load('<scratch>/plate_ref_in.npy')
    ro = np.load('<scratch>/plate_ref_out.npy')
    plate = la.make_singlet(np.inf, np.inf, 3.2e-3, 'N-BK7', aperture=4e-3)
    n = ri.shape[0]
    x = (np.arange(n) - n // 2) * DXC
    rr = np.hypot(x[None, :], x[:, None])
    I = np.abs(ri) ** 2
    w_in = float(np.sqrt(2 * np.sum(rr ** 2 * I) / np.sum(I)))
    for rs in rs_list:
        for fill in (False, True):
            LT.REMAP_FORWARD_RING_FILL = fill
            d = {}
            t0 = time.time()
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                kw = dict(inverse_map=False) if rs > 1 else {}
                Eo = np.asarray(la.apply_real_lens_traced(
                    ri, prescription=plate, wavelength=LAM, dx=DXC, carrier=CAR,
                    ray_subsample=rs, n_workers=1, amplitude_model='ray_density',
                    preserve_input_phase='remap', fit_radius_beam_factor=2.0,
                    remap_sampling='full', _remap_launch_out=d, **kw))
            c = np.vdot(Eo, ro) / np.vdot(Eo, Eo)
            err = float(np.linalg.norm(c * Eo - ro) / np.linalg.norm(ro))
            pk = np.abs(ro).max()
            off = rr > 1.5 * w_in
            ghost = float(np.max(np.abs(np.abs(c * Eo[off]) - np.abs(ro[off]))) / pk)
            core = rr < w_in
            dphi = np.angle(c * Eo[core] * np.conj(ro[core]))
            wg = np.abs(ro[core]) ** 2
            prms = float(np.sqrt(np.sum(wg * dphi ** 2) / np.sum(wg)))
            print(f"rs{rs} ring fill {'ON ' if fill else 'off'}: field {err:.3e} | max ||E|-|E_ref|| "
                  f"beyond 1.5 w_in {ghost:.2e} of peak | core phase rms {prms:.2e} rad | "
                  f"ring {d.get('forward_ring')} | {time.time()-t0:.0f} s", flush=True)
    LT.REMAP_FORWARD_RING_FILL = True


if __name__ == '__main__':
    main()
