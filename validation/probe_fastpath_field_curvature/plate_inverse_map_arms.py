"""The plate of the two-group f/5 chain (2 mm after an f = 8 mm singlet), fed
the EXACT gap field on the chain's lattice, under the chain's element kwargs
with each Newton/inverse-map arm.  Scored on the complex field against the
exact slab (angular spectrum in glass) on the same lattice.

usage: python plate_inverse_map_arms.py [N_chain]
"""
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, '.')
import lumenairy as la  # noqa: E402
import lumenairy.elements._lens_traced as LT  # noqa: E402

LAM = 1.31e-6
DX_CHAIN = 1.442706830990462e-06
CARRIER = -0.0056530386987987576


def ferr(F, ref):
    c = np.vdot(ref, F) / np.vdot(ref, ref)
    return float(np.linalg.norm(F - c * ref) / np.linalg.norm(F))


def gauss(N, dx, w):
    x = (np.arange(N) - N // 2) * dx
    return (np.exp(-(x[None, :] ** 2 + x[:, None] ** 2) / w ** 2)).astype(complex)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2048
    nb = float(la.get_glass_index('N-BK7', LAM))
    R = 2 * (nb - 1) * 8e-3
    lens = la.make_singlet(R, -R, 2e-3, 'N-BK7', aperture=4e-3)
    plate = la.make_singlet(np.inf, np.inf, 3.2e-3, 'N-BK7', aperture=4e-3)
    Nr, dr = 2048, 4e-3 / 2048
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        El = np.asarray(la.apply_real_lens(gauss(Nr, dr, 0.8e-3), prescription=lens,
                                           wavelength=LAM, dx=dr, surface_model='tangent_facet',
                                           on_screen_obliquity='silent'))
        Eg = np.asarray(la.angular_spectrum_propagate(El, 2e-3, LAM, dr))
        Es = np.asarray(la.angular_spectrum_propagate(Eg, 3.2e-3, LAM / nb, dr))
    ref_in = np.asarray(la.angular_spectrum_propagate_mft(Eg, 0.0, LAM, dr, DX_CHAIN, n,
                                                          bandlimit=False))
    ref_out = np.asarray(la.angular_spectrum_propagate_mft(Es, 0.0, LAM, dr, DX_CHAIN, n,
                                                           bandlimit=False))
    base = dict(prescription=plate, wavelength=LAM, dx=DX_CHAIN, carrier=CARRIER,
                ray_subsample=4, n_workers=1, amplitude_model='ray_density',
                preserve_input_phase='remap', fit_radius_beam_factor=2.0,
                remap_sampling='full')
    arms = [
        ('default (inverse map)', {}, None),
        ('inverse_map=False', dict(inverse_map=False), None),
        ("inverse_map=False, newton_fit='spline'", dict(inverse_map=False, newton_fit='spline'), None),
        ('inverse_map=False, newton_poly_order=10', dict(inverse_map=False, newton_poly_order=10), None),
        ("inverse_map=False, POLY_FIT_RESIDUAL_ACTION='spline'", dict(inverse_map=False), 'spline'),
    ]
    for name, kw, action in arms:
        old = LT.POLY_FIT_RESIDUAL_ACTION
        if action is not None:
            LT.POLY_FIT_RESIDUAL_ACTION = action
        diag = {}
        t0 = time.time()
        try:
            with warnings.catch_warnings(record=True) as wl:
                warnings.simplefilter('always')
                Eo = np.asarray(la.apply_real_lens_traced(ref_in, _remap_launch_out=diag,
                                                          **base, **kw))
        finally:
            LT.POLY_FIT_RESIDUAL_ACTION = old
        pf = diag.get('poly_fit_residual')
        pfs = (f"poly fit: OPL {pf['opl_rms_waves']:.4f} waves rms, pos {pf['pos_rms_px']:.3f} px rms"
               if pf else 'poly fit: not measured')
        nw = sum('polynomial ray-map fit' in str(w.message) for w in wl)
        print(f"{name:55s} field {ferr(Eo, ref_out):.3e}  | {pfs} | guard warnings {nw} "
              f"| {time.time() - t0:.0f} s", flush=True)


if __name__ == '__main__':
    main()
