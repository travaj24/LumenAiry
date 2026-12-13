"""Where does the polynomial-Newton plate error live?  Same plate / exact gap
field as plate_inverse_map_arms.py; arms vary the fit domain and
ray_subsample.  For each arm: whole-field error, the error energy fraction in
radial annuli (in units of the input 1/e amplitude radius w_in), and the
peak-normalised |E| / phase along the x axis against the exact slab.

usage: python plate_forward_fit_where.py [N_chain]
"""
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, '.')
import lumenairy as la  # noqa: E402

LAM = 1.31e-6
DX_CHAIN = 1.442706830990462e-06
CARRIER = -0.0056530386987987576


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
    x = (np.arange(n) - n // 2) * DX_CHAIN
    rr = np.hypot(x[None, :], x[:, None])
    I_in = np.abs(ref_in) ** 2
    w_in = float(np.sqrt(2 * np.sum(rr ** 2 * I_in) / np.sum(I_in)))
    print(f"input 1/e amplitude radius w_in {w_in*1e3:.3f} mm; grid half-width "
          f"{x[-1]*1e3:.3f} mm", flush=True)
    base = dict(prescription=plate, wavelength=LAM, dx=DX_CHAIN, carrier=CARRIER,
                n_workers=1, amplitude_model='ray_density', preserve_input_phase='remap',
                remap_sampling='full')
    arms = [
        ('rs4 imap off, frb 2.0 (chain leg)', dict(ray_subsample=4, inverse_map=False,
                                                   fit_radius_beam_factor=2.0)),
        ('rs4 imap off, frb None', dict(ray_subsample=4, inverse_map=False)),
        ('rs4 imap off, frb 3.0', dict(ray_subsample=4, inverse_map=False,
                                       fit_radius_beam_factor=3.0)),
        ('rs1, frb 2.0 (production rs)', dict(ray_subsample=1, fit_radius_beam_factor=2.0)),
        ("rs1, frb 2.0, newton_fit spline", dict(ray_subsample=1, fit_radius_beam_factor=2.0,
                                                 newton_fit='spline')),
        ('rs4 imap on, frb 2.0', dict(ray_subsample=4, fit_radius_beam_factor=2.0)),
    ]
    edges = np.array([0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 99]) * w_in
    jc = n // 2
    for name, kw in arms:
        t0 = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            Eo = np.asarray(la.apply_real_lens_traced(ref_in, **base, **kw))
        c = np.vdot(Eo, ref_out) / np.vdot(Eo, Eo)
        D = c * Eo - ref_out
        tot = float(np.sum(np.abs(D) ** 2))
        err = float(np.sqrt(tot / np.sum(np.abs(ref_out) ** 2)))
        ann = [float(np.sum(np.abs(D[(rr >= a) & (rr < b)]) ** 2) / tot)
               for a, b in zip(edges[:-1], edges[1:])]
        A = np.abs(c * Eo[jc]); Ar = np.abs(ref_out[jc]); pk = Ar.max()
        live = Ar > 1e-2 * pk
        dphi = np.angle(c * Eo[jc] * np.conj(ref_out[jc]))
        print(f"{name:36s} field {err:.3e} ({time.time()-t0:.0f} s); error energy by annulus "
              f"(w_in units 0-.5-1-1.5-2-2.5-3-edge): "
              + ' '.join(f"{a:.2f}" for a in ann), flush=True)
        print(f"{'':36s} x-axis profile: max ||E|-|E_ref|| / peak {np.max(np.abs(A-Ar))/pk:.3e}, "
              f"phase rms over |E|>1% peak {np.sqrt(np.mean(dphi[live]**2)):.3e} rad, "
              f"max {np.max(np.abs(dphi[live])):.3e} rad", flush=True)


if __name__ == '__main__':
    main()
