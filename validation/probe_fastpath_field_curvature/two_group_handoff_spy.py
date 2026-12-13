"""Two-group f/5 chain: capture what the chain hands the PLATE element (the
full field after the gap leg) and what the plate element returns, and score
each against the exact composition on the same lattice.

usage: python two_group_handoff_spy.py [N]
"""
import sys
import warnings

import numpy as np

sys.path.insert(0, '.')
import lumenairy as la  # noqa: E402
import lumenairy.elements as C  # noqa: E402  (the chain imports the element from here at call time)

LAM = 1.31e-6


def ferr(F, ref):
    c = np.vdot(ref, F) / np.vdot(ref, ref)
    return float(np.linalg.norm(F - c * ref) / np.linalg.norm(F))


def gauss(N, dx, w):
    x = (np.arange(N) - N // 2) * dx
    return (np.exp(-(x[None, :] ** 2 + x[:, None] ** 2) / w ** 2)).astype(complex)


def main():
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 2048
    dx = 4e-3 / N
    nb = float(la.get_glass_index('N-BK7', LAM))
    R = 2 * (nb - 1) * 8e-3
    lens = la.make_singlet(R, -R, 2e-3, 'N-BK7', aperture=4e-3)
    plate = la.make_singlet(np.inf, np.inf, 3.2e-3, 'N-BK7', aperture=4e-3)
    rec = []
    orig = C.apply_real_lens_traced

    def spy(E, **kw):
        out = orig(E, **kw)
        rec.append((np.array(E), np.array(out), kw.get('dx'), kw.get('carrier'), dict(kw)))
        return out
    C.apply_real_lens_traced = spy
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            la.propagate_traced_carrier_chain(
                gauss(N, dx, 0.8e-3), [{'prescription': lens, 'gap_before': 0.0},
                                       {'prescription': plate, 'gap_before': 2e-3}],
                LAM, dx, final_distance=0.0, n_workers=1)
    finally:
        C.apply_real_lens_traced = orig
    Nr, dr = 2048, 4e-3 / 2048
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        El = np.asarray(la.apply_real_lens(gauss(Nr, dr, 0.8e-3), prescription=lens,
                                           wavelength=LAM, dx=dr, surface_model='tangent_facet',
                                           on_screen_obliquity='silent'))
        Eg = np.asarray(la.angular_spectrum_propagate(El, 2e-3, LAM, dr))
        Es = np.asarray(la.angular_spectrum_propagate(Eg, 3.2e-3, LAM / nb, dr))
    for i, (Ei, Eo, dxi, car, kwi) in enumerate(rec):
        n = Ei.shape[0]
        ref_in = (np.asarray(la.angular_spectrum_propagate_mft(El if i == 0 else Eg, 0.0, LAM, dr,
                                                               dxi, n, bandlimit=False))
                  if i == 1 else None)
        ref_out = np.asarray(la.angular_spectrum_propagate_mft(El if i == 0 else Es, 0.0, LAM, dr,
                                                               dxi, n, bandlimit=False))
        print(f"element call {i}: dx {dxi*1e6:.3f} um, carrier {car}: "
              + (f"INPUT vs exact gap field {ferr(Ei, ref_in):.3e}; " if ref_in is not None else '')
              + f"OUTPUT vs exact {'lens' if i == 0 else 'slab'} {ferr(Eo, ref_out):.3e}", flush=True)
        if i == 1:
            np.save('<scratch>/chain_plate_in.npy', Ei)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                Eo2 = np.asarray(la.apply_real_lens_traced(
                    ref_in, prescription=plate, wavelength=LAM, dx=dxi, carrier=car,
                    amplitude_model='ray_density', preserve_input_phase='remap',
                    remap_sampling='full', fit_radius_beam_factor=2.0, ray_subsample=4,
                    n_workers=1, on_undersample='silent', on_noncollimated='silent',
                    on_aperture_beam='silent'))
            print(f"   plate fed the EXACT gap field on the chain lattice: vs exact slab "
                  f"{ferr(Eo2, ref_out):.3e}", flush=True)
            kk = {k: v for k, v in kwi.items() if k != 'prescription'}
            print('   chain kwargs:', {k: v for k, v in kk.items() if k not in ('wavelength',)}, flush=True)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                Eo3 = np.asarray(orig(ref_in, prescription=plate, **kk))
                Eo4 = np.asarray(orig(Ei, prescription=plate, **kk))
            print(f"   plate with the CHAIN's kwargs on the exact gap field: {ferr(Eo3, ref_out):.3e}; "
                  f"on the chain's input: {ferr(Eo4, ref_out):.3e}", flush=True)


if __name__ == '__main__':
    main()
