"""Attribution of the two-group f/5 chain's exit error (audit (a): 0.27 against
the exact composition): the TRACED plate element on a strongly converging
beam vs the exact slab, both fed the same exact incoming field.

f = 8 mm singlet (tangent_facet, fine grid) -> exact ASM 2 mm -> 3.2 mm N-BK7
plate: traced element (chain settings, carrier = the beam's sphere R) vs the
exact slab (angular spectrum in the glass).

usage: python plate_near_focus.py [N]
"""
import sys
import warnings

import numpy as np

sys.path.insert(0, '.')
import lumenairy as la  # noqa: E402

LAM = 1.31e-6


def ferr(F, ref):
    c = np.vdot(ref, F) / np.vdot(ref, ref)
    return float(np.linalg.norm(F - c * ref) / np.linalg.norm(F))


def main():
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 2048
    dx = 4e-3 / N
    nb = float(la.get_glass_index('N-BK7', LAM))
    R = 2 * (nb - 1) * 8e-3
    lens = la.make_singlet(R, -R, 2e-3, 'N-BK7', aperture=4e-3)
    plate = la.make_singlet(np.inf, np.inf, 3.2e-3, 'N-BK7', aperture=4e-3)
    x = (np.arange(N) - N // 2) * dx
    X, Y = np.meshgrid(x, x)
    E = np.exp(-(X ** 2 + Y ** 2) / (0.8e-3) ** 2).astype(complex)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        El = np.asarray(la.apply_real_lens(E, prescription=lens, wavelength=LAM, dx=dx,
                                           surface_model='tangent_facet',
                                           on_screen_obliquity='silent'))
        Ein = np.asarray(la.angular_spectrum_propagate(El, 2e-3, LAM, dx))
        slab = np.asarray(la.angular_spectrum_propagate(Ein, 3.2e-3, LAM / nb, dx))
        for lab, kw in (('traced, chain settings, carrier R -5.653 mm',
                         dict(amplitude_model='ray_density', preserve_input_phase='remap',
                              remap_sampling='full', fit_radius_beam_factor=2.0,
                              ray_subsample=4, carrier=la.TiltedCarrier(-5.653e-3, 0.0, 0.0))),
                        ('analytic apply_real_lens (thin screen + ASM in glass)', None)):
            if kw is None:
                out = np.asarray(la.apply_real_lens(Ein, prescription=plate, wavelength=LAM,
                                                    dx=dx, on_screen_obliquity='silent'))
            else:
                out = np.asarray(la.apply_real_lens_traced(
                    Ein, prescription=plate, wavelength=LAM, dx=dx, n_workers=1,
                    on_undersample='silent', on_noncollimated='silent',
                    on_aperture_beam='silent', **kw))
            print(f"N={N} {lab:52s}: vs exact slab {ferr(out, slab):.3e}", flush=True)


if __name__ == '__main__':
    main()
