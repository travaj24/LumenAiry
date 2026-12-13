"""Profile the forward ring fill at ray_subsample 1 on the unit-test fixture
(f = 8 mm singlet, 2 mm gap, 3.2 mm plate; N given).  Prints wall time with
the ring on and off and the top cumulative entries of the ring-on call.

usage: python plate_ring_profile.py [N]
"""
import cProfile
import io
import pstats
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, '.')
import lumenairy as la  # noqa: E402
import lumenairy.elements._lens_traced as LT  # noqa: E402

LAM = 1.31e-6


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1536
    nb = float(la.get_glass_index('N-BK7', LAM))
    R = 2 * (nb - 1) * 8e-3
    lens = la.make_singlet(R, -R, 2e-3, 'N-BK7', aperture=4e-3)
    plate = la.make_singlet(np.inf, np.inf, 3.2e-3, 'N-BK7', aperture=4e-3)
    dx = 4e-3 / n
    x = (np.arange(n) - n // 2) * dx
    r2 = x[None, :] ** 2 + x[:, None] ** 2
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        El = np.asarray(la.apply_real_lens(np.exp(-r2 / 0.8e-3 ** 2).astype(complex),
                                           prescription=lens, wavelength=LAM, dx=dx,
                                           surface_model='tangent_facet',
                                           on_screen_obliquity='silent'))
        Eg = np.asarray(la.angular_spectrum_propagate(El, 2e-3, LAM, dx))

    def call():
        d = {}
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            la.apply_real_lens_traced(
                Eg, prescription=plate, wavelength=LAM, dx=dx, carrier=-5.653e-3,
                ray_subsample=1, n_workers=1, amplitude_model='ray_density',
                preserve_input_phase='remap', fit_radius_beam_factor=2.0,
                remap_sampling='full', _remap_launch_out=d)
        return d
    LT.REMAP_FORWARD_RING_FILL = False
    t0 = time.time()
    call()
    print(f"ring off: {time.time()-t0:.1f} s", flush=True)
    LT.REMAP_FORWARD_RING_FILL = True
    pr = cProfile.Profile()
    t0 = time.time()
    pr.enable()
    d = call()
    pr.disable()
    print(f"ring on: {time.time()-t0:.1f} s; {d.get('forward_ring')}", flush=True)
    s = io.StringIO()
    pstats.Stats(pr, stream=s).sort_stats('cumulative').print_stats(25)
    print(s.getvalue()[:6000])


if __name__ == '__main__':
    main()
