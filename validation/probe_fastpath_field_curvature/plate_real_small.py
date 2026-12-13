"""Unit-test-sized fixture for the forward-ring defect, built from the real
two-group geometry: an f = 8 mm N-BK7 singlet (exact apply_real_lens), a 2 mm
angular-spectrum gap, then the 3.2 mm N-BK7 plate through the traced element
with the chain's leg kwargs.  The plate's exact reference is the angular
spectrum in glass of the same gap field.  Ring fill off vs on.

usage: python plate_real_small.py [N] [rs_list]
"""
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, '.')
import lumenairy as la  # noqa: E402
import lumenairy.elements._lens_traced as LT  # noqa: E402

LAM = 1.31e-6


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
    rs_list = [int(a) for a in (sys.argv[2].split(',') if len(sys.argv) > 2 else ['4', '1'])]
    nb = float(la.get_glass_index('N-BK7', LAM))
    R = 2 * (nb - 1) * 8e-3
    lens = la.make_singlet(R, -R, 2e-3, 'N-BK7', aperture=4e-3)
    plate = la.make_singlet(np.inf, np.inf, 3.2e-3, 'N-BK7', aperture=4e-3)
    dx = 4e-3 / n
    x = (np.arange(n) - n // 2) * dx
    r2 = x[None, :] ** 2 + x[:, None] ** 2
    rr = np.sqrt(r2)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        El = np.asarray(la.apply_real_lens(np.exp(-r2 / 0.8e-3 ** 2).astype(complex),
                                           prescription=lens, wavelength=LAM, dx=dx,
                                           surface_model='tangent_facet',
                                           on_screen_obliquity='silent'))
        Eg = np.asarray(la.angular_spectrum_propagate(El, 2e-3, LAM, dx))
        Es = np.asarray(la.angular_spectrum_propagate(Eg, 3.2e-3, LAM / nb, dx))
    # carrier of the gap field: the lens's paraxial focus seen from the plate
    I = np.abs(Eg) ** 2
    w_in = float(np.sqrt(2 * np.sum(r2 * I) / np.sum(I)))
    pk = np.abs(Es).max()
    for car in (-5.653e-3,):
        for rs in rs_list:
            arms = [('fill off', False, {}), ('fill ON ', True, {}),
                    ('spline  ', True, dict(newton_fit='spline'))]
            if rs > 1:
                arms.append(('imap    ', True, None))
            for tag, fill, extra in arms:
                LT.REMAP_FORWARD_RING_FILL = fill
                d = {}
                t0 = time.time()
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    if extra is None:
                        kw = {}
                    else:
                        kw = dict(inverse_map=False, **extra) if rs > 1 else dict(extra)
                    Eo = np.asarray(la.apply_real_lens_traced(
                        Eg, prescription=plate, wavelength=LAM, dx=dx, carrier=car,
                        ray_subsample=rs, n_workers=1, amplitude_model='ray_density',
                        preserve_input_phase='remap', fit_radius_beam_factor=2.0,
                        remap_sampling='full', _remap_launch_out=d, **kw))
                c = np.vdot(Eo, Es) / np.vdot(Eo, Eo)
                err = float(np.linalg.norm(c * Eo - Es) / np.linalg.norm(Es))
                off = rr > 1.5 * w_in
                ghost = float(np.max(np.abs(np.abs(c * Eo[off]) - np.abs(Es[off]))) / pk)
                print(f"N {n} rs{rs} {tag}: field {err:.3e} | off-beam |E| "
                      f"error {ghost:.2e} of peak | C6 {d.get('engaged')} | ring "
                      f"{d.get('forward_ring')} | {time.time()-t0:.0f} s", flush=True)
    LT.REMAP_FORWARD_RING_FILL = True


if __name__ == '__main__':
    main()
