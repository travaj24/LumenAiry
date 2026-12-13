"""Item (a) of the chain free-leg defect: at the lens exit (final distance
~0) the chain is 4.1e-2 off the element.  Compare, on the chain's own grid,
the chain's exit field with the element called directly with the chain's own
settings, and with tangent_facet / traced-default, and the free leg (Fresnel)
against exact ASM of the SAME exit field.

usage: python chain_exit_handoff.py
"""
import sys
import warnings

import numpy as np

sys.path.insert(0, '.')
import lumenairy as la  # noqa: E402

LAM = 1.31e-6


def gauss(N, dx, w):
    x = (np.arange(N) - N // 2) * dx
    return (np.exp(-(x[None, :] ** 2 + x[:, None] ** 2) / w ** 2)).astype(complex)


def ferr(F, ref):
    c = np.vdot(ref, F) / np.vdot(ref, ref)
    return float(np.linalg.norm(F - c * ref) / np.linalg.norm(F))


def main():
    nb = float(la.get_glass_index('N-BK7', LAM))
    R = 2 * (nb - 1) * 8e-3
    presc = la.make_singlet(R, -R, 2e-3, 'N-BK7', aperture=4e-3)
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 2048
    dx = 4e-3 / N
    E = gauss(N, dx, 0.8e-3)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r0 = la.propagate_traced_carrier_chain(
            E, [{'prescription': presc, 'gap_before': 0.0}], LAM, dx,
            final_distance=1e-9, n_workers=1, transport='sziklas')
        F0 = np.asarray(r0.field)
        chain_kw = dict(amplitude_model='ray_density', preserve_input_phase='remap',
                        remap_sampling='full', fit_radius_beam_factor=2.0,
                        ray_subsample=4, n_workers=1, on_undersample='silent',
                        on_noncollimated='silent', on_aperture_beam='silent')
        Etr = np.asarray(la.apply_real_lens_traced(E, prescription=presc, wavelength=LAM,
                                                   dx=dx, carrier=np.inf, **chain_kw))
        Etr_def = np.asarray(la.apply_real_lens_traced(E, prescription=presc, wavelength=LAM,
                                                       dx=dx, on_undersample='silent',
                                                       on_noncollimated='silent',
                                                       on_aperture_beam='silent'))
        Etf = np.asarray(la.apply_real_lens(E, prescription=presc, wavelength=LAM, dx=dx,
                                            surface_model='tangent_facet',
                                            on_screen_obliquity='silent'))
    print(f"chain exit dx {r0.dx*1e6:.3f} um (input {dx*1e6:.3f}); R {r0.R}", flush=True)
    if abs(r0.dx - dx) < 1e-9 * dx:
        print(f"  chain exit vs traced(chain kwargs, carrier inf): {ferr(F0, Etr):.3e}")
        print(f"  chain exit vs traced(default):                 {ferr(F0, Etr_def):.3e}")
        print(f"  chain exit vs tangent_facet:                   {ferr(F0, Etf):.3e}")
        print(f"  traced(chain kw) vs tangent_facet:             {ferr(Etr, Etf):.3e}")
        print(f"  traced(default) vs tangent_facet:              {ferr(Etr_def, Etf):.3e}")
    # free leg alone: Fresnel (carrier-referenced Sziklas) vs exact ASM of the same field
    from lumenairy.propagators.carrier import (carrier_referenced_envelope,
                                               propagate_carrier_referenced,
                                               carrier_referenced_reconstruct)
    Rout = r0.stages[0]['R_out'] if 'R_out' in r0.stages[0] else -7.653e-3
    env = carrier_referenced_envelope(Etf, Rout, LAM, dx)
    for z in (0.5e-3, 2e-3, 6.2e-3):
        for gk in ('fresnel', 'exact', 'auto'):
            cr = propagate_carrier_referenced(env, Rout, z, LAM, dx, gap_kernel=gk,
                                              transport='sziklas')
            dxo = cr.dx if not isinstance(cr.dx, tuple) else cr.dx[0]
            Fz = np.asarray(carrier_referenced_reconstruct(cr.env, cr.R if not isinstance(cr.R, tuple) else cr.R[0], LAM, dxo))
            ref = np.asarray(la.angular_spectrum_propagate_mft(Etf, z, LAM, dx, dxo, Fz.shape[0],
                                                               bandlimit=False))
            print(f"  free leg z={z*1e3:.1f}mm gap_kernel={gk:7s}: Sziklas vs exact ASM of the same "
                  f"field {ferr(Fz, ref):.3e}", flush=True)


if __name__ == '__main__':
    main()
