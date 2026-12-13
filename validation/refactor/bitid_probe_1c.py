"""Bit-identity probe for refactor package 1c (instrumented propagators).

    python bitid_probe_1c.py <out.npz>

Run it once with PYTHONPATH at the integration base and once at the package
branch, then compare with ``bitid_compare.py``.  Package 1c only RECORDS (the
free-space propagators, ``evaluate``, the GBD / HFPI entry points gain a
numerics record), so every array must be reproduced bit for bit.
"""
import sys
import warnings

import numpy as np

import lumenairy as la
from lumenairy.propagators import gbd as G, hfpi as H

warnings.simplefilter('ignore')
LAM = 1.31e-6


def gauss(n, dx, w, tilt=(0.0, 0.0), x0=0.0):
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    k = 2 * np.pi / LAM
    return (np.exp(-((X - x0) ** 2 + Y ** 2) / w ** 2)
            * np.exp(1j * k * (tilt[0] * X + tilt[1] * Y))).astype(complex)


def main(out):
    res = {}
    presc = la.make_singlet(R1=40e-3, R2=-40e-3, d=3e-3, glass='N-BK7',
                            aperture=2.0e-3)
    E = gauss(256, 8e-6, 0.3e-3)
    Eodd = gauss(255, 8e-6, 0.3e-3, (1e-3, 0.0))
    # free-space kernels
    res['asm'] = la.angular_spectrum_propagate(E, 5e-3, LAM, 8e-6)
    res['asm_odd_nobl'] = la.angular_spectrum_propagate(
        Eodd, -3e-3, LAM, 8e-6, bandlimit=False)
    res['asm_stream'] = la.angular_spectrum_propagate(
        E, 5e-3, LAM, 8e-6, stream_transfer_function=True)
    e_h, h_h = la.angular_spectrum_propagate(E, 5e-3, LAM, 8e-6,
                                             return_transfer_function=True)
    res['asm_rtf_E'], res['asm_rtf_H'] = e_h, h_h
    res['asm_c64'] = la.angular_spectrum_propagate(
        E.astype(np.complex64), 5e-3, LAM, 8e-6)
    ef, dxo, dyo = la.fresnel_propagate(E, 50e-3, LAM, 8e-6)
    res['fresnel_E'], res['fresnel_dx'] = ef, np.array([dxo, dyo])
    # dispatcher
    res['dispatch_asm'] = la.propagate(E, z=5e-3, wavelength=LAM, dx=8e-6,
                                       method='asm', return_result=False)
    r = la.propagate(E, z=0.5, wavelength=LAM, dx=8e-6)
    res['dispatch_auto'] = np.asarray(r.field)
    res['dispatch_auto_dx'] = np.array([r.dx, r.dy])
    # evaluate
    src = la.Source.gaussian(N=128, dx=16e-6, wavelength=LAM, w0=0.4e-3)
    res['evaluate'] = np.asarray(la.evaluate(presc, src).field)
    # GBD family (small grids: the beamlet sums are O(beamlets * pixels))
    Eg = gauss(64, 16e-6, 0.2e-3)
    Egc = gauss(64, 16e-6, 0.2e-3, (2e-3, 0.0))
    res['gbd_freespace'] = G.propagate_gbd_freespace(Eg, 16e-6, z=5e-3,
                                                     wavelength=LAM)
    res['gbd'] = G.propagate_gbd(Eg, 5e-3, LAM, 16e-6, waist_factor=1.5)
    res['gbd_spectral'] = G.propagate_gbd_freespace_spectral(
        Eg, 16e-6, z=5e-3, wavelengths=[LAM, 1.55e-6], combine='intensity')
    Ev = np.stack([Eg, 0.3 * Egc])
    res['gbd_vector'] = G.propagate_gbd_freespace_vector(
        Ev, 16e-6, z=5e-3, wavelength=LAM, return_longitudinal=True)
    res['gbd_csp'] = G.propagate_gbd_freespace_csp(Eg[16:48, 16:48], 16e-6,
                                                   z=5e-3, wavelength=LAM)
    res['gbd_thin'] = G.propagate_gbd_thin_lens(
        Eg, 16e-6, z_to_lens=2e-3, focal_length=30e-3,
        z_lens_to_output=20e-3, wavelength=LAM, aperture_semi_diameter=0.4e-3)
    res['gbd_presc'] = G.propagate_gbd_through_prescription(
        Egc, 16e-6, presc, wavelength=LAM)
    res['gbd_presc_ps'] = G.propagate_gbd_through_prescription(
        Eg, 16e-6, presc, wavelength=LAM, per_surface=True, z_image=30e-3)
    res['gbd_vec_presc'] = G.propagate_gbd_vector_through_prescription(
        Ev, 16e-6, presc, wavelength=LAM)
    # HFPI family (seeded; a narrow cone so the paths land on the grid)
    Eh = gauss(48, 16e-6, 0.15e-3)
    res['hfpi_ap'] = H.propagate_hfpi_freespace_aperture(
        Eh, 16e-6, z_to_aperture=2e-3, aperture_radius=0.2e-3,
        z_aperture_to_output=5e-3, wavelength=LAM, n_paths=4000, rng=7,
        on_undersampled='silent', cone_half_angle=0.05)
    res['hfpi'] = H.propagate_hfpi(
        Eh, 2e-3, LAM, 16e-6, aperture_radius=0.2e-3,
        z_aperture_to_output=5e-3, n_paths=4000, rng=11,
        on_undersampled='silent', cone_half_angle=0.05)
    res['hfpi_presc'] = H.propagate_hfpi_through_prescription(
        Eh, 16e-6, presc, wavelength=LAM, n_paths=4000, rng=3,
        on_undersampled='silent')
    np.savez(out, **res)
    print('saved', out, len(res), 'arrays')


if __name__ == '__main__':
    main(sys.argv[1])
