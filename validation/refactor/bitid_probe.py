"""Bit-identity probe: the same small set of propagations, saved to one npz.

    python bitid_probe.py <out.npz>

Run it once with PYTHONPATH at the integration base and once at a package
branch, then compare with ``bitid_compare.py``.  A package that only RECORDS
(refactor 1a) must reproduce every array bit for bit.  Cases: analytic lens
(thin, tangent_facet), traced element in the chain configuration with a tilted
carrier, the traced chain with the exact final leg and readout, and
re_reference onto a shifted grid.
"""
import sys
import warnings

import numpy as np

import lumenairy as la
from lumenairy.propagators import carrier_field as CF

warnings.simplefilter('ignore')
LAM = 1.31e-6


def gauss(n, dx, w, tilt=(0.0, 0.0)):
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    k = 2 * np.pi / LAM
    return (np.exp(-(X ** 2 + Y ** 2) / w ** 2)
            * np.exp(1j * k * (tilt[0] * X + tilt[1] * Y))).astype(complex)


def main(out):
    res = {}
    presc = la.make_singlet(R1=40e-3, R2=-40e-3, d=3e-3, glass='N-BK7',
                            aperture=2.0e-3)
    E = gauss(256, 8e-6, 0.3e-3)
    res['thin'] = la.apply_real_lens(E, prescription=presc, wavelength=LAM,
                                     dx=8e-6)
    res['tangent_facet'] = la.apply_real_lens(
        E, prescription=presc, wavelength=LAM, dx=8e-6,
        surface_model='tangent_facet')
    Et = gauss(256, 8e-6, 0.3e-3, (1.0e-3, 0.0))
    res['traced_chaincfg'] = la.apply_real_lens_traced(
        Et, prescription=presc, wavelength=LAM, dx=8e-6, ray_subsample=1,
        n_workers=1, amplitude_model='ray_density',
        preserve_input_phase='remap', remap_sampling='full',
        fit_radius_beam_factor=2.0,
        carrier=la.TiltedCarrier(np.inf, 1.0e-3, 0.0))
    ch = la.propagate_traced_carrier_chain(
        gauss(256, 8e-6, 0.3e-3), [presc], LAM, 8e-6, ray_subsample=2,
        n_workers=1, final_distance=36e-3, final_leg='exact',
        focus_readout={'dx_out': 1e-6, 'N_out': 128, 'n_fine_cap': 1024})
    res['chain_exact_readout'] = np.asarray(ch.field)
    g = CF.FieldGrid(shape=(256, 256), dx=8e-6, origin=(0.0, 0.0))
    car = CF.CarrierSpec(R=np.inf)
    f = CF.CarrierField(envelope=E, grid=g, carrier=car, wavelength=LAM)
    g2 = CF.FieldGrid(shape=(200, 200), dx=7e-6, origin=(40e-6, -24e-6))
    res['re_reference'] = CF.re_reference(f, car, g2).envelope
    np.savez(out, **res)
    print('saved', out, {k: v.shape for k, v in res.items()})


if __name__ == '__main__':
    main(sys.argv[1])
