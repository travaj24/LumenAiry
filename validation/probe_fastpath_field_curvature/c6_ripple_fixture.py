"""Unit-test numbers for RESID_SLOPE_SPAN_STRIDE: the real-geometry gap field
(f = 8 mm singlet via exact apply_real_lens, 2 mm angular spectrum; N given,
4 mm grid) with a synthetic period-4-pixel PHASE ripple of amplitude A rad on
both axes (what an upstream ray_subsample = 4 element leaves).

Reports, flag True vs False:
  fit level  max |a_fit(rippled) - a_fit(clean)| over r < 1.5 w (waves), at
             stride 4; and at stride 1 whether the two readings are bit-equal
  plate      the 3.2 mm N-BK7 plate (rs 4, inverse map) on the rippled input
             against the exact slab of the SAME rippled input: field and
             intensity rel L2

usage: python c6_ripple_fixture.py [N] [A_rad]
"""
import sys
import warnings

import numpy as np

sys.path.insert(0, '.')
import lumenairy as la  # noqa: E402
import lumenairy.elements._lens_traced as LT  # noqa: E402
from lumenairy.propagators.carrier import _exact_sphere_eikonal  # noqa: E402

LAM = 1.31e-6
CAR = -5.653e-3


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
    A = float(sys.argv[2]) if len(sys.argv) > 2 else 4e-3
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
    i = np.arange(n)
    rip = np.exp(1j * A * (np.cos(0.5 * np.pi * i)[None, :] + np.cos(0.5 * np.pi * i)[:, None]))
    Er = Eg * rip
    W = _exact_sphere_eikonal((n, n), dx, dx, LAM, CAR)
    w = float(LT._input_beam_amp_radius(Eg, dx, dx))
    m = r2 < (1.5 * w) ** 2
    XX, YY = np.meshgrid(x, x)
    for flag in (True, False):
        LT.RESID_SLOPE_SPAN_STRIDE = flag
        a = LT._fit_residual_eikonal(Eg, W, LAM, dx, dx, (0.0, 0.0), w, stride=4,
                                     ray_fit_radius=2 * w)
        b = LT._fit_residual_eikonal(Er, W, LAM, dx, dx, (0.0, 0.0), w, stride=4,
                                     ray_fit_radius=2 * w)
        da = (b.value(XX, YY) - a.value(XX, YY))
        da = da - da[n // 2, n // 2]
        print(f"flag {flag}: fit stride 4: max |a_fit(rippled) - a_fit(clean)| inside 1.5 w "
              f"{np.abs(da[m]).max()/LAM:.4f} waves; grad residual clean "
              f"{a.diag['grad_a_residual_rms']*1e6:.2f} rippled {b.diag['grad_a_residual_rms']*1e6:.2f} urad",
              flush=True)
    LT.RESID_SLOPE_SPAN_STRIDE = True
    c1 = LT._fit_residual_eikonal(Er, W, LAM, dx, dx, (0.0, 0.0), w, stride=1, ray_fit_radius=2 * w)
    LT.RESID_SLOPE_SPAN_STRIDE = False
    c0 = LT._fit_residual_eikonal(Er, W, LAM, dx, dx, (0.0, 0.0), w, stride=1, ray_fit_radius=2 * w)
    LT.RESID_SLOPE_SPAN_STRIDE = True
    print(f"stride 1: coefficients bit-equal across the flag: {np.array_equal(c1.coef, c0.coef)}")
    ref = np.asarray(la.angular_spectrum_propagate(Er, 3.2e-3, LAM / nb, dx))
    for flag in (True, False):
        LT.RESID_SLOPE_SPAN_STRIDE = flag
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            Eo = np.asarray(la.apply_real_lens_traced(
                Er, prescription=plate, wavelength=LAM, dx=dx, carrier=CAR, ray_subsample=4,
                n_workers=1, amplitude_model='ray_density', preserve_input_phase='remap',
                fit_radius_beam_factor=2.0, remap_sampling='full'))
        c = np.vdot(Eo, ref) / np.vdot(Eo, Eo)
        Io, Ir = np.abs(c * Eo) ** 2, np.abs(ref) ** 2
        print(f"flag {flag}: plate on rippled input vs its exact slab: field "
              f"{np.linalg.norm(c*Eo-ref)/np.linalg.norm(ref):.3e} intensity "
              f"{np.linalg.norm(Io-Ir)/np.linalg.norm(Ir):.3e}", flush=True)
    LT.RESID_SLOPE_SPAN_STRIDE = True


if __name__ == '__main__':
    main()
