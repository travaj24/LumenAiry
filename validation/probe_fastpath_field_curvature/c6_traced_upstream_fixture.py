"""Plate-level fixture for RESID_SLOPE_SPAN_STRIDE with a REAL upstream lattice
ripple: the f = 8 mm singlet through the TRACED element at ray_subsample 4
(inverse map, chain kwargs, collimated input -> no carrier), an exact 2 mm
angular-spectrum gap, then the 3.2 mm plate (rs 4, inverse map, carrier
-5.653 mm).  Reference: the exact slab of that same plate input.  Flag on/off.

usage: python c6_traced_upstream_fixture.py [N]
"""
import sys, warnings
import numpy as np
sys.path.insert(0, '.')
import lumenairy as la  # noqa: E402
import lumenairy.elements._lens_traced as LT  # noqa: E402
LAM = 1.31e-6
n = int(sys.argv[1]) if len(sys.argv) > 1 else 1536
nb = float(la.get_glass_index('N-BK7', LAM))
R = 2 * (nb - 1) * 8e-3
lens = la.make_singlet(R, -R, 2e-3, 'N-BK7', aperture=4e-3)
plate = la.make_singlet(np.inf, np.inf, 3.2e-3, 'N-BK7', aperture=4e-3)
dx = 4e-3 / n
x = (np.arange(n) - n // 2) * dx
r2 = x[None, :] ** 2 + x[:, None] ** 2
kw = dict(amplitude_model='ray_density', preserve_input_phase='remap', remap_sampling='full',
          fit_radius_beam_factor=2.0, n_workers=1, ray_subsample=4)
with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    El = np.asarray(la.apply_real_lens_traced(np.exp(-r2 / 0.8e-3 ** 2).astype(complex),
                                              prescription=lens, wavelength=LAM, dx=dx, **kw))
    Eg = np.asarray(la.angular_spectrum_propagate(El, 2e-3, LAM, dx))
ref = np.asarray(la.angular_spectrum_propagate(Eg, 3.2e-3, LAM / nb, dx))
for flag in (True, False):
    LT.RESID_SLOPE_SPAN_STRIDE = flag
    d = {}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        Eo = np.asarray(la.apply_real_lens_traced(Eg, prescription=plate, wavelength=LAM, dx=dx,
                                                  carrier=-5.653e-3, _remap_launch_out=d, **kw))
    c = np.vdot(Eo, ref) / np.vdot(Eo, Eo)
    Io, Ir = np.abs(c * Eo) ** 2, np.abs(ref) ** 2
    print(f"flag {flag}: plate vs exact slab of its (traced-upstream) input: field "
          f"{np.linalg.norm(c*Eo-ref)/np.linalg.norm(ref):.3e} intensity "
          f"{np.linalg.norm(Io-Ir)/np.linalg.norm(Ir):.3e} | grad res {d.get('grad_a_residual_rms', np.nan)*1e6:.1f} urad",
          flush=True)
LT.RESID_SLOPE_SPAN_STRIDE = True
