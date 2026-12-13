"""C6_BEAM_FIT_DISC on the real-geometry plate fixture (N given): element
called WITHOUT fit_radius_beam_factor, C6 engaged; switch on vs off; inverse
map (rs 4) and rs 1; against the exact slab (field, intensity, off-beam |E|)."""
import sys, time, warnings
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
with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    El = np.asarray(la.apply_real_lens(np.exp(-r2 / 0.8e-3 ** 2).astype(complex), prescription=lens,
                                       wavelength=LAM, dx=dx, surface_model='tangent_facet',
                                       on_screen_obliquity='silent'))
    Eg = np.asarray(la.angular_spectrum_propagate(El, 2e-3, LAM, dx))
    Es = np.asarray(la.angular_spectrum_propagate(Eg, 3.2e-3, LAM / nb, dx))
I = np.abs(Eg) ** 2
w = float(np.sqrt(2 * np.sum(r2 * I) / np.sum(I)))
rr = np.sqrt(r2)
for rs in (4, 1):
    for flag in (True, False):
        LT.C6_BEAM_FIT_DISC = flag
        d = {}
        t0 = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            Eo = np.asarray(la.apply_real_lens_traced(
                Eg, prescription=plate, wavelength=LAM, dx=dx, carrier=-5.653e-3,
                ray_subsample=rs, n_workers=1, amplitude_model='ray_density',
                preserve_input_phase='remap', remap_sampling='full', _remap_launch_out=d))
        c = np.vdot(Eo, Es) / np.vdot(Eo, Eo)
        Io, Ir = np.abs(c * Eo) ** 2, np.abs(Es) ** 2
        off = rr > 1.5 * w
        g = np.max(np.abs(np.abs(c * Eo[off]) - np.abs(Es[off]))) / np.abs(Es).max()
        print(f"rs {rs} C6_BEAM_FIT_DISC={flag}: field {np.linalg.norm(c*Eo-Es)/np.linalg.norm(Es):.3e} "
              f"intensity {np.linalg.norm(Io-Ir)/np.linalg.norm(Ir):.3e} off-beam {g:.2e} | C6 "
              f"ray_fit {d.get('ray_fit_radius')} r_freeze {d.get('r_freeze')} | {time.time()-t0:.0f} s",
              flush=True)
LT.C6_BEAM_FIT_DISC = True
