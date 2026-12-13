"""Item 1: is the C6 fit biased by ALIASING of the upstream lattice ripple?
Degree-6 fit on the chain and exact inputs with the shipped stride 4, stride 1,
and stride 4 at a 1..3 px offset (decimation phase); leftover a - a_fit inside
1.5 w and over 1.73-2.0 w (waves), and the plate's output error against the
exact slab of the same input for the shipped fit vs stride 1."""
import sys, time, warnings
import numpy as np
sys.path.insert(0, '.')
sys.path.insert(0, 'validation/probe_fastpath_field_curvature')
import lumenairy as la  # noqa: E402
import lumenairy.elements._lens_traced as LT  # noqa: E402
from lumenairy.propagators.carrier import _exact_sphere_eikonal  # noqa: E402
import c6_item1_residual as R  # noqa: E402

LAM, DXC, CAR, K0 = R.LAM, R.DXC, R.CAR, R.K0
ORIG = R.ORIG_FIT
fields = R.load()
n = fields['exact'].shape[0]
W = _exact_sphere_eikonal((n, n), DXC, DXC, LAM, CAR)


def leftover(E, e, w):
    z = E * np.exp(-1j * K0 * W)
    r, th, X, Y, ph, amp = R.radial_residual(z, DXC, rmax=2.1 * w)
    lo = ph / K0 - (e.value(X, Y) - e.value(np.zeros(1), np.zeros(1))[0])
    a = np.abs(lo[:, r < 1.5 * w]).max() / LAM
    b = np.abs(lo[:, (r >= 1.73 * w) & (r < 2.0 * w)]).max() / LAM
    return a, b


for name, E in fields.items():
    w = float(LT._input_beam_amp_radius(E, DXC, DXC))
    for lab, st, off in (('stride 4 (shipped)', 4, 0), ('stride 4, offset 1', 4, 1),
                         ('stride 4, offset 2', 4, 2), ('stride 1', 1, 0)):
        Ee = np.roll(np.roll(E, -off, 0), -off, 1) if off else E
        We = np.roll(np.roll(W, -off, 0), -off, 1) if off else W
        e = ORIG(Ee, We, LAM, DXC, DXC, (0.0, 0.0), w, degree=6, stride=st,
                 ray_fit_radius=2 * w, origin=(0.0, 0.0))
        a, b = leftover(E, e, w) if not off else (np.nan, np.nan)
        print(f"{name:5s} {lab:20s}: grad residual {e.diag['grad_a_residual_rms']*1e6:7.2f} urad; "
              f"leftover max <1.5w {a:.4f} wv, 1.73-2w {b:.4f} wv; c(1,0)={e.coef[0]:+.3e} c(0,1)={e.coef[1]:+.3e}",
              flush=True)

nb = float(la.get_glass_index('N-BK7', LAM))
plate = la.make_singlet(np.inf, np.inf, 3.2e-3, 'N-BK7', aperture=4e-3)
for name, E in fields.items():
    ref = np.asarray(la.angular_spectrum_propagate(E, 3.2e-3, LAM / nb, DXC))
    for lab, st in (('shipped (stride = rs = 4)', None), ('stride 1', 1)):
        def fit1(*a, **k):
            if st is not None:
                k['stride'] = st
            return ORIG(*a, **k)
        LT._fit_residual_eikonal = fit1
        t0 = time.time()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                Eo = np.asarray(la.apply_real_lens_traced(
                    E, prescription=plate, wavelength=LAM, dx=DXC, carrier=CAR, ray_subsample=4,
                    n_workers=1, amplitude_model='ray_density', preserve_input_phase='remap',
                    fit_radius_beam_factor=2.0, remap_sampling='full'))
        finally:
            LT._fit_residual_eikonal = ORIG
        c = np.vdot(Eo, ref) / np.vdot(Eo, Eo)
        err = np.linalg.norm(c * Eo - ref) / np.linalg.norm(ref)
        Io, Ir = np.abs(c * Eo) ** 2, np.abs(ref) ** 2
        print(f"plate on {name:5s} input, C6 fit {lab:26s}: field {err:.3e} intensity "
              f"{np.linalg.norm(Io-Ir)/np.linalg.norm(Ir):.3e}  ({time.time()-t0:.0f} s)", flush=True)
