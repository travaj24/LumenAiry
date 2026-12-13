"""Item 1 with the implemented fix: the plate on the chain's own input and on
the exact input, RESID_SLOPE_SPAN_STRIDE True (default) vs False, against the
exact slab of the same input."""
import sys, warnings
import numpy as np
sys.path.insert(0, '.')
import lumenairy as la  # noqa: E402
import lumenairy.elements._lens_traced as LT  # noqa: E402
LAM, DXC, CAR = 1.31e-6, 1.442706830990462e-06, -0.0056530386987987576
nb = float(la.get_glass_index('N-BK7', LAM))
plate = la.make_singlet(np.inf, np.inf, 3.2e-3, 'N-BK7', aperture=4e-3)
for nm, f in (('chain', '<scratch>/chain_plate_in.npy'), ('exact', '<scratch>/plate_ref_in.npy')):
    E = np.load(f)
    ref = np.asarray(la.angular_spectrum_propagate(E, 3.2e-3, LAM / nb, DXC))
    for flag in (True, False):
        LT.RESID_SLOPE_SPAN_STRIDE = flag
        d = {}
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            Eo = np.asarray(la.apply_real_lens_traced(
                E, prescription=plate, wavelength=LAM, dx=DXC, carrier=CAR, ray_subsample=4,
                n_workers=1, amplitude_model='ray_density', preserve_input_phase='remap',
                fit_radius_beam_factor=2.0, remap_sampling='full', _remap_launch_out=d))
        c = np.vdot(Eo, ref) / np.vdot(Eo, Eo)
        Io, Ir = np.abs(c * Eo) ** 2, np.abs(ref) ** 2
        print(f"{nm} span_stride={flag}: field {np.linalg.norm(c*Eo-ref)/np.linalg.norm(ref):.3e} "
              f"intensity {np.linalg.norm(Io-Ir)/np.linalg.norm(Ir):.3e} grad res "
              f"{d.get('grad_a_residual_rms', np.nan)*1e6:.1f} urad", flush=True)
LT.RESID_SLOPE_SPAN_STRIDE = True
