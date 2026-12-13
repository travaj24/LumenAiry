"""Plate on the chain's own input: niche-C6 stationary-phase launch on vs off
(REMAP_STATIONARY_PHASE_LAUNCH), spline and inverse-map paths, against the
angular spectrum in glass of the same (chain) input and of the exact input."""
import sys
import warnings

import numpy as np

sys.path.insert(0, '.')
import lumenairy as la  # noqa: E402
import lumenairy.elements._lens_traced as LT  # noqa: E402

LAM = 1.31e-6
DXC = 1.442706830990462e-06
CAR = -0.0056530386987987576


def rel(F, ref):
    c = np.vdot(F, ref) / np.vdot(F, F)
    return float(np.linalg.norm(c * F - ref) / np.linalg.norm(ref))


ri = np.load('<scratch>/plate_ref_in.npy')
ci = np.load('<scratch>/chain_plate_in.npy')
nb = float(la.get_glass_index('N-BK7', LAM))
plate = la.make_singlet(np.inf, np.inf, 3.2e-3, 'N-BK7', aperture=4e-3)
base = dict(prescription=plate, wavelength=LAM, dx=DXC, carrier=CAR, ray_subsample=4, n_workers=1,
            amplitude_model='ray_density', preserve_input_phase='remap',
            fit_radius_beam_factor=2.0, remap_sampling='full')
for name, Ein in (('chain input', ci), ('exact input', ri)):
    ref = np.asarray(la.angular_spectrum_propagate(Ein, 3.2e-3, LAM / nb, DXC))
    for c6 in (True, False):
        LT.REMAP_STATIONARY_PHASE_LAUNCH = c6
        for tag, kw in (('inverse map', {}), ('forward ring', dict(inverse_map=False))):
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                Eo = np.asarray(la.apply_real_lens_traced(Ein, **base, **kw))
            print(f"{name}: C6 {'on ' if c6 else 'off'} {tag:12s} vs exact slab of the same input "
                  f"{rel(Eo, ref):.3e}", flush=True)
LT.REMAP_STATIONARY_PHASE_LAUNCH = True
