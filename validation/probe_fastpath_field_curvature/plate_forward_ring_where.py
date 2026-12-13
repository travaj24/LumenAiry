"""Where the forward-ring plate output still departs from the exact slab
(ray_subsample 4, inverse_map=False; exact fields from plate_launch_diag.py)."""
import sys
import warnings

import numpy as np

sys.path.insert(0, '.')
import lumenairy as la  # noqa: E402

LAM = 1.31e-6
DXC = 1.442706830990462e-06
CAR = -0.0056530386987987576
ri = np.load('<scratch>/plate_ref_in.npy')
ro = np.load('<scratch>/plate_ref_out.npy')
plate = la.make_singlet(np.inf, np.inf, 3.2e-3, 'N-BK7', aperture=4e-3)
n = ri.shape[0]
x = (np.arange(n) - n // 2) * DXC
rr = np.hypot(x[None, :], x[:, None])
rs = int(sys.argv[1]) if len(sys.argv) > 1 else 4
with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    kw = (dict(inverse_map=False) if rs > 1 else {}) if 'imap' not in sys.argv else {}
    Eo = np.asarray(la.apply_real_lens_traced(
        ri, prescription=plate, wavelength=LAM, dx=DXC, carrier=CAR, ray_subsample=rs,
        n_workers=1, amplitude_model='ray_density', preserve_input_phase='remap',
        fit_radius_beam_factor=2.0, remap_sampling='full', **kw))
c = np.vdot(Eo, ro) / np.vdot(Eo, Eo)
pk = np.abs(ro).max()
D = np.abs(c * Eo) - np.abs(ro)
for thr in (1e-1, 1e-2, 1e-3):
    m = np.abs(D) > thr * pk
    if m.any():
        print(f"||E|-|E_ref|| > {thr:g} peak: {int(m.sum())} px, r {rr[m].min()*1e3:.3f}..{rr[m].max()*1e3:.3f} mm,"
              f" sign + {int((D[m] > 0).sum())} / - {int((D[m] < 0).sum())}")
j = np.unravel_index(np.argmax(np.abs(D)), D.shape)
print(f"worst at r {rr[j]*1e3:.4f} mm row {j[0]} col {j[1]}: |E| {abs(c*Eo[j])/pk:.3e} ref {abs(ro[j])/pk:.3e}")
print("neighbourhood |E|/pk (5x5):")
print(np.array2string(np.abs(c * Eo[j[0]-2:j[0]+3, j[1]-2:j[1]+3]) / pk, precision=3))
print("ref:")
print(np.array2string(np.abs(ro[j[0]-2:j[0]+3, j[1]-2:j[1]+3]) / pk, precision=3))
