"""Synthetic fixture for the forward-ring defect: a converging spherical
Gaussian (focus |R| beyond the entrance face) carrying a small r^4 residual
(so the niche-C6 launch engages, as on a real singlet's output) through a flat
N-BK7 plate.  Exact reference: the angular spectrum in glass of the same input.
Ring fill on vs off, at the given N, ray_subsample 4 (inverse_map=False) and 1.

usage: python plate_synthetic_ring.py [N] [a4] [rs_list] [floor]

``floor``: relative amplitude of a seeded complex noise floor added to the
input (the exact lens + ASM gap field carries ~1e-5 of peak out to the grid
edge).
"""
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, '.')
import lumenairy as la  # noqa: E402
import lumenairy.elements._lens_traced as LT  # noqa: E402

LAM = 1.31e-6
R = -5.653e-3
T = 3.2e-3
W = 0.54e-3
HALF = 1.477e-3


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
    a4 = float(sys.argv[2]) if len(sys.argv) > 2 else 1.6e6
    rs_list = [int(a) for a in (sys.argv[3].split(',') if len(sys.argv) > 3 else ['4', '1'])]
    floor = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
    dx = 2 * HALF / n
    nb = float(la.get_glass_index('N-BK7', LAM))
    plate = la.make_singlet(np.inf, np.inf, T, 'N-BK7', aperture=4e-3)
    x = (np.arange(n) - n // 2) * dx
    r2 = x[None, :] ** 2 + x[:, None] ** 2
    rr = np.sqrt(r2)
    k = 2 * np.pi / LAM
    Ein = (np.exp(-r2 / W ** 2)
           * np.exp(-1j * k * (np.sqrt(r2 + R ** 2) - abs(R)))
           * np.exp(1j * k * a4 * r2 ** 2)).astype(complex)
    if floor > 0:
        rng = np.random.default_rng(7)
        Ein = Ein + floor * (rng.standard_normal(Ein.shape)
                             + 1j * rng.standard_normal(Ein.shape)) / np.sqrt(2)
    ref = np.asarray(la.angular_spectrum_propagate(Ein, T, LAM / nb, dx))
    pk = np.abs(ref).max()
    for rs in rs_list:
        for fill in (False, True):
            LT.REMAP_FORWARD_RING_FILL = fill
            d = {}
            t0 = time.time()
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                kw = dict(inverse_map=False) if rs > 1 else {}
                Eo = np.asarray(la.apply_real_lens_traced(
                    Ein, prescription=plate, wavelength=LAM, dx=dx, carrier=R,
                    ray_subsample=rs, n_workers=1, amplitude_model='ray_density',
                    preserve_input_phase='remap', fit_radius_beam_factor=2.0,
                    remap_sampling='full', _remap_launch_out=d, **kw))
            c = np.vdot(Eo, ref) / np.vdot(Eo, Eo)
            err = float(np.linalg.norm(c * Eo - ref) / np.linalg.norm(ref))
            off = rr > 1.5 * W
            ghost = float(np.max(np.abs(np.abs(c * Eo[off]) - np.abs(ref[off]))) / pk)
            c6 = d.get('engaged')
            print(f"N {n} a4 {a4:g} rs{rs} fill {'ON ' if fill else 'off'}: field {err:.3e} | "
                  f"off-beam |E| error {ghost:.2e} of peak | C6 engaged {c6} | ring "
                  f"{d.get('forward_ring', {}).get('engaged')} | {time.time()-t0:.0f} s", flush=True)
    LT.REMAP_FORWARD_RING_FILL = True


if __name__ == '__main__':
    main()
