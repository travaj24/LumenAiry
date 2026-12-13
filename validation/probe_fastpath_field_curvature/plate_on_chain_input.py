"""The plate of the two-group f/5 chain on the CHAIN's own input (saved by
two_group_handoff_spy.py) versus the exact gap field (plate_launch_diag.py):
where the two inputs differ (radial error-energy split), and the plate output
of each traced path (forward ring, spline, inverse map) against the exact
slab of the EXACT input and against the angular spectrum in glass of the
CHAIN input (what an exact plate would do with that input).
"""
import sys
import warnings

import numpy as np

sys.path.insert(0, '.')
import lumenairy as la  # noqa: E402

LAM = 1.31e-6
DXC = 1.442706830990462e-06
CAR = -0.0056530386987987576


def rel(F, ref):
    c = np.vdot(F, ref) / np.vdot(F, F)
    return float(np.linalg.norm(c * F - ref) / np.linalg.norm(ref)), c


def main():
    ri = np.load('<scratch>/plate_ref_in.npy')
    ro = np.load('<scratch>/plate_ref_out.npy')
    ci = np.load('<scratch>/chain_plate_in.npy')
    nb = float(la.get_glass_index('N-BK7', LAM))
    plate = la.make_singlet(np.inf, np.inf, 3.2e-3, 'N-BK7', aperture=4e-3)
    n = ri.shape[0]
    x = (np.arange(n) - n // 2) * DXC
    rr = np.hypot(x[None, :], x[:, None])
    I = np.abs(ri) ** 2
    w = float(np.sqrt(2 * np.sum(rr ** 2 * I) / np.sum(I)))
    e, c = rel(ci, ri)
    D = np.abs(c * ci - ri) ** 2
    edges = np.array([0, 0.5, 1, 1.5, 2, 2.5, 99]) * w
    split = [float(D[(rr >= a) & (rr < b)].sum() / D.sum()) for a, b in zip(edges[:-1], edges[1:])]
    print(f"chain input vs exact gap field {e:.3e}; error energy by annulus (w units "
          f"0-.5-1-1.5-2-2.5-edge): " + ' '.join(f'{s:.2f}' for s in split), flush=True)
    cos_ = np.asarray(la.angular_spectrum_propagate(ci, 3.2e-3, LAM / nb, DXC))
    print(f"exact slab of the chain input vs exact slab of the exact input: {rel(cos_, ro)[0]:.3e}",
          flush=True)
    base = dict(prescription=plate, wavelength=LAM, dx=DXC, carrier=CAR, ray_subsample=4,
                n_workers=1, amplitude_model='ray_density', preserve_input_phase='remap',
                fit_radius_beam_factor=2.0, remap_sampling='full')
    for tag, kw in [('forward ring', dict(inverse_map=False)),
                    ('spline', dict(inverse_map=False, newton_fit='spline')),
                    ('inverse map', {})]:
        d = {}
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            Eo = np.asarray(la.apply_real_lens_traced(ci, _remap_launch_out=d, **base, **kw))
        e1, c1 = rel(Eo, ro)
        e2, c2 = rel(Eo, cos_)
        D = np.abs(c2 * Eo - cos_) ** 2
        split = [float(D[(rr >= a) & (rr < b)].sum() / D.sum())
                 for a, b in zip(edges[:-1], edges[1:])]
        print(f"{tag:12s} on chain input: vs exact slab(exact input) {e1:.3e}; vs exact slab(chain "
              f"input) {e2:.3e}; error split " + ' '.join(f'{s:.2f}' for s in split)
              + f" | C6 {d.get('engaged')} deg {d.get('degree')} r_fit {d.get('r_fit')}", flush=True)


if __name__ == '__main__':
    main()
