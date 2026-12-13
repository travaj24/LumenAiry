"""Item 1 fix options for the C6 slope measurement, on the two-group plate.

Options (all degree 6, the shipped fit otherwise):
  shipped   adjacent-pixel wrapped differences, decimated at stride = rs
  stride1   adjacent-pixel differences at EVERY pixel
  span_s    differences across s = rs pixels, decimated at stride s (cancels a
            period-s lattice ripple exactly)
  lowpass   Gaussian low-pass of the de-chirped field (sigma = rs px), then the
            shipped sampling
  off       C6 off (launch from the carrier alone)

Per option: the plate's output (rs 4, inverse map) against the exact slab of
the SAME input, for the chain input and the exact input (field rel L2,
intensity rel L2); fit wall time; LINEARITY: E1 = chain input, E2 = 0.5 x the
chain input tilted by 3 mrad in x and 2 mrad in y -- rel L2 of
out(E1 + E2) - out(E1) - out(E2) over |out(E1 + E2)|.

usage: python c6_options_item1.py [options comma list]
"""
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, '.')
import lumenairy as la  # noqa: E402
import lumenairy.elements._lens_traced as LT  # noqa: E402

LAM = 1.31e-6
DXC = 1.442706830990462e-06
CAR = -0.0056530386987987576
ORIG = LT._fit_residual_eikonal


def fit_variant(mode):
    """A drop-in for _fit_residual_eikonal implementing ``mode``."""
    if mode == 'shipped':
        return ORIG

    def fit(E_in, W_grid, wavelength, dx, dy, centre, w_beam, degree=None,
            stride=1, ray_fit_radius=None, origin=(0.0, 0.0)):
        s = max(1, int(stride))
        if mode == 'stride1':
            return ORIG(E_in, W_grid, wavelength, dx, dy, centre, w_beam, degree=degree,
                        stride=1, ray_fit_radius=ray_fit_radius, origin=origin)
        E = np.asarray(E_in)
        k0 = 2 * np.pi / wavelength
        if mode == 'lowpass':
            from scipy.ndimage import gaussian_filter
            z = E * np.exp(-1j * k0 * np.asarray(W_grid))
            z = gaussian_filter(z.real, s) + 1j * gaussian_filter(z.imag, s)
            # hand the filtered residual back with a zero carrier so ORIG reads it
            return ORIG(z, np.zeros_like(np.asarray(W_grid)), wavelength, dx, dy, centre,
                        w_beam, degree=degree, stride=s, ray_fit_radius=ray_fit_radius,
                        origin=origin)
        if mode == 'span_s':
            # differences across s pixels: emulate by fitting on a field whose
            # adjacent pixels are s apart -- the decimated lattice itself
            # (pixel pitch s*dx), sampled at stride 1.  A period-s ripple is
            # constant on that lattice, so it cancels in every difference.
            z = E * np.exp(-1j * k0 * np.asarray(W_grid))
            out = None
            best = None
            # one decimation phase; the fit reads the lattice x[::s]
            zs = z[::s, ::s]
            ny, nx = E.shape
            # origin of the decimated grid's centre pixel in ABSOLUTE coords
            xax = (np.arange(nx) - nx / 2) * dx + origin[0]
            yax = (np.arange(ny) - ny / 2) * (dy or dx) + origin[1]
            xs, ys = xax[::s], yax[::s]
            nxs, nys = xs.size, ys.size
            org = (xs[nxs // 2] , ys[nys // 2])
            out = ORIG(zs, np.zeros(zs.shape), wavelength, dx * s, (dy or dx) * s, centre,
                       w_beam, degree=degree, stride=1, ray_fit_radius=ray_fit_radius,
                       origin=org)
            return out
        raise ValueError(mode)
    return fit


def run_plate(E, plate, mode):
    if mode == 'off':
        LT.REMAP_STATIONARY_PHASE_LAUNCH = False
    else:
        LT._fit_residual_eikonal = fit_variant(mode)
    d = {}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            Eo = np.asarray(la.apply_real_lens_traced(
                E, prescription=plate, wavelength=LAM, dx=DXC, carrier=CAR, ray_subsample=4,
                n_workers=1, amplitude_model='ray_density', preserve_input_phase='remap',
                fit_radius_beam_factor=2.0, remap_sampling='full', _remap_launch_out=d))
    finally:
        LT.REMAP_STATIONARY_PHASE_LAUNCH = True
        LT._fit_residual_eikonal = ORIG
    return Eo, d


def errs(Eo, ref):
    c = np.vdot(Eo, ref) / np.vdot(Eo, Eo)
    e = np.linalg.norm(c * Eo - ref) / np.linalg.norm(ref)
    Io, Ir = np.abs(c * Eo) ** 2, np.abs(ref) ** 2
    return e, np.linalg.norm(Io - Ir) / np.linalg.norm(Ir)


def main():
    modes = (sys.argv[1].split(',') if len(sys.argv) > 1
             else ['shipped', 'stride1', 'span_s', 'lowpass', 'off'])
    ri = np.load('<scratch>/plate_ref_in.npy')
    ci = np.load('<scratch>/chain_plate_in.npy')
    n = ri.shape[0]
    nb = float(la.get_glass_index('N-BK7', LAM))
    plate = la.make_singlet(np.inf, np.inf, 3.2e-3, 'N-BK7', aperture=4e-3)
    refs = {nm: np.asarray(la.angular_spectrum_propagate(E, 3.2e-3, LAM / nb, DXC))
            for nm, E in (('chain', ci), ('exact', ri))}
    x = (np.arange(n) - n // 2) * DXC
    k0 = 2 * np.pi / LAM
    E2 = 0.5 * ci * np.exp(1j * k0 * (3e-3 * x[None, :] + 2e-3 * x[:, None]))
    w = float(LT._input_beam_amp_radius(ci, DXC, DXC))
    from lumenairy.propagators.carrier import _exact_sphere_eikonal
    W = _exact_sphere_eikonal((n, n), DXC, DXC, LAM, CAR)
    for mode in modes:
        line = f"{mode:8s}"
        if mode != 'off':
            f = fit_variant(mode)
            t0 = time.time()
            e = f(ci, W, LAM, DXC, DXC, (0.0, 0.0), w, stride=4, ray_fit_radius=2 * w)
            line += f" fit {time.time()-t0:5.2f} s (deg {e.diag['degree']}, grad res {e.diag['grad_a_residual_rms']*1e6:.1f} urad) |"
        t0 = time.time()
        outs = {}
        for nm, E in (('chain', ci), ('exact', ri)):
            Eo, d = run_plate(E, plate, mode)
            outs[nm] = Eo
            fe, ie = errs(Eo, refs[nm])
            line += f" {nm}: field {fe:.3e} I {ie:.3e} |"
        tcall = (time.time() - t0) / 2
        o2, _ = run_plate(E2, plate, mode)
        o12, _ = run_plate(ci + E2, plate, mode)
        lin = np.linalg.norm(o12 - outs['chain'] - o2) / np.linalg.norm(o12)
        line += f" linearity {lin:.2e} | {tcall:.0f} s/call"
        print(line, flush=True)


if __name__ == '__main__':
    main()
