"""Does POLY_FIT_RESIDUAL_ACTION='spline' build a wrong fallback spline when
the fit disc is a concentric HARD mask?

Fixture: the real-geometry plate (f = 8 mm N-BK7 singlet via exact
apply_real_lens, 2 mm angular-spectrum gap, 3.2 mm N-BK7 plate through the
traced element with the chain's leg kwargs, fit_radius_beam_factor 2.0, i.e.
a concentric hard-masked disc, light well outside the disc's image).  The
residual guard does not fire on this fixture by itself (the polynomial matches
the rays to 0.0006 wave), so it is FORCED (POLY_FIT_OPL_TOL_WAVES = 0) to
exercise the fallback's construction; the question is what the fallback
returns when it does fire.

Arms (ray_subsample 4, inverse_map=False unless noted):
  ref-imap    inverse-characteristic path (default; traced-map ring fill)
  ref-spline  newton_fit='spline' explicitly (spline of the FULL traced map)
  fallback    polynomial + forced guard + POLY_FIT_RESIDUAL_ACTION='spline'
              (the shipped fallback: spline of the arrays as the guard sees them)
Scores against ref-imap and ref-spline: field rel L2 (best complex scale),
max |E| beyond 1.5 w_in over peak, and the radial cut (azimuthal mean of
|E|^2, dB re peak) -- max dB difference where the reference is above -60 dB.

usage: python spline_fallback_masked.py [N]
"""
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, '.')
import lumenairy as la  # noqa: E402
import lumenairy.elements._lens_traced as LT  # noqa: E402

LAM = 1.31e-6
CARRIER = -5.653e-3


def fixture(n):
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
    I = np.abs(Eg) ** 2
    w_in = float(np.sqrt(2 * np.sum(r2 * I) / np.sum(I)))
    return plate, dx, Eg, np.sqrt(r2), w_in


def run(plate, dx, Eg, **kw):
    d = {}
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        Eo = np.asarray(la.apply_real_lens_traced(
            Eg, prescription=plate, wavelength=LAM, dx=dx, carrier=CARRIER,
            ray_subsample=4, n_workers=1, amplitude_model='ray_density',
            preserve_input_phase='remap', fit_radius_beam_factor=2.0,
            remap_sampling='full', _remap_launch_out=d, **kw))
    fell_back = any('Falling back to newton_fit' in str(w.message) for w in wl)
    return Eo, fell_back


def radial_db(E, rr, edges):
    I = np.abs(E) ** 2
    ia = np.digitize(rr.ravel(), edges)
    m = np.array([I.ravel()[ia == i].mean() for i in range(1, edges.size)])
    return 10 * np.log10(np.maximum(m, 1e-300))


def compare(name, E, ref, rr, w_in):
    c = np.vdot(E, ref) / np.vdot(E, E)
    E = c * E
    err = float(np.linalg.norm(E - ref) / np.linalg.norm(ref))
    pk = float(np.abs(ref).max())
    off = rr > 1.5 * w_in
    ghost = float(np.abs(E[off]).max() / pk)
    ghost_ref = float(np.abs(ref[off]).max() / pk)
    edges = np.arange(0.0, 1.9e-3, 25e-6)
    a = radial_db(E, rr, edges) - 20 * np.log10(pk)
    b = radial_db(ref, rr, edges) - 20 * np.log10(pk)
    live = b > -60.0
    ddb = float(np.max(np.abs(a[live] - b[live]))) if live.any() else float('nan')
    rmid = 0.5 * (edges[:-1] + edges[1:])
    j = int(np.argmax(np.where(live, np.abs(a - b), -1)))
    return (f"{name:28s} field {err:.3e} | off-beam max|E| {ghost:.2e} (ref {ghost_ref:.2e}) "
            f"of peak | radial cut max |dB| {ddb:.2f} dB at r {rmid[j]*1e3:.3f} mm "
            f"({a[j]:.1f} vs {b[j]:.1f} dB)")


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
    plate, dx, Eg, rr, w_in = fixture(n)
    t0 = time.time()
    E_imap, _ = run(plate, dx, Eg)
    E_spl, _ = run(plate, dx, Eg, inverse_map=False, newton_fit='spline')
    old = (LT.POLY_FIT_OPL_TOL_WAVES, LT.POLY_FIT_RESIDUAL_ACTION)
    LT.POLY_FIT_OPL_TOL_WAVES, LT.POLY_FIT_RESIDUAL_ACTION = 0.0, 'spline'
    try:
        E_fb, fb = run(plate, dx, Eg, inverse_map=False)
    finally:
        LT.POLY_FIT_OPL_TOL_WAVES, LT.POLY_FIT_RESIDUAL_ACTION = old
    print(f"N {n}, w_in {w_in*1e3:.3f} mm, fallback fired: {fb}  ({time.time()-t0:.0f} s)")
    for refname, ref in (('ref-imap', E_imap), ('ref-spline', E_spl)):
        print(f"-- against {refname}")
        if refname != 'ref-spline':
            print('  ' + compare('ref-spline', E_spl, ref, rr, w_in))
        print('  ' + compare('fallback (shipped)', E_fb, ref, rr, w_in))


if __name__ == '__main__':
    main()
