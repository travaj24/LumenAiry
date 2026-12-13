"""D3 detection table with the C6-on vs C6-off accuracy beside it, on the
reviewer's fixture (1.55 um; N-BK7 biconvex f ~ 10 mm via apply_real_lens
tangent_facet; 3 mm exact gap; traced 5 mm N-BK7 plate; N 1536 over 5 mm).

For every field: the traced plate (rs 1, remap, ray_density, remap_sampling
'full', carrier = paraxial exit radius + gap) with the stationary-phase launch
ON (check in 'record' mode) and OFF, against the exact slab (angular spectrum
in glass).  Scores: field rel L2 (one complex scale removed), intensity rel L2,
x-cut and y-cut intensity rel L2 through the reference peak, and the detector's
measured quantity and verdict.  With --profiles, dumps the x-cut profiles of the
two named cases to out_d3/ (npz) for the profile evidence.

usage: python d3_twobeam_onoff.py [--profiles]
"""
import os
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, TREE)
import lumenairy as la  # noqa: E402
import lumenairy.elements._lens_traced as LT  # noqa: E402
import lumenairy.propagators.carrier as CM  # noqa: E402

assert os.path.dirname(la.__file__).startswith(TREE), la.__file__
LAM = 1.55e-6
K = 2 * np.pi / LAM
NB = float(la.get_glass_index('N-BK7', LAM))
RR = 2 * (NB - 1) * 10e-3
LENS = la.make_singlet(RR, -RR, 2.5e-3, 'N-BK7', aperture=6e-3)
PLATE = la.make_singlet(np.inf, np.inf, 5e-3, 'N-BK7', aperture=6e-3)
GAP = 3e-3
CAR = float(CM._paraxial_group_r_out(LENS, np.inf, LAM)) + GAP
N, SPAN = 1536, 5e-3
DX = SPAN / N
x = (np.arange(N) - N // 2) * DX
X, Y = np.meshgrid(x, x)
R = np.hypot(X, Y)
OUT = os.path.join(HERE, 'out_d3')


def lens_exit(E, traced_rs=None):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if traced_rs is None:
            El = la.apply_real_lens(E.astype(complex), prescription=LENS, wavelength=LAM, dx=DX,
                                    surface_model='tangent_facet', on_screen_obliquity='silent')
        else:
            El = la.apply_real_lens_traced(E.astype(complex), prescription=LENS, wavelength=LAM,
                                           dx=DX, ray_subsample=traced_rs, n_workers=1)
        return np.asarray(la.angular_spectrum_propagate(np.asarray(El), GAP, LAM, DX))


def cases():
    g = np.exp(-(R / 0.7e-3) ** 2)
    out = []
    for ratio in (1.0, 0.3):
        for dth in (0.5e-3, 1e-3, 2e-3, 4e-3, 8e-3, 16e-3):
            E0 = g * (np.exp(1j * K * 0.5 * dth * X) + ratio * np.exp(-1j * K * 0.5 * dth * X))
            out.append((f'two-beam r{ratio} {dth*1e3:4.1f} mrad', lens_exit(E0)))
    Eg = lens_exit(g)
    out.append(('single: clean Gaussian', Eg))
    out.append(('single: strong residual curvature',
                lens_exit(g * np.exp(1j * K * 2 * LAM * (R / 0.7e-3) ** 4))))
    out.append(('single: 60 mrad tilt', Eg * np.exp(1j * K * 0.06 * X)))
    out.append(('single: upstream ripple (rs 4)', lens_exit(g, traced_rs=4)))
    out.append(('single: flat-top', lens_exit(np.exp(-(R / 0.8e-3) ** 20))))
    out.append(('single: core + 15 % ring 1.8 mm',
                lens_exit(g + 0.15 * np.exp(-((R - 1.8e-3) / 0.15e-3) ** 2))))
    out.append(('single: elliptical', lens_exit(np.exp(-(X / 0.7e-3) ** 2 - (Y / 0.35e-3) ** 2))))
    out.append(('single: clipped', lens_exit(np.exp(-(R / 0.9e-3) ** 2) * (R < 0.8e-3))))
    return out


def plate(E, launch):
    d = {}
    LT.REMAP_STATIONARY_PHASE_LAUNCH = launch
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            Eo = np.asarray(la.apply_real_lens_traced(
                E, prescription=PLATE, wavelength=LAM, dx=DX, carrier=CAR, ray_subsample=1,
                n_workers=1, amplitude_model='ray_density', preserve_input_phase='remap',
                remap_sampling='full', _remap_launch_out=d))
    finally:
        LT.REMAP_STATIONARY_PHASE_LAUNCH = True
    return Eo, d


def scores(Eo, ref):
    c = np.vdot(Eo, ref) / np.vdot(Eo, Eo)
    Ef = c * Eo
    Io, Ir = np.abs(Ef) ** 2, np.abs(ref) ** 2
    j, i = np.unravel_index(int(np.argmax(Ir)), Ir.shape)
    rl = lambda a, b: float(np.linalg.norm(a - b) / np.linalg.norm(b))  # noqa: E731
    return (rl(Ef, ref), rl(Io, Ir), rl(Io[j, :], Ir[j, :]), rl(Io[:, i], Ir[:, i]), Ef, j, i)


def main():
    prof = '--profiles' in sys.argv
    os.makedirs(OUT, exist_ok=True)
    LT.C6_CONGRUENCE_CHECK = 'record'
    print(f"fixture: carrier R {CAR*1e3:.3f} mm, plate 5 mm, N {N}, dx {DX*1e6:.3f} um; refuse "
          f"when second/main > {LT.C6_SECOND_LOBE_FRAC_MAX} beyond {LT.C6_SECOND_LOBE_EXCL_THD} "
          f"theta_d", flush=True)
    for name, E in cases():
        t0 = time.time()
        ref = np.asarray(la.angular_spectrum_propagate(E, 5e-3, LAM / NB, DX))
        Eon, don = plate(E, True)
        Eoff, _ = plate(E, False)
        son, soff = scores(Eon, ref), scores(Eoff, ref)
        c = don.get('c6_congruence') or {}
        verdict = ('REFUSE' if c.get('second_to_main', 0.0) > LT.C6_SECOND_LOBE_FRAC_MAX
                   else 'pass') if c else 'C6 not engaged'
        worse = 'ON WORSE' if son[0] > soff[0] else 'on better'
        print(f"{name:36s} field on {son[0]:.3e} off {soff[0]:.3e} ({worse}) | I on {son[1]:.3e} "
              f"off {soff[1]:.3e} | xcut on {son[2]:.3e} off {soff[2]:.3e} | ycut on "
              f"{son[3]:.3e} off {soff[3]:.3e} | detector second/main "
              f"{c.get('second_to_main', float('nan')):.4f} at {c.get('second_lobe_sep_thd', float('nan')):.1f}"
              f" theta_d (theta_d {c.get('theta_d', float('nan'))*1e3:.3f} mrad) -> {verdict} "
              f"[{time.time()-t0:.0f} s]", flush=True)
        if prof and name in ('two-beam r0.3  8.0 mrad', 'single: clean Gaussian'):
            tag = 'refused_r03_8mrad' if name.startswith('two') else 'passed_gaussian'
            np.savez(os.path.join(OUT, f'profile_{tag}.npz'), x=x, ref=ref,
                     on=son[4], off=soff[4], j=son[5], i=son[6],
                     cong=np.array(repr(c)))


if __name__ == '__main__':
    main()
