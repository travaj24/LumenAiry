"""D3 detector calibration on the reviewer's fixture (1.55 um; N-BK7 biconvex
f ~ 10 mm via apply_real_lens tangent_facet; 3 mm exact gap; plate input;
carrier = paraxial exit radius + gap; grid 5 mm / N 1536).

Computes only the stationary-phase fit and the spectral one-congruence check
(no element run) for: the reviewer's 12 two-beam fields (amplitude ratio 1 and
0.3, separation 0.5-16 mrad) and the legitimate single beams (clean Gaussian,
strong residual curvature, 60 mrad tilt near the wrap limit, upstream-ripple
input from a traced lens at rs 4, flat-top, core with a 15 % ring at 1.8 mm,
elliptical, clipped).

usage: python d3_calibrate.py
"""
import sys
import warnings

import numpy as np

sys.path.insert(0, '.')
import lumenairy as la  # noqa: E402
import lumenairy.elements._lens_traced as LT  # noqa: E402
import lumenairy.propagators.carrier as CM  # noqa: E402

LAM = 1.55e-6
K = 2 * np.pi / LAM
NB = float(la.get_glass_index('N-BK7', LAM))
RR = 2 * (NB - 1) * 10e-3
LENS = la.make_singlet(RR, -RR, 2.5e-3, 'N-BK7', aperture=6e-3)
GAP = 3e-3
CAR = float(CM._paraxial_group_r_out(LENS, np.inf, LAM)) + GAP
N, SPAN = 1536, 5e-3
DX = SPAN / N
x = (np.arange(N) - N // 2) * DX
X, Y = np.meshgrid(x, x)
R = np.hypot(X, Y)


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
            out.append((f'two-beam ratio {ratio} sep {dth*1e3:4.1f} mrad', lens_exit(E0), True))
    Eg = lens_exit(g)
    out.append(('single: clean Gaussian', Eg, False))
    out.append(('single: strong residual curvature (2 waves r^4 at w)',
                lens_exit(g * np.exp(1j * K * 2 * LAM * (R / 0.7e-3) ** 4)), False))
    out.append(('single: 60 mrad tilt (0.79 rad/px)', Eg * np.exp(1j * K * 0.06 * X), False))
    out.append(('single: upstream ripple (traced lens rs 4)', lens_exit(g, traced_rs=4), False))
    out.append(('single: flat-top (super-Gaussian 20, 0.8 mm)',
                lens_exit(np.exp(-(R / 0.8e-3) ** 20)), False))
    out.append(('single: core + 15 % ring at 1.8 mm',
                lens_exit(g + 0.15 * np.exp(-((R - 1.8e-3) / 0.15e-3) ** 2)), False))
    out.append(('single: elliptical 0.7 x 0.35 mm',
                lens_exit(np.exp(-(X / 0.7e-3) ** 2 - (Y / 0.35e-3) ** 2)), False))
    out.append(('single: clipped (w 0.9 mm, hard stop r 0.8 mm)',
                lens_exit(np.exp(-(R / 0.9e-3) ** 2) * (R < 0.8e-3)), False))
    return out


def main():
    W = np.sign(CAR) * (np.sqrt(R ** 2 + CAR ** 2) - abs(CAR))
    print(f"fixture: carrier R {CAR*1e3:.3f} mm; excl {LT.C6_SECOND_LOBE_EXCL_THD} theta_d",
          flush=True)
    for name, E, multi in cases():
        w = float(LT._input_beam_amp_radius(E, DX, DX))
        e = LT._fit_residual_eikonal(E, W, LAM, DX, DX, (0.0, 0.0), w, stride=4,
                                     ray_fit_radius=2 * w)
        c = LT._congruence_spectrum_check(E, W, e, LAM, DX, DX, (0.0, 0.0), w)
        print(f"{name:52s} w {w*1e3:.3f} mm theta_d {c['theta_d']*1e3:.3f} mrad | second lobe "
              f"{c['second_lobe_frac']:.4f} (/main {c['second_to_main']:.4f}, main "
              f"{c['main_lobe_frac']:.3f}, lobes {c['n_resolved_lobes']}) at "
              f"{c['second_lobe_sep_thd']:5.1f} theta_d | out of core "
              f"{c['out_of_core_frac']:.4f} | fit {'declined' if e is None else 'deg %d' % e.diag['degree']}",
              flush=True)


if __name__ == '__main__':
    main()
