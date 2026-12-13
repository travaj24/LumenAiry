"""G6 review of the D3 one-congruence check (ac2bde8a): misses, false refusals,
threshold separation, cost, the 'c6_off' path.

Fixture as c6_review.py: 1.55 um, f ~ 10 mm N-BK7 biconvex (tangent_facet),
3 mm exact gap, 5 mm N-BK7 plate (unclipped) traced with remap / ray_density
/ remap_sampling 'full' / frb 2.0 / rs 4 / inverse_map=False; carrier =
paraxial exit radius + gap; exact reference = angular spectrum in glass.
Grid 5 mm / N 1536.  Each case: C6 on with C6_CONGRUENCE_CHECK='record'
(measures, launch used), and C6 off; scored on field rel L2 vs exact.

usage: python d3_review.py <tree> <group>   group in miss, single, misc
"""
import os
import sys
import time
import warnings

tree, group = sys.argv[1], sys.argv[2]
sys.path.insert(0, tree)
os.chdir(tree)
import numpy as np  # noqa: E402
import lumenairy as la  # noqa: E402
import lumenairy.elements._lens_traced as LT  # noqa: E402
import lumenairy.propagators.carrier as C  # noqa: E402

assert os.path.normcase(la.__file__).startswith(os.path.normcase(tree))
LAM = 1.55e-6
K = 2 * np.pi / LAM
NB = float(la.get_glass_index('N-BK7', LAM))
RR = 2 * (NB - 1) * 10e-3
LENS = la.make_singlet(RR, -RR, 2.5e-3, 'N-BK7', aperture=6e-3)
PLATE = la.make_singlet(np.inf, np.inf, 5e-3, 'N-BK7', aperture=10e-3)
GAP = 3e-3
CAR = float(C._paraxial_group_r_out(LENS, np.inf, LAM)) + GAP
N, SPAN = 1536, 5e-3
DX = SPAN / N
x = (np.arange(N) - N // 2) * DX
X, Y = np.meshgrid(x, x)
r = np.hypot(X, Y)
TH = np.arctan2(Y, X)

_t_check = []
_orig = LT._congruence_spectrum_check


def _timed(*a, **k):
    t0 = time.perf_counter()
    out = _orig(*a, **k)
    _t_check.append(time.perf_counter() - t0)
    return out


LT._congruence_spectrum_check = _timed


def G(w=0.7e-3, x0=0.0, y0=0.0, L=0.0, M=0.0, R=np.inf):
    E = np.exp(-((X - x0) ** 2 + (Y - y0) ** 2) / w ** 2) * np.exp(1j * K * (L * X + M * Y))
    if np.isfinite(R):
        E = E * np.exp(1j * K * ((X - x0) ** 2 + (Y - y0) ** 2) / (2 * R))
    return E


def lens_exit(E):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        El = la.apply_real_lens(E.astype(complex), prescription=LENS, wavelength=LAM, dx=DX,
                                surface_model='tangent_facet', on_screen_obliquity='silent')
        return np.asarray(la.angular_spectrum_propagate(np.asarray(El), GAP, LAM, DX))


def slab(Eg):
    return np.asarray(la.angular_spectrum_propagate(Eg, 5e-3, LAM / NB, DX))


def plate(Eg, c6=True, policy='record', frb=2.0):
    LT.REMAP_STATIONARY_PHASE_LAUNCH = c6
    LT.C6_CONGRUENCE_CHECK = policy
    d = {}
    err = None
    t0 = time.perf_counter()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            Eo = np.asarray(la.apply_real_lens_traced(
                Eg, prescription=PLATE, wavelength=LAM, dx=DX, carrier=CAR,
                ray_subsample=4, n_workers=1, amplitude_model='ray_density',
                preserve_input_phase='remap', fit_radius_beam_factor=frb,
                remap_sampling='full', inverse_map=False, _remap_launch_out=d))
    except ValueError as e:
        Eo, err = None, str(e)[:100]
    finally:
        LT.REMAP_STATIONARY_PHASE_LAUNCH = True
        LT.C6_CONGRUENCE_CHECK = 'error'
    return Eo, d, err, time.perf_counter() - t0


def fe(F, ref):
    c = np.vdot(F, ref) / np.vdot(F, F)
    return float(np.linalg.norm(c * F - ref) / np.linalg.norm(ref))


def run_case(name, E0=None, Eg=None):
    if Eg is None:
        Eg = lens_exit(E0)
    Es = slab(Eg)
    n0 = len(_t_check)
    Fon, d, _e, t_on = plate(Eg)
    tchk = sum(_t_check[n0:])
    Foff, _d2, _e2, t_off = plate(Eg, c6=False)
    cg = d.get('c6_congruence', {})
    s2m = cg.get('second_to_main')
    verdict = ('REFUSE' if (s2m is not None and s2m > LT.C6_SECOND_LOBE_FRAC_MAX)
               else ('pass' if s2m is not None else 'not measured (C6 declined)'))
    e_on, e_off = fe(Fon, Es), fe(Foff, Es)
    print(f'{name:44s} second/main {s2m if s2m is None else f"{s2m:.4f}"}  sep '
          f'{cg.get("second_lobe_sep_thd", float("nan")):.2f} thd  theta_d '
          f'{cg.get("theta_d", float("nan"))*1e3:.3f} mrad  -> {verdict:6s} | field C6 on '
          f'{e_on:.3e}  off {e_off:.3e}  on/off {e_on/e_off:.2f} | check {tchk:.2f} s of {t_on:.1f} s',
          flush=True)
    return Eg


def main_miss():
    w = 0.7e-3
    for ratio_p in (0.01, 0.001):
        a = np.sqrt(ratio_p)
        for dth in (2e-3, 4e-3, 8e-3):
            run_case(f'2 beams, power ratio {ratio_p}, sep {dth*1e3:.0f} mrad',
                     G(w, L=0.5 * dth) + a * G(w, L=-0.5 * dth))
    for dth, a in ((1.5e-3, 0.3), (1.5e-3, 0.5), (2.5e-3, 0.15), (3e-3, 0.1)):
        run_case(f'skirt: sep {dth*1e3:.1f} mrad amp {a}', G(w, L=0.5 * dth) + a * G(w, L=-0.5 * dth))
    run_case('3 equal beams, -4/0/+4 mrad', G(w, L=-4e-3) + G(w) + G(w, L=4e-3))
    run_case('3 beams 0/+3/+7 mrad amps 1/0.5/0.3', G(w) + 0.5 * G(w, L=3e-3) + 0.3 * G(w, L=7e-3))
    run_case('5 beams, -8..+8 mrad step 4, equal', sum(G(w, L=t) for t in (-8e-3, -4e-3, 0, 4e-3, 8e-3)))
    for Rb, a in ((-0.3, 0.5), (-0.1, 0.5), (0.2, 0.5), (-0.05, 0.3)):
        run_case(f'2nd beam other CURVATURE R {Rb*1e3:.0f} mm amp {a}', G(w) + a * G(w, R=Rb))
    run_case('beam + ghost (amp 0.2, R -20 mm, 1 mrad)', G(w) + 0.2 * G(1.0e-3, R=-0.02, L=1e-3))
    run_case('beam + ghost (amp 0.2, R +15 mm)', G(w) + 0.2 * G(1.2e-3, R=0.015))
    run_case('decentred 2nd beam, same direction (1 congruence)', G(0.5e-3) + 0.7 * G(0.5e-3, x0=1.2e-3))
    Eg = lens_exit(G(w))
    sh = int(round(0.25e-3 / DX))
    Eg2 = Eg + 0.5 * np.roll(Eg, sh, axis=1)
    run_case('gap field + its copy shifted 0.25 mm (2 foci)', Eg=Eg2)


def main_single():
    w = 0.7e-3
    rho = r / w
    run_case('clean Gaussian', G(w))
    for amp in (2.0, 5.0):
        run_case(f'coma {amp} waves at r=w', G(w) * np.exp(1j * 2 * np.pi * amp * rho ** 3 * np.cos(TH)))
        run_case(f'astigmatism {amp} waves at r=w', G(w) * np.exp(1j * 2 * np.pi * amp * rho ** 2 * np.cos(2 * TH)))
    run_case('annulus (central obscuration 40 %)', np.exp(-(r / 0.9e-3) ** 8) * (r > 0.36e-3))
    run_case('Airy: hard aperture r 0.9 mm', (r <= 0.9e-3).astype(float))
    run_case('top-hat with 10 % ripple, period 100 um', np.exp(-(r / 0.9e-3) ** 16) * (1 + 0.1 * np.cos(2 * np.pi * X / 100e-6)))
    run_case('phase-mask residual 0.1 rad, period 50 um', G(w) * np.exp(1j * 0.1 * np.sin(2 * np.pi * X / 50e-6)))
    run_case('phase-mask residual 0.3 rad, period 50 um (real side orders)', G(w) * np.exp(1j * 0.3 * np.sin(2 * np.pi * X / 50e-6)))
    run_case('vortex LG01 (r e^{i phi})', (r / w) * np.exp(-(r / w) ** 2) * np.exp(1j * TH))
    run_case('beam tilted 100 mrad (1.32 rad/px)', G(w, L=0.1))
    run_case('beam at the grid edge (x0 +1.9 mm, truncated)', G(0.5e-3, x0=1.9e-3))


def main_misc():
    w = 0.7e-3
    # c6_off path vs explicit launch-off at frb 2.0
    Eg = lens_exit(G(w, L=4e-3) + G(w, L=-4e-3))
    a, d, e, _ = plate(Eg, policy='c6_off')
    b, d2, e2, _ = plate(Eg, c6=False)
    print(f"c6_off vs explicit launch off, frb 2.0: bitwise {np.array_equal(a, b)}  maxdiff "
          f"{float(np.max(np.abs(a - b))):.2e}; record action {d.get('c6_congruence', {}).get('action')}; "
          f"ray_fit_disc {d.get('ray_fit_disc')}", flush=True)
    # same, no frb given (C6_BEAM_FIT_DISC supplies 2.0 under c6_off)
    a, d, e, _ = plate(Eg, policy='c6_off', frb=None)
    b, d2, e2, _ = plate(Eg, c6=False, frb=2.0)
    print(f"c6_off (no frb) vs explicit launch off frb 2.0: bitwise {np.array_equal(a, b)}  maxdiff "
          f"{float(np.max(np.abs(a - b))):.2e}; disc {d.get('ray_fit_disc')}", flush=True)
    # refused call: what is recorded
    F, d, e, _ = plate(Eg, policy='error')
    print(f"policy 'error': raised {e is not None}; _remap_launch_out keys after raise: "
          f"{sorted(d.keys())}; c6_congruence {d.get('c6_congruence')}", flush=True)
    # w robustness: decentred two beams (second-moment radius inflated)
    run_case('2 beams decentred +-0.6 mm, sep 4 mrad', G(0.5e-3, x0=-0.6e-3, L=2e-3) + G(0.5e-3, x0=0.6e-3, L=-2e-3))


def main_aberr():
    w = 0.7e-3
    rho = r / w
    for amp in (0.25, 0.5, 1.0, 2.0, 4.0):
        run_case(f'spherical (r/w)^4, {amp} waves at r=w', G(w) * np.exp(1j * 2 * np.pi * amp * rho ** 4))
    for amp in (0.5, 1.0):
        run_case(f'coma {amp} waves at r=w', G(w) * np.exp(1j * 2 * np.pi * amp * rho ** 3 * np.cos(TH)))
        run_case(f'astigmatism {amp} waves at r=w', G(w) * np.exp(1j * 2 * np.pi * amp * rho ** 2 * np.cos(2 * TH)))
    # decentred beam with 3 rad of (r/w)^4 about its own centre (the author's tripping case, my fixture)
    rd = np.hypot(X - 0.6e-3, Y) / w
    run_case('decentred x0 0.6 mm, 3 rad of (r/w)^4', G(w, x0=0.6e-3) * np.exp(1j * 3.0 * rd ** 4))


if __name__ == '__main__':
    {'miss': main_miss, 'single': main_single, 'misc': main_misc, 'aberr': main_aberr}[group]()
