"""Why is a legitimate single FLAT-TOP beam 13 % wrong through the traced plate
(reviewer's fixture), C6 on AND off?  Hypothesis: a hard-edged beam the traced
element cannot carry geometrically -- the exact slab diffracts the edge over the
plate's glass path, the geometric remap does not.

Test: field / intensity rel L2 vs the exact slab, C6 on and off, for
  * super-Gaussian order 20 (the flagged case), 6 and 2 (Gaussian) edges;
  * the order-20 beam through plates of 5, 2 and 0.5 mm.
Edge criterion printed per case: the 10-90 % radial width d of |E| at the
element input, and P_edge = lambda t / (n d^2) -- the edge's diffraction spread
over the glass path in units of its own width (>~ 1: the element changes the
edge by diffraction, which geometric transport cannot represent).
Writes the x-cut profiles of the order-20 / 5 mm case to out_d3/flattop_cut.npz
and a one-plot PNG out_d3/flattop_cut.png.

usage: python flattop_edge_probe.py
"""
import os
import sys
import time
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, TREE)
import numpy as np  # noqa: E402, I001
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
OUT = os.path.join(HERE, 'out_d3')
LT.C6_CONGRUENCE_CHECK = 'record'


def lens_exit(E):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        El = la.apply_real_lens(E.astype(complex), prescription=LENS, wavelength=LAM, dx=DX,
                                surface_model='tangent_facet', on_screen_obliquity='silent')
        return np.asarray(la.angular_spectrum_propagate(np.asarray(El), GAP, LAM, DX))


def edge_width(E):
    a = np.abs(E[N // 2, N // 2:])
    a = a / a.max()
    r = x[N // 2:]
    i90 = int(np.argmax(a < 0.9))
    i10 = int(np.argmax(a < 0.1))
    return float(r[i10] - r[i90])


def plate(E, t, launch):
    pl = la.make_singlet(np.inf, np.inf, t, 'N-BK7', aperture=6e-3)
    LT.REMAP_STATIONARY_PHASE_LAUNCH = launch
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return np.asarray(la.apply_real_lens_traced(
                E, prescription=pl, wavelength=LAM, dx=DX, carrier=CAR, ray_subsample=1,
                n_workers=1, amplitude_model='ray_density', preserve_input_phase='remap',
                remap_sampling='full'))
    finally:
        LT.REMAP_STATIONARY_PHASE_LAUNCH = True


def sc(Eo, ref):
    c = np.vdot(Eo, ref) / np.vdot(Eo, Eo)
    Ef = c * Eo
    return (float(np.linalg.norm(Ef - ref) / np.linalg.norm(ref)),
            float(np.linalg.norm(np.abs(Ef) ** 2 - np.abs(ref) ** 2) / np.linalg.norm(np.abs(ref) ** 2)), Ef)


def main():
    os.makedirs(OUT, exist_ok=True)
    cases = [(20, 5e-3), (6, 5e-3), (2, 5e-3), (20, 2e-3), (20, 0.5e-3)]
    for order, t in cases:
        t0 = time.time()
        a0 = 0.8e-3 if order > 2 else 0.7e-3
        E = lens_exit(np.exp(-(R / a0) ** order))
        d = edge_width(E)
        pe = LAM * t / (NB * d * d)
        ref = np.asarray(la.angular_spectrum_propagate(E, t, LAM / NB, DX))
        Eon, Eoff = plate(E, t, True), plate(E, t, False)
        fon, ion, Fon = sc(Eon, ref)
        foff, ioff, Foff = sc(Eoff, ref)
        print(f"SG order {order:2d}, plate {t*1e3:.1f} mm: edge 10-90 % width {d*1e6:6.1f} um, "
              f"P_edge = lambda t/(n d^2) {pe:.3f} | field on {fon:.3e} off {foff:.3e} | intensity on "
              f"{ion:.3e} off {ioff:.3e} [{time.time()-t0:.0f} s]", flush=True)
        if order == 20 and t == 5e-3:
            j = N // 2
            np.savez(os.path.join(OUT, 'flattop_cut.npz'), x=x, ref=ref[j], on=Fon[j], off=Foff[j],
                     Ein=E[j], edge=d, P_edge=pe)
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            pk = float(np.max(np.abs(ref[j]) ** 2))
            fig, ax = plt.subplots(figsize=(8, 4.5))
            db = lambda v: 10 * np.log10(np.maximum(np.abs(v) ** 2 / pk, 1e-8))  # noqa: E731
            ax.plot(x * 1e3, db(ref[j]), 'k-', lw=1.6, label='A  exact slab')
            ax.plot(x * 1e3, db(Fon[j]), 'C0--', lw=1.2, label='B  traced, C6 on')
            ax.plot(x * 1e3, db(Foff[j]), 'C3:', lw=1.4, label='C  traced, C6 off')
            ax.set_xlim(-0.6, 0.6)
            ax.set_ylim(-50, 3)
            ax.set_xlabel('x (mm), plate exit')
            ax.set_ylabel('|E|^2 (dB re exact peak)')
            ax.set_title(f'Flat-top (SG 20) through 5 mm N-BK7, x cut: edge {d*1e6:.0f} um, '
                         f'P_edge {pe:.2f}')
            ax.legend(loc='lower center')
            ax.grid(alpha=0.3)
            fig.tight_layout()
            fig.savefig(os.path.join(OUT, 'flattop_cut.png'), dpi=130)


if __name__ == '__main__':
    main()
