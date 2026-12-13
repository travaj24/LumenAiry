"""Attack the ring-versus-lobe test of cf468518 (verdict + C6 on / off field
error against the exact slab, d3_review.py fixture), plus 'record' vs 'off'
bit identity, the refused-call record, the memory cap, and the check's cost.

usage: python d3_ring.py <tree> <part>    part in ring1, ring2, misc, cost
"""
import os
import sys
import time

tree, part = sys.argv[1], sys.argv[2]
HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = [sys.argv[0], tree, 'miss']
sys.path.insert(0, HERE)
import d3_review as D  # noqa: E402
import numpy as np  # noqa: E402

LT = D.LT
X, Y, r, TH, K, G = D.X, D.Y, D.r, D.TH, D.K, D.G
w = 0.7e-3


def LG(l, x0=0.0):
    rr = np.hypot(X - x0, Y)
    th = np.arctan2(Y, X - x0)
    return (rr / w) ** abs(l) * np.exp(-(r / w) ** 2) * np.exp(1j * l * th)


def ring_of_beams(n, rad, amp=1.0):
    return sum(amp * G(w, L=rad * np.cos(2 * np.pi * q / n), M=rad * np.sin(2 * np.pi * q / n))
               for q in range(n))


def ring1():
    D.run_case('vortex LG charge 2', LG(2))
    D.run_case('vortex LG charge 3', LG(3))
    D.run_case('off-centre vortex (core at x 0.3 mm)', G(w) * ((X - 0.3e-3) + 1j * Y) / w)
    D.run_case('LG01 + tilted Gaussian (amp 0.5, 3 mrad)', LG(1) + 0.5 * G(w, L=3e-3))
    D.run_case('two LG01 vortices at +-4 mrad', LG(1) * np.exp(1j * K * 4e-3 * X) + LG(1) * np.exp(-1j * K * 4e-3 * X))
    D.run_case('HG10 (x e^-r2/w2)', (X / w) * np.exp(-(r / w) ** 2))


def ring2():
    D.run_case('6 equal beams on a 4 mrad ring', ring_of_beams(6, 4e-3))
    D.run_case('12 equal beams on a 4 mrad ring', ring_of_beams(12, 4e-3))
    D.run_case('12 beams on a 4 mrad ring + centre beam x3', ring_of_beams(12, 4e-3) + 3.0 * G(w))
    D.run_case('elliptical 3:1 (0.9 x 0.3 mm)', np.exp(-(X / 0.9e-3) ** 2 - (Y / 0.3e-3) ** 2))
    D.run_case('astigmatism 3 waves at r=w', G(w) * np.exp(1j * 2 * np.pi * 3.0 * (r / w) ** 2 * np.cos(2 * TH)))
    D.run_case('Airy: hard aperture r 0.9 mm', (r <= 0.9e-3).astype(float))
    for dth, a in ((1.6e-3, 1.0), (1.8e-3, 1.0), (2.0e-3, 0.3)):
        D.run_case(f'close pair sep {dth*1e3:.1f} mrad amp {a}', G(w, L=0.5 * dth) + a * G(w, L=-0.5 * dth))


def misc():
    import warnings
    Eg1 = D.lens_exit(G(w))
    Eg2 = D.lens_exit(G(w, L=4e-3) + G(w, L=-4e-3))
    for nm, Eg in (('single beam', Eg1), ('two beams +-4 mrad', Eg2)):
        a, da, _, _ = D.plate(Eg, policy='record')
        b, db, _, _ = D.plate(Eg, policy='off')
        print(f"'record' vs 'off', {nm}: bitwise {np.array_equal(a, b)}; record action "
              f"{da.get('c6_congruence', {}).get('action')}", flush=True)
    F, d, e, _ = D.plate(Eg2, policy='error')
    print(f"refused call: raised {e is not None}; keys {sorted(d.keys())}; ray_fit_disc "
          f"{d.get('ray_fit_disc')}; engaged {d.get('engaged')}", flush=True)
    old = LT.C6_CHECK_RAM_BYTES
    LT.C6_CHECK_RAM_BYTES = 1e3
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        F, d, e, _ = D.plate(Eg2, policy='error')
    LT.C6_CHECK_RAM_BYTES = old
    print(f"memory cap below the grid, two-beam field, policy 'error': raised {e is not None}; "
          f"action {d.get('c6_congruence', {}).get('action')}; warnings mentioning the check: "
          f"{sum(('congruence' in str(x.message)) or ('not checked' in str(x.message)) for x in rec)}",
          flush=True)


def cost():
    for N in (1024, 4096):
        dx = 6e-3 / N
        x = (np.arange(N) - N / 2) * dx
        XX, YY = np.meshgrid(x, x)
        RR = np.hypot(XX, YY)
        lam = 1.31e-6
        k = 2 * np.pi / lam
        Rc = -6e-3
        Wg = RR ** 2 / (2 * Rc)
        for wb in (0.6e-3, 1.5e-3):
            E = (np.exp(-(RR / wb) ** 2) * np.exp(1j * k * Wg)).astype(complex)
            ww = float(LT._input_beam_amp_radius(E, dx, dx))
            e = LT._fit_residual_eikonal(E, Wg, lam, dx, dx, (0.0, 0.0), ww, stride=4,
                                         ray_fit_radius=2 * ww)
            t0 = time.perf_counter()
            c = D._orig(E, Wg, e, lam, dx, dx, (0.0, 0.0), ww)
            print(f'N {N}, w {wb*1e3:.1f} mm: check {time.perf_counter()-t0:.2f} s, pad {c.get("pad")}, '
                  f'not_checked {c.get("not_checked")}', flush=True)


{'ring1': ring1, 'ring2': ring2, 'misc': misc, 'cost': cost}[part]()
