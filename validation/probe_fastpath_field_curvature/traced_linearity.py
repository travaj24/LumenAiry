"""Linearity of ONE traced element (apply_real_lens_traced) in the chain's
configuration (amplitude_model='ray_density', preserve_input_phase='remap',
remap_sampling='full', explicit carrier, ray_subsample=1).

Input: two collimated Gaussians tilted +-theta about the carrier direction,
centred at +-x0.  The element is linear in the field if T(E1 + E2) equals
T(E1) + T(E2).  Reports the relative L2 difference and the powers, for a
sweep of grid pitch (samples per fringe of each beam against the carrier).

usage: python traced_linearity.py [theta_mrad] [N] [dx_um list]
"""
import sys
import time
import warnings

import numpy as np

from _probe_common import la

warnings.filterwarnings('ignore')
LAM = 1.31e-6
th = float(sys.argv[1]) * 1e-3 if len(sys.argv) > 1 else 2.85e-3
N = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
dxs = ([float(v) * 1e-6 for v in sys.argv[3].split(',')]
       if len(sys.argv) > 3 else [102e-6, 51e-6, 25.5e-6])
W = 6.0e-3
X0 = 1.5e-3
n = la.get_glass_index('N-BK7', LAM)
R = 2 * (n - 1) * 0.2
presc = la.make_singlet(R, -R, 6e-3, 'N-BK7', aperture=50e-3)
KW = dict(amplitude_model='ray_density', preserve_input_phase='remap',
          remap_sampling='full', ray_subsample=1, on_noncollimated='ignore')
EXTRA = {}
for a in sys.argv[4:]:
    k, v = a.split('=')
    EXTRA[k] = int(v) if v.isdigit() else v


def beam(N, dx, L, x0):
    x = (np.arange(N) - N // 2) * dx
    k = 2 * np.pi / LAM
    g = np.exp(-((x - x0) ** 2) / W ** 2) * np.exp(1j * k * L * x)
    gy = np.exp(-(x ** 2) / W ** 2)
    return (gy[:, None] * g[None, :]).astype(np.complex128)


def T(E, dx):
    return np.asarray(la.apply_real_lens_traced(
        E, prescription=presc, wavelength=LAM, dx=dx,
        carrier=la.TiltedCarrier(np.inf, 0.0, 0.0), **KW, **EXTRA))


print(f"singlet f~200 mm, two beams +-{th*1e3:.3f} mrad at +-{X0*1e3} mm, w={W*1e3} mm, "
      f"N={N}; extra={EXTRA}", flush=True)
for dx in dxs:
    E1 = beam(N, dx, +th, -X0)
    E2 = beam(N, dx, -th, +X0)
    t0 = time.perf_counter()
    T1 = T(E1, dx)
    T2 = T(E2, dx)
    T12 = T(E1 + E2, dx)
    dt = (time.perf_counter() - t0) / 3
    P = lambda F: float(np.sum(np.abs(F) ** 2))  # noqa: E731
    lin = np.sqrt(P(T12 - T1 - T2) / P(T1 + T2))
    spf = LAM / th / dx
    # accuracy, not just linearity: beam 1 carried with its OWN tilted carrier
    # (the validated single-congruence configuration) as the reference
    T1own = np.asarray(la.apply_real_lens_traced(
        E1, prescription=presc, wavelength=LAM, dx=dx,
        carrier=la.TiltedCarrier(np.inf, +th, 0.0, -X0, 0.0), **KW, **EXTRA))
    acc = np.sqrt(P(T1 - T1own) / P(T1own))
    ip = np.vdot(T1own, T1)
    acc_np = np.sqrt(max(0.0, 1 - abs(ip) ** 2 / (P(T1) * P(T1own))))
    # phase-gradient comparison: landing / tilt difference via centroid of |FT|
    print(f"    accuracy: relL2(T1[carrier 0] - T1[own tilted carrier]) = {acc:.3e}; "
          f"after removing a global complex factor = {acc_np:.3e} (piston "
          f"{np.angle(ip):+.3f} rad); P(T1own)/P(E1) = {P(T1own)/P(E1):.6f}", flush=True)
    print(f"  dx={dx*1e6:7.2f} um ({spf:5.1f} samples/fringe vs carrier): "
          f"P(T1)/P(E1)={P(T1)/P(E1):.6f} P(T2)/P(E2)={P(T2)/P(E2):.6f} "
          f"P(T12)/P(E1+E2)={P(T12)/P(E1+E2):.6f} | relL2(T12 - T1 - T2)={lin:.3e} "
          f"| {dt:.1f} s/call", flush=True)
