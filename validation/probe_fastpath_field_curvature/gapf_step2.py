"""GAP-FOCUS step 2: where along an inter-group gap the traced-carrier chain goes wrong, and how.

Setup (the reviewer's two-singlet relay, reports\\review_s1_guards): Gaussian w on a 1024 x 10 um grid ->
singlet 1 (N-BK7, R1 = -R2 = RS, 3 mm, 8 mm aperture) -> plain final leg of length z (planes along the gap).
The chain runs the SPLINE route (traced_kwargs newton_fit='spline'), so the singlet-1 exit is right and only
the gap is under test.

At every plane z:
  * the chain's FIELD (result.field, documented as the full physical field) against the EXACT Hankel field
    there (QDHT of the exact singlet-1 exit field from f4_go_<tag>.npz), point by point on the chain's centre
    row; also with the carrier exp(i k r^2 / 2R) attached, to pin the convention;
  * the chain's field against the EXACT transport of the chain's OWN z = 0 field (same QDHT) -> isolates
    the transport step from any singlet-1 error;
  * power (chain / input, chain / exact) and the fraction of the chain's power in the outer 20 % of its grid;
  * every _carrier_step_fast call (R, z, dx, m, power in -> out, outer-20 % fraction of the output) and every
    focus-crossing bridge (R, z, w_in, zR_est, delta, z_a, z_b, dx_a, co-moving half-width at a, power at a
    and of the exact field inside that half-width at a);
  * every warning / refusal raised (the chain's own guards).

usage: python gapf_step2.py <RS_mm> <w_mm> <gap_mm> <f4_npz> <zlist_mm,comma> <out.json> [N] [dx_um] [route]
"""
import json
import sys
import time
import warnings

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import j0, j1, jn_zeros

import lumenairy as la
import lumenairy.propagators.carrier as CR

RS, W, GAP = (float(v) * 1e-3 for v in sys.argv[1:4])
F4, ZL, OUT = sys.argv[4], [float(z) * 1e-3 for z in sys.argv[5].split(',')], sys.argv[6]
N = int(sys.argv[7]) if len(sys.argv) > 7 else 1024
DX = float(sys.argv[8]) * 1e-6 if len(sys.argv) > 8 else 10e-6
ROUTE = sys.argv[9] if len(sys.argv) > 9 else 'spline'
import os
TRANSPORT = os.environ.get('GAPF_TRANSPORT', 'collins')
KERNEL = os.environ.get('GAPF_KERNEL', 'auto')
CARREF = os.environ.get('GAPF_CARRIER_REF', 'sphere')
if os.environ.get('GAPF_EXACT_LEG') == '1':
    CR.CHAIN_EXACT_SPHERE_LEG = True
if os.environ.get('GAPF_BRIDGE_FIX') == '1':
    CR.CHAIN_BRIDGE_FIX = True
LAM = 1.31e-6
K = 2 * np.pi / LAM

G = np.load(F4)
r_n, E1 = G['r'], G['E1']
NQ, RMAX = r_n.size, 6.5e-3
alpha = jn_zeros(0, NQ + 1)
S = alpha[-1]
alpha = alpha[:-1]
assert np.allclose(alpha * RMAX / S, r_n)
nu = alpha / (2 * np.pi * RMAX)
J1a = np.abs(j1(alpha))
T = (2.0 / S) * j0(np.outer(alpha, alpha) / S) / np.outer(J1a, J1a)
kz = 2 * np.pi * np.sqrt((1 / LAM ** 2 - nu ** 2).astype(complex))


def prop(E, z):
    return (T @ ((T @ (E / J1a)) * np.where(nu < 1 / LAM, np.exp(1j * kz * z), 0))) * J1a


def spl(r, E):
    m = np.abs(E) > 1e-9 * np.abs(E).max()
    i = np.where(m)[0]
    rf, Ef = r[i[0]:i[-1] + 1], E[i[0]:i[-1] + 1]
    A, P = CubicSpline(rf, np.abs(Ef)), CubicSpline(rf, np.unwrap(np.angle(Ef)))

    def f(rq):
        o = np.zeros(rq.shape, complex)
        ins = (rq >= rf[0]) & (rq <= rf[-1])
        o[ins] = A(rq[ins]) * np.exp(1j * P(rq[ins]))
        return o
    return f


def metrics(Ec, Er, r):
    w = r * np.gradient(r)
    c = np.sum(np.conj(Er) * Ec * w) / np.sum(np.abs(Er) ** 2 * w)
    Ic, Ir = np.abs(Ec) ** 2, np.abs(Er) ** 2
    return dict(field_relL2=float(np.sqrt(np.sum(np.abs(Ec - c * Er) ** 2 * w) / np.sum(np.abs(Ec) ** 2 * w))),
                intensity_relL2=float(np.sqrt(np.sum((Ic / np.sum(Ic * w) - Ir / np.sum(Ir * w)) ** 2 * w)
                                              / np.sum((Ir / np.sum(Ir * w)) ** 2 * w))),
                power_ratio=float(np.sum(Ic * w) / np.sum(Ir * w)))


def outer_frac(E, frac=0.4):
    n = E.shape[-1]
    I = np.abs(E) ** 2
    i = np.arange(n) - n // 2
    edge = (np.abs(i)[None, :] > frac * n) | (np.abs(i)[:, None] > frac * n)
    return float(I[edge].sum() / max(I.sum(), 1e-300))


# ---- instrumentation ---------------------------------------------------------------------------------
LOG = {'steps': [], 'bridges': []}
_step0 = CR._carrier_step_fast
_bridge0 = CR._propagate_carrier_focus_crossing


def step_spy(E_env, R, z, wavelength, dx, dy, *a, **k):
    out = _step0(E_env, R, z, wavelength, dx, dy, *a, **k)
    env, R2, dx2 = out[0], out[1], out[2]
    LOG['steps'].append(dict(R=float(R), z=float(z), m=float((R + z) / R) if np.isfinite(R) else 1.0,
                             dx_in=float(dx), dx_out=float(dx2), N=int(np.shape(E_env)[-1]),
                             P_in=float(np.sum(np.abs(E_env) ** 2) * dx * dy),
                             P_out=float(np.sum(np.abs(env) ** 2) * dx2 * dy * dx2 / dx),
                             outer20_out=outer_frac(np.asarray(env))))
    return out


def bridge_spy(E_env, R, z, wavelength, dx, dy, *a, **k):
    w_in = CR._envelope_amp_radius(E_env, dx, dy)
    w0 = wavelength * abs(R) / (np.pi * w_in)
    zR = np.pi * w0 * w0 / wavelength
    z_f = -R
    delta = min(CR._BRIDGE_ZR_FACTOR * zR, 0.45 * abs(z_f))
    sgn = 1.0 if z_f >= 0 else -1.0
    z_a, z_b = z_f - sgn * delta, z_f + sgn * delta
    n = int(np.shape(E_env)[-1])
    dx_a = dx * abs((R + z_a) / R)
    half_a = 0.5 * n * dx_a
    Ea_exact = prop(E1_LEG0, z_a + Z0_LEG[0])
    w = r_n * np.gradient(r_n)
    Pa = np.abs(Ea_exact) ** 2 * w
    rec = dict(R=float(R), z=float(z), w_in=float(w_in), zR_est=float(zR), delta=float(delta), z_a=float(z_a),
               z_b=float(z_b), dx_a=float(dx_a), half_width_a=float(half_a),
               exact_power_inside_half_width_at_a=float(Pa[r_n < half_a].sum() / Pa.sum()),
               exact_power_inside_0p8_half_width_at_a=float(Pa[r_n < 0.8 * half_a].sum() / Pa.sum()))
    out = _bridge0(E_env, R, z, wavelength, dx, dy, *a, **k)
    rec['P_out'] = float(np.sum(np.abs(np.asarray(out[0])) ** 2) * out[2] * out[2])
    LOG['bridges'].append(rec)
    return out


CR._carrier_step_fast = step_spy
CR._propagate_carrier_focus_crossing = bridge_spy
E1_LEG0 = E1          # exact field at the start of the leg (the singlet-1 exit vertex plane)
Z0_LEG = [0.0]

s = lambda r, gb, ga: {'radius': r, 'glass_before': gb, 'glass_after': ga, 'conic': 0.0, 'radius_y': None,
                       'conic_y': None, 'aspheric_coeffs': None, 'aspheric_coeffs_y': None}
sing = {'name': 'g1', 'aperture_diameter': 8e-3, 'surfaces': [s(RS, 'air', 'N-BK7'), s(-RS, 'N-BK7', 'air')],
        'thicknesses': [3e-3]}
xx = (np.arange(N) - N / 2) * DX
X, Y = np.meshgrid(xx, xx)
E0 = np.exp(-(X ** 2 + Y ** 2) / W ** 2).astype(complex)
P_in = float(np.sum(np.abs(E0) ** 2) * DX * DX)
del X, Y
tkw = {'newton_fit': 'spline'} if ROUTE == 'spline' else {}


def run(z):
    LOG['steps'].clear()
    LOG['bridges'].clear()
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        try:
            r = la.propagate_traced_carrier_chain(E0, [{'prescription': sing, 'gap_before': 0.0}], LAM, DX,
                                                  r_in=np.inf, ray_subsample=4, n_workers=4, final_distance=z,
                                                  traced_kwargs=tkw, transport=TRANSPORT, gap_kernel=KERNEL,
                                                  carrier_reference=CARREF)
            err = None
        except Exception as e:
            r, err = None, '%s: %s' % (type(e).__name__, str(e)[:300])
    msgs = sorted({'%s: %s' % (x.category.__name__, str(x.message)[:160]) for x in wl})
    return r, err, msgs


out = {'case': dict(RS_mm=RS * 1e3, w_mm=W * 1e3, gap_mm=GAP * 1e3, N=N, dx_um=DX * 1e6, route=ROUTE,
                    transport=TRANSPORT, gap_kernel=KERNEL, carrier_reference=CARREF), 'planes': {}}
t0 = time.perf_counter()
r0, err0, _ = run(0.0)
row0 = np.asarray(r0.field)[N // 2, N // 2:]
rc0 = np.arange(row0.size) * float(r0.dx)
# the chain's own z = 0 field: carrier removed before the spline (its phase is not resolvable at 10 um),
# put back analytically on the fine QDHT radii
_R0 = r0.R if (r0.R is not None and np.isfinite(r0.R)) else np.inf
_c0 = (lambda rr: np.exp(1j * K * rr ** 2 / (2 * _R0))) if np.isfinite(_R0) else (lambda rr: 1.0)
E1_chain = spl(rc0, row0 * np.conj(_c0(rc0)))(r_n) * _c0(r_n)
_s0 = (rc0 > 0) & (rc0 < 6.0e-3)
out['s1_exit_vs_exact'] = metrics(row0[_s0], spl(r_n, E1)(rc0[_s0]), rc0[_s0])
print('singlet-1 exit (z = 0) vs exact:', json.dumps(out['s1_exit_vs_exact']), flush=True)
for z in ZL:
    r, err, msgs = run(z)
    rec = dict(warnings=msgs, error=err, steps=[dict(d) for d in LOG['steps']], bridges=[dict(d) for d in LOG['bridges']])
    rec['bridge_fix'] = dict(getattr(CR, 'LAST_BRIDGE', {})) if os.environ.get('GAPF_BRIDGE_FIX') == '1' else None
    if rec['bridge_fix'] is not None:
        CR.LAST_BRIDGE.clear()
    if r is not None:
        f = np.asarray(r.field)
        n = f.shape[-1]
        dxc = float(r.dx)
        row = f[n // 2, n // 2:]
        rc = np.arange(row.size) * dxc
        sel = (rc > 0) & (rc < 6.0e-3)
        Ez = spl(r_n, prop(E1, z))(rc[sel])
        Ezc = spl(r_n, prop(E1_chain, z))(rc[sel])
        Rr = r.R
        car = np.exp(1j * K * rc[sel] ** 2 / (2 * Rr)) if (Rr is not None and np.isfinite(Rr)) else 1.0
        rec.update(dx_um=dxc * 1e6, R_out=None if Rr is None else float(Rr), N_out=int(n),
                   P_chain_over_P_in=float(np.sum(np.abs(f) ** 2) * dxc * dxc / P_in), outer20=outer_frac(f),
                   vs_exact=metrics(row[sel], Ez, rc[sel]), vs_exact_with_carrier=metrics(row[sel] * car, Ez, rc[sel]),
                   vs_exact_transport_of_own_input=metrics(row[sel], Ezc, rc[sel]))
    out['planes']['%.3f' % (z * 1e3)] = rec
    v = rec.get('vs_exact', {})
    print('z %7.3f mm: field %s int %s P %s | own-input transport field %s | outer20 %s | bridges %d | %s%s' % (
        z * 1e3, '%.3f' % v['field_relL2'] if v else '-', '%.3f' % v['intensity_relL2'] if v else '-',
        '%.3f' % rec['P_chain_over_P_in'] if 'P_chain_over_P_in' in rec else '-',
        '%.3f' % rec['vs_exact_transport_of_own_input']['field_relL2'] if v else '-',
        '%.2e' % rec['outer20'] if 'outer20' in rec else '-', len(rec['bridges']),
        ('ERROR ' + err[:80]) if err else '', (' | WARN ' + msgs[0][:90]) if msgs else ''), flush=True)
json.dump(out, open(OUT, 'w'), indent=1, default=str)
print('done', round(time.perf_counter() - t0, 1), 's', flush=True)
