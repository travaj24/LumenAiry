"""Gap guards: MEASURE the legs the guards refuse on existing test fixtures (no opt-out, no test edit).

For each fixture the chain runs exactly as the test builds it, with the three gap knobs at 'warn' so the
legs are transported; the envelope handed to every free-space leg is captured (a spy on the chain's own
spread measurement, which is called once per leg, in record order) and matched to the leg's record in
resolved['gap_legs'].  Every leg whose Q_eff or spread verdict is 'refuse' is then measured:

  A (step error):   the chain's gap step (_collins_carrier_leg, chain defaults) against the EXACT
                    sphere-frame leg (_exact_sphere_leg: band-limited fine-grid angular spectrum) on the SAME
                    sampled input envelope -- the error of the step itself (Q_eff's subject);
  B (spread):       for the coarse-grid fixtures the spread guard refuses, also the step output against the
                    exact leg applied to the SAME leg's input from the same chain run on a 4x finer grid
                    (same extent), read on the coarse output samples (exact sub-lattice) -- the error the
                    coarse sampling of the input adds, which is the spread guard's subject.  The input
                    difference itself (fine vs coarse chain at the leg's start, coarse samples) is reported.

Both outputs are compared as FIELDS (envelope x its own carrier: sphere, or parabola for a parabola-frame
chain), so different output references compare correctly.  Metrics: gap_spread_calibration.compare (field
rel L2 after the best complex constant, intensity rel L2 at unit power, encircled-energy deviation, ring-
averaged misplaced power between the reference's -30 and -45 dB radii).

A leg that crosses its carrier's focus cannot be measured this way (the exact sphere leg does not cross a
focus) and is reported as such.

usage: python gap_refusal_measure.py <out_json> [case labels, comma separated]
"""
import json
import os
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..')))
import gap_spread_calibration as G  # noqa: E402

import lumenairy as la  # noqa: E402
from lumenairy.propagators import carrier as CR  # noqa: E402

OUT = sys.argv[1]
ONLY = set(sys.argv[2].split(',')) if len(sys.argv) > 2 else None
WARN = dict(on_gap_spread='warn', on_gap_q_eff='warn', on_gap_focus='warn')
# also measure legs the guards do not refuse when their Q_eff exceeds this (env GAPM_ALL_Q, default off)
MEASURE_ALL_Q = float(os.environ.get('GAPM_ALL_Q', '0') or 0.0)
# measure each leg on its captured envelope Fourier-upsampled by this integer (band-limited: the same field on a
# finer pitch -- the spread fraction falls by the factor, N_w rises by its square, Q_eff is unchanged)
UPSAMPLE = int(os.environ.get('GAPM_UPSAMPLE', '1') or 1)


def fourier_upsample(env, f):
    n = env.shape[-1]
    F = np.fft.fftshift(np.fft.fft2(env))
    m = n * f
    P = np.zeros((m, m), complex)
    o = m // 2 - n // 2
    P[o:o + n, o:o + n] = F
    return np.fft.ifft2(np.fft.ifftshift(P)) * (f * f)

_CAP = []
_orig_spread = CR._gap_envelope_angular_spread


def _spy(env, dx, wavelength, return_kind=False):
    _CAP.append((np.array(env), float(dx), float(wavelength)))
    return _orig_spread(env, dx, wavelength, return_kind=return_kind)


CR._gap_envelope_angular_spread = _spy


def run_capture(fn):
    """Run ``fn`` (a chain call) and return (gap_legs records, captured inputs)."""
    _CAP.clear()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res = fn()
    legs = la.numerics_fingerprint(res)['resolved']['gap_legs']
    caps = list(_CAP)
    measured = [g for g in legs if g.get('theta_env') is not None]
    assert len(measured) == len(caps), (len(measured), len(caps))
    return measured, caps


def carrier(n, d, wl, R, frame):
    if not np.isfinite(R):
        return 1.0
    x = (np.arange(n) - n // 2) * d
    r2 = x[None, :] ** 2 + x[:, None] ** 2
    k = 2 * np.pi / wl
    if frame == 'parabola':
        return np.exp(1j * k * r2 / (2 * R))
    return np.exp(1j * k * np.sign(R) * (np.sqrt(r2 + R * R) - abs(R)))


# the exact leg's support threshold (fraction of the peak intensity; the library default is 1e-12) and a cap on
# its estimated peak memory, checked BEFORE it runs
SUPPORT_FRAC = float(os.environ.get('GAPM_SUPPORT', '1e-12'))
MAX_EXACT_GB = float(os.environ.get('GAPM_MAX_GB', '30'))


def exact_leg_memory_gb(env, R, wl, dx, margin=1.15, n_arrays=10):
    """Rough peak memory of _exact_sphere_leg on this envelope (its fine grid times ~10 complex arrays)."""
    n = env.shape[-1]
    I = np.abs(env) ** 2
    x = (np.arange(n) - n // 2) * dx
    jj, ii = np.nonzero(I > SUPPORT_FRAC * I.max())
    r_sup = float(np.max(np.hypot(x[ii], x[jj]))) + 2 * dx
    th = float(_orig_spread(env, dx, wl)[0])
    na = min(r_sup / np.hypot(r_sup, R) + th, 0.98)
    d_f = min(dx, 0.9 * wl / (2.0 * na))
    nf = 2 * margin * r_sup / d_f
    return n_arrays * 16.0 * nf * nf / 2 ** 30


def exact_leg(env, R, z, wl, dx, frame):
    """Exact transport of the field env x carrier(R): returns (FIELD on the co-moving output grid, dx_out)."""
    n = env.shape[-1]
    if frame == 'parabola':      # re-reference the parabola-frame envelope to the exact sphere first
        env = env * carrier(n, dx, wl, R, 'parabola') * np.conj(carrier(n, dx, wl, R, 'sphere'))
    est = exact_leg_memory_gb(env, R, wl, dx)
    if est > MAX_EXACT_GB:
        raise MemoryError('exact leg would need about %.0f GB (cap %.0f; raise GAPM_SUPPORT)' % (est, MAX_EXACT_GB))
    ee, Re, dxe, info = CR._exact_sphere_leg(env, R, z, wl, dx, support_frac=SUPPORT_FRAC)
    ee = np.asarray(ee)
    return ee * carrier(n, dxe, wl, Re, 'sphere'), dxe, info


def step_leg(env, R, z, wl, dx, frame):
    cr = CR._collins_carrier_leg(env, R, z, wl, dx, dx, gap_kernel='auto', on_collins_sampling='ignore')
    eo, Ro, dxo = np.asarray(cr.env), float(cr.R), float(cr.dx)
    return eo * carrier(eo.shape[-1], dxo, wl, Ro, frame), dxo, Ro


def measure(env, dx, wl, rec, frame):
    R, z = float(rec['R_in']), float(rec['z'])
    if not np.isfinite(R) or (R + z) / R <= 0.0:
        return {'skipped': 'leg crosses its carrier focus (or collimated): exact sphere leg not applicable'}
    t0 = time.perf_counter()
    Fs, dxs, Ro = step_leg(env, R, z, wl, dx, frame)
    Fe, dxe, info = exact_leg(env, R, z, wl, dx, frame)
    if abs(dxs - dxe) > 1e-9 * dxe:
        return {'skipped': 'output pitch differs (step %.4g um, exact %.4g um)' % (dxs * 1e6, dxe * 1e6)}
    n = Fs.shape[-1]
    xo = (np.arange(n) - n // 2) * dxs
    ro = np.hypot(xo[None, :], xo[:, None])
    c = G.compare(Fs, Fe, ro, dxs)
    c.pop('_profile', None)
    c['t_s'] = time.perf_counter() - t0
    c['exact_fine'] = {k: (float(v) if np.isscalar(v) else str(v)) for k, v in dict(info).items()}
    return c


def _num(v):
    """A record value as a float (the numerics record writes non-finite numbers as strings)."""
    try:
        return float(v)
    except (TypeError, ValueError):
        return float('nan')


def theta_rms(env, dx, wl):
    """Power-weighted rms angle of the envelope's angular spectrum (about zero angle), rad."""
    n = env.shape[-1]
    P = np.abs(np.fft.fft2(env)) ** 2
    f = np.fft.fftfreq(n, d=dx)
    f2 = f[None, :] ** 2 + f[:, None] ** 2
    return float(wl * np.sqrt((P * f2).sum() / P.sum()))


def theta_pct(env, dx, wl, frac):
    """Angular radius holding ``frac`` of the envelope's spectral power (the chain's definition at 0.999)."""
    n = env.shape[-1]
    P = np.abs(np.fft.fft2(env)) ** 2
    f = np.fft.fftfreq(n, d=dx)
    s = wl * np.sqrt(f[None, :] ** 2 + f[:, None] ** 2)
    o = np.argsort(s.ravel())
    c = np.cumsum(P.ravel()[o])
    c /= c[-1]
    return float(s.ravel()[o[min(int(np.searchsorted(c, frac)), o.size - 1)]])


def summarise(lab, rec, m, extra=None):
    q = rec['q_eff']
    row = dict(case=lab, where=rec['where'], leg=rec['leg'], z_mm=rec['z'] * 1e3, z_eff_mm=rec['z_eff'] * 1e3,
               R_in_mm=rec['R_in'] * 1e3, gap_na=rec['gap_na'], theta_env=rec['theta_env'],
               frac=rec['env_nyq_frac'], n_walk=rec['n_walk'], spread_F=rec.get('spread_F'),
               q_eff=q, law_pred_field=0.2 * q if q is not None else None,
               verdict_q_eff=rec.get('verdict_q_eff'), verdict_spread=rec.get('verdict_spread'),
               dx_um=rec['dx'] * 1e6)
    row.update(m)
    if extra:
        row.update(extra)
    return row


# ------------------------------------------------------------------ fixtures
def p2_triplet(wl):
    import tests.unit.test_niche_p2_design_battery as T

    def go():
        return T._run_chain(T._d_triplet, 1.6e-3, 1.2, wl=wl, final_distance=0.0, **WARN)[0]
    return go, 'sphere'


def p2_relay(ap_ratio, wl, guard='default'):
    import tests.unit.test_niche_p2_design_battery as T

    def go():
        return T._run_chain(T._d_relay, 2.0e-3, ap_ratio, guard, wl=wl, final_distance=0.0, **WARN)[0]
    return go, 'sphere'


def d1_scalar():
    import tests.unit.test_niche_d1_tilted_carrier as T
    gA, gB = T._relay_prescriptions()
    st = T._paraxial_state(gA, gB, T._TILT)
    relay = dict(gA=gA, gB=gB, st=st, x_exact=T._exact_chief_height(gA, gB, T._TILT, st['fd']),
                 env=T._gauss_env(), groups=[{'prescription': gA, 'gap_before': 0.0},
                                             {'prescription': gB, 'gap_before': T._GAP}])
    x = (np.arange(T._N) - T._N // 2) * T._DX
    scalar_in = relay['env'] * np.exp(1j * T._K0 * T._TILT * x[None, :])

    def go():
        return T._run_chain(relay, scalar_in, np.inf, relay['x_exact'], n_out=1024, tkw=T._TKW_SCALAR,
                            on_multi_congruence='warn', **WARN)
    return go, 'sphere'


def d5(N, rs, tag, chain_kw, traced_kw=None):
    import tests.unit.test_niche_d5_dx_flatness_gate as T
    ckw = dict(chain_kw)
    ckw.update(WARN)

    def go():
        env, dx, R1, P_in = T._launch(N)
        groups, _w_c, _w_last, f4 = T._stand_in()
        kw = dict(r_in=R1, ray_subsample=rs, n_workers=1, final_distance=f4,
                  focus_readout={'dx_out': T._DXO, 'N_out': T._NOUT, 'n_fine_cap': T._NFC,
                                 'window_factor': T._WFAC, 'on_replica': 'ignore',
                                 'on_focus_containment': 'ignore'}, final_leg='auto')
        kw.update(ckw)
        if traced_kw:
            kw['traced_kwargs'] = traced_kw
        return la.propagate_traced_carrier_chain(env, groups, T._WL, dx, **kw)
    frame = 'parabola' if ckw.get('carrier_reference') == 'parabola' else 'sphere'
    return go, frame


def p_fixture(n, dx, w, gaps, fd, remap=None):
    import tests.unit.test_c3_collins_default as T
    x = (np.arange(n) - n / 2) * dx

    def go():
        X, Y = np.meshgrid(x, x)
        env = np.exp(-(X ** 2 + Y ** 2) / (w * w)).astype(np.complex128)
        p = T._singlet()
        tkw = dict(T._TKW)
        if remap:
            tkw['remap_interp'] = remap
        return la.propagate_traced_carrier_chain(
            env, [{'prescription': p, 'gap_before': gaps[0]}, {'prescription': p, 'gap_before': gaps[1]}],
            1.31e-6, dx, r_in=60e-3, ray_subsample=16, n_workers=1, traced_kwargs=tkw, final_leg='paraxial',
            final_distance=fd, **WARN)
    return go, 'sphere'


def e4_relay(ap, guard='default'):
    import tests.unit.test_niche_e4_corrected_relay_oracle as T
    N, dx = 1536, 7e-6

    def go():
        x = (np.arange(N) - N / 2) * dx
        X, Y = np.meshgrid(x, x)
        env0 = np.exp(-(X ** 2 + Y ** 2) / T._W0 ** 2).astype(np.complex128)
        tkw = dict(parallel_amp=False)
        ckw = dict(WARN)
        if guard is None:
            tkw['fit_radius_beam_factor'] = None
            tkw['on_poly_fit_residual'] = 'ignore'
            ckw['on_multi_congruence'] = 'warn'
        return la.propagate_traced_carrier_chain(env0, T._groups(ap), T._WL, dx, r_in=np.inf, ray_subsample=4,
                                                 n_workers=1, traced_kwargs=tkw, final_distance=0.0, **ckw)
    return go, 'sphere'


CASES = {
    'triplet_w1.6_ap1.2_1310': lambda: p2_triplet(1.31e-6),
    'triplet_w1.6_ap1.2_633': lambda: p2_triplet(0.633e-6),
    'e4_4mm': lambda: e4_relay(4e-3),
    'e4_10mm': lambda: e4_relay(10e-3),
    'e4_10mm_unguarded': lambda: e4_relay(10e-3, guard=None),
    'relay_w2_ap1.2_1310': lambda: p2_relay(1.2, 1.31e-6),
    'relay_w2_ap2.5_1310': lambda: p2_relay(2.5, 1.31e-6),
    'relay_w2_ap2.5_1310_unguarded': lambda: p2_relay(2.5, 1.31e-6, guard=None),
    'relay_w2_ap1.2_633': lambda: p2_relay(1.2, 0.633e-6),
    'd1_scalar_arm': d1_scalar,
    'd5_parabola_512': lambda: d5(512, 2, 'parabola', {'carrier_reference': 'parabola'}),
    'd5_parabola_1024': lambda: d5(1024, 4, 'parabola', {'carrier_reference': 'parabola'}),
    # the same stand-in on its shipped (sphere-frame) defaults: a long slow leg the guard does not refuse
    'd5_sphere_1024': lambda: d5(1024, 4, 'defaults', {}),
    'p_c3_fixture': lambda: p_fixture(256, 60e-6, 4.5e-3, (20e-3, 10e-3), 8e-3),
    'p_b4_fixture_phasor': lambda: p_fixture(256, 60e-6, 4.5e-3, (20e-3, 10e-3), 8e-3, remap='phasor'),
    'p_ordinary_relay': lambda: p_fixture(256, 10.24e-3 / 256, 3.0e-3, (20e-3, 15e-3), 5e-3),
}
# B: the fine-grid twins (same extent, 4x the samples) of the spread-refused coarse fixtures
FINE = {
    'p_c3_fixture': lambda: p_fixture(1024, 15e-6, 4.5e-3, (20e-3, 10e-3), 8e-3),
    'p_b4_fixture_phasor': lambda: p_fixture(1024, 15e-6, 4.5e-3, (20e-3, 10e-3), 8e-3, remap='phasor'),
    'p_ordinary_relay': lambda: p_fixture(1024, 10.24e-3 / 1024, 3.0e-3, (20e-3, 15e-3), 5e-3),
}

rows = []
for lab, build in CASES.items():
    if ONLY and lab not in ONLY:
        continue
    t0 = time.perf_counter()
    go, frame = build()
    try:
        legs, caps = run_capture(go)
    except Exception as e:  # noqa: BLE001
        print('%s: chain raised %s: %s' % (lab, type(e).__name__, str(e)[:300]), flush=True)
        rows.append(dict(case=lab, error='%s: %s' % (type(e).__name__, str(e)[:300])))
        continue
    fine = None
    for i, (rec, (env, dx, wl)) in enumerate(zip(legs, caps)):
        if (rec.get('verdict_q_eff') != 'refuse' and rec.get('verdict_spread') != 'refuse'
                and not (MEASURE_ALL_Q and _num(rec.get('q_eff')) > MEASURE_ALL_Q)):
            continue
        if rec.get('route') == 'paraxial focus readout':
            continue
        extra = {}
        if UPSAMPLE > 1:
            env, dx = fourier_upsample(env, UPSAMPLE), dx / UPSAMPLE
            extra['upsampled'] = UPSAMPLE
            extra['frac_upsampled'] = float(_orig_spread(env, dx, wl)[1])
            extra['n_walk_upsampled'] = float(abs(rec['z_eff']) * wl / (4 * dx * dx))
        m = measure(env, dx, wl, rec, frame)
        if rec.get('verdict_spread') == 'refuse' and lab in FINE and 'skipped' not in m:
            if fine is None:
                fine = run_capture(FINE[lab]()[0])
            flegs, fcaps = fine
            fenv, fdx, _ = fcaps[i]
            frec = flegs[i]
            j = int(round(dx / fdx))
            ok = (abs(j * fdx - dx) < 1e-9 * dx and fenv.shape[-1] == j * env.shape[-1]
                  and abs(frec['R_in'] - rec['R_in']) < 1e-6 * abs(rec['R_in']))
            extra['fine'] = dict(j=j, aligned=bool(ok), frac_fine=frec['env_nyq_frac'], R_fine_mm=frec['R_in'] * 1e3)
            if ok:
                # input difference at the coarse samples
                ec = env
                ef = fenv[::j, ::j]
                cc = np.vdot(ef.ravel(), ec.ravel()) / np.vdot(ef.ravel(), ef.ravel())
                extra['fine']['input_field_relL2'] = float(np.linalg.norm(ec - cc * ef) / np.linalg.norm(cc * ef))
                Fs, dxs, Ro = step_leg(env, rec['R_in'], rec['z'], wl, dx, frame)
                Fe, dxe, _ = exact_leg(fenv, frec['R_in'], frec['z'], wl, fdx, frame)
                Fe = Fe[::j, ::j]
                n = Fs.shape[-1]
                xo = (np.arange(n) - n // 2) * dxs
                ro = np.hypot(xo[None, :], xo[:, None])
                c = G.compare(Fs, Fe, ro, dxs)
                extra['fine'].update({k: c[k] for k in ('field_relL2', 'intensity_relL2', 'dEE_points_max',
                                                        'wing_rel_L1', 'core_rel_L1', 'r_m30dB_um',
                                                        'r_m45dB_um')})
                extra['fine']['dx_match'] = bool(abs(dxe * j - dxs) < 1e-9 * dxs)
        th_rms = theta_rms(env, dx, wl)
        extra['theta_rms'] = th_rms
        extra['q_eff_rms'] = float(2 * np.pi / wl * abs(rec['z_eff']) * rec['gap_na'] ** 2 * th_rms ** 2)
        for pc in (0.99, 0.95):
            th_p = theta_pct(env, dx, wl, pc)
            extra['theta_%g' % (pc * 100)] = th_p
            extra['q_eff_%g' % (pc * 100)] = float(2 * np.pi / wl * abs(rec['z_eff']) * rec['gap_na'] ** 2 * th_p ** 2)
        row = summarise(lab, rec, m, extra)
        rows.append(row)
        print('%-28s %-26s Q_eff %.4f (law %.2f%%) frac %.3f N_w %.3g F %s | step vs exact: field %s int %s dEE %s '
              'wing %s%s' % (
                  lab, rec['where'][:26], rec['q_eff'], 20 * rec['q_eff'], rec['env_nyq_frac'], rec['n_walk'],
                  '%.3f' % rec['spread_F'] if rec.get('spread_F') else '-',
                  '%.4f' % m['field_relL2'] if 'field_relL2' in m else m.get('skipped'),
                  '%.1e' % m['intensity_relL2'] if 'intensity_relL2' in m else '-',
                  '%.4f' % m['dEE_points_max'] if 'dEE_points_max' in m else '-',
                  '%.4f' % m['wing_rel_L1'] if 'wing_rel_L1' in m else '-',
                  (' | FINE-INPUT ref: field %.4f int %.1e wing %.4f (input diff %.4f, frac fine %.3f)' % (
                      extra['fine']['field_relL2'], extra['fine']['intensity_relL2'], extra['fine']['wing_rel_L1'],
                      extra['fine']['input_field_relL2'], extra['fine']['frac_fine'])
                   if extra.get('fine', {}).get('field_relL2') is not None else
                   (' | fine: %s' % extra['fine'] if extra.get('fine') else ''))), flush=True)
    print('   (%s: %.1f s)' % (lab, time.perf_counter() - t0), flush=True)
    with open(OUT, 'w') as fh:
        json.dump(rows, fh, indent=1, default=str)
