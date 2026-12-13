"""Per-group split of design larch's e33 order (0,0) acceptance chain.

Runs the production acceptance chain (superpose_larch.run_chain, study83d
environment, library = the FROZEN acceptance tree dbg_fastpath_acc) with every
traced element call (chain A's groups, the order chain's groups, the fine
re-trace) intercepted.

mode 'split'  -- each call returns the traced output unchanged (so the tile
                 reproduces the acceptance tile), and is compared with a WAVE
                 hand-off of ITS OWN input: apply_real_lens surface by surface
                 (tangent_facet screens, exact angular spectrum in every glass
                 and air gap of the group, so in-glass diffraction is IN), on
                 a fine axis-centred grid that samples the FULL field:
                   input  : u = E_in exp(-i k W_carrier) on the call's grid
                            (W from the call's own carrier, so u is the chain's
                            smooth envelope), Fourier-interpolated to the fine
                            pitch, re-chirped with W evaluated there;
                   output : both outputs de-chirped by one exact sphere + tilt
                            fitted to the wave output's phase, the traced one
                            Fourier-interpolated to the fine grid;
                 scored by field and intensity rel L2 (one complex scale
                 removed) and the azimuthal mean of |difference|^2 in dB re the
                 peak, at r / w = 0 ... 3 about the beam centre.
mode 'tfchain' -- each call returns the WAVE output instead (Fourier-cropped
                 back to the call's grid and re-chirped), so the tile is the
                 end-to-end chain with diffraction-inclusive elements.  A call
                 whose full field cannot be sampled within the fine-grid cap
                 keeps the traced output (logged).

Also per call: the estimate t / (2 n z_R) per glass, z_R = pi w^2 / lambda of
the call's input beam.

usage: python d_larch_group_split.py <mode split|tfchain> <out_root> [nf_cap]
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
WT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
TREE = os.path.join(WT, 'dbg_fastpath_acc')
MAIN = os.path.abspath(os.path.join(WT, '..', 'Lumenairy', 'validation', 'repro_traced_carrier_larch'))
MODE = sys.argv[1]
ROOT = os.path.abspath(sys.argv[2])
NF_CAP = int(sys.argv[3]) if len(sys.argv) > 3 else 12288
os.environ.update({'MPLBACKEND': 'Agg', 'D_LARCH_Z1_MM': '10', 'D_LARCH_SE_DOWN': '2', 'D_LARCH_C6': 'on',
                   'D_LARCH_SE_SPLINE_CALLS': '5', 'D_LARCH_SE_RECENTRE': '1', 'D_LARCH_SE_STOP_MM': '9.722',
                   'D_LARCH_SE_DIR': os.path.join(ROOT, 'se_' + MODE).replace('\\', '/'),
                   'D_LARCH_CACHE_DIR': os.path.join(ROOT, 'cache_' + MODE).replace('\\', '/'),
                   'D_LARCH_LT_FLAGS': '{}'})
os.makedirs(os.environ['D_LARCH_SE_DIR'], exist_ok=True)
os.makedirs(os.environ['D_LARCH_CACHE_DIR'], exist_ok=True)
sys.path.insert(0, TREE)
import numpy as np  # noqa: E402, I001
import lumenairy as la  # noqa: E402
assert os.path.dirname(la.__file__).startswith(TREE), la.__file__
import lumenairy.elements as ELM  # noqa: E402
import lumenairy.elements._lens_traced as LT  # noqa: E402
import lumenairy.propagators.carrier as CM  # noqa: E402

os.chdir(MAIN)
sys.path.insert(1, MAIN)
import superpose_larch as S  # noqa: E402

LOG = open(os.path.join(ROOT, f'split_{MODE}.log'), 'a')


def say(*a):
    s = ' '.join(str(v) for v in a)
    print(s, flush=True)
    LOG.write(s + '\n')
    LOG.flush()


def upsample(u, m):
    """Fourier interpolation of samples at x0 + i dx to x0 + j dx/m."""
    if m == 1:
        return u.copy()
    n0, n1 = u.shape
    U = np.fft.fftshift(np.fft.fft2(u))
    P = np.zeros((n0 * m, n1 * m), complex)
    a0, a1 = (n0 * m - n0) // 2, (n1 * m - n1) // 2
    P[a0:a0 + n0, a1:a1 + n1] = U
    return np.fft.ifft2(np.fft.ifftshift(P)) * (m * m)


def downsample(uf, m):
    if m == 1:
        return uf.copy()
    N0, N1 = uf.shape
    n0, n1 = N0 // m, N1 // m
    U = np.fft.fftshift(np.fft.fft2(uf))
    a0, a1 = (N0 - n0) // 2, (N1 - n1) // 2
    return np.fft.ifft2(np.fft.ifftshift(U[a0:a0 + n0, a1:a1 + n1])) / (m * m)


def moments(E, x, y):
    I = np.abs(E) ** 2
    s = I.sum()
    xb = float((I.sum(0) * x).sum() / s)
    yb = float((I.sum(1) * y).sum() / s)
    r2 = float((I * ((x[None, :] - xb) ** 2 + (y[:, None] - yb) ** 2)).sum() / s)
    return xb, yb, float(np.sqrt(2 * r2))      # 1/e^2 radius of a Gaussian = sqrt(2 <r^2>)


def max_step(u):
    a = np.abs(u)
    b = a > 1e-2 * a.max()
    sx = np.abs(np.angle(u[:, 1:] * np.conj(u[:, :-1])))[b[:, 1:] & b[:, :-1]]
    sy = np.abs(np.angle(u[1:, :] * np.conj(u[:-1, :])))[b[1:, :] & b[:-1, :]]
    return float(max(sx.max(initial=0), sy.max(initial=0)))


def sphere_fit(E, x, y, lam):
    """Exact sphere + tilt about the beam centre, fitted to E's phase (via the
    library's wrapping-safe 'auto' carrier, degree 2)."""
    X, Y = np.meshgrid(x, y)
    dx = float(x[1] - x[0])
    _W, _g, wfn = LT._compute_carrier('auto', E, lam, dx, X, Y)
    xb, yb, w = moments(E, x, y)
    a = np.abs(E)
    b = a > 0.05 * a.max()
    xs, ys = X[b] - xb, Y[b] - yb
    A = np.column_stack([np.ones(xs.size), xs, ys, xs ** 2 + ys ** 2])
    sol, *_ = np.linalg.lstsq(A, wfn(X[b], Y[b]), rcond=None)
    Rf = 1.0 / (2.0 * sol[3]) if abs(sol[3]) > 1e-12 else np.inf
    L, M = float(sol[1]), float(sol[2])

    def W(xq, yq):
        r2 = (xq - xb) ** 2 + (yq - yb) ** 2
        s = 0.0 if not np.isfinite(Rf) else np.sign(Rf) * (np.sqrt(r2 + Rf * Rf) - abs(Rf))
        return s + L * (xq - xb) + M * (yq - yb)
    return W, (xb, yb, w, Rf, L, M)


def glass_estimate(presc, w, lam):
    zR = np.pi * w * w / lam
    out = []
    surfs = presc.get('surfaces', [])
    for i, t in enumerate(presc.get('thicknesses', [])):
        g = None
        if i < len(surfs) and isinstance(surfs[i], dict):
            for key in ('glass_after', 'glass', 'material'):
                if surfs[i].get(key):
                    g = surfs[i][key]
                    break
        try:
            n = float(la.get_glass_index(g, lam)) if g else float('nan')
        except Exception:  # noqa: BLE001
            n = float('nan')
        out.append((float(t), g, n, float(t) / (2 * (n if np.isfinite(n) else 1.5) * zR)))
    return out


ORIG = ELM.apply_real_lens_traced
CALLS = []


def wave_handoff(E_in, kw, E_tr):
    lam = float(kw['wavelength'])
    k = 2 * np.pi / lam
    dx = float(kw['dx'])
    org = kw.get('origin') or (0.0, 0.0)
    if abs(org[0]) > 0 or abs(org[1]) > 0:
        return None, 'grid origin set (not supported by the wave model)'
    n = E_in.shape[0]
    xc = (np.arange(n) - n / 2) * dx
    XC, YC = np.meshgrid(xc, xc)
    car = kw.get('carrier')
    Wg, gfn, wfn = LT._compute_carrier(car, E_in, lam, dx, XC, YC)
    u = E_in * np.exp(-1j * k * Wg)
    st_in = max_step(u)
    xb, yb, w = moments(E_in, xc, xc)
    xbo, ybo, wo = moments(E_tr, xc, xc)
    H = max(abs(xb) + 3.2 * w, abs(yb) + 3.2 * w, abs(xbo) + 3.2 * wo, abs(ybo) + 3.2 * wo)
    h = int(np.ceil(H / dx))
    h = min(h, n // 2)
    # fine pitch: the steepest full-field slope over the crop, input and output
    pts = np.linspace(-h * dx, h * dx, 41)
    PX, PY = np.meshgrid(pts, pts)
    Lq, Mq = gfn(PX.ravel(), PY.ravel())
    s_in = float(np.nanmax(np.hypot(Lq, Mq)))
    R_in = car.R if hasattr(car, 'R') else float(car)
    try:
        R_out = float(CM._paraxial_group_r_out(kw['prescription'], R_in, lam))
    except Exception:  # noqa: BLE001
        R_out = np.inf
    s_out = (h * dx / abs(R_out) if np.isfinite(R_out) else 0.0) + abs(getattr(car, 'L', 0.0)) + \
        abs(getattr(car, 'M', 0.0))
    smax = max(s_in, s_out, 1e-4)
    m = int(max(1, np.ceil(dx / (lam / (2.5 * smax)))))
    Nf = 2 * h * m
    info = dict(n=n, dx=dx, w_in=w, w_out_traced=wo, centre_in=(xb, yb), crop_half=h * dx, slope_in=s_in,
                slope_out_est=s_out, R_in=R_in, R_out_paraxial=R_out, m=m, Nf=Nf,
                envelope_step_in=st_in)
    if Nf > NF_CAP:
        return info, f'fine grid {Nf} > cap {NF_CAP}'
    i0 = n // 2 - h
    usub = u[i0:i0 + 2 * h, i0:i0 + 2 * h]
    xf = (np.arange(Nf) - Nf / 2) * (dx / m)
    XF, YF = np.meshgrid(xf, xf)
    Ef = upsample(usub, m) * np.exp(1j * k * wfn(XF, YF))
    del XF, YF
    t0 = time.time()
    Eo = np.asarray(la.apply_real_lens(Ef, prescription=kw['prescription'], wavelength=lam, dx=dx / m,
                                       surface_model='tangent_facet', carrier='auto',
                                       screen_obliquity=False, on_screen_obliquity='silent'))
    info['t_wave_s'] = time.time() - t0
    del Ef
    info['P_wave_over_in'] = float(np.sum(np.abs(Eo) ** 2) * (dx / m) ** 2 /
                                   (np.sum(np.abs(E_in) ** 2) * dx * dx))
    Wo, fit = sphere_fit(Eo, xf, xf, lam)
    info['exit_fit'] = dict(xc=fit[0], yc=fit[1], w=fit[2], R=fit[3], L=fit[4], M=fit[5])
    XF, YF = np.meshgrid(xf, xf)
    uo = Eo * np.exp(-1j * k * Wo(XF, YF))
    del XF, YF, Eo
    ut = E_tr * np.exp(-1j * k * Wo(XC, YC))
    info['envelope_step_out_traced'] = max_step(ut)
    info['envelope_step_out_wave_coarse'] = max_step(downsample(uo, m))
    return (info, uo, ut, i0, h, m, xf, Wo, XC, YC, k), None


def score(uo, ut_sub_f, xf, wo, cen):
    c = np.vdot(uo, ut_sub_f) / np.vdot(uo, uo)
    ref = c * uo
    d = ut_sub_f - ref
    fe = float(np.linalg.norm(d) / np.linalg.norm(ut_sub_f))
    Io, It = np.abs(ref) ** 2, np.abs(ut_sub_f) ** 2
    ie = float(np.linalg.norm(It - Io) / np.linalg.norm(Io))
    X, Y = np.meshgrid(xf - cen[0], xf - cen[1])
    rr = np.hypot(X, Y) / wo
    pk = float(Io.max())
    prof = {}
    for r in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
        b = np.abs(rr - r) <= 0.125
        if b.any():
            prof[r] = (10 * np.log10(max(float(np.mean(np.abs(d[b]) ** 2)) / pk, 1e-30)),
                       10 * np.log10(max(float(np.mean(Io[b])) / pk, 1e-30)))
    return fe, ie, prof, c


def hook(E_in, **kw):
    idx = len(CALLS)
    name = kw['prescription'].get('name', '?')
    t0 = time.time()
    E_tr = np.asarray(ORIG(E_in, **kw))
    t_tr = time.time() - t0
    rec = dict(call=idx, name=name, t_traced_s=t_tr, ray_subsample=kw.get('ray_subsample'),
               newton_fit=kw.get('newton_fit'))
    out = E_tr
    try:
        res, why = wave_handoff(np.asarray(E_in), kw, E_tr)
        if why is not None:
            rec.update(skipped=why, info=res)
        else:
            info, uo, ut, i0, h, m, xf, Wo, XC, YC, k = res
            ut_f = upsample(ut[i0:i0 + 2 * h, i0:i0 + 2 * h], m)
            fe, ie, prof, c = score(uo, ut_f, xf, info['exit_fit']['w'],
                                    (info['exit_fit']['xc'], info['exit_fit']['yc']))
            rec.update(info=info, field_rel_l2=fe, intensity_rel_l2=ie,
                       diff_profile_dB={str(r): v for r, v in prof.items()})
            if MODE == 'tfchain':
                uc = downsample(uo * c, m)                  # the traced scale kept
                Ec = np.zeros_like(E_tr)
                Ec[i0:i0 + 2 * h, i0:i0 + 2 * h] = uc
                out = (Ec * np.exp(1j * k * Wo(XC, YC))).astype(E_tr.dtype)
                rec['returned'] = 'wave'
        rec['glass_estimate'] = glass_estimate(kw['prescription'], rec.get('info', {}).get('w_in', np.nan)
                                               if isinstance(rec.get('info'), dict) else np.nan,
                                               float(kw['wavelength']))
    except Exception as e:  # noqa: BLE001
        import traceback
        rec['error'] = f'{type(e).__name__}: {e}'
        rec['trace'] = traceback.format_exc()[-1500:]
    rec['t_total_s'] = time.time() - t0
    CALLS.append(rec)
    say(json.dumps(rec, default=lambda o: (list(o) if isinstance(o, tuple) else str(o))))
    return out


def main():
    say(f'== d_larch_group_split mode {MODE} root {ROOT} cap {NF_CAP} lib {la.__file__}')
    ELM.apply_real_lens_traced = hook
    try:
        fn = S.run_chain(3, 3, 0, 0, os.path.join(os.environ['D_LARCH_SE_DIR'], 'tiles_accept'), MODE)
    finally:
        ELM.apply_real_lens_traced = ORIG
    json.dump(CALLS, open(os.path.join(ROOT, f'split_{MODE}.json'), 'w'), indent=1,
              default=lambda o: (list(o) if isinstance(o, tuple) else str(o)))
    say('tile', fn)
    fe = [c['field_rel_l2'] for c in CALLS if 'field_rel_l2' in c]
    if fe:
        say(f'per-call field rel L2: {["%.3e" % v for v in fe]}; straight sum {sum(fe):.4e}; '
            f'quadrature {np.sqrt(sum(v * v for v in fe)):.4e}')


if __name__ == '__main__':
    main()
