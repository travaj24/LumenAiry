"""Root cause of cause (b): the relay groups S24-S25 and S26-S28 add spherical
of their own on an EXACT input (group walk).  For one group (argv), the
production call is captured from the chain, the prescription printed, and the
element is run on the exact-ray oracle's entrance field under variations,
each scored against the oracle exit field (zero-excluded phase score):
grid pitch / size, ray_subsample, decentred fit order, the stationary-phase
launch, the fit disc, remap sampling.  A neighbouring group that reads ~0
(S22-S23) can be run the same way for comparison.

usage: D_LARCHWALK_TREE=<worktree> python d_larch_group_b_probe.py <out_root> "<group name>" [c6]
       c6: variations of the stationary-phase launch's residual fit instead
       (degree cap, freeze margin, fit disc, bright fraction).
"""
import json
import os
import sys
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
GROUP = sys.argv[2]
MODE = sys.argv[3] if len(sys.argv) > 3 else 'grid'
import d_larch_group_oracle_walk as W  # noqa: E402

np = W.np
LT = __import__('lumenairy.elements._lens_traced', fromlist=['x'])


def describe(presc):
    out = [f"name {presc.get('name')}, aperture {presc.get('aperture_diameter')}"]
    for i, srf in enumerate(presc['surfaces']):
        out.append(f"  S{i}: R {srf.get('radius')!r} k {srf.get('conic')!r} asph {srf.get('aspheric_coeffs')!r} "
                   f"{srf.get('glass_before')} -> {srf.get('glass_after')}")
    out.append(f"  thicknesses {presc.get('thicknesses')}")
    return '\n'.join(out)


def main():
    planes, par = W.oracle_planes()
    names = [p[1] for p in planes]
    cap = {}
    orig = W.ELM.apply_real_lens_traced

    def hook(E, **kw):
        out = orig(E, **kw)
        nm = kw['prescription'].get('name')
        if nm == GROUP and nm not in cap:
            cap[nm] = (np.asarray(E).copy(), dict(kw))
        return out
    W.ELM.apply_real_lens_traced = hook
    try:
        W.S.run_chain(W.IX, W.IY, 0, 0, os.path.join(W.ROOT, 'se', 'tiles_bprobe'), 'bprobe')
    finally:
        W.ELM.apply_real_lens_traced = orig
    E_in, kw = cap[GROUP]
    jj = [i for i, n in enumerate(names) if n == GROUP][0]
    print(describe(kw['prescription']), flush=True)
    print('call keywords: ' + ', '.join(f'{k}={v!r}' for k, v in sorted(kw.items())
                                       if k not in ('prescription',) and not hasattr(v, 'shape')), flush=True)
    n = E_in.shape[0]
    dx = float(kw['dx'])
    org = kw.get('origin') or (0.0, 0.0)
    rows = []

    def run(label, n_=n, dx_=dx, flags=None, **over):
        xg = (np.arange(n_) - n_ / 2) * dx_ + float(org[0])
        yg = (np.arange(n_) - n_ / 2) * dx_ + float(org[1])
        Ei = W.field_on_grid(planes[jj][2], par, xg, yg)
        Eo_ref = W.field_on_grid(planes[jj][3], par, xg, yg)
        k2 = dict(kw)
        k2['dx'] = dx_
        k2.update(over)
        old = {}
        for f, v in (flags or {}).items():
            old[f] = getattr(LT, f)
            setattr(LT, f, v)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                Eo = np.asarray(orig(Ei, **k2))
        except Exception as e:  # noqa: BLE001
            print(f"{label:44s}: RAISED {type(e).__name__}: {str(e)[:120]}", flush=True)
            return
        finally:
            for f, v in old.items():
                setattr(LT, f, v)
        sc = W.score(Eo, Eo_ref, xg, yg)
        rows.append(dict(label=label, n=n_, dx=dx_, **{k: v for k, v in sc.items()}))
        print(f"{label:44s}: " + W.fmt(sc), flush=True)
    rs = int(kw.get('ray_subsample', 1) or 1)
    run(f'production (n {n}, dx {dx*1e6:.2f} um, rs {rs})')
    if MODE == 'c6':
        for deg in (4, 8, 10, 12):
            run(f'launch fit degree {deg}', flags={'_REMAP_RESID_DEGREE_CAP': deg,
                                                   '_REMAP_RESID_EIKONAL_DEGREE': deg})
        for fm in (1.0, 1.5, 2.0):
            run(f'freeze margin {fm}', flags={'_REMAP_RESID_FREEZE_MARGIN': fm})
        for fw in (1.5, 2.5):
            run(f'launch fit disc {fw} w', flags={'_REMAP_RESID_FIT_W': fw})
        for bf in (0.01, 0.2):
            run(f'bright fraction {bf}', flags={'_REMAP_RESID_BRIGHT_FRAC': bf})
        run('degree 10 + freeze margin 1.5', flags={'_REMAP_RESID_DEGREE_CAP': 10,
                                                   '_REMAP_RESID_EIKONAL_DEGREE': 10,
                                                   '_REMAP_RESID_FREEZE_MARGIN': 1.5})
        json.dump(rows, open(os.path.join(W.ROOT, 'bprobe_c6.json'), 'w'), indent=1)
        return
    run('dx / 2, same extent', n_=2 * n, dx_=dx / 2)
    run('2x extent, same dx', n_=2 * n, dx_=dx)
    run('ray_subsample 1', ray_subsample=1)
    run('ray_subsample 2x', ray_subsample=max(2, 2 * rs))
    for order in (10, 20, 24):
        run(f'decentred_fit_poly_order {order}', decentred_fit_poly_order=order)
    run('stationary-phase launch off', flags={'REMAP_STATIONARY_PHASE_LAUNCH': False})
    run('fit_radius_beam_factor 3.0', fit_radius_beam_factor=3.0)
    run('fit_radius_beam_factor None', fit_radius_beam_factor=None)
    run('inverse_map True', inverse_map=True)
    run('inverse_map False', inverse_map=False)
    json.dump(rows, open(os.path.join(W.ROOT, 'bprobe.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
