"""GAP-FOCUS item 3: where the exact sphere-frame leg parts from the present step on the design-larch chain.

Runs the FROZEN study83e runner's 'one' mode (cwd = frozen setup folder, production env called, D_LARCH_LIB_TREE /
LUMENAIRY_ROOT = this branch) with CHAIN_EXACT_SPHERE_LEG on, but every exact leg is SPIED: both the exact leg
and the present step (the chain's default collins leg) are computed on the same input, compared, logged,
and the PRESENT result is returned -- so every later leg sees production-identical inputs.  Each record: the call
site (chain A or the main chain, from the stack), R, z, m, dx, N, dtype, the envelope's support radius and
spread, the exact leg's fine grid, power in / out of both, and the field rel L2 between the two outputs raw and
after the best complex constant.

usage: python gapf_leg_compare.py <out.json> ix iy mx my label
"""
import json
import os
import sys
import traceback

import numpy as np

FROZEN = os.getcwd()
sys.path.insert(0, os.environ['D_LARCH_LIB_TREE'])
import lumenairy  # noqa: E402
import lumenairy.propagators.carrier as CR  # noqa: E402

CR.CHAIN_EXACT_SPHERE_LEG = True
_orig = CR._exact_sphere_leg
LOG = []


def spy(env, R, z, wavelength, dx, *a, **k):
    env = np.asarray(env)
    stack = [f.name for f in traceback.extract_stack()[-12:]]
    eo, Ro, dxo, info = _orig(env, R, z, wavelength, dx, *a, **k)
    # the PRODUCTION step: the chain's default transport is collins
    pr = CR._collins_carrier_leg(env, R, z, wavelength, dx, dx, gap_kernel='auto', tilt=(0.0, 0.0),
                                 on_collins_sampling='warn', fn='gapf_leg_compare', diag=None, mft_method=None)
    po, Rp, dxp = np.asarray(pr.env), pr.R, pr.dx
    rec = dict(n=len(LOG), stack=stack[-6:], R=float(R), z=float(z), m=float((R + z) / R), dx=float(dx),
               N=int(env.shape[-1]), shape=list(env.shape), dtype=str(env.dtype), info={kk: (float(v) if np.isscalar(v) else v)
                                                                                         for kk, v in info.items()},
               R_out_exact=float(Ro), R_out_present=float(Rp) if np.isscalar(Rp) else str(Rp),
               dx_out_exact=float(dxo), dx_out_present=float(dxp) if np.isscalar(dxp) else str(dxp),
               P_in=float(np.sum(np.abs(env) ** 2)), P_exact=float(np.sum(np.abs(eo) ** 2)),
               P_present=float(np.sum(np.abs(po) ** 2)))
    if eo.shape == po.shape:
        rec['relL2_raw'] = float(np.linalg.norm(eo - po) / np.linalg.norm(po))
        c = np.vdot(po, eo) / np.vdot(po, po)
        rec['relL2_after_constant'] = float(np.linalg.norm(eo - c * po) / np.linalg.norm(eo))
        rec['constant'] = [float(abs(c)), float(np.angle(c))]
        Ie, Ip = np.abs(eo) ** 2, np.abs(po) ** 2
        rec['intensity_relL2'] = float(np.linalg.norm(Ie / Ie.sum() - Ip / Ip.sum()) / np.linalg.norm(Ip / Ip.sum()))
        # where the power sits: fraction of each output's power in the outer 20 % of the grid
        n = po.shape[-1]
        i = np.abs(np.arange(n) - n // 2)
        edge = (i[None, :] > 0.4 * n) | (i[:, None] > 0.4 * n)
        rec['outer20_exact'] = float(Ie[edge].sum() / Ie.sum())
        rec['outer20_present'] = float(Ip[edge].sum() / Ip.sum())
    LOG.append(rec)
    print('[leg %d] %s R %.5g m z %.5g m m %.4f dx %.3g um N %d -> relL2 %.3e (after const %.3e) int %.3e P %.4g/%.4g/%.4g  %s'
          % (rec['n'], '>'.join(stack[-4:-1]), R, z, rec['m'], dx * 1e6, rec['N'], rec.get('relL2_raw', -1),
             rec.get('relL2_after_constant', -1), rec.get('intensity_relL2', -1), rec['P_in'], rec['P_exact'],
             rec['P_present'], {kk: round(v, 4) if isinstance(v, float) else v for kk, v in rec['info'].items()}), flush=True)
    return po, Rp, dxp, info


CR._exact_sphere_leg = spy
print('[leg_compare] lumenairy', lumenairy.__file__, flush=True)
sys.path.insert(1, FROZEN)
import superpose_larch as S  # noqa: E402
out = sys.argv[1]
sys.argv = ['superpose_larch.py', 'one'] + sys.argv[2:]
try:
    S.main()
finally:
    json.dump(LOG, open(out, 'w'), indent=1, default=str)
