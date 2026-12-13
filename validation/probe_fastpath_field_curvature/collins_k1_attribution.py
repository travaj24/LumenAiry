"""Which branch change moves the Collins readout K1 on the WP-B4 / VERIFY-C3
relay fixtures?  Runs the two fixtures the failing tests use with
remap_interp 'field' / 'phasor' crossed with the polynomial-fit residual guard
'spline' / 'off', and prints the published K1, route, and whether the guard
fired.

usage: python collins_k1_attribution.py   (run from the worktree root)
"""
import sys
import warnings

import numpy as np

sys.path.insert(0, '.')
import lumenairy  # noqa: E402
import lumenairy.elements._lens_traced as LT  # noqa: E402
import lumenairy.propagators.carrier as C  # noqa: E402
from tests.unit.test_audit2609_b4_collins_transport import (  # noqa: E402
    _CHAIN_TKW, _chain_fixture, _gauss_env)

assert lumenairy.__file__.replace('\\', '/').find('Lumenairy_wt/dbg_fastpath') > 0, lumenairy.__file__

LAM = 1.31e-6


def run(label, n, fd, ray_subsample, base_kw, interp, action):
    env0, dx0, r_in, groups = _chain_fixture()
    dx = dx0 * env0.shape[0] / n
    old = LT.POLY_FIT_RESIDUAL_ACTION
    LT.POLY_FIT_RESIDUAL_ACTION = action
    tkw = dict(_CHAIN_TKW, remap_interp=interp)
    try:
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter('always')
            res = C.propagate_traced_carrier_chain(
                _gauss_env(n, dx, 4.5e-3), groups, LAM, dx, r_in=r_in,
                ray_subsample=ray_subsample, n_workers=1, traced_kwargs=tkw,
                final_distance=fd, transport='collins', final_leg='paraxial',
                focus_readout=dict(dx_out=0.5e-6, N_out=64), **base_kw)
    finally:
        LT.POLY_FIT_RESIDUAL_ACTION = old
    st = res.stages[-1]
    fell = sum('Falling back' in str(w.message) for w in wl)
    pfw = [str(w.message)[:420] for w in wl if 'polynomial ray-map fit misses' in str(w.message)]
    print(f"{label:10s} interp={interp:6s} guard={action:6s}: K1={st.get('readout_route_k1')!r} "
          f"route={st.get('readout_route')!r} guard-fallbacks={fell} P={float(np.sum(np.abs(np.asarray(res.field))**2)):.6e}",
          flush=True)
    for m in pfw[:2]:
        print('     ', m, flush=True)


def main():
    for interp in ('field', 'phasor'):
        for action in ('off',):
            run('C3 N=256', 256, 8e-3, 16, {}, interp, action)
    for interp in ('field', 'phasor'):
        for action in ('off',):
            run('B4 N=1024', 1024, 46e-3, 16, {}, interp, action)


if __name__ == '__main__':
    main()
