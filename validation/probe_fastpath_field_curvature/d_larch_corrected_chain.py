"""Design larch, corrected setup (substrate as a real slab, chosen W0): one
single-emitter production chain from the worktree's setup copies
(validation/repro_traced_carrier_larch_plate, switches D_LARCH_SUBSTRATE /
D_LARCH_W0_UM) on THIS tree's library, with the fine tile (1024 x 0.2 um)
CENTRED ON THE SPOT (the exact chief-ray landing on the slab's exit face) so
every case has room for a 20 um radius and the 80 um normalisation.
Production study83d settings otherwise (boxB/env_se_prod_e.cmd: DOWN 2, C6 on,
spline call 5, stop radius 9.722 mm at the DOE plane, no recentring, Z1 10 mm,
own carriers; chain A launched in the tracking frame).

usage: python d_larch_corrected_chain.py run <ix> <iy> <mx> <my> <root>
  env: D_LARCH_W0_UM (default 4), D_LARCH_SUBSTRATE (fold|plate, default fold),
       D_LARCH_SE_STOP_PLANE (doe|pupil), D_LARCH_SE_TAPER (none|doe)
  writes <root>/se_w<W0>/tiles_spot_<substrate>/t_e<ix><iy>_<tag>.npz
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.abspath(os.path.join(HERE, '..', '..'))
SETUP = os.path.join(TREE, 'validation', 'repro_traced_carrier_larch_plate')


def run(ix, iy, mx, my, root):
    import numpy as np
    w0 = float(os.environ.get('D_LARCH_W0_UM', '4'))
    sub = os.environ.get('D_LARCH_SUBSTRATE', 'fold')
    wtag = ('w%.2f' % w0).replace('.', 'p')
    se = os.path.join(root, 'se_' + wtag).replace(os.sep, '/')
    os.environ.update({'MPLBACKEND': 'Agg', 'D_LARCH_Z1_MM': '10', 'D_LARCH_SE_DOWN': '2', 'D_LARCH_C6': 'on',
                       'D_LARCH_SE_SPLINE_CALLS': '5', 'D_LARCH_SE_RECENTRE': '0', 'D_LARCH_SE_STOP_MM': '9.722',
                       'D_LARCH_SE_NO': '1024', 'D_LARCH_SE_DXO_UM': '0.2', 'D_LARCH_SE_DIR': se,
                       'D_LARCH_SE_CHAINA': 'chainA_fix' + ('' if abs(w0 - 4) < 1e-12 else '_' + wtag),
                       'D_LARCH_LT_FLAGS': '{}'})
    os.environ.setdefault('D_LARCH_CACHE_DIR', os.path.join(root, 'cache').replace(os.sep, '/'))
    # DIAGNOSTIC overrides of the production settings (JSON of env names -> values), and a tile-folder tag
    import json as _json
    os.environ.update({k: str(v) for k, v in _json.loads(os.environ.get('D_LARCHCC_OVERRIDES', '{}')).items()})
    sys.path.insert(0, TREE)
    import lumenairy  # noqa: F401  -- this tree, before the setup's path edits
    assert os.path.dirname(lumenairy.__file__).startswith(TREE), lumenairy.__file__
    os.chdir(SETUP)
    sys.path.insert(1, SETUP)
    import superpose_larch as S
    assert os.path.dirname(os.path.abspath(S.C.__file__)) == SETUP, S.C.__file__
    assert S.SUBSTRATE == sub and abs(S.C.W0 - w0 * 1e-6) < 1e-15
    # exact chief-ray landing on the slab's exit face (every post-DOE group as glass)
    from lumenairy.raytrace import trace
    from lumenairy.raytrace.trace import _make_bundle
    if (ix, iy) == (-1, -1):
        xd, yd, Le, Me = S.doe_axis_ray(0.0, 0.0)
    else:
        xd, yd, Le, Me = S.doe_axis_ray(S.OFFS[ix], S.OFFS[iy])
    L = Le + mx * S.C.LAM / S.PERIOD
    M = Me + my * S.C.LAM / S.PERIOD
    b = _make_bundle([xd], [yd], [L], [M], S.C.LAM)
    r = trace(b, S.C.post_surfaces(S.POST, trailing=S.C.ZMX_RESIDUAL_AFTER_SUBSTRATE), S.C.LAM).image_rays
    land = (float(r.x[0]), float(r.y[0]))
    orig = S.frame_centre

    def centred(mx_, my_, pitch):
        if (mx_, my_) == (mx, my) and abs(pitch - S.DXO) < 1e-15:
            return (np.sign(land[0]) * round(abs(land[0]) / pitch) * pitch,
                    np.sign(land[1]) * round(abs(land[1]) / pitch) * pitch)
        return orig(mx_, my_, pitch)
    S.frame_centre = centred
    print(f'[corr] e{ix}{iy} ({mx},{my}) W0 {w0} um substrate {sub}: landing ({land[0]*1e3:+.6f}, '
          f'{land[1]*1e3:+.6f}) mm; lumenairy {os.path.dirname(lumenairy.__file__)}', flush=True)
    tag = sub + ('_pupilstop' if S.STOP_PLANE == 'pupil' else '') + ('_taper' if S.TAPER == 'doe' else '')
    tag += os.environ.get('D_LARCHCC_TAG', '')
    S.run_chain(ix, iy, mx, my, os.path.join(se, 'tiles_spot_' + tag), 'spot_' + tag)


if __name__ == '__main__':
    if sys.argv[1] != 'run':
        raise SystemExit(__doc__)
    ix, iy, mx, my = (int(v) for v in sys.argv[2:6])
    run(ix, iy, mx, my, sys.argv[6])
