"""Which library commits change the design-larch production numbers?

One production chain (the main tree's superpose_larch.py, study83d settings of
boxB/env_se_prod_e.cmd: DOWN 2, C6 on, spline call 5, stop radius 9.722 mm,
no recentring, Z1 10 mm, frame-centred fine + coarse tiles), chain A included,
run on a given library tree (a `git archive` of lumenairy/ at one commit).
The tiles of consecutive commits are then compared bit for bit.

usage: python d_larch_commit_census.py run <tree_dir> <out_root> <ix> <iy> <mx> <my>
       python d_larch_commit_census.py runcopy <tree_dir> <out_root> <ix> <iy> <mx> <my>
              (the same with the worktree's setup COPY, validation/repro_traced_carrier_larch_plate,
               at its defaults unless D_LARCH_SUBSTRATE / D_LARCH_W0_UM are set)
       python d_larch_commit_census.py compare <out_root> <hash1,hash2,...> <case_tag>
"""
import json
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
MAIN = os.path.abspath(os.path.join(WT, '..', 'Lumenairy', 'validation', 'repro_traced_carrier_larch'))


def run(tree, root, ix, iy, mx, my, runner_dir=None):
    os.environ.update({'MPLBACKEND': 'Agg', 'D_LARCH_Z1_MM': '10', 'D_LARCH_SE_DOWN': '2', 'D_LARCH_C6': 'on',
                       'D_LARCH_SE_SPLINE_CALLS': '5', 'D_LARCH_SE_RECENTRE': '0', 'D_LARCH_SE_STOP_MM': '9.722',
                       'D_LARCH_SE_DIR': os.path.join(root, 'se').replace(os.sep, '/'),
                       'D_LARCH_CACHE_DIR': os.path.join(root, 'cache').replace(os.sep, '/'),
                       'D_LARCH_SE_CHAINA': 'chainA_e%s%s' % (ix, iy), 'D_LARCH_LT_FLAGS': '{}'})
    os.makedirs(os.environ['D_LARCH_SE_DIR'], exist_ok=True)
    os.makedirs(os.environ['D_LARCH_CACHE_DIR'], exist_ok=True)
    os.environ['LUMENAIRY_ROOT'] = os.path.abspath(tree)   # lens_design_study_sim's library check
    sys.path.insert(0, tree)
    import lumenairy
    assert os.path.abspath(lumenairy.__file__).lower().startswith(os.path.abspath(tree).lower()), lumenairy.__file__
    rd = runner_dir or MAIN
    if runner_dir:
        os.environ['D_LARCH_LIB_TREE'] = tree          # the setup copy honours it (and checks it)
        os.environ.setdefault('D_LARCH_SUBSTRATE', 'fold')
        os.environ.setdefault('D_LARCH_W0_UM', '4')
    os.chdir(rd)
    sys.path.insert(1, rd)
    sys.argv = ['superpose_larch.py', 'one', ix, iy, mx, my, 'census']
    runpy.run_path(os.path.join(rd, 'superpose_larch.py'), run_name='__main__')


def compare(root, hashes, case):
    import numpy as np
    prev = None
    out = []
    for h in hashes:
        fn = os.path.join(root, h, 'se', 'tiles_census', case + '.npz')
        if not os.path.exists(fn):
            out.append(dict(commit=h, missing=True))
            print(h, 'MISSING')
            prev = None
            continue
        d = np.load(fn)
        F = np.asarray(d['fine'], complex)
        if prev is None:
            rec = dict(commit=h, vs_previous=None)
        else:
            same = bool(np.array_equal(d['fine'], prev[1]))
            rel = float(np.linalg.norm(F - prev[0]) / np.linalg.norm(prev[0]))
            rec = dict(commit=h, bit_identical_to_previous=same, rel_l2_vs_previous=rel)
        out.append(rec)
        print(json.dumps(rec))
        prev = (F, np.asarray(d['fine']))
    json.dump(out, open(os.path.join(root, 'census_%s.json' % case), 'w'), indent=1)


if __name__ == '__main__':
    if sys.argv[1] == 'run':
        run(sys.argv[2], sys.argv[3], *sys.argv[4:8])
    elif sys.argv[1] == 'runcopy':
        run(sys.argv[2], sys.argv[3], *sys.argv[4:8],
            runner_dir=os.path.join(os.path.abspath(os.path.join(HERE, '..')), 'repro_traced_carrier_larch_plate'))
    elif sys.argv[1] == 'compare':
        compare(sys.argv[2], sys.argv[3].split(','), sys.argv[4])
    else:
        raise SystemExit(__doc__)
