"""Which Maslov output is closer to the truth on a chart whose input is NOT
dark at its grid edge: the chart of tests/unit/test_niche_audit_eh1_maslov_
upsample.py (a weak symmetric singlet, N = 96, dx = 5 um, a Gaussian input
of radius 0.15 mm, 0.077 of its peak at the grid edge, quadrature, output
sub-sampling 1).

The reference is the same call with the same analytic input on a window
wide enough that the input is below 1e-6 of its peak at the edge (N = 256,
1.2e-8), cropped to the original output region.  Run this script once per
tree (each in a fresh process); it writes the narrow and the wide output
of that tree to OUT_NPZ.  ``compare`` then scores each tree's narrow output
against the wide references: relative L2 and power ratio over the original
region, and central-row cuts.

usage: python measure_maslov_input_window.py run OUT_NPZ      (cwd = tree)
       python measure_maslov_input_window.py compare OUT_JSON A.npz B.npz
"""
import inspect
import json
import os
import sys
import warnings

import numpy as np

LAM = 632.8e-9
DX = 5e-6
W = 0.15e-3
N_NARROW, N_WIDE = 96, 256


def _presc(R=2000e-3, ap=1.6e-3):
    return {
        'name': 'weak-symmetric', 'aperture_diameter': ap,
        'surfaces': [
            {'radius': R, 'conic': 0.0, 'glass_before': 'air',
             'glass_after': 'N-BK7', 'semi_diameter': ap / 2},
            {'radius': -R, 'conic': 0.0, 'glass_before': 'N-BK7',
             'glass_after': 'air', 'semi_diameter': ap / 2},
        ],
        'thicknesses': [1.5e-3],
    }


def _run(la, n):
    x = (np.arange(n) - n / 2) * DX
    X, Y = np.meshgrid(x, x)
    E = np.exp(-(X ** 2 + Y ** 2) / W ** 2).astype(np.complex128)
    kw = dict(prescription=_presc(), wavelength=LAM, dx=DX,
              integration_method='quadrature', ray_field_samples=12,
              ray_pupil_samples=12, poly_order=4, n_v2=16,
              normalize_output='none', verbose=False, output_subsample=1)
    if 'on_resample' in inspect.signature(la.apply_real_lens_maslov).parameters:
        kw['on_resample'] = 'ignore'
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return np.asarray(la.apply_real_lens_maslov(E, **kw))


def run(out_npz):
    sys.path.insert(0, os.getcwd())
    import lumenairy as la
    narrow = _run(la, N_NARROW)
    wide = _run(la, N_WIDE)
    np.savez(out_npz, narrow=narrow, wide=wide)
    print('wrote', out_npz, 'from', la.__file__)


def compare(out_json, a_npz, b_npz):
    A, B = np.load(a_npz), np.load(b_npz)
    o = (N_WIDE - N_NARROW) // 2
    res = {}
    refs = {'wide_' + k: v['wide'][o:o + N_NARROW, o:o + N_NARROW]
            for k, v in (('A', A), ('B', B))}
    res['wide_A_vs_wide_B_rel_l2'] = float(
        np.linalg.norm(refs['wide_A'] - refs['wide_B'])
        / np.linalg.norm(refs['wide_B']))
    for name, V in (('A', A), ('B', B)):
        nar = V['narrow']
        for rk, ref in refs.items():
            res[f'{name}_narrow_vs_{rk}'] = {
                'rel_l2': float(np.linalg.norm(nar - ref)
                                / np.linalg.norm(ref)),
                'power_ratio': float(np.sum(np.abs(nar) ** 2)
                                     / np.sum(np.abs(ref) ** 2)),
                'max_err_over_peak': float(np.abs(nar - ref).max()
                                           / np.abs(ref).max())}
        res[f'{name}_cut_abs'] = np.abs(nar[N_NARROW // 2]).tolist()
    res['ref_cut_abs'] = np.abs(refs['wide_B'][N_NARROW // 2]).tolist()
    res['A'], res['B'] = os.path.basename(a_npz), os.path.basename(b_npz)
    with open(out_json, 'w', encoding='ascii') as f:
        json.dump(res, f, indent=1)
    for k, v in res.items():
        if not k.endswith('cut_abs'):
            print(k, v)


if __name__ == '__main__':
    if sys.argv[1] == 'run':
        run(sys.argv[2])
    else:
        compare(sys.argv[2], sys.argv[3], sys.argv[4])
