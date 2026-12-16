"""Where the stationary-phase Maslov element's power excess comes from, on
the energy-bound fixture of tests/unit/test_propagation_invariants.py (the
f ~ 30 mm N-BK7 biconvex, w = 0.47 mm, span 2.6 mm, rescaling off).

  a  the input read alone: the element's read at the ray entrance points
     against the analytic Gaussian at the same points (power ratio and
     relative L2 over every read the call makes);
  b  the same call with the read replaced by the analytic Gaussian (a
     probe-side swap of the reader, not library code): the integrator's own
     output power P;
  c  P of the unmodified call at N = 256 and N = 512.

The excess P - 1 is the integrator's when |P_b - P_head| < 1e-6.

usage: python measure_maslov_sp_power.py [OUT_JSON]   (cwd = the tree)
"""
import json
import os
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, ROOT)

import lumenairy as la  # noqa: E402
import lumenairy.elements.lenses_maslov as LM  # noqa: E402
from tests.support import propagation_invariants as PI  # noqa: E402

LAM = PI.LAM


def run(N, swap=None, log=None):
    cs = PI.make_cases()['ss']
    dx = cs['span'] / N
    w = cs['w']
    E = PI.gauss(N, dx, w)
    orig = LM._maslov_input_reader

    def reader(Ein, dx_, dy_, wl, carrier, r_ent, on_resample, xp):
        lib = orig(Ein, dx_, dy_, wl, carrier, r_ent, on_resample, xp)
        r2 = None if r_ent is None else float(r_ent) ** 2

        def exact(sx, sy):
            v = np.exp(-(sx * sx + sy * sy) / w ** 2) + 0j
            if r2 is not None:
                v = np.where(sx * sx + sy * sy <= r2, v, 0.0)
            return v

        def read(sx, sy):
            got = lib(sx, sy)
            ex = exact(np.asarray(sx), np.asarray(sy))
            if log is not None:
                log['p_read'] += float(np.sum(np.abs(got) ** 2))
                log['p_exact'] += float(np.sum(np.abs(ex) ** 2))
                log['e2'] += float(np.sum(np.abs(got - ex) ** 2))
                log['calls'] += 1
                log['points'] += int(np.size(ex))
            return ex.astype(Ein.dtype) if swap == 'exact' else got
        return read
    LM._maslov_input_reader = reader
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            out = la.apply_real_lens_maslov(
                E, prescription=cs['presc'], wavelength=LAM, dx=dx,
                integration_method='stationary_phase',
                normalize_output='none')
    finally:
        LM._maslov_input_reader = orig
    return PI.power(np.asarray(out), dx) / PI.power(E, dx)


def main(out_json):
    res = {}
    for N in (256, 512):
        log = {'p_read': 0.0, 'p_exact': 0.0, 'e2': 0.0, 'calls': 0,
               'points': 0}
        p_head = run(N, log=log)
        p_exact = run(N, swap='exact')
        res[N] = {'P_head': p_head, 'P_exact_read': p_exact,
                  'P_head_minus_P_exact_read': p_head - p_exact,
                  'read_power_ratio': log['p_read'] / log['p_exact'],
                  'read_rel_l2': float(np.sqrt(log['e2'] / log['p_exact'])),
                  'read_calls': log['calls'], 'read_points': log['points']}
        print('N %d: P head %.9f, P with the exact read %.9f (diff %.2e); '
              'read power ratio %.9f, read relL2 %.2e over %d points'
              % (N, p_head, p_exact, p_head - p_exact,
                 res[N]['read_power_ratio'], res[N]['read_rel_l2'],
                 log['points']), flush=True)
    with open(out_json, 'w', encoding='ascii') as f:
        json.dump(res, f, indent=1)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else
         os.path.join(HERE, 'results_maslov_sp_power.json'))
