"""Re-run design larch's six study83d acceptance chains on THIS tree's library and
score them with the main tree's accept_d_larch.py (read-only use of the main
tree: the runner and the scorer are executed from there, outputs go to our own
directories).

The production environment of study83d (boxB/env_se_prod_d.cmd): relay-grid
decimation 2, C6 on, window group spline (call 5), chain-A recentre, system
stop 9.722 mm, Z1 = 10 mm.  ``arm`` selects the 12-05 C6 switches:
  on   library defaults (RESID_SLOPE_SPAN_STRIDE, C6_BEAM_FIT_DISC True)
  off  both False (their fail-before values), via D_LARCH_LT_FLAGS

usage: python accept_larch_run.py <arm on|off> <out_root> [n_parallel]
       python accept_larch_run.py one <arm> <out_root> ix iy mx my lab   (internal)
"""
import json
import os
import runpy
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.abspath(os.path.join(HERE, '..', '..'))
MAIN = os.path.abspath(os.path.join(TREE, '..', '..', 'Lumenairy', 'validation',
                                    'repro_traced_carrier_larch'))
CASES = [('-1', '-1', '0', '0', 'onaxis'), ('-1', '-1', '-2', '-4', 'onaxis'),
         ('3', '3', '0', '0', 'accept'), ('7', '7', '0', '0', 'accept'),
         ('7', '7', '-2', '-4', 'accept'), ('0', '0', '-2', '-4', 'accept')]
FLAGS = {'on': {}, 'off': {'RESID_SLOPE_SPAN_STRIDE': False, 'C6_BEAM_FIT_DISC': False}}


def env_for(arm, root):
    e = dict(os.environ)
    e.update({'MPLBACKEND': 'Agg', 'PYTHONUNBUFFERED': '1', 'PYTHONIOENCODING': 'cp1252:replace',
              'OMP_NUM_THREADS': '3', 'NUMBA_NUM_THREADS': '3', 'D_LARCH_Z1_MM': '10',
              'D_LARCH_SE_DOWN': '2', 'D_LARCH_C6': 'on', 'D_LARCH_SE_SPLINE_CALLS': '5',
              'D_LARCH_SE_RECENTRE': '1', 'D_LARCH_SE_STOP_MM': '9.722',
              'D_LARCH_SE_DIR': os.path.join(root, 'se_' + arm).replace('\\', '/'),
              'D_LARCH_CACHE_DIR': os.path.join(root, 'cache_' + arm).replace('\\', '/'),
              'D_LARCH_LT_FLAGS': json.dumps(FLAGS[arm])})
    os.makedirs(e['D_LARCH_SE_DIR'], exist_ok=True)
    os.makedirs(e['D_LARCH_CACHE_DIR'], exist_ok=True)
    return e


def one(arm, root, ix, iy, mx, my, lab):
    sys.path.insert(0, TREE)
    import lumenairy  # noqa: F401  -- this tree, cached before the runner's path edits
    assert os.path.dirname(lumenairy.__file__).startswith(TREE), lumenairy.__file__
    os.chdir(MAIN)
    sys.path.insert(1, MAIN)
    sys.argv = ['superpose_larch.py', 'one', ix, iy, mx, my, lab]
    runpy.run_path(os.path.join(MAIN, 'superpose_larch.py'), run_name='__main__')


def main():
    if sys.argv[1] == 'one':
        _, _, arm, root, ix, iy, mx, my, lab = sys.argv
        one(arm, root, ix, iy, mx, my, lab)
        return
    arm, root = sys.argv[1], os.path.abspath(sys.argv[2])
    npar = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    e = env_for(arm, root)
    logs = os.path.join(root, 'logs_' + arm)
    os.makedirs(logs, exist_ok=True)
    if len(sys.argv) > 4 and sys.argv[4] == 'score_only':
        procs, CASES_RUN = [], []
    else:
        procs, CASES_RUN = [], CASES
    for c in CASES_RUN:
        while len([p for p in procs if p.poll() is None]) >= npar:
            procs[[p.poll() is None for p in procs].index(True)].wait()
        lg = open(os.path.join(logs, 'e%s%s_%s_%s.log' % c[:4]), 'w')
        procs.append(subprocess.Popen([sys.executable, '-u', __file__, 'one', arm, root, *c],
                                      env=e, stdout=lg, stderr=subprocess.STDOUT))
        print('[accept_larch] started', arm, c, flush=True)
    for p in procs:
        p.wait()
    print('[accept_larch] chains done; codes', [p.returncode for p in procs], flush=True)
    out = os.path.join(root, 'accept_' + arm)
    # the scorer runs on the MAIN tree's library, which does not have this
    # tree's switches: the chains already ran with them, so drop them here
    e.pop('D_LARCH_LT_FLAGS', None)
    r = subprocess.run([sys.executable, '-u', os.path.join(MAIN, 'accept_d_larch.py'),
                        e['D_LARCH_SE_DIR'], out], env=e, cwd=MAIN, capture_output=True, text=True)
    open(os.path.join(root, 'accept_%s.log' % arm), 'w').write(r.stdout + r.stderr)
    print(r.stdout[-4000:], r.stderr[-2000:], flush=True)


if __name__ == '__main__':
    main()
