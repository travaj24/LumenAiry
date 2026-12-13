"""Run the FROZEN study83e runner's 'one' mode against THIS branch's library (D_LARCH_LIB_TREE / LUMENAIRY_ROOT
point at the dbg_fastpath worktree), optionally with CHAIN_EXACT_SPHERE_LEG switched on.

  GAPF_EXACT_LEG=1  -> lumenairy.propagators.carrier.CHAIN_EXACT_SPHERE_LEG = True (default: untouched = False)

Run from the frozen setup folder with the production env file called, then D_LARCH_LIB_TREE / LUMENAIRY_ROOT /
D_LARCH_SE_DIR overridden.  usage: python d_larch_one_switch.py ix iy mx my label
"""
import os
import sys

FROZEN = os.getcwd()
sys.path.insert(0, os.environ['D_LARCH_LIB_TREE'])
import lumenairy  # noqa: E402
import lumenairy.propagators.carrier as CR  # noqa: E402
if os.environ.get('GAPF_EXACT_LEG') == '1':
    CR.CHAIN_EXACT_SPHERE_LEG = True
print('[one_switch] lumenairy %s from %s; CHAIN_EXACT_SPHERE_LEG=%s' % (
    lumenairy.__version__, lumenairy.__file__, CR.CHAIN_EXACT_SPHERE_LEG), flush=True)
sys.path.insert(1, FROZEN)
import superpose_larch as S  # noqa: E402
sys.argv = ['superpose_larch.py', 'one'] + sys.argv[1:]
S.main()
