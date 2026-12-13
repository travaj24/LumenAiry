"""Does the REMAP rung remove the last-group pointing error once its fold
guard is scored over the beam (|E| > 1e-3 of peak) instead of 1e-6?"""
import sys
import rung_groups_willow as rg          # first: puts the WORKTREE lumenairy in place
import lumenairy.elements._lens_real as LR
assert LR.__file__.startswith(rg.pc._WT), LR.__file__
LR._TF_REMAP_SUPPORT_FRAC = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-3
print('support frac', LR._TF_REMAP_SUPPORT_FRAC, flush=True)
sys.argv = ['rung_groups_willow.py', '8192', '1.5', '4,0;-4,-2', '5', 'tfr_exact,tf_exact']
rg.main()
