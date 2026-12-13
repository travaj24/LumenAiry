#!/bin/bash
# box-e launcher: wait for the frozen acceptance worktree dbg_fastpath_acc2
# (the one-congruence check, default 'error') to sync, then run one arm of its
# accept_larch_run.py.  usage: _box_e_acc2.sh <arm> <root> <npar>
ARM=$1; ROOT=$2; NPAR=$3
cd <workspace>/Lumenairy_wt || exit 1
for i in $(seq 1 120); do
  if [ -f dbg_fastpath_acc2/validation/probe_fastpath_field_curvature/accept_larch_run.py ] \
     && grep -q "C6_CONGRUENCE_CHECK = 'error'" dbg_fastpath_acc2/lumenairy/elements/_lens_traced.py \
     && grep -q "score_only" dbg_fastpath_acc2/validation/probe_fastpath_field_curvature/accept_larch_run.py; then
    break
  fi
  sleep 10
done
sleep 120
cd dbg_fastpath_acc2 || exit 1
mkdir -p <scratch>/dbg_fastpath
python -u validation/probe_fastpath_field_curvature/accept_larch_run.py "$ARM" "$ROOT" "$NPAR" \
  > <scratch>/dbg_fastpath/acc_larch_c_$ARM.log 2>&1
