#!/bin/bash
# box-e launcher: wait for the frozen acceptance worktree to sync, then
# run one arm of accept_larch_run.py from it.  usage: _box_e_acc.sh <arm> <root> <npar>
ARM=$1; ROOT=$2; NPAR=$3
cd <workspace>/Lumenairy_wt || exit 1
for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 \
         31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60; do
  if [ -f dbg_fastpath_acc/validation/probe_fastpath_field_curvature/accept_larch_run.py ] \
     && [ -f dbg_fastpath_acc/lumenairy/elements/_traced_flags.py ] \
     && grep -q C6_BEAM_FIT_DISC dbg_fastpath_acc/lumenairy/elements/_lens_traced.py; then
    break
  fi
  sleep 10
done
sleep 60
cd dbg_fastpath_acc || exit 1
mkdir -p <scratch>/dbg_fastpath
python -u validation/probe_fastpath_field_curvature/accept_larch_run.py "$ARM" "$ROOT" "$NPAR" \
  > <scratch>/dbg_fastpath/acc_larch_b_$ARM.log 2>&1
