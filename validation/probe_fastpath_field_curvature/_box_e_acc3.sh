#!/bin/bash
# box-e: acceptance from the frozen worktree dbg_fastpath_acc3.  usage: _box_e_acc3.sh <arm> <root> <npar>
ARM=$1; ROOT=$2; NPAR=$3
cd <workspace>/Lumenairy_wt || exit 1
for i in $(seq 1 120); do
  if grep -q "C6_RING_RATIO_MAX = 0.5" dbg_fastpath_acc3/lumenairy/elements/_lens_traced.py 2>/dev/null \
     && grep -q "on_paraxial_aberration: str = 'warn'" dbg_fastpath_acc3/lumenairy/propagators/carrier.py 2>/dev/null \
     && [ -f dbg_fastpath_acc3/validation/probe_fastpath_field_curvature/accept_larch_run.py ]; then break; fi
  sleep 10
done
sleep 120
cd dbg_fastpath_acc3 || exit 1
python -u validation/probe_fastpath_field_curvature/accept_larch_run.py "$ARM" "$ROOT" "$NPAR" > <scratch>/dbg_fastpath/acc_larch_d_$ARM.log 2>&1
