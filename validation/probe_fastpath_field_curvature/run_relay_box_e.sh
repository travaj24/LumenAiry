#!/bin/bash
# Launch a rung_relay_willow run detached on box-e.  args: tag N dx orders methods [emitter]
PY="${PY:-python}"
cd <repo>/validation/probe_fastpath_field_curvature
export MPLBACKEND=Agg OMP_NUM_THREADS=10
TAG=$1; shift
mkdir -p <scratch>/dbg_fastpath
"$PY" -u rung_relay_willow.py "$@" > <scratch>/dbg_fastpath/relay_$TAG.log 2>&1
