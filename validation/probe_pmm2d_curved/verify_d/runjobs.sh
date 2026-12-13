#!/bin/sh
# usage: sh runjobs.sh JOBFILE NPAR   (each line: "script.py args...")
# skips a job whose output JSON already exists only if the script supports it;
# logs one line per job to <JOBFILE>.log
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=<scratch>/lum_vcurved_d
grep -v '^#' "$1" | grep -v '^$' | xargs -P "$2" -I{} sh -c 'python {} 2>&1 | tail -1 || echo "FAIL {}"' >> "$1.log"
echo DONE >> "$1.log"
