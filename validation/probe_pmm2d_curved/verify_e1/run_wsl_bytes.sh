#!/bin/bash
# WSL build: the verifier's byte-identity set, pre vs post (same file)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=~/lumvenv/bin/python
V=<scratch>/lum_vcurved_e1/validation/probe_pmm2d_curved/verify_e1
cd <scratch>/vce1_pre_eae4 && PYTHONPATH=<scratch>/vce1_pre_eae4 $PY $V/v1_bytes.py <scratch>/vce1_pre_eae4 wslpre 2>&1 | tail -1
cd <scratch>/lum_vcurved_e1 && PYTHONPATH=<scratch>/lum_vcurved_e1 $PY $V/v1_bytes.py <scratch>/lum_vcurved_e1 wslpost 2>&1 | tail -1
