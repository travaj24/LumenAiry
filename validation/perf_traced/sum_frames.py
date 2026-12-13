# validation/perf_traced/sum_frames.py -- the LINEAR reference: coherently sum
# the readout frames of several single-emitter runs into one pseudo-run that
# diff_runs.py / conv_table.py read like any other work directory.
#
# Each input run carried ONE emitter through the whole staged pipeline (its
# own launch chain, its own order chains, aggregate, leg, readout).  Every
# stage after the launch is linear in the field in exact physics, so the sum of
# the per-emitter frames is what the multi-emitter launch SHOULD produce.  The
# frames are absolute physical fields on identical output grids (same dx_out,
# n_out, frame centres -- checked), so the sum is a plain complex addition.
#
# Cost bookkeeping: the pseudo-run's chains/ holds a copy of every input run's
# chain JSON (renamed <run>__<beam>.json), and its bench_timing.json sums the
# aggregate / leg / readout walls and takes the max peak, so conv_table.py
# charges the per-emitter route its full cost.
#
# USAGE: python sum_frames.py OUT_DIR RUN1 RUN2 ...
# cp1252-safe ASCII only.
import glob
import json
import os
import shutil
import sys

import numpy as np


def main():
    out, runs = sys.argv[1], sys.argv[2:]
    acc, keys0, dxo0 = None, None, None
    stages = {'aggregate': 0.0, 'leg': 0.0, 'readout': 0.0}
    peak = 0.0
    os.makedirs(os.path.join(out, 'chains'), exist_ok=True)
    for r in runs:
        fz = sorted(glob.glob(os.path.join(r, 'readout', '*', 'frames.npz')))
        if not fz:
            raise SystemExit(f"{r}: no frames")
        z = np.load(fz[-1])
        sp = json.load(open(os.path.join(r, 'spec.json')))['payload']
        dxo = (float(sp['readout']['dx_out']), int(sp['readout']['n_out']))
        if acc is None:
            acc = {k: np.array(z[k], dtype=np.complex128) for k in z.files}
            keys0, dxo0 = set(z.files), dxo
            shutil.copy2(os.path.join(r, 'spec.json'),
                         os.path.join(out, 'spec.json'))
        else:
            if set(z.files) != keys0 or dxo != dxo0:
                raise SystemExit(f"{r}: frame set or output grid differs")
            for k in z.files:
                acc[k] += z[k]
        bt = json.load(open(os.path.join(r, 'bench_timing.json')))
        for s in stages:
            stages[s] += float(bt['stages'].get(s, {}).get('wall', 0.0))
        peak = max(peak, float(bt.get('peak_wset_gb') or 0.0))
        for p in glob.glob(os.path.join(r, 'chains', '*.json')):
            shutil.copy2(p, os.path.join(
                out, 'chains', os.path.basename(r.rstrip('/\\')) + '__'
                + os.path.basename(p)))
    os.makedirs(os.path.join(out, 'readout', 'sum__full'), exist_ok=True)
    np.savez(os.path.join(out, 'readout', 'sum__full', 'frames.npz'), **acc)
    with open(os.path.join(out, 'bench_timing.json'), 'w') as fh:
        json.dump({'stages': {s: {'wall': v} for s, v in stages.items()},
                   'peak_wset_gb': peak, 'summed_from': runs}, fh, indent=1)
    print(f"summed {len(runs)} runs -> {out}: frames {sorted(acc)}")


if __name__ == '__main__':
    main()
