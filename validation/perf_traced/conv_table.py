# validation/perf_traced/conv_table.py -- the convergence table: cost and
# error of each pipeline setting against a reference setting.
#
# Cost of a setting = the sum of its chains' own stage walls (from
# chains/<k>.json, so a setting whose chains were copied from another run is
# charged what those chains cost when computed) + its aggregate, leg and
# readout walls (bench_timing.json).  Peak = max over the chains' recorded
# peaks and the run's own process peak.  Error = per-frame metrics from
# diff_runs.frame_metrics against the reference's frames.
#
# USAGE: python conv_table.py --ntx 8 --pimg-um 23.94 REF_DIR LABEL=DIR ...
# cp1252-safe ASCII only.
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diff_runs import _frames_path, frame_metrics  # noqa: E402


def cost(run):
    ch_wall, ch_peak = 0.0, 0.0
    for p in glob.glob(os.path.join(run, 'chains', '*.json')):
        with open(p, encoding='cp1252') as fh:
            m = json.load(fh)['payload']
        ch_wall += float(m.get('stage_wall') or 0.0)
        ch_peak = max(ch_peak, float(m.get('peak_wset_gb') or 0.0))
    with open(os.path.join(run, 'bench_timing.json')) as fh:
        bt = json.load(fh)
    st = bt['stages']
    post = sum(float(st.get(s, {}).get('wall', 0.0))
               for s in ('aggregate', 'leg', 'readout'))
    return {'chains_s': ch_wall,
            'agg_s': float(st.get('aggregate', {}).get('wall', 0.0)),
            'leg_s': float(st.get('leg', {}).get('wall', 0.0)),
            'readout_s': float(st.get('readout', {}).get('wall', 0.0)),
            'total_s': ch_wall + post,
            'peak_gb': max(ch_peak, float(bt.get('peak_wset_gb') or 0.0)),
            'chain_peak_gb': ch_peak}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ref')
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--ntx', type=int, required=True)
    ap.add_argument('--pimg-um', type=float, required=True)
    ap.add_argument('--dx-out', type=float, default=2e-7)
    ap.add_argument('--json', default=None)
    a = ap.parse_args()
    za = np.load(_frames_path(a.ref))
    pimg = a.pimg_um * 1e-6
    ref_m = {k: frame_metrics(za[k], a.dx_out, a.ntx, pimg, 6e-6, 3e-6)
             for k in za.files}
    rc = cost(a.ref)
    out = {'ref': {'dir': a.ref, 'cost': rc, 'frames': ref_m}, 'runs': {}}
    print("| setting | chains s | aggregate s | leg s | readout s | total s "
          "| cost / ref | peak GB | frame | rel L2 | in-spot 3 um % (d) "
          "| haze % (d) | FWHM um (d) | centroid um (dx, dy) |")
    print("|---" * 14 + "|")

    def row(label, c, k, m, d):
        return (f"| {label} | {c['chains_s']:.0f} | {c['agg_s']:.0f} | "
                f"{c['leg_s']:.0f} | {c['readout_s']:.0f} | "
                f"{c['total_s']:.0f} | {c['total_s'] / rc['total_s']:.2f} | "
                f"{c['peak_gb']:.1f} | {k[2:]} | {d.get('rel_l2', 0.0):.2e} | "
                f"{m['inspot3_pct']:.3f} ({d.get('dinspot3', 0.0):+.3f}) | "
                f"{m['haze_pct']:.3f} ({d.get('dhaze', 0.0):+.3f}) | "
                f"{m['fwhm_um']:.2f} ({d.get('dfwhm', 0.0):+.2f}) | "
                f"({d.get('dcx', 0.0):+.3f}, {d.get('dcy', 0.0):+.3f}) |")
    for k in sorted(ref_m):
        print(row('REF', rc, k, ref_m[k], {}))
    for spec in a.runs:
        label, run = spec.split('=', 1)
        zb = np.load(_frames_path(run))
        c = cost(run)
        rows = {}
        for k in sorted(set(za.files) & set(zb.files)):
            A, B = za[k], zb[k]
            m = frame_metrics(B, a.dx_out, a.ntx, pimg, 6e-6, 3e-6)
            r = ref_m[k]
            d = {'rel_l2': float(np.linalg.norm(B - A) / np.linalg.norm(A)),
                 'dinspot3': m['inspot3_pct'] - r['inspot3_pct'],
                 'dhaze': m['haze_pct'] - r['haze_pct'],
                 'dfwhm': m['fwhm_um'] - r['fwhm_um'],
                 'dcx': m['cx_um'] - r['cx_um'],
                 'dcy': m['cy_um'] - r['cy_um']}
            rows[k] = {'metrics': m, 'delta': d}
            print(row(label, c, k, m, d))
        out['runs'][label] = {'dir': run, 'cost': c, 'frames': rows}
    if a.json:
        with open(a.json, 'w') as fh:
            json.dump(out, fh, indent=1)


if __name__ == '__main__':
    main()
