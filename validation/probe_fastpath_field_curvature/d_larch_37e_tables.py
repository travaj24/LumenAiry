"""study83e tables: per-frame numbers of the sum of record (index 0 zeroed in mirror-made tiles
only) next to the two brackets (as run: stale rows kept, biased high; all-tile zeroing: real
wing light removed from direct tiles, biased low) and study83d; haze by row of orders; FWHM,
EE3/6/12, cross-frame light, emitter uniformity, peak relative to the best frame, frame power
spread; the power removed by the zeroing; the bookkeeping rows.

usage: python d_larch_37e_tables.py <metrics_record> <metrics_asrun> <metrics_alltile> <metrics_37d>
       <uni_record> <uni_37d> <out.json>
"""
import json
import sys

import numpy as np


def rows(p):
    return json.load(open(p))['payload']['rows']


def stats(v):
    v = np.asarray([x for x in v if x is not None], float)
    return dict(min=float(v.min()), max=float(v.max()), mean=float(v.mean()))


def my_of(t):
    return int(t.split('_')[1][1:])


def main():
    rr, ra, rt, rd = (rows(p) for p in sys.argv[1:5])
    ur, ud = json.load(open(sys.argv[5])), json.load(open(sys.argv[6]))
    tags = sorted(rr)
    out = {'frames': {}}
    pk_r = max(rr[t]['spot']['peak'] for t in tags)
    pk_d = max(rd[t]['spot']['peak'] for t in tags)
    for t in tags:
        out['frames'][t] = dict(
            haze_record=rr[t]['haze_pct'], haze_asrun=ra[t]['haze_pct'], haze_alltile=rt[t]['haze_pct'],
            haze_37d=rd[t]['haze_pct'],
            fwhm_um=rr[t]['spot']['fwhm'] * 1e6, fwhm_37d_um=rd[t]['spot']['fwhm'] * 1e6,
            ee3=rr[t]['spot']['ee3'], ee6=rr[t]['spot']['ee6'], ee12=rr[t]['spot']['ee12'],
            ee3_37d=rd[t]['spot']['ee3'], ee6_37d=rd[t]['spot']['ee6'], ee12_37d=rd[t]['spot']['ee12'],
            peak_rel=rr[t]['spot']['peak'] / pk_r, peak_rel_37d=rd[t]['spot']['peak'] / pk_d,
            power=rr[t]['spot']['power'], power_37d=rd[t]['spot']['power'],
            interorder=rr[t].get('interorder_frac'), interorder_37d=rd[t].get('interorder_frac'),
            uni_in_sum=ur[t]['in_sum_minmax'], uni_in_sum_37d=ud[t]['in_sum_minmax'],
            uni_own=ur[t]['own_chain_minmax'], uni_own_37d=ud[t]['own_chain_minmax'],
            edge_removed_mirror_record=rr[t].get('edge_zero_removed_mirror'),
            edge_removed_direct_record=rr[t].get('edge_zero_removed_direct'),
            edge_removed_direct_alltile=rt[t].get('edge_zero_removed_direct'),
            stop_power_kept=rr[t].get('stop_power_kept'), P_after_stop_over_P_in=rr[t].get('P_after_stop_over_P_in'),
            fine_tile_capture=rr[t].get('fine_tile_capture'), coarse_tile_capture=rr[t].get('coarse_tile_capture'),
            chain_P_exit_over_P_doe=rr[t].get('chain_P_exit_over_P_doe'),
            chainA=rr[t].get('chainA_P_doe_UNSTOPPED_over_P_in'))
    F = out['frames']

    def change(a, b):
        dh = [F[t][a] - F[t][b] for t in tags]
        k = int(np.argmax(np.abs(dh)))
        return dict(largest_pct_points=float(dh[k]), frame=tags[k], relative=float(dh[k] / F[tags[k]][b]),
                    mean_pct_points=float(np.mean(dh)))

    byrow = {}
    for r in range(5):
        tt = [t for t in tags if my_of(t) == r]
        byrow[str(r)] = {k: [min(F[t][k] for t in tt), max(F[t][k] for t in tt)]
                         for k in ('haze_record', 'haze_asrun', 'haze_alltile', 'haze_37d')}
    pw = [F[t]['power'] for t in tags]
    pw7 = [F[t]['power_37d'] for t in tags]
    out['summary'] = dict(
        haze_record=stats([F[t]['haze_record'] for t in tags]),
        haze_asrun=stats([F[t]['haze_asrun'] for t in tags]),
        haze_alltile=stats([F[t]['haze_alltile'] for t in tags]),
        haze_37d=stats([F[t]['haze_37d'] for t in tags]),
        record_minus_asrun=change('haze_record', 'haze_asrun'),
        alltile_minus_record=change('haze_alltile', 'haze_record'),
        record_minus_37d=change('haze_record', 'haze_37d'),
        haze_by_row_my=byrow,
        fwhm_um=stats([F[t]['fwhm_um'] for t in tags]), fwhm_37d_um=stats([F[t]['fwhm_37d_um'] for t in tags]),
        ee3=stats([F[t]['ee3'] for t in tags]), ee6=stats([F[t]['ee6'] for t in tags]),
        ee12=stats([F[t]['ee12'] for t in tags]),
        ee3_37d=stats([F[t]['ee3_37d'] for t in tags]), ee6_37d=stats([F[t]['ee6_37d'] for t in tags]),
        ee12_37d=stats([F[t]['ee12_37d'] for t in tags]),
        peak_rel=stats([F[t]['peak_rel'] for t in tags]), peak_rel_37d=stats([F[t]['peak_rel_37d'] for t in tags]),
        frame_power_spread=float((max(pw) - min(pw)) / np.mean(pw)),
        frame_power_spread_37d=float((max(pw7) - min(pw7)) / np.mean(pw7)),
        interorder=stats([F[t]['interorder'] for t in tags]), interorder_37d=stats([F[t]['interorder_37d'] for t in tags]),
        uni_in_sum=[min(F[t]['uni_in_sum'][0] for t in tags), max(F[t]['uni_in_sum'][1] for t in tags)],
        uni_in_sum_37d=[min(F[t]['uni_in_sum_37d'][0] for t in tags), max(F[t]['uni_in_sum_37d'][1] for t in tags)],
        uni_own=[min(F[t]['uni_own'][0] for t in tags), max(F[t]['uni_own'][1] for t in tags)],
        uni_own_37d=[min(F[t]['uni_own_37d'][0] for t in tags), max(F[t]['uni_own_37d'][1] for t in tags)],
        edge_removed_mirror_record_max=max((F[t]['edge_removed_mirror_record'] or [0, 0])[1] for t in tags),
        edge_removed_direct_record=[F[t]['edge_removed_direct_record'] for t in tags if F[t]['edge_removed_direct_record']],
        edge_removed_direct_alltile_max=max((F[t]['edge_removed_direct_alltile'] or [0, 0])[1] for t in tags),
        stop_power_kept=[min(F[t]['stop_power_kept'][0] for t in tags), max(F[t]['stop_power_kept'][1] for t in tags)],
        P_after_stop_over_P_in=[min(F[t]['P_after_stop_over_P_in'][0] for t in tags),
                                max(F[t]['P_after_stop_over_P_in'][1] for t in tags)],
        fine_tile_capture=[min(F[t]['fine_tile_capture'][0] for t in tags), max(F[t]['fine_tile_capture'][1] for t in tags)],
        coarse_tile_capture=[min(F[t]['coarse_tile_capture'][0] for t in tags),
                             max(F[t]['coarse_tile_capture'][1] for t in tags)],
        chain_P_exit_over_P_doe=[min(F[t]['chain_P_exit_over_P_doe'][0] for t in tags),
                                 max(F[t]['chain_P_exit_over_P_doe'][1] for t in tags)],
        chainA_unstopped=[min(F[t]['chainA'][0] for t in tags), max(F[t]['chainA'][1] for t in tags)])
    json.dump(out, open(sys.argv[7], 'w'), indent=1)
    for k2, v in out['summary'].items():
        print(k2, v)


if __name__ == '__main__':
    main()
