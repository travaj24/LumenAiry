"""Fold check of the exact references used in the study83e accuracy statement: for each case, the ray grid
of make_exact_ref_d_larch.ray_grid_exit_point (same environment as the reference build) is traced and the
smallest q at which the signed ray-tube determinant (launch direction -> exit-plane position) changes sign
is reported, with the taper of that reference.  The builder itself refuses a fold inside the taper's
outer radius; here that refusal is caught and reported per case.  Ray grids only (no field build).

usage (env as the reference build: D_LARCH_Z1_MM=10 D_LARCH_STOP_MM=19.444 D_LARCH_REF_START=point
D_LARCH_REF_NRAY=2401 D_LARCH_REF_APOD=tan D_LARCH_W0_UM=3.90 D_LARCH_SUBSTRATE=plate D_LARCH_REF_STOP_PLANE=pupil):
    python d_larch_ref_fold_check.py <out.json> "ix,iy,mx,my" ...
"""
import json
import sys

import make_exact_ref_d_larch as M


def main():
    rows = []
    for c in sys.argv[2:]:
        ix, iy, mx, my = (int(v) for v in c.split(','))
        r = dict(case=[ix, iy, mx, my])
        try:
            pup = M.ray_grid_exit_point(ix, iy, mx, my)[5]
            q_lost, taper = pup[4]
            r.update(q_fold=M.Q_FOLD[0], q_grid_max=M.Q_FOLD[1], taper=list(taper), q_first_ray_lost=q_lost,
                     refused=False)
        except RuntimeError as e:
            r.update(q_fold=M.Q_FOLD[0], q_grid_max=M.Q_FOLD[1], refused=True, error=str(e))
        rows.append(r)
        print('e%d%d (%+d,%+d): fold %s; ray grid reaches q %.3f; taper %s; %s' % (
            ix, iy, mx, my, ('at q = %.4f' % r['q_fold']) if r['q_fold'] != float('inf') else 'none',
            r['q_grid_max'], ('%.4f-%.4f' % tuple(r['taper'])) if 'taper' in r else '-',
            'REFUSED: ' + r['error'] if r['refused'] else 'taper wholly inside the unfolded region'), flush=True)
    json.dump(rows, open(sys.argv[1], 'w'), indent=1, default=str)


if __name__ == '__main__':
    main()
