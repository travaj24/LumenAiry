"""study83e first-tiles gate (run on box B while the bulk is running; stop the set
if it fails).

1. Every tile present in <SE>/tiles (and tiles_onaxis): meta stop_plane ==
   'pupil', w0 == 3.90e-6, substrate == 'plate', a pupil_stop block with
   kept_fine in [0.990, 0.994] and the power kept equal to the real-space stop's
   to 1e-4.
2. The six acceptance cases taken from the PRODUCTION tiles (through the
   runner's own mirror-aware load_tile) against the readiness tiles computed
   from the same frozen tree with the same settings (<READY>/tiles_onaxis,
   tiles_accept): directly computed cases must be BIT identical (same code,
   same box, same inputs); mirror-made cases (e33 (0,0) <- e44 (0,0), e77
   (-2,-4) <- e00 (2,4), e00 (-2,-4) <- e77 (2,4)) must agree to the mirror
   tolerance of the production post-check (field rel L2 < 1e-2; measured in
   this setting: 2.2e-3 on the fine tile, 4.6e-4 on the coarse tile).
Exit code 0 = pass, 1 = fail (prints why).

usage: python d_larch_first_tiles_check.py <SE_dir> <READY_SE_dir>
"""
import glob
import json
import os
import sys

import numpy as np

SE, READY = sys.argv[1], sys.argv[2]
HERE = os.path.dirname(os.path.abspath(__file__))
SETUP = os.path.join(os.path.abspath(os.path.join(HERE, '..')), 'repro_traced_carrier_larch_plate')
fail = []
files = [f for f in glob.glob(os.path.join(SE, 'tiles*', 't_*.npz')) if '.tmp.' not in f]
for f in files:
    m = json.loads(str(np.load(f)['meta']))
    ps = m.get('pupil_stop') or {}
    ok = (m.get('stop_plane') == 'pupil' and abs(float(m.get('w0', 0)) - 3.9e-6) < 1e-12
          and m.get('substrate') == 'plate' and ps and 0.990 <= ps.get('kept_fine', 0) <= 0.994
          and abs(ps.get('kept_fine', 0) - ps.get('real_space_stop_kept', 1)) < 1e-4)
    if not ok:
        fail.append(f'{os.path.basename(f)}: stop_plane {m.get("stop_plane")} w0 {m.get("w0")} substrate '
                    f'{m.get("substrate")} pupil_stop {ps}')
print(f'[first-tiles] {len(files)} tiles checked for settings; {len(fail)} bad', flush=True)


def tag(mx, my):
    return '%s%d_%s%d' % ('p' if mx >= 0 else 'm', abs(mx), 'p' if my >= 0 else 'm', abs(my))


def flip(a, fx, fy):
    if fx:
        a = np.roll(a[:, ::-1], 1, axis=1)
    if fy:
        a = np.roll(a[::-1, :], 1, axis=0)
    return a


def source_of(ix, iy, mx, my):           # = superpose_larch.source_of
    fx = mx < 0 or (mx == 0 and ix < 4)
    fy = my < 0 or (my == 0 and iy < 4)
    jx, kx = (7 - ix, -mx) if fx else (ix, mx)
    jy, ky = (7 - iy, -my) if fy else (iy, my)
    return (jx, jy, kx, ky), fx, fy


CASES = [((-1, -1, 0, 0), 'tiles_onaxis'), ((-1, -1, -2, -4), 'tiles_onaxis'), ((3, 3, 0, 0), 'tiles_accept'),
         ((7, 7, 0, 0), 'tiles_accept'), ((7, 7, -2, -4), 'tiles_accept'), ((0, 0, -2, -4), 'tiles_accept')]
for (ix, iy, mx, my), rdir in CASES:
    r = np.load(os.path.join(READY, rdir, 't_e%d%d_%s.npz' % (ix, iy, tag(mx, my))))
    if ix < 0:
        p = os.path.join(SE, 'tiles_onaxis', 't_e%d%d_%s.npz' % (ix, iy, tag(mx, my)))
        fx = fy = False
        direct = True
    else:
        (jx, jy, kx, ky), fx, fy = source_of(ix, iy, mx, my)
        p = os.path.join(SE, 'tiles', 't_e%d%d_%s.npz' % (jx, jy, tag(kx, ky)))
        direct = not (fx or fy)
    if not os.path.exists(p):
        print(f'[first-tiles] e{ix}{iy} ({mx},{my}): production tile {os.path.basename(p)} not written yet', flush=True)
        continue
    d = np.load(p)
    a = flip(np.asarray(d['fine']), fx, fy)
    b = np.asarray(r['fine'])
    rel = float(np.linalg.norm(a.astype(complex) - b) / np.linalg.norm(b.astype(complex)))
    bit = bool(np.array_equal(a, b))
    good = bit if direct else rel < 1e-2
    extra = ''
    if not direct:
        # measured values for the coordinator (stop bar stays rel L2 < 1e-2; flag > 3e-3 field or > 0.05 % wing)
        sys.path.insert(0, HERE)
        import d_larch_ref_compare as RC
        Ia, Ib = np.abs(a.astype(complex)) ** 2, np.abs(b.astype(complex)) ** 2
        irel = float(np.linalg.norm(Ia - Ib) / np.linalg.norm(Ib))
        ca = flip(np.asarray(d['coarse']), fx, fy)
        cb = np.asarray(r['coarse'])
        pa, pb = RC.profile(np.abs(ca.astype(complex)) ** 2, 2e-6), RC.profile(np.abs(cb.astype(complex)) ** 2, 2e-6)
        wing = {rr: 100 * (pa['out_80'][rr] / pb['out_80'][rr] - 1) for rr in (6, 10, 20)}
        flag = rel > 3e-3 or max(abs(v) for v in wing.values()) > 0.05
        extra = (f' | intensity rel L2 {irel:.2e} | wings 6/10/20 um ' + ' '.join('%+.3f%%' % wing[rr] for rr in (6, 10, 20))
                 + (' | FINDING (above 3e-3 field or 0.05 % wing)' if flag else ''))
    print(f'[first-tiles] e{ix}{iy} ({mx},{my}) {"direct" if direct else "mirror-made"}: bit identical {bit}, '
          f'rel L2 {rel:.2e} -> {"ok" if good else "FAIL"}{extra}', flush=True)
    if not good:
        fail.append(f'acceptance e{ix}{iy} ({mx},{my}): rel L2 {rel:.2e} bit {bit}')
for f in fail:
    print('[first-tiles] FAIL', f)
sys.exit(1 if fail else 0)
