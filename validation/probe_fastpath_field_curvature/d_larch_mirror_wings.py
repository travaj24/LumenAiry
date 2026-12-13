"""Mirror check in the study83e setting, with wing power: for each pair written by
superpose_larch.py mirrorcheck (source computed into <SE>/tiles, mirrored target
computed directly into <SE>/tiles_direct), the flipped source against the
direct tile: rel L2 of intensity and field (fine tile), and power outside 6 /
10 / 20 um as % of the power inside 80 um on the COARSE tile (1024 x 2 um,
room for 80 um at any spot position), flipped vs direct.

usage: python d_larch_mirror_wings.py <SE_dir>
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import d_larch_ref_compare as RC  # noqa: E402

SE = sys.argv[1]
PAIRS = (((7, 7, 2, 4), (0, 7, -2, 4)), ((7, 7, 2, 4), (7, 0, 2, -4)), ((6, 5, 1, 3), (1, 2, -1, -3)))


def tag(mx, my):
    return '%s%d_%s%d' % ('p' if mx >= 0 else 'm', abs(mx), 'p' if my >= 0 else 'm', abs(my))


def flip(a, fx, fy):
    if fx:
        a = np.roll(a[:, ::-1], 1, axis=1)
    if fy:
        a = np.roll(a[::-1, :], 1, axis=0)
    return a


for src, dst in PAIRS:
    s = np.load(os.path.join(SE, 'tiles', 't_e%d%d_%s.npz' % (src[0], src[1], tag(src[2], src[3]))))
    d = np.load(os.path.join(SE, 'tiles_direct', 't_e%d%d_%s.npz' % (dst[0], dst[1], tag(dst[2], dst[3]))))
    fx, fy = src[2] != dst[2], src[3] != dst[3]
    out = {}
    for key, dx in (('fine', 2e-7), ('coarse', 2e-6)):
        a = flip(np.asarray(s[key], complex), fx, fy)
        b = np.asarray(d[key], complex)
        out[key + '_field_rel_l2'] = float(np.linalg.norm(a - b) / np.linalg.norm(b))
        Ia, Ib = np.abs(a) ** 2, np.abs(b) ** 2
        out[key + '_intensity_rel_l2'] = float(np.linalg.norm(Ia - Ib) / np.linalg.norm(Ib))
        if key == 'coarse':
            pa, pb = RC.profile(Ia, dx), RC.profile(Ib, dx)
            out['wing_out80_flipped'] = {r: pa['out_80'][r] for r in (6, 10, 20)}
            out['wing_out80_direct'] = {r: pb['out_80'][r] for r in (6, 10, 20)}
            out['wing_rel_pct'] = {r: 100 * (pa['out_80'][r] / pb['out_80'][r] - 1) for r in (6, 10, 20)}
    m = json.loads(str(d['meta']))
    print(f"{src} -> {dst}: fine field rel L2 {out['fine_field_rel_l2']:.2e} intensity {out['fine_intensity_rel_l2']:.2e} | "
          f"coarse field {out['coarse_field_rel_l2']:.2e} | wings 6/10/20 um flipped vs direct "
          + ' '.join('%+.3f%%' % out['wing_rel_pct'][r] for r in (6, 10, 20))
          + f" | direct: stop_plane {m.get('stop_plane')} w0 {m.get('w0')} substrate {m.get('substrate')}")
