"""study83e bitwise checks after the run.

(1) default-off summation copy vs the as-run (frozen post lane) outputs: every array in
    readout/superposed_8x8/frames.npz and coarse_canvas.npz, and metrics.json /
    emitter_uniformity.json content.
(2) scratch recomputes of the one-shot tiles vs the set's tiles: fine and coarse arrays bitwise;
    if not identical, field and intensity rel L2 and the meta keys that differ.

usage: python d_larch_bitcheck_37e.py <SE_asrun> <SUM_defaultoff_dir> <scratch_tile.npz>=<set_tile.npz> ...
"""
import json
import os
import sys

import numpy as np


def cmp_npz(a, b):
    A, B = np.load(a, allow_pickle=True), np.load(b, allow_pickle=True)
    ka, kb = sorted(A.files), sorted(B.files)
    bad = [k for k in ka if k in kb and not np.array_equal(np.asarray(A[k]), np.asarray(B[k]))]
    return ka == kb, bad, len(ka)


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items()}
    if isinstance(o, list):
        return [strip(v) for v in o]
    return o


def main():
    se, do = sys.argv[1], sys.argv[2]
    print('== (1) default-off summation copy vs as-run')
    for rel in ('readout/superposed_8x8/frames.npz', 'coarse_canvas.npz'):
        same_keys, bad, n = cmp_npz(os.path.join(se, rel), os.path.join(do, rel))
        print('%s: %d arrays, same keys %s, differing arrays %s' % (rel, n, same_keys, bad or 'NONE (bit identical)'))
    for rel in ('readout/superposed_8x8/metrics.json', 'emitter_uniformity.json'):
        a, b = json.load(open(os.path.join(se, rel))), json.load(open(os.path.join(do, rel)))
        sa, sb = json.dumps(strip(a), sort_keys=True), json.dumps(strip(b), sort_keys=True)
        if sa == sb:
            print('%s: identical content' % rel)
        else:
            ra = a.get('payload', a).get('rows', {}) if isinstance(a, dict) else {}
            rb = b.get('payload', b).get('rows', {}) if isinstance(b, dict) else {}
            same_rows = json.dumps(ra, sort_keys=True) == json.dumps(rb, sort_keys=True)
            top = sorted(k for k in set(a) | set(b) if json.dumps(a.get(k), sort_keys=True) != json.dumps(b.get(k), sort_keys=True))
            print('%s: content differs; per-frame rows identical %s; differing top-level keys %s' % (rel, same_rows, top))
    print('== (2) scratch recomputes vs the set tiles')
    for pair in sys.argv[3:]:
        s, t = pair.split('=')
        S, T = np.load(s, allow_pickle=True), np.load(t, allow_pickle=True)
        line = []
        for k in ('fine', 'coarse'):
            a, b = np.asarray(S[k]), np.asarray(T[k])
            if a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b):
                line.append('%s BIT IDENTICAL' % k)
            else:
                a, b = a.astype(complex), b.astype(complex)
                fe = np.linalg.norm(a - b) / np.linalg.norm(b)
                Ia, Ib = np.abs(a) ** 2, np.abs(b) ** 2
                ie = np.linalg.norm(Ia - Ib) / np.linalg.norm(Ib)
                line.append('%s DIFFERS: field rel L2 %.3e intensity rel L2 %.3e' % (k, fe, ie))
        ma, mb = json.loads(str(S['meta'])), json.loads(str(T['meta']))
        dk = sorted(k for k in set(ma) | set(mb) if ma.get(k) != mb.get(k))
        print('%s vs %s: %s; meta keys differing: %s' % (s, t, '; '.join(line), dk))
        for k in dk:
            va, vb = str(ma.get(k)), str(mb.get(k))
            print('    %s: scratch %s | set %s' % (k, va[:120], vb[:120]))


if __name__ == '__main__':
    main()
