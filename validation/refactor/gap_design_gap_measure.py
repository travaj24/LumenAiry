"""Gap guards: the production design's widest-spread gap (into the last fast group) measured as run and with
the gap pitch halved, on the corner-anchor envelope.

Runs ONE design chain through the frozen per-emitter runner (superpose_larch.py in <runner_dir>, imported, not
executed as a script) with the anchor's settings, writing its tile into <scratch_out> (never into the anchor
folder), and captures the envelope handed to every inter-group gap (a spy on the chain's own spread measurement)
and each gap's judged record (a spy on the gap-guard check).  The leg whose name contains <leg_key> is then
measured with gap_refusal_measure's step-vs-exact comparison, as run and Fourier-upsampled by 2 (band-limited:
spread fraction halved, N_w x4, Q_eff unchanged).

The design carriers are TILTED; the exact sphere leg is untilted, so the comparison is made on the envelope with
the step run untilted too (as for the coma check, where the carrier tilt moved the step by 2.4e-4).

usage: python gap_design_gap_measure.py <runner_dir> <anchor_se_dir> <scratch_out> <out_json>
       [ix iy mx my] [leg_key]
env:   the runner's own settings (D_LARCH_SE_DOWN, D_LARCH_SE_STOP_MM, D_LARCH_SE_CHAINA ...) as for the anchor
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUNNER, SE_DIR, SCRATCH, OUT = sys.argv[1:5]
IX, IY, MX, MY = (int(v) for v in (sys.argv[5:9] if len(sys.argv) > 8 else (7, 7, -2, -4)))
LEG_KEY = sys.argv[9] if len(sys.argv) > 9 else 'S26-S28'
os.environ['D_LARCH_SE_DIR'] = SE_DIR
sys.argv = [sys.argv[0], OUT + '.unused', 'none']       # gap_refusal_measure parses argv at import
sys.path.insert(0, HERE)
import gap_refusal_measure as M  # noqa: E402

from lumenairy.propagators import carrier as CR  # noqa: E402

RECS = []
_orig_check = CR._check_gap_leg


def _check_spy(rec, *a, **k):
    try:
        return _orig_check(rec, *a, **k)
    finally:
        RECS.append(dict(rec))


CR._check_gap_leg = _check_spy
sys.path.insert(0, RUNNER)
import superpose_larch as SP  # noqa: E402

CACHE = os.path.join(SCRATCH, 'gap_envelopes_e%d%d_%+d%+d.npz' % (IX, IY, MX, MY))
if os.path.exists(CACHE):          # the captured legs of an earlier run of this same chain
    d = np.load(CACHE, allow_pickle=True)
    gaps = list(d['recs'])
    caps = [(d['env%d' % i], float(d['dx%d' % i]), float(d['wl%d' % i])) for i in range(len(gaps))]
    print('loaded %d captured gap legs from %s' % (len(gaps), CACHE), flush=True)
else:
    M._CAP.clear()
    t0 = time.perf_counter()
    SP.run_chain(IX, IY, MX, MY, SCRATCH, 'gapprobe')
    print('chain %.1f s; %d gap records, %d captured envelopes' % (time.perf_counter() - t0, len(RECS), len(M._CAP)),
          flush=True)
    gaps = [r for r in RECS if r['leg'] == 'gap']
    caps = M._CAP[:len(gaps)]
    np.savez(CACHE, recs=np.array(gaps, dtype=object),
             **{('env%d' % i): c[0] for i, c in enumerate(caps)},
             **{('dx%d' % i): c[1] for i, c in enumerate(caps)},
             **{('wl%d' % i): c[2] for i, c in enumerate(caps)})
rows = []
for rec, (env, dx, wl) in zip(gaps, caps):
    print('  %-24s frac %.4f N_w %.4g F %.4f Q_eff %.4g dx %.3f um' % (
        rec['where'][:24], rec['env_nyq_frac'], rec['n_walk'], rec['spread_F'], rec['q_eff'], dx * 1e6), flush=True)
    if LEG_KEY not in rec['where']:
        continue
    for up in (1, 2):
        e, d = (env, dx) if up == 1 else (M.fourier_upsample(env, 2), dx / 2)
        print('    exact-leg memory estimate %.1f GB at support %.0e' % (
            M.exact_leg_memory_gb(e, rec['R_in'], wl, d), M.SUPPORT_FRAC), flush=True)
        frac = float(M._orig_spread(e, d, wl)[1])
        m = M.measure(e, d, wl, rec, 'sphere')
        row = dict(where=rec['where'], pitch='as run' if up == 1 else 'halved', dx_um=d * 1e6, frac=frac,
                   n_walk=abs(rec['z_eff']) * wl / (4 * d * d), q_eff=rec['q_eff'], spread_F=rec['spread_F'],
                   **{k: v for k, v in m.items() if k != 'exact_fine'})
        rows.append(row)
        print('    %-7s frac %.4f N_w %.4g Q_eff %.4g | field %.4f intensity %.2e dEE %.4f wing %.4f' % (
            row['pitch'], frac, row['n_walk'], rec['q_eff'], m['field_relL2'], m['intensity_relL2'],
            m['dEE_points_max'], m['wing_rel_L1']), flush=True)
with open(OUT, 'w') as fh:
    json.dump(rows, fh, indent=1, default=str)
