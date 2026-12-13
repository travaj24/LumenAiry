"""READ-ONLY scan of chain tiles for the gap-guard calibration: per-stage envelope-spread fraction
(gap_env_nyq_frac), Q_eff and the implied gap-start grid pitch, grouped by folder (= run setting).

Reads ONLY the 'meta' member of every .npz found (field arrays are never loaded); writes nothing next to the
tiles.  For each inter-group gap row it reports:
  frac      gap_env_nyq_frac (estimator's 99.9 % spectral radius / grid Nyquist tilt lambda/(2 dx))
  theta     gap_env_theta (rad)
  dx_in     implied gap-start pitch = lambda / (2 theta / frac)  (identifies the grid the fraction refers to)
  Q_eff     k |z_eff| gap_na^2 theta^2
plus the run-setting keys of the tile (down, window_factor, stop radius, chainA_dir, nfc, no, label).

usage: python -I gap_spread_tile_scan.py <out_json> <folder> [<folder> ...]
"""
import glob
import json
import os
import sys
import zipfile

import numpy as np

LAM = 1.31e-6
K = 2 * np.pi / LAM
out, roots = sys.argv[1], sys.argv[2:]
setting_keys = ('label', 'down', 'window_factor', 'chainA_dir', 'nfc', 'no', 'dxo', 'final_leg',
                'c6_stationary_phase_launch', 'lumenairy', 'ray_subsample')
fam = {}
for root in roots:
    files = sorted(glob.glob(os.path.join(root, '*.npz')))
    rows, bad, settings = [], [], {}
    for fn in files:
        try:
            with zipfile.ZipFile(fn) as z:
                if 'meta.npy' not in z.namelist():
                    bad.append([os.path.basename(fn), 'no meta'])
                    continue
                with z.open('meta.npy') as f:
                    meta = json.loads(str(np.lib.format.read_array(f, allow_pickle=True)))
        except Exception as e:  # noqa: BLE001
            bad.append([os.path.basename(fn), repr(e)[:160]])
            continue
        st_set = {k: meta.get(k) for k in setting_keys}
        stop = meta.get('stop') or {}
        st_set['stop_radius_m'] = stop.get('stop_radius_m') if isinstance(stop, dict) else None
        settings[os.path.basename(fn)] = st_set
        for i, st in enumerate(meta.get('stages') or []):
            v = st.get('gap_env_nyq_frac')
            if v is None:
                continue
            na, th, ze = st.get('gap_na'), st.get('gap_env_theta'), st.get('gap_z_eff')
            q = (K * abs(float(ze)) * float(na) ** 2 * float(th) ** 2) if None not in (na, th, ze) else None
            dx_in = (LAM / (2 * float(th) / float(v))) if (th and v) else None
            rows.append(dict(file=os.path.basename(fn), emitter=meta.get('emitter'), order=meta.get('order'),
                             stage_index=i, stage=st.get('name'), frac=float(v), theta=th, gap_na=na,
                             z_eff=ze, q_eff=q, dx_in_um=(dx_in * 1e6 if dx_in else None),
                             spectral=st.get('gap_env_spectral'), R_in=st.get('R_in')))
    fr = np.array([r['frac'] for r in rows]) if rows else np.zeros(0)
    qs = np.array([r['q_eff'] for r in rows if r['q_eff'] is not None])
    summ = dict(n_files=len(files), n_rows=len(rows), n_bad=len(bad), bad=bad[:10])
    if fr.size:
        summ.update(frac_max=float(fr.max()), frac_q50=float(np.quantile(fr, 0.5)),
                    frac_q90=float(np.quantile(fr, 0.9)), frac_q99=float(np.quantile(fr, 0.99)),
                    n_gt_0p5=int((fr > 0.5).sum()), n_gt_0p6=int((fr > 0.6).sum()))
    if qs.size:
        summ.update(q_max=float(qs.max()), q_q50=float(np.quantile(qs, 0.5)), q_q90=float(np.quantile(qs, 0.9)))
    rows.sort(key=lambda r: -r['frac'])
    summ['top'] = rows[:8]
    summ['rows'] = rows
    summ['settings'] = settings
    fam[root] = summ
    print('%-60s files %3d rows %4d  frac max %s  q50 %s  q90 %s  >0.5 %s  Qeff max %s' % (
        root[-60:], len(files), len(rows), '%.4f' % summ.get('frac_max', np.nan),
        '%.4f' % summ.get('frac_q50', np.nan), '%.4f' % summ.get('frac_q90', np.nan), summ.get('n_gt_0p5'),
        '%.4f' % summ.get('q_max', np.nan)))
    for r in rows[:3]:
        print('    %s %s %s %-14s frac %.4f theta %.5f na %.4f dx_in %.2f um Qeff %.4f spectral %s' % (
            r['file'], r['emitter'], r['order'], r['stage'], r['frac'], r['theta'], r['gap_na'],
            r['dx_in_um'] or np.nan, r['q_eff'] or np.nan, r['spectral']))
with open(out, 'w') as f:
    json.dump(fam, f, indent=1)
