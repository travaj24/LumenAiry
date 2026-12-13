import json
import sys

import numpy as np

LAM = 1.31e-6
for fn in sys.argv[1:]:
    try:
        d = np.load(fn)
    except Exception as exc:  # noqa: BLE001
        print(fn, 'unreadable', exc)
        continue
    m = json.loads(str(d['meta']))
    F = np.asarray(d['fine'], complex)
    dxo = float(m.get('dxo', 2e-7))
    n = F.shape[0]
    P = np.abs(np.fft.fftshift(np.fft.fft2(F))) ** 2
    f = np.fft.fftshift(np.fft.fftfreq(n, dxo))
    FX, FY = np.meshgrid(f, f)
    L = float((P * FX).sum() / P.sum() * LAM)
    M = float((P * FY).sum() / P.sum() * LAM)
    keys = {k: m[k] for k in m if any(s in k.lower() for s in ('carrier', 'centre', 'tilt', 'lm', 'dir'))}
    print(f"{fn}: tile mean direction cosines L={L:+.3e} M={M:+.3e} (k L = {2*np.pi/LAM*L*1e-6:+.4f} rad/um); "
          f"n={n} dxo={dxo}; meta {keys}")
