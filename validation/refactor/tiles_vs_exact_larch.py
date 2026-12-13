"""Design-larch single-emitter tiles against the exact-eikonal references, by
PROFILE (intensity and complex-field relative L2 in a 25.6 um window about
the chief-ray landing, best-fit image-space tilt, centroid offset, EE within
3 um) -- the comparison accept_d_larch.py makes, for any set of tile folders.

    python tiles_vs_exact_larch.py <exact_dir> <label>=<tiles_dir> [...]

Tiles are superpose_larch.py outputs (t_e<ix><iy>_<order>.npz with 'fine' and
'meta'); the reference is the STOPPED one when the tile's meta names a stop,
else the unstopped one.  Prints one line per (label, case) and a JSON blob.
"""
import json
import os
import sys

import numpy as np

CASES = [((-1, -1), (0, 0), '-1-1'), ((-1, -1), (-2, -4), '-1-1'),
         ((7, 7), (0, 0), '77'), ((7, 7), (-2, -4), '77')]


def tag(mx, my):
    return '%s%d_%s%d' % ('p' if mx >= 0 else 'm', abs(mx),
                          'p' if my >= 0 else 'm', abs(my))


def numbers(tf, exd, em, mx, my):
    d = np.load(tf)
    m = json.loads(str(d['meta']))
    suffix = 'stop19p444mm' if m.get('stop') else 'nostop'
    ef = os.path.join(exd, 'exact_eikonal_ref_d_larch_em%s_m%+d%+d_%s.npz'
                      % (em, mx, my, suffix))
    ex = np.load(ef, allow_pickle=True)
    Ec = np.asarray(ex['crop_design'], complex)
    dxe = float(ex['dx'])
    cc, cl = ex['crop_centre_xy'], ex['chief_landing_xy']
    ne = Ec.shape[0]
    Af = np.fft.fft2(Ec)
    f = np.fft.fftfreq(ne, dxe)
    F = np.asarray(d['fine'], complex)
    dxo = float(m.get('dxo', 2e-7))
    no = F.shape[0]
    xt = m['centre_fine'][0] + (np.arange(no) - no // 2) * dxo
    yt = m['centre_fine'][1] + (np.arange(no) - no // 2) * dxo
    si = np.nonzero(np.abs(xt - cl[0]) <= 12.8e-6)[0]
    sj = np.nonzero(np.abs(yt - cl[1]) <= 12.8e-6)[0]
    T = F[np.ix_(sj, si)]
    R = (np.exp(2j * np.pi * f[None, :] * (yt[sj][:, None]
                                            - (cc[1] - ne // 2 * dxe))) @ Af
         @ np.exp(2j * np.pi * f[:, None] * (xt[si][None, :]
                                              - (cc[0] - ne // 2 * dxe)))
         ) / (ne * ne)
    a, b = T.ravel(), R.ravel()
    c = np.vdot(b, a) / np.vdot(b, b)
    frel = float(np.linalg.norm(a - c * b) / np.linalg.norm(a))
    It, Ir = np.abs(T) ** 2, np.abs(R) ** 2
    It_n, Ir_n = It / It.sum(), Ir / Ir.sum()
    irel = float(np.linalg.norm(It_n - Ir_n) / np.linalg.norm(Ir_n))
    X, Y = np.meshgrid(xt[si] - cl[0], yt[sj] - cl[1])
    w = Ir
    q = T * np.conj(R)
    kx = ky = 0.0
    for _ in range(3):
        ph = np.angle(q * np.exp(-1j * (kx * X + ky * Y)))
        A = np.vstack([np.ones(w.size), X.ravel(), Y.ravel()]).T \
            * np.sqrt(w.ravel())[:, None]
        sol, *_ = np.linalg.lstsq(A, ph.ravel() * np.sqrt(w.ravel()),
                                  rcond=None)
        kx += sol[1]
        ky += sol[2]
    r2 = X ** 2 + Y ** 2
    ee3 = float(It[r2 <= 9e-12].sum() / It.sum())
    ee3r = float(Ir[r2 <= 9e-12].sum() / Ir.sum())
    ctx = float((It * X).sum() / It.sum() - (Ir * X).sum() / Ir.sum())
    cty = float((It * Y).sum() / It.sum() - (Ir * Y).sum() / Ir.sum())
    return dict(ref=os.path.basename(ef), intensity_rel_l2=irel,
                field_rel_l2=frel, tilt_rad_per_um=[kx * 1e-6, ky * 1e-6],
                centroid_offset_um=[ctx * 1e6, cty * 1e6], ee3=ee3,
                ee3_exact=ee3r)


def main():
    exd = sys.argv[1]
    out = {}
    for spec in sys.argv[2:]:
        label, tdir = spec.split('=', 1)
        for (ix, iy), (mx, my), em in CASES:
            tf = os.path.join(tdir, 't_e%d%d_%s.npz' % (ix, iy, tag(mx, my)))
            name = 'e%d%d_%s' % (ix, iy, tag(mx, my))
            if not os.path.exists(tf):
                out.setdefault(label, {})[name] = None
                print('%-10s %-14s missing' % (label, name))
                continue
            r = numbers(tf, exd, em, mx, my)
            out.setdefault(label, {})[name] = r
            print('%-10s %-14s I relL2 %.4f  E relL2 %.4f  tilt (%+.5f,%+.5f) '
                  'rad/um  centroid (%+.3f,%+.3f) um  EE3 %.4f (exact %.4f)  [%s]'
                  % (label, name, r['intensity_rel_l2'], r['field_rel_l2'],
                     *r['tilt_rad_per_um'], *r['centroid_offset_um'], r['ee3'],
                     r['ee3_exact'], r['ref']), flush=True)
    print('JSON:' + json.dumps(out))


if __name__ == '__main__':
    main()
