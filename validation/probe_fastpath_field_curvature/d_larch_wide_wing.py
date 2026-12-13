"""Design-larch haze bias measured directly: single-emitter production chains
with the FINE read-out tile CENTRED ON THE SPOT (the exact chief-ray landing
from the stopped exact-eikonal reference) and 1024 x 0.2 um wide (+-102 um,
room for an 80 um radius), production study83d settings otherwise; scored like
wide_wing_check_larch.py: power outside r = 3, 5, 6, 8, 10, 12.7, 20, 30, 40 um
as a fraction of the power inside 80 um, chain against the stopped exact
reference (Fourier-upsampled 8x).

usage: python d_larch_wide_wing.py run <ix> <iy> <mx> <my> <root>    (one chain; library = this tree)
       python d_larch_wide_wing.py score <root>
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
# the library tree to run (default: the frozen production-validated tree)
TREE = os.path.join(WT, os.environ.get('D_LARCHWW_TREE', 'dbg_fastpath_acc'))
MAIN = os.path.abspath(os.path.join(WT, '..', 'Lumenairy', 'validation', 'repro_traced_carrier_larch'))
EXD = os.path.join(MAIN, 'validation_out', 'exact_eikonal_ref_debug')
CASES = [(3, 3, 0, 0), (3, 3, -2, -4), (7, 7, 0, 0), (7, 7, -2, -4), (0, 0, -2, -4)]
RADII = (3, 5, 6, 8, 10, 12.7, 20, 30, 40)


def exact_file(ix, iy, mx, my):
    d = os.environ.get('D_LARCHWW_EXACT_DIR', EXD)
    sfx = os.environ.get('D_LARCHWW_EXACT_SUFFIX', '')
    return os.path.join(d, 'exact_eikonal_ref_d_larch_em%d%d_m%+d%+d_stop19p444mm%s.npz' % (ix, iy, mx, my, sfx))


def run(ix, iy, mx, my, root):
    import numpy as np
    os.environ.update({'MPLBACKEND': 'Agg', 'D_LARCH_Z1_MM': '10', 'D_LARCH_SE_DOWN': '2', 'D_LARCH_C6': 'on',
                       'D_LARCH_SE_SPLINE_CALLS': '5', 'D_LARCH_SE_RECENTRE': '1', 'D_LARCH_SE_STOP_MM': '9.722',
                       'D_LARCH_SE_NO': '1024', 'D_LARCH_SE_DXO_UM': '0.2',
                       'D_LARCH_SE_DIR': os.path.join(root, 'se').replace('\\', '/'),
                       'D_LARCH_CACHE_DIR': os.path.join(root, 'cache').replace('\\', '/'),
                       'D_LARCH_LT_FLAGS': '{}'})
    sys.path.insert(0, TREE)
    import lumenairy  # noqa: F401
    assert os.path.dirname(lumenairy.__file__).startswith(TREE), lumenairy.__file__
    os.chdir(MAIN)
    sys.path.insert(1, MAIN)
    import superpose_larch as S
    cl = np.load(exact_file(ix, iy, mx, my), allow_pickle=True)['chief_landing_xy']
    land = (float(cl[0]), float(cl[1]))
    orig = S.frame_centre

    def centred(mx_, my_, pitch):
        if (mx_, my_) == (mx, my) and abs(pitch - S.DXO) < 1e-15:
            # the spot, rounded to the tile pitch (mirror-exact rounding kept)
            return (np.sign(land[0]) * round(abs(land[0]) / pitch) * pitch,
                    np.sign(land[1]) * round(abs(land[1]) / pitch) * pitch)
        return orig(mx_, my_, pitch)
    S.frame_centre = centred
    S.run_chain(ix, iy, mx, my, os.path.join(root, 'se', 'tiles_spot'), 'spot')


def upsample(E, f):
    import numpy as np
    n = E.shape[0]
    F = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(E)))
    m = n * f
    G = np.zeros((m, m), complex)
    s = (m - n) // 2
    G[s:s + n, s:s + n] = F
    return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(G))) * f * f


def curve(I, dx):
    import numpy as np
    n = I.shape[0]
    iy, ix = np.unravel_index(np.argmax(I), I.shape)
    c = np.arange(n) * dx
    X, Y = np.meshgrid(c, c)
    m0 = (X - c[ix]) ** 2 + (Y - c[iy]) ** 2 < (5e-6) ** 2
    x0 = (I[m0] * X[m0]).sum() / I[m0].sum()
    y0 = (I[m0] * Y[m0]).sum() / I[m0].sum()
    R = np.hypot(X - x0, Y - y0)
    room = min(x0, y0, c[-1] - x0, c[-1] - y0)
    P80 = float(I[R < 80e-6].sum())
    return room, {r: 1.0 - float(I[R < r * 1e-6].sum()) / P80 for r in RADII}


def tag(mx, my):
    return '%s%d_%s%d' % ('p' if mx >= 0 else 'm', abs(mx), 'p' if my >= 0 else 'm', abs(my))


def score(root):
    import numpy as np
    out = {}
    print('power OUTSIDE r, % of the power inside 80 um: chain / exact / bias (chain - exact)')
    for ix, iy, mx, my in CASES:
        f = os.path.join(root, 'se', 'tiles_spot', 't_e%d%d_%s.npz' % (ix, iy, tag(mx, my)))
        if not os.path.exists(f):
            print('missing', f)
            continue
        z = np.load(f, allow_pickle=True)
        meta = json.loads(str(z['meta']))
        It = np.abs(z['fine'].astype(complex)) ** 2
        e = np.load(exact_file(ix, iy, mx, my), allow_pickle=True)
        Ie = np.abs(upsample(e['crop_design'], 8)) ** 2
        ra, ca = curve(It, float(meta.get('dxo', 2e-7)))
        rb, cb = curve(Ie, float(e['dx']) / 8)
        key = 'e%d%d (%d,%d)' % (ix, iy, mx, my)
        out[key] = dict(chain=ca, exact=cb, room_um=[ra * 1e6, rb * 1e6])
        print(f"{key:14s} room {ra*1e6:.0f}/{rb*1e6:.0f} um | " + ' | '.join(
            f"r{r:g}: {100*ca[r]:.4f}/{100*cb[r]:.4f}/{100*(ca[r]-cb[r]):+.4f}" for r in RADII))
    json.dump(out, open(os.path.join(root, 'wide_wing.json'), 'w'), indent=1)


if __name__ == '__main__':
    if sys.argv[1] == 'run':
        run(*(int(v) for v in sys.argv[2:6]), os.path.abspath(sys.argv[6]))
    else:
        score(os.path.abspath(sys.argv[2]))
