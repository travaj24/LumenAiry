"""Exact-eikonal reference spot for design larch, independent of every wave
lens model.

Rays: a square grid over the emitter's collimated beam at the DOE plane
(substrate exit face), traced EXACTLY through g0..g5 (window kept) to the
exit vertex of g5.  On that plane:
    phase      = k * S,  S = OPL + L x_in + M y_in  (exact eikonal)
    intensity  = I_in(x_in) / |det d(x_out, y_out)/d(x_in, y_in)|
                 (ray-tube energy conservation; rays vignetted by any
                 aperture are dropped, so the stop truncation is included)
Both are interpolated onto a regular grid, the field is propagated by exact
ASM over the design-plane leg (air + substrate t/n, ``relay_split``), and a
crop around the exact chief-ray landing is kept and refocus-scanned.

Saved per case (npz): the complex crop at the design plane on its native
grid (dx, centre coordinates), the peak-criterion best dz, the 8x
Fourier-upsampled intensity at the design plane and at the best plane,
and profile metrics (FWHM x/y, EE 3/5/8 um, 6-10 um annulus level in dB
re peak).  The only approximation beyond geometrical optics on the exit
plane is the ASM leg and the interpolation (no wave lens model at all).

2026-12-06 switches (defaults = the historical reference):
  D_LARCH_SUBSTRATE  'fold' (default): the 0.5 mm N-BK7 substrate is the air leg
                  t/n inside TRAIL.  'plate': the leg after the window is the
                  exact transfer function of the 3.8958 mm air gap AND the
                  0.5 mm glass slab, exp(i 2 pi [d sqrt(1/lam^2 - f^2) +
                  t sqrt(n^2/lam^2 - f^2)]), so the design plane is the slab's
                  exit face (= Zemax's image surface, in air).
  D_LARCH_REF_STOP_PLANE  'exit' (default): rays outside the stop / NA cut are
                  dropped, which puts a HARD EDGE ON THE WINDOW-EXIT PLANE
                  (4.2 mm before focus, not conjugate to the stop): its Fresnel
                  zone there, sqrt(lam z) = 74 um on a ~1 mm beam, softens the
                  pupil edge in direction space.  'pupil': the exit field is
                  built from ALL rays (the Gaussian continues smoothly past the
                  stop) and the stop is applied in the image-space angular
                  spectrum -- the exit pupil, which is at infinity to 0.3 % of
                  the pupil radius here (chief ray 0.001 rad at 2.25 mm: exit
                  pupil ~2.3 m away) -- as a hard edge (area-weighted on the
                  edge bins) at the directions whose rays meet the stop / cut.
  D_LARCH_REF_APOD   adds 'tan': a Gaussian in tan(theta) of 1/e^2 half-width
                  lambda / (pi W0) per unit (tan_x, tan_y) area, no NA cut --
                  the production chain's paraxial launch (an envelope
                  exp(-r^2/w^2) on the launch plane maps to tan = r / R1).
  D_LARCH_W0_UM      W0 for 'gauss' / 'tan' (default the setup's W0, 4.00 um).

usage: python make_exact_ref_d_larch.py OUTDIR N dx_um "ix,iy;..." "mx,my;..."
"""
import os
import sys
import time

import numpy as np
from scipy.interpolate import LinearNDInterpolator

import rung_d_larch as R            # imports _probe_common first (worktree lib)
from rung_d_larch import la, pc, C, LAM, PERIOD, TRAIL, trace

if os.environ.get('D_LARCH_FORCE_SCIPY_FFT') == '1':
    C.force_scipy_fft()          # boxes where an Application Control policy blocks pyFFTW (box B)
SUBSTRATE = os.environ.get('D_LARCH_SUBSTRATE', 'fold')
STOP_PLANE = os.environ.get('D_LARCH_REF_STOP_PLANE', 'exit')
W0_REF = float(os.environ.get('D_LARCH_W0_UM', repr(C.W0 * 1e6))) * 1e-6
if SUBSTRATE not in ('fold', 'plate') or STOP_PLANE not in ('exit', 'pupil'):
    raise SystemExit('D_LARCH_SUBSTRATE must be fold|plate and D_LARCH_REF_STOP_PLANE exit|pupil')
TAN_NA = float(np.tan(np.arcsin(0.16)))     # Zemax OBNA 0.16 -> tan 0.162088


def substrate_leg():
    """(air gap window -> substrate, substrate thickness, its glass, n) from the
    prescription; checks gap + t/n == TRAIL (the fold) to 1e-12 m."""
    from lumenairy.glass import get_glass_index
    from lumenairy.raytrace.trace import surfaces_from_prescription as _sfp
    g6 = R.post[C.N_RELAY_GROUPS]
    sub = _sfp(g6['prescription'])
    gap, t, gl = float(g6['gap_before']), float(sub[0].thickness), sub[0].glass_after
    n = float(get_glass_index(gl, LAM))
    if abs(gap + t / n + C.ZMX_RESIDUAL_AFTER_SUBSTRATE - TRAIL) > 1e-12:
        raise RuntimeError('substrate_leg: gap + t/n does not reproduce the folded leg')
    return gap, t, gl, n


def plate_surfaces():
    """DOE plane -> g0..g5 -> air gap -> the substrate as real glass -> its exit
    face (the image surface), for the chief-ray landing."""
    import dataclasses as _dc
    gap, t, gl, _n = substrate_leg()
    sf = R.exit_surfaces(trailing=gap)
    sf[-1] = _dc.replace(sf[-1], glass_after=gl, thickness=t, label='substrate_in')
    sf.append(_dc.replace(sf[-1], glass_before=gl, glass_after='air', thickness=0.0, label='substrate_out'))
    sf.append(R.flat('img', 0.0))
    return sf


#: System stop (Zemax SURF 9, circular, 9.722 mm diameter), applied as a
#: hard cut of the launch rays at the DOE plane, centred on the axis
#: (STOP_D_M = 0 disables it).  Set from the environment (D_LARCH_STOP_MM).
STOP_D_M = float(os.environ.get('D_LARCH_STOP_MM', '0')) * 1e-3
#: 'hard' (default, the historical reference): rays outside the stop are
#: dropped (and the ray-tube determinant then loses the boundary ring too).
#: 'area' (2026-12-05 test 1): the ray-tube determinant is taken from ALL alive
#: rays and each ray's intensity is weighted by the fraction of its launch cell
#: (h x h, 16 x 16 sub-samples) inside the stop -- the chain's area-weighted
#: stop, applied on the ray grid.
STOP_MODE = os.environ.get('D_LARCH_STOP_MODE', 'hard')


#: 'doe' (default, the historical reference): a COLLIMATED Gaussian launched
#: at the DOE plane along the emitter's traced beam axis.  'point'
#: (2026-12-06): rays launched from the emitter POINT (W0 = 4 um, zR 38 um <<
#: the 47.8 mm object gap) with a Gaussian angular weight exp(-2 theta^2 /
#: theta0^2), theta0 = lambda / (pi W0), traced through the collimator and
#: the DOE substrate (chain A's optics) to the DOE plane and on -- so the
#: beam's residual curvature and aberration at the DOE are the optics', not
#: an assumed plane wave.
START = os.environ.get('D_LARCH_REF_START', 'doe')
#: point start only: 'gauss' (default) -- weight exp(-2 theta^2/theta0^2) per
#: (theta_x, theta_y) cell; 'zemax' -- the design file's source: amplitude
#: exp(-G (sin theta / NA)^2), G = 2.3, NA = 0.16, i.e. intensity
#: exp(-2 G s^2 / NA^2) per unit (L, M) area (times the cell's Jacobian
#: cos theta_x cos theta_y), hard-limited at sin theta <= NA as Zemax does.
APOD = os.environ.get('D_LARCH_REF_APOD', 'gauss')
#: 'zemax_tan' (2026-12-06, from Zemax's own rays, zos_pupil_larch.py): with ray
#: aiming off Zemax's pupil coordinate is LINEAR IN TAN(theta) (rho = 1 at
#: tan(asin 0.16) = 0.162088) and its ray intensity is exp(-2 G rho^2) per
#: unit pupil-PLANE area -- a Gaussian in tan(theta), limited at rho <= 1.


#: [first fold q (inf if none), largest q with a finite determinant] of the last ray_grid_exit_point call
Q_FOLD = [np.inf, np.nan]


def ray_grid_exit_point(ix, iy, mx, my, n=int(os.environ.get('D_LARCH_REF_NRAY', '1201')), extent=2.6):
    xe0 = 0.0 if ix < 0 else R.OFF[ix]
    ye0 = 0.0 if iy < 0 else R.OFF[iy]
    th0 = LAM / (np.pi * W0_REF)
    t = np.linspace(-extent, extent, n) * th0
    TL, TM = np.meshgrid(t, t)
    Ls, Ms = np.sin(TL).ravel(), np.sin(TM).ravel()
    from lumenairy.raytrace.surface import RayBundle
    nr = Ls.size
    b0 = RayBundle(x=np.full(nr, xe0), y=np.full(nr, ye0), z=np.zeros(nr), L=Ls, M=Ms,
                   N=np.sqrt(1 - Ls ** 2 - Ms ** 2), wavelength=LAM, alive=np.ones(nr, bool),
                   opd=np.zeros(nr))
    b1 = trace(b0, R.pre_surfaces(), LAM, output_filter='last').image_rays
    ok = np.asarray(b1.alive, bool)
    # the aperture as a normalised radius q (edge at q = 1): the launch NA cut
    # and / or the stop at the DOE plane, whichever is tighter for the ray
    q = np.zeros(nr)
    qparts = []                     # each aperture separately (each a smooth map; their max has a kink)
    _obna = float(os.environ.get('D_LARCH_REF_OBNA', '0'))
    if APOD == 'zemax' and _obna <= 0:
        _obna = 0.16
    if APOD == 'zemax_tan':
        _Nn = np.sqrt(np.clip(1 - Ls ** 2 - Ms ** 2, 1e-12, 1))
        qparts.append(np.hypot(Ls / _Nn, Ms / _Nn) / TAN_NA)
        q = np.maximum(q, qparts[-1])
    if _obna > 0:
        qparts.append(np.hypot(Ls, Ms) / _obna)
        q = np.maximum(q, qparts[-1])
    xd, yd = np.asarray(b1.x), np.asarray(b1.y)
    if STOP_D_M > 0:
        qparts.append(np.hypot(xd, yd) / (0.5 * STOP_D_M))
        q = np.maximum(q, qparts[-1])
    if STOP_PLANE == 'exit':
        ok &= q <= 1.0
    # DOE order (mx, my): direction cosines shifted by the grating
    Ld = np.asarray(b1.L) + mx * LAM / PERIOD
    Md = np.asarray(b1.M) + my * LAM / PERIOD
    b2in = RayBundle(x=xd, y=yd, z=np.zeros(nr), L=Ld, M=Md, N=np.sqrt(np.clip(1 - Ld ** 2 - Md ** 2, 0, 1)),
                     wavelength=LAM, alive=ok.copy(), opd=np.zeros(nr))
    b2 = trace(b2in, R.exit_surfaces(), LAM, output_filter='last').image_rays
    ok &= np.asarray(b2.alive, bool)
    xo = np.asarray(b2.x).reshape(n, n)
    yo = np.asarray(b2.y).reshape(n, n)
    S = (np.asarray(b1.opd) + np.asarray(b2.opd) + mx * LAM / PERIOD * xd + my * LAM / PERIOD * yd).reshape(n, n)
    ok = ok.reshape(n, n)
    h = t[1] - t[0]
    dxo_y, dxo_x = np.gradient(np.where(ok, xo, np.nan), h, h)
    dyo_y, dyo_x = np.gradient(np.where(ok, yo, np.nan), h, h)
    sdet = dxo_x * dyo_y - dxo_y * dyo_x
    det = np.abs(sdet)
    # FOLD CHECK (2026-12-07, after the achromat agent's finding in study45_scripts\wave\rb_exact_ref.py):
    # outside the stop the map launch direction -> exit-plane position can fold back (a caustic of rays
    # the stop removes anyway).  Rays past a fold overlap the beam edge on the exit plane and corrupt the
    # interpolated field.  The smallest q at which the SIGNED ray-tube determinant changes sign (relative
    # to the beam centre) is the fold; the build is refused below when it lies inside the taper's outer
    # radius.
    _qg = q.reshape(n, n)
    _s0 = np.sign(sdet[n // 2, n // 2])
    _flip = ok & np.isfinite(sdet) & (np.sign(sdet) != _s0) & (sdet != 0)
    Q_FOLD[0] = float(np.min(_qg[_flip])) if _flip.any() else np.inf
    _fin = ok & np.isfinite(sdet)
    Q_FOLD[1] = float(np.max(_qg[_fin])) if _fin.any() else np.nan
    if APOD == 'zemax':
        s2 = np.sin(TL) ** 2 + np.sin(TM) ** 2
        Iin = np.exp(-2 * 2.3 * s2 / 0.16 ** 2) * np.cos(TL) * np.cos(TM)
    elif APOD in ('zemax_tan', 'tan'):
        _Ls, _Ms = np.sin(TL), np.sin(TM)
        _Nn = np.sqrt(np.clip(1 - _Ls ** 2 - _Ms ** 2, 1e-12, 1))
        _tx, _ty = _Ls / _Nn, _Ms / _Nn
        _a, _b = np.gradient(_tx, h, h)
        _c, _d = np.gradient(_ty, h, h)
        _g2 = 2 * 2.3 / TAN_NA ** 2 if APOD == 'zemax_tan' else 2 / th0 ** 2
        Iin = np.exp(-_g2 * (_tx ** 2 + _ty ** 2)) * np.abs(_b * _c - _a * _d)
    else:
        Iin = np.exp(-2 * (TL ** 2 + TM ** 2) / th0 ** 2)
    taper = None
    if STOP_PLANE == 'pupil':
        # The first rays the lens rims stop (q_lost) would leave a hard edge on the exit plane -- the
        # wrong-plane edge this mode removes.  Taper the amplitude smoothly (raised cosine) from
        # q_a = (1 + q_b) / 2 to q_b = q_lost - 0.005, well outside the pupil stop at q = 1.
        # q of a DEAD ray cannot be read from its (frozen) DOE position -- a ray stopped by a
        # collimator rim keeps the rim's coordinates (2026-12-06: that read 1.055 for a loss that
        # is at q ~ 1.35).  Use its launch direction instead: q as a function of the launch
        # tan-radius, interpolated from the live rays.
        lost0 = (~np.asarray(b2.alive, bool)).reshape(n, n) & (Iin > 1e-12 * np.nanmax(Iin))
        _tr = np.hypot(np.tan(TL), np.tan(TM))
        _live = np.asarray(b2.alive, bool).reshape(n, n)
        _o = np.argsort(_tr[_live])
        _qf = lambda tr: np.interp(tr, _tr[_live][_o], q.reshape(n, n)[_live][_o])
        ql0 = float(_qf(_tr[lost0].min())) if lost0.any() else 1.25
        _QL0 = ql0
        qb = min(ql0, 1.25) - 0.005
        qa = 0.5 * (1.0 + qb)
        if os.environ.get('D_LARCH_REF_TAPER'):          # DIAGNOSTIC: 'qa,qb' (taper-sensitivity check)
            qa, qb = (float(v) for v in os.environ['D_LARCH_REF_TAPER'].split(','))
        qq2 = q.reshape(n, n)
        wamp = np.where(qq2 <= qa, 1.0, np.where(qq2 >= qb, 0.0, 0.5 * (1 + np.cos(np.pi * (qq2 - qa) / (qb - qa)))))
        Iin = Iin * wamp ** 2
        taper = (qa, qb)
    _qouter = taper[1] if taper else 1.0
    if Q_FOLD[0] <= _qouter:
        raise RuntimeError('ray-map FOLD at q = %.4f lies inside the outer radius of the amplitude support '
                           '(q = %.4f): rays past the fold overlap the beam edge on the exit plane; '
                           'reference REFUSED' % (Q_FOLD[0], _qouter))
    print('[ref] fold check: launch -> exit-plane map %s; amplitude support ends at q = %.4f'
          % (('folds first at q = %.4f' % Q_FOLD[0]) if np.isfinite(Q_FOLD[0]) else
             ('does not fold up to q = %.4f (edge of the ray grid)' % Q_FOLD[1]), _qouter), flush=True)
    Iout = Iin / det
    good = ok & np.isfinite(Iout) & np.isfinite(det) & (det > 0)
    if STOP_PLANE == 'pupil':
        good &= Iout > 0
    pup = None
    if STOP_PLANE == 'pupil':
        # image-space direction of every ray and its aperture radius q, for the
        # pupil-plane stop (rays that meet any lens rim are already dead)
        Lo = np.asarray(b2.L).reshape(n, n)
        Mo = np.asarray(b2.M).reshape(n, n)
        q_lost = _QL0
        pup = (Lo[good], Mo[good], [qp.reshape(n, n)[good] for qp in qparts],
               (Lo[n // 2, n // 2], Mo[n // 2, n // 2]), (q_lost, taper))
    return xo[good], yo[good], S[good], Iout[good], int((~ok).sum()), pup


def pupil_stop_mask(N, dx, pup, deg=10):
    """Hard stop in the image-space angular spectrum (area-weighted edge bins).

    Each aperture radius q_k(L, M) (launch NA cut, stop at the DOE plane) --
    of the ray leaving in direction (L, M) -- is a smooth map, fitted by a
    degree-``deg`` polynomial over the rays with q_k < 1.3 and evaluated on
    the FFT grid; an edge bin keeps clip(0.5 - d / df, 0, 1), d the signed
    distance to q_k = 1 (direction cosine), df = lam / (N dx).  The mask is
    the product over the apertures.  Returns (mask on the fftfreq grid,
    report)."""
    Lr, Mr, qps, (Lc, Mc), (q_lost, taper) = pup
    sc = 0.3
    terms = [(i, d - i) for d in range(deg + 1) for i in range(d + 1)]
    f = np.fft.fftfreq(N, dx) * LAM
    df = LAM / (N * dx)
    rep = dict(fit_degree=deg, parts=[], q_first_ray_lost_in_optics=q_lost, exit_taper_q=taper,
               fitted='q^2 (a polynomial; q itself has a cone point at the centre)')
    mask = np.zeros((N, N), np.float32)
    qmin = np.min(np.vstack(qps), axis=0) if qps else None
    rad = float(np.hypot(Lr[np.max(np.vstack(qps), axis=0) < 1.2] - Lc,
                         Mr[np.max(np.vstack(qps), axis=0) < 1.2] - Mc).max())
    ii = np.nonzero(np.abs(f - Lc) <= rad)[0]
    jj = np.nonzero(np.abs(f - Mc) <= rad)[0]
    U, V = np.meshgrid((f[ii] - Lc) / sc, (f[jj] - Mc) / sc)
    sub = np.where(np.hypot(U * sc, V * sc) <= rad, 1.0, 0.0)
    u1, v1 = (f[ii] - Lc) / sc, (f[jj] - Mc) / sc          # 1-D: terms are outer products
    Up = [np.ones_like(u1)]
    Vp = [np.ones_like(v1)]
    for _k in range(deg):
        Up.append(Up[-1] * u1)
        Vp.append(Vp[-1] * v1)
    del U, V
    for qr in qps:
        sel = qr < 1.3
        u, v, qq = (Lr[sel] - Lc) / sc, (Mr[sel] - Mc) / sc, qr[sel] ** 2
        step = max(1, u.size // 400000)
        B = np.column_stack([u[::step] ** i * v[::step] ** j for i, j in terms])
        cf, *_ = np.linalg.lstsq(B, qq[::step], rcond=None)
        band = np.abs(qq - 1) < 0.1
        res = 0.5 * (np.column_stack([u[band] ** i * v[band] ** j for i, j in terms]) @ cf - qq[band])  # ~ error in q
        e1 = np.abs(qq - 1) < 0.004
        rep['parts'].append(dict(fit_max_in_edge_band=float(np.max(np.abs(res))) if band.any() else None,
                                 fit_rms_in_edge_band=float(np.sqrt(np.mean(res ** 2))) if band.any() else None,
                                 edge_radius_dircos=float(np.median(np.hypot(u[e1], v[e1])) * sc) if e1.any() else None))
        Q = np.zeros_like(sub)
        dQu = np.zeros_like(sub)
        dQv = np.zeros_like(sub)
        for c, (i, j) in zip(cf, terms):
            Q += np.outer(c * Vp[j], Up[i])
            if i:
                dQu += np.outer((c * i / sc) * Vp[j], Up[i - 1])
            if j:
                dQv += np.outer((c * j / sc) * Vp[j - 1], Up[i])
        d = (Q - 1.0) / np.maximum(np.hypot(dQu, dQv), 1e-12)
        sub = sub * np.clip(0.5 - d / df, 0.0, 1.0)
        del Q, dQu, dQv, d
    mask[np.ix_(jj, ii)] = sub
    rep['fit_max_in_edge_band'] = max(p['fit_max_in_edge_band'] or 0 for p in rep['parts'])
    rep['fit_rms'] = max(p['fit_rms_in_edge_band'] or 0 for p in rep['parts'])
    del qmin, Up, Vp
    return mask, rep


def leg_transfer(N, dx):
    """Exact transfer function of the leg after the window exit on the fftfreq
    grid: fold -> air TRAIL; plate -> air gap + glass slab (propagating waves
    only; Fresnel reflections ignored, as in Zemax's Huygens PSF)."""
    f = np.fft.fftfreq(N, dx)
    fx2 = f[None, :] ** 2
    H = np.empty((N, N), np.complex128)
    for r0 in range(0, N, 512):
        F2 = fx2 + f[r0:r0 + 512, None] ** 2
        kza = np.sqrt(np.maximum(1.0 / LAM ** 2 - F2, 0.0))
        if SUBSTRATE == 'plate':
            gap, t, _gl, n = substrate_leg()
            kzg = np.sqrt(np.maximum(n * n / LAM ** 2 - F2, 0.0))
            ph = gap * kza + t * kzg
        else:
            ph = TRAIL * kza
        H[r0:r0 + 512] = np.where(F2 < 1.0 / LAM ** 2, np.exp(2j * np.pi * ph), 0.0)
    return H


def ray_grid_exit(xe, ye, L, M, w, n=int(os.environ.get('D_LARCH_REF_NRAY', '1201')), extent=2.6):
    t = np.linspace(-extent, extent, n) * w
    TX, TY = np.meshgrid(t, t)
    xi = (TX + xe).ravel()
    yi = (TY + ye).ravel()
    b = trace(pc._bundle(xi, yi, L, M, LAM), R.exit_surfaces(), LAM,
              output_filter='last').image_rays
    alive = np.asarray(b.alive, bool).reshape(n, n)
    ok = alive.copy()
    h = t[1] - t[0]
    wgt = np.ones((n, n))
    if STOP_D_M > 0:
        rs = 0.5 * STOP_D_M
        inside = ((xi ** 2 + yi ** 2) <= rs ** 2).reshape(n, n)
        if STOP_MODE == 'area':
            rr = np.hypot(xi, yi).reshape(n, n)
            edge = np.abs(rr - rs) <= 0.75 * h
            wgt = inside.astype(float)
            sub = (np.arange(16) + 0.5) / 16 - 0.5
            SX, SY = np.meshgrid(sub, sub)
            XI, YI = xi.reshape(n, n), yi.reshape(n, n)
            for j0, i0 in zip(*np.nonzero(edge)):
                wgt[j0, i0] = np.mean(np.hypot(XI[j0, i0] + SX * h, YI[j0, i0] + SY * h) <= rs)
        else:
            ok &= inside
    xo = b.x.reshape(n, n)
    yo = b.y.reshape(n, n)
    S = (b.opd + L * xi + M * yi).reshape(n, n)
    dxo_y, dxo_x = np.gradient(np.where(ok, xo, np.nan), h, h)
    dyo_y, dyo_x = np.gradient(np.where(ok, yo, np.nan), h, h)
    det = np.abs(dxo_x * dyo_y - dxo_y * dyo_x)
    Iin = np.exp(-2 * (TX ** 2 + TY ** 2) / w ** 2) * wgt
    Iout = Iin / det
    good = ok & np.isfinite(Iout) & np.isfinite(det) & (det > 0)
    if STOP_D_M > 0 and STOP_MODE == 'area':
        # keep the zero-weight rays just outside the edge so the interpolated
        # amplitude falls to zero across one cell, as the chain's grid does
        good &= (wgt > 0) | (np.hypot(xi, yi).reshape(n, n) <= 0.5 * STOP_D_M + 1.5 * h)
    if STOP_PLANE == 'pupil':
        raise SystemExit("D_LARCH_REF_STOP_PLANE=pupil is implemented for D_LARCH_REF_START=point only")
    return xo[good], yo[good], S[good], Iout[good], int((~ok).sum()), None


def profile_metrics(I, dxf):
    n = I.shape[0]
    x = (np.arange(n) - n // 2) * dxf
    X, Y = np.meshgrid(x, x)
    j, i = np.unravel_index(np.argmax(I), I.shape)
    pk = I[j, i]
    near = ((X - x[i]) ** 2 + (Y - x[j]) ** 2) < (20e-6) ** 2
    wgt = np.where(near & (I > 1e-3 * pk), I, 0.0)
    cx = float((wgt * X).sum() / wgt.sum())
    cy = float((wgt * Y).sum() / wgt.sum())
    r = np.hypot(X - cx, Y - cy)
    tot = I.sum()
    out = dict(cx=cx, cy=cy, peak=float(pk))
    for rr in (3e-6, 5e-6, 8e-6):
        out[f'ee{int(rr*1e6)}'] = float(I[r <= rr].sum() / tot)
    ann = (r >= 6e-6) & (r <= 10e-6)
    out['annulus_6_10_dB'] = float(10 * np.log10(I[ann].mean() / pk))
    sm = R.spot_metrics(np.sqrt(I).astype(complex), dxf)
    out['fwhm_x'] = sm['fwhm_x']
    out['fwhm_y'] = sm['fwhm_y']
    return out


def main():
    outdir = sys.argv[1]
    N = int(sys.argv[2])
    dx = float(sys.argv[3]) * 1e-6
    emitters = [tuple(int(v) for v in s.split(',')) for s in sys.argv[4].split(';')]
    orders = [tuple(int(v) for v in s.split(',')) for s in sys.argv[5].split(';')]
    os.makedirs(outdir, exist_ok=True)
    k = 2 * np.pi / LAM
    x = pc.grid(N, dx)
    X, Y = np.meshgrid(x, x)
    dzs = np.arange(-30e-6, 30e-6 + 1e-12, 0.5e-6)
    print(f"exact-eikonal reference, design larch: N={N} dx={dx*1e6} um, leg {TRAIL*1e3:.6f} mm, "
          f"lumenairy {la.__file__}", flush=True)
    for (ix, iy) in emitters:
        xe, ye, Le, Me, w = R.emitter_at_doe(ix, iy)
        for (mx, my) in orders:
            t0 = time.perf_counter()
            L = Le + mx * LAM / PERIOD
            M = Me + my * LAM / PERIOD
            ch = trace(pc._bundle(np.array([xe]), np.array([ye]), L, M, LAM),
                       plate_surfaces() if SUBSTRATE == 'plate' else R.exit_surfaces(trailing=TRAIL),
                       LAM, output_filter='last').image_rays
            xl, yl = float(ch.x[0]), float(ch.y[0])
            xo, yo, S, Iout, ndead, pup = (ray_grid_exit_point(ix, iy, mx, my) if START == 'point'
                                           else ray_grid_exit(xe, ye, L, M, w))
            pts = np.column_stack([xo, yo])
            i0 = max(0, int(np.floor(xo.min() / dx)) + N // 2 - 2)
            i1 = min(N, int(np.ceil(xo.max() / dx)) + N // 2 + 3)
            j0 = max(0, int(np.floor(yo.min() / dx)) + N // 2 - 2)
            j1 = min(N, int(np.ceil(yo.max() / dx)) + N // 2 + 3)
            # interpolate S minus its quadratic fit (small remainder), and sqrt(I)
            B = np.column_stack([np.ones_like(xo), xo, yo, xo * xo, xo * yo, yo * yo])
            cf, *_ = np.linalg.lstsq(B, S, rcond=None)
            from scipy.spatial import Delaunay
            tri = Delaunay(pts)
            Xs, Ys = X[j0:j1, i0:i1], Y[j0:j1, i0:i1]
            Sr = LinearNDInterpolator(tri, S - B @ cf)(Xs, Ys)
            A = LinearNDInterpolator(tri, np.sqrt(Iout))(Xs, Ys)
            # cf[0] (the fit's constant) MUST be added back: without it each reference loses its own piston,
            # harmless for one emitter but it breaks the relative phase of a COHERENT sum of references
            # (2026-12-07: study83e minus reference spot phase spread 1.7 rad rms, quadratic in the site).
            # D_LARCH_REF_DROP_PISTON=1 reproduces the old behaviour (references built before 2026-12-07).
            _c0 = 0.0 if os.environ.get('D_LARCH_REF_DROP_PISTON') == '1' else cf[0]
            Sq = _c0 + cf[1] * Xs + cf[2] * Ys + cf[3] * Xs * Xs + cf[4] * Xs * Ys + cf[5] * Ys * Ys
            E = np.zeros((N, N), complex)
            m = np.isfinite(Sr) & np.isfinite(A)
            E[j0:j1, i0:i1] = np.where(m, A * np.exp(1j * k * (Sq + np.nan_to_num(Sr))), 0)
            del Sr, A, Sq, Xs, Ys
            mrep = None
            if SUBSTRATE == 'fold' and STOP_PLANE == 'exit':
                Ei = la.angular_spectrum_propagate(E, TRAIL, LAM, dx)
            else:
                A_ = np.fft.fft2(E)
                del E
                if STOP_PLANE == 'pupil':
                    msk, mrep = pupil_stop_mask(N, dx, pup)
                    p0 = float(np.sum(np.abs(A_) ** 2))
                    A_ *= msk
                    mrep['power_kept_by_pupil_stop'] = float(np.sum(np.abs(A_) ** 2)) / p0
                    del msk
                    print(f"    pupil stop: q-fit in the edge band rms {mrep['fit_rms']:.2e}, max "
                          f"{mrep['fit_max_in_edge_band']:.2e} (per aperture {mrep['parts']}); first ray lost in "
                          f"the optics at q = {mrep['q_first_ray_lost_in_optics']}; power kept "
                          f"{mrep['power_kept_by_pupil_stop']:.6f}", flush=True)
                A_ *= leg_transfer(N, dx)
                Ei = np.fft.ifft2(A_)
                del A_
            E = None
            del E
            half = 128
            ic = int(round(xl / dx)) + N // 2
            jc = int(round(yl / dx)) + N // 2
            crop = Ei[jc - half:jc + half, ic - half:ic + half].copy()
            # optional WIDE crop (D_LARCH_REF_WIDE_HALF pixels each side, complex64), for pupil
            # comparisons that need a fine angular-spectrum grid (e.g. against the chain's coarse tile)
            _wh = int(os.environ.get('D_LARCH_REF_WIDE_HALF', '0'))
            crop_wide = Ei[jc - _wh:jc + _wh, ic - _wh:ic + _wh].astype(np.complex64) if _wh else np.zeros(0, np.complex64)
            frac = float(np.sum(np.abs(crop) ** 2) / np.sum(np.abs(Ei) ** 2))
            del Ei
            cx0 = (ic - N // 2) * dx
            cy0 = (jc - N // 2) * dx
            pk = []
            for dz in dzs:
                F = la.angular_spectrum_propagate(crop, float(dz), LAM, dx) if dz else crop
                pk.append(float(np.max(np.abs(R.upsample(F[96:160, 96:160], 4)) ** 2)))
            dzb = float(dzs[int(np.argmax(pk))])
            up = 8
            Id = np.abs(R.upsample(crop[64:192, 64:192], up)) ** 2
            Fb = la.angular_spectrum_propagate(crop, dzb, LAM, dx)
            Ib = np.abs(R.upsample(Fb[64:192, 64:192], up)) ** 2
            md = profile_metrics(Id, dx / up)
            mb = profile_metrics(Ib, dx / up)
            _sfx = (f'_stop{STOP_D_M*1e3:.3f}mm'.replace('.', 'p') if STOP_D_M > 0 else '_nostop')
            _sfx += '_pointsrc' if START == 'point' else ''
            _sfx += '_zapod' if (START == 'point' and APOD == 'zemax') else ''
            _sfx += '_zapodtan' if (START == 'point' and APOD == 'zemax_tan') else ''
            _sfx += ('_obna%s' % os.environ['D_LARCH_REF_OBNA'].replace('.', 'p')) if os.environ.get('D_LARCH_REF_OBNA') else ''
            _sfx += '_apodtan' if (START == 'point' and APOD == 'tan') else ''
            _sfx += ('_w%.2f' % (W0_REF * 1e6)).replace('.', 'p') if abs(W0_REF - 4e-6) > 1e-12 else ''
            _sfx += '_plate' if SUBSTRATE == 'plate' else ''
            _sfx += '_pupilstop' if STOP_PLANE == 'pupil' else ''
            _sfx += ('_taper' + os.environ['D_LARCH_REF_TAPER'].replace(',', '-').replace('.', 'p')) if os.environ.get('D_LARCH_REF_TAPER') else ''
            fn = os.path.join(outdir, f'exact_eikonal_ref_d_larch_em{ix}{iy}_m{mx:+d}{my:+d}{_sfx}.npz')
            np.savez_compressed(
                fn, crop_design=crop, crop_wide=crop_wide, dx=dx, crop_centre_xy=np.array([cx0, cy0]),
                piston_kept=(os.environ.get('D_LARCH_REF_DROP_PISTON') != '1'), fit_constant_m=float(cf[0]),
                chief_landing_xy=np.array([xl, yl]), lam=LAM, dz_best_peak=dzb,
                I_design_up=Id.astype(np.float32), I_best_up=Ib.astype(np.float32),
                dx_up=dx / up, up_centre_xy=np.array([cx0, cy0]),
                emitter=np.array([ix, iy]), order=np.array([mx, my]), w_doe=w,
                design_plane_leg=TRAIL, substrate=SUBSTRATE, stop_plane=STOP_PLANE, w0=W0_REF,
                apod=APOD, start=START, pupil_stop_report=str(mrep), crop_power_fraction=frac, n_dead_rays=ndead, stop_diameter_m=STOP_D_M,
                metrics_design=np.array(sorted(md.items()), dtype=object),
                metrics_best=np.array(sorted(mb.items()), dtype=object),
                note='crop_design[i,j] is the field at x = crop_centre_x + (j-128)*dx, '
                     'y = crop_centre_y + (i-128)*dx on the design image plane; '
                     'I_*_up are |E|^2 of the central 128x128 of the crop Fourier-upsampled '
                     '8x (pixel dx_up, centred at up_centre_xy); best = peak-intensity plane, '
                     'dz_best_peak (m) past the design plane.')
            print(f"  em({ix},{iy}) order ({mx:+d},{my:+d}): chief ({xl*1e3:+.5f},{yl*1e3:+.5f}) mm, "
                  f"dead rays {ndead}, best dz {dzb*1e6:+.1f} um | design: FWHM {md['fwhm_x']*1e6:.3f} x "
                  f"{md['fwhm_y']*1e6:.3f} um EE3/5/8 {md['ee3']:.4f}/{md['ee5']:.4f}/{md['ee8']:.4f} "
                  f"annulus6-10 {md['annulus_6_10_dB']:+.1f} dB | best: FWHM {mb['fwhm_x']*1e6:.3f} x "
                  f"{mb['fwhm_y']*1e6:.3f} EE3/5/8 {mb['ee3']:.4f}/{mb['ee5']:.4f}/{mb['ee8']:.4f} "
                  f"annulus {mb['annulus_6_10_dB']:+.1f} dB | crop {frac:.4f} | {time.perf_counter()-t0:.0f} s"
                  f" -> {fn}", flush=True)


if __name__ == '__main__':
    main()
