"""Multi-congruence detection by LOCAL SPECTRAL PURITY (detector C).

WHY A THIRD DETECTOR.  The traced chain's entry gate had two (``carrier.py``,
"P3 -- multi-congruence detection"): A, the wrapped nearest-neighbour phase
increment rms, and B, the spread of the local wavevector about its regional
mean (``fga._tilt_dispersion``).  Both read the field through its local PHASE
GRADIENT, and two comparable beams crossing at a small angle defeat that
structurally: their sum is a real cosine fringe times ONE mean carrier, so
every phase increment inside a lobe reports the MEAN direction and all the
multi-valuedness sits in the amplitude nulls.  B's own documented floor is a
crossing half-angle of ~19 mrad.  The design-larch 64-emitter launch spans
+-2.85 mrad about the carrier at the grating -- 7x below that floor -- and the
gate never fired on it while the chain lost 14 % of the frame power (refactor
stage 1, package 1b).

WHAT THIS MEASURES.  The field is cut into Hann-windowed tiles about one beam
radius across (50 % overlap).  Within one tile a SINGLE congruence is locally
one plane wave plus a slow envelope, so the tile's spectrum is ONE main lobe;
K congruences that differ in direction by more than the lobe width give K
lobes.  ``impurity`` = 1 - (power inside +-``r_bins`` of the tile's spectral
peak) / (tile spectral power), averaged over the tiles with the tiles' own
power as weight.  Reading:

* ~0.0-0.1 for one congruence (smooth aberration, a clipped or propagated
  beam, a hard top hat at most ~0.06);
* ~0.5 for two equal beams, ~1 - 1/K for K equal beams.

A strong residual CURVATURE (carrier mismatch) also spreads each tile's
spectrum, although it is one congruence.  So the measurement is made twice:
as is, and after removing the curvature the tiles' own peak directions imply
(a power-weighted linear fit of peak wavevector against tile centre, i.e. the
best-fit quadratic phase).  The SMALLER impurity is reported: removing a
quadratic phase cannot make several crossing beams look like one, so the
minimum is safe in the direction that matters.

DETECTION FLOOR.  Two beams are resolved when their directions differ by more
than ~2 spectral bins of a tile, i.e. by more than ~2 lambda / (tile width).
With tiles one beam radius wide that is ~2 lambda / w: for the design-larch
DOE-plane beam (w ~ 3 mm at 1.31 um) about 0.9 mrad of separation, against
B's ~38 mrad.  It does not depend on the grid pitch (measured identical at
dx = 5, 10, 20 um on the fixtures of ``tests/unit/test_multi_congruence_
detector.py``), because tiles are sized in metres.

WHAT C DOES NOT SEE, AND DETECTOR D.  Beams that do not overlap in space
(each tile holds one) read as one congruence per tile.  Measured on design
larch: two corner emitters of the 8x8 array with a 2 mm launch plane arrive at
the DOE as two DISJOINT beams (0.46 of the power each) and C reads 0.08 --
but a GLOBAL model such as the stationary-phase launch, which fits one
potential to the whole residual, treats them as one, and the chain gained
11 % of power at the fine retrace with the launch left on at the groups C
passed.  Detector D (:func:`_separated`) labels the connected bright regions
and compares the mean directions of those holding >= 5 % of the power; two
that differ by more than 4 diffraction angles are two congruences.  The two
lobes of a Hermite-Gauss mode, a donut, and separated PARALLEL emitters pass
(one direction).  :func:`is_multi_congruence` is the combined verdict.

A second beam much weaker than the first (power ratio 1:10 reads ~0.09) is
below the default threshold by design: the gate is for comparable-power
beams.

MEASURED BLIND SPOTS of C and D together (refactor 1b review; a w = 1.5 mm
Gaussian on 1024 x 10 um at 1.31 um, the second beam's power relative to the
first, the full angle between them, against the 0.20 threshold):

* two EQUAL beams 2 mrad apart are MISSED (0.099; 1 mrad 0.073), caught at
  4 mrad (0.501) -- the ~2 lambda / w floor above (1.75 mrad here) is
  optimistic by 1.3-2.3x;
* a 1:2 pair is MISSED at 2 mrad (0.130), caught at 4 mrad (0.335);
* a 1:4 pair is MARGINAL: 0.202 at 4-16 mrad;
* a 1:10 pair is NEVER caught (0.093-0.094 at 4-16 mrad);
* a pair differing only in CURVATURE is MISSED (a plane wave and an R = 1 m
  sphere read 0.044; R = 0.2 m is caught at 0.42).

A silent verdict is not proof of one congruence: these detectors are a
safety net for comparable-power beams at resolved separations.  Each miss is
pinned by a strict expected failure in
``tests/unit/test_multi_congruence_detector.py``.  A FOCAL field (an Airy pattern at focus) reads ~0.25 and is refused:
it is a caustic, where rays from every direction cross -- also outside the
traced element's one-direction-per-pixel premise.
"""
from __future__ import annotations

import numpy as np

#: Refusal threshold on the impurity.  Measured on the fixtures (see module
#: docstring): one congruence <= 0.065 (hard top hat), <= 0.42 only for a
#: 43-rad residual defocus before the curvature pass (<= 0.01 after it); two
#: equal beams >= 0.50, 64 emitters 0.89-0.94.  0.25 sits ~4x above the
#: single-congruence population and 2x below the two-beam floor.
SPECTRAL_IMPURITY_THRESH = 0.20

#: Main-lobe half-width counted as "the one congruence", in tile bins.  The
#: Hann main lobe is +-2 bins.
_R_BINS = 2
#: Zero-padding factor of each tile FFT (bin interpolation).
_PAD = 2
#: Tiles whose windowed power is below this fraction of the brightest tile's
#: are skipped (they carry no weight anyway, and cost an FFT each).
_TILE_POWER_FLOOR = 1e-3
#: Tile width in units of the field's rms radius.
_TILE_FRAC = 1.0
_MIN_TILE = 16
#: Largest tile in pixels before the field is block-averaged (cost cap).
_MAX_TILE = 64
#: Half-width of the crop about the power centroid, in rms radii.
_CROP_RADII = 4.0
#: A tile reading above this is re-measured after removing its own best-fit
#: quadratic phase (one strongly-curved congruence vs several directions).
_LOCAL_DECHIRP_FROM = 0.05
#: Detector D (spatially separated congruences): bright-region level as a
#: fraction of peak intensity (above an Airy first ring's 1.75 %), minimum
#: power per component, and the direction difference in diffraction angles.
_SEP_LEVEL = 0.05
_SEP_MIN_POWER = 0.05
_SEP_DIFF_FACTOR = 4.0


def _rms_radius(I, dx, dy, centre_px=False):
    ny, nx = I.shape
    x = (np.arange(nx) - nx / 2) * dx
    y = (np.arange(ny) - ny / 2) * dy
    P = I.sum()
    px, py = I.sum(axis=0), I.sum(axis=1)
    cx, cy = (px * x).sum() / P, (py * y).sum() / P
    r2 = ((px * (x - cx) ** 2).sum() + (py * (y - cy) ** 2).sum()) / P
    r = float(np.sqrt(max(r2, 0.0)))
    if not centre_px:
        return r
    return r, (int(round(cy / dy + ny / 2)), int(round(cx / dx + nx / 2)))


def _tiles(n, T):
    step = max(T // 2, 1)
    starts = list(range(0, max(n - T, 0) + 1, step))
    if starts and starts[-1] != n - T and n > T:
        starts.append(n - T)
    return starts


def _tile_impurity(tile, W2, M, rad):
    """``(1 - main-lobe fraction, peak row, peak col)`` of one tile, or
    ``(None, 0, 0)`` for an empty tile."""
    S = np.abs(np.fft.fft2(tile * W2, s=(M, M))) ** 2
    tot = float(S.sum())
    if not (tot > 0.0):
        return None, 0, 0
    ki, kj = divmod(int(np.argmax(S)), M)
    d_i = np.minimum(np.abs(np.arange(M) - ki), M - np.abs(np.arange(M) - ki))
    d_j = np.minimum(np.abs(np.arange(M) - kj), M - np.abs(np.arange(M) - kj))
    main = float(S[(d_i[:, None] ** 2 + d_j[None, :] ** 2) <= rad].sum())
    return 1.0 - main / tot, ki, kj


def _local_dechirp(tile):
    """``tile * exp(-i q(x, y))`` with ``q`` the tile's own best-fit QUADRATIC
    phase (pixel units), fitted by weighted least squares to the wrapping-safe
    neighbour phase increments (``angle(E[i+1] E[i]*)``, weight ``|E[i+1]
    E[i]|``): ``dq/dx = a + 2c x + e y``, ``dq/dy = b + 2d y + e x``."""
    T0, T1 = tile.shape
    from .._math.local_direction import neighbour_products
    gx = neighbour_products(tile, -1, xp=np)
    gy = neighbour_products(tile, -2, xp=np)
    yy, xx = np.mgrid[0:T0, 0:T1].astype(np.float64)
    yy -= T0 / 2.0
    xx -= T1 / 2.0
    xm = 0.5 * (xx[:, 1:] + xx[:, :-1])
    ym_x = yy[:, 1:]
    ym = 0.5 * (yy[1:, :] + yy[:-1, :])
    xm_y = xx[1:, :]
    wx = np.abs(gx).ravel()
    wy = np.abs(gy).ravel()
    sx = np.angle(gx).ravel()
    sy = np.angle(gy).ravel()
    # unknowns (a, b, c, d, e)
    Ax = np.stack([np.ones_like(wx), np.zeros_like(wx), 2 * xm.ravel(),
                   np.zeros_like(wx), ym_x.ravel()], axis=1)
    Ay = np.stack([np.zeros_like(wy), np.ones_like(wy), np.zeros_like(wy),
                   2 * ym.ravel(), xm_y.ravel()], axis=1)
    A = np.concatenate([Ax * wx[:, None], Ay * wy[:, None]])
    rhs = np.concatenate([sx * wx, sy * wy])
    if not (np.isfinite(A).all() and np.isfinite(rhs).all()):
        return tile
    try:
        coef = np.linalg.lstsq(A, rhs, rcond=None)[0]
    except np.linalg.LinAlgError:
        return tile
    _a, _b, c, d, e = coef
    return tile * np.exp(-1j * (c * xx ** 2 + d * yy ** 2 + e * xx * yy))


def _pass(E, dx, dy, T, collect=False):
    ny, nx = E.shape
    win = np.hanning(T)
    W2 = np.outer(win, win)
    M = _PAD * T
    f = np.fft.fftfreq(M)
    rad = (_R_BINS * _PAD) ** 2
    I = np.abs(E) ** 2
    ri, rj = _tiles(ny, T), _tiles(nx, T)
    pw = np.array([[float((I[i:i + T, j:j + T] * W2).sum()) for j in rj]
                   for i in ri])
    if pw.size == 0 or not (pw.max() > 0.0):
        return 0.0, []
    keep = pw >= _TILE_POWER_FLOOR * pw.max()
    acc = wsum = 0.0
    peaks = []
    for a, i0 in enumerate(ri):
        for b, j0 in enumerate(rj):
            if not keep[a, b]:
                continue
            tile = E[i0:i0 + T, j0:j0 + T]
            imp_t, ki, kj = _tile_impurity(tile, W2, M, rad)
            if imp_t is None:
                continue
            if imp_t > _LOCAL_DECHIRP_FROM:
                # One congruence whose direction VARIES across the tile (a
                # strong non-quadratic aberration, e.g. a quartic the carrier
                # does not describe) spreads the tile spectrum into a
                # continuous band; remove the tile's OWN best-fit quadratic
                # phase and measure again.  A quadratic cannot merge two
                # distinct plane waves, so the smaller reading is safe.
                imp_q, _, _ = _tile_impurity(_local_dechirp(tile), W2, M,
                                             rad)
                if imp_q is not None and imp_q < imp_t:
                    imp_t = imp_q
            p = pw[a, b]
            acc += p * imp_t
            wsum += p
            if collect:
                xc = (j0 + T / 2 - nx / 2) * dx
                yc = (i0 + T / 2 - ny / 2) * dy
                peaks.append((p, xc, yc, 2 * np.pi * f[kj] / dx,
                              2 * np.pi * f[ki] / dy))
    return (acc / wsum if wsum > 0.0 else 0.0), peaks


def spectral_impurity(env, dx, dy=None, wavelength=None, W=None):
    """Power-weighted local spectral impurity of ``env`` (see module doc).

    ``W`` (optional, same shape, metres) is a reference eikonal divided out
    first -- ``env * exp(-i k W)`` is what is measured, de-chirped band by band
    on the cropped, decimated copy, so a full-size complex residual is never
    built.  Returns ``(impurity, info)`` with ``info`` a dict of the tile size
    (px and m), the decimation, the two passes' readings and the fitted
    curvature.  Never raises on a degenerate field (returns 0.0)."""
    E = np.asarray(env)
    if E.ndim != 2 or E.size == 0:
        return 0.0, {'skipped': 'not a 2-D field'}
    dx = float(dx)
    dy = float(dx if dy is None else dy)
    I = np.abs(E) ** 2
    if not (I.sum() > 0.0) or not np.isfinite(I.sum()):
        return 0.0, {'skipped': 'zero or non-finite field'}
    s_r, (ci, cj) = _rms_radius(I, dx, dy, centre_px=True)
    T = int(2 ** np.round(np.log2(max(_TILE_FRAC * s_r / dx, 1.0))))
    T = int(np.clip(T, _MIN_TILE, min(E.shape)))
    # CROP to +-_CROP_RADII rms radii about the power centroid: tiles outside
    # carry no weight, and the crop bounds the memory of the de-chirped copy.
    h = int(np.ceil(_CROP_RADII * s_r / dx)) + T
    i0, i1 = max(0, ci - h), min(E.shape[0], ci + h)
    j0, j1 = max(0, cj - h), min(E.shape[1], cj + h)
    # COST CAP.  The tile count is ~constant (tiles are sized to the beam), so
    # the cost is set by the tile size in pixels.  Above _MAX_TILE the field is
    # block-averaged by D first: the measurement only needs angles out to the
    # residual's own band, and the tile still spans the same metres, so the
    # angular resolution (bins of lambda / tile width) is unchanged.
    D = 1
    while T // D > _MAX_TILE:
        D *= 2
    i1 = i0 + ((i1 - i0) // D) * D
    j1 = j0 + ((j1 - j0) // D) * D
    k0 = (2 * np.pi / float(wavelength)) if (W is not None
                                             and wavelength) else None
    if W is not None and k0 is None:
        raise ValueError('spectral_impurity: W needs the wavelength.')
    rows = []
    band = max(D, (1 << 22) // max(j1 - j0, 1) // D * D)
    for r0 in range(i0, i1, band):
        r1 = min(i1, r0 + band)
        blk = E[r0:r1, j0:j1].astype(np.complex128, copy=True)
        if W is not None:
            blk *= np.exp(-1j * k0 * np.asarray(W[r0:r1, j0:j1],
                                                dtype=np.float64))
        if D > 1:
            nr = (r1 - r0) // D
            blk = blk[:nr * D].reshape(nr, D, (j1 - j0) // D, D).mean(
                axis=(1, 3))
        rows.append(blk)
    E = np.concatenate(rows, axis=0) if rows else E[:0, :0]
    dx, dy, T = dx * D, dy * D, max(T // D, 1)
    if min(E.shape) < T:
        T = int(min(E.shape))
    if T < 4:
        return 0.0, {'skipped': 'field smaller than one tile'}
    imp1, peaks = _pass(E, dx, dy, T, collect=True)
    info = {'tile_px': T, 'tile_m': T * dx, 'decimation': D,
            'rms_radius_m': s_r, 'impurity_raw': imp1}
    if wavelength:
        info['separated'] = _separated(E, dx, dy, float(wavelength))
    imp = imp1
    if len(peaks) >= 3 and imp1 > 0.0:
        P = np.array(peaks)
        w = P[:, 0]
        bx = _wslope(P[:, 1], P[:, 3], w)
        by = _wslope(P[:, 2], P[:, 4], w)
        if bx != 0.0 or by != 0.0:
            ny, nx = E.shape
            x = (np.arange(nx) - nx / 2) * dx
            y = (np.arange(ny) - ny / 2) * dy
            E2 = (E * np.exp(-0.5j * by * y ** 2)[:, None]
                  * np.exp(-0.5j * bx * x ** 2)[None, :])
            imp2, _ = _pass(E2, dx, dy, T)
            info['impurity_dechirped'] = imp2
            info['curvature_rad_per_m2'] = (bx, by)
            if wavelength:
                k = 2 * np.pi / float(wavelength)
                info['curvature_radius_m'] = tuple(
                    (k / b if b != 0.0 else float('inf')) for b in (bx, by))
            imp = min(imp1, imp2)
    info['impurity'] = imp
    return float(imp), info


def separated_lobes(E, dx, dy, wavelength, curvature=False):
    """THE lobe reading of a field (detector D's, and the GBD guard's
    shared-wavefront test's): the connected bright regions (``|E|^2 >
    _SEP_LEVEL`` of peak) holding at least ``_SEP_MIN_POWER`` of the power,
    each with its power fraction, power-weighted mean DIRECTION (the angle of
    the summed neighbour products of the library's one local-direction
    estimator -- wrapping-safe), power centroid and rms radius.  Returns
    ``(lobes, n_regions)``, ``lobes`` a list of dicts in label order.

    ``curvature=True`` adds, per lobe, ``'curvature'``: the 2 x 2 symmetric
    local-curvature matrix ``K`` (rad/m) fitted INSIDE the lobe alone -- the
    power-weighted least-squares slope of its local direction deviations
    (from its own mean direction, wrapping-safe) against position about its
    own mean, over its bounding box.  Nothing from the other lobes enters
    it."""
    from scipy.ndimage import find_objects, label
    I = np.abs(E) ** 2
    pk = float(I.max()) if I.size else 0.0
    if not (pk > 0.0):
        return [], 0
    lab, n = label(I > _SEP_LEVEL * pk)
    if n < 2 and not curvature:
        return [], int(n)
    P = float(I.sum())
    k = 2 * np.pi / wavelength
    from .._math.local_direction import neighbour_products
    gx = neighbour_products(E, -1, xp=np)
    gy = neighbour_products(E, -2, xp=np)
    ny, nx = E.shape
    xs = (np.arange(nx) - nx / 2) * dx
    ys = (np.arange(ny) - ny / 2) * dy
    lobes = []
    sums = np.bincount(lab.ravel(), weights=I.ravel(), minlength=n + 1)
    boxes = find_objects(lab) if curvature else None
    for c in range(1, n + 1):
        if sums[c] < _SEP_MIN_POWER * P:
            continue
        m = lab == c
        mx = m[:, 1:] & m[:, :-1]
        my_ = m[1:, :] & m[:-1, :]
        if not (mx.any() and my_.any()):
            continue
        Sx, Sy = gx[mx].sum(), gy[my_].sum()
        tx = float(np.angle(Sx)) / (k * dx)
        ty = float(np.angle(Sy)) / (k * dy)
        Ic = np.where(m, I, 0.0)
        pc = float(Ic.sum())
        cx = float((Ic.sum(axis=0) * xs).sum() / pc)
        cy = float((Ic.sum(axis=1) * ys).sum() / pc)
        sig = float(np.sqrt(((Ic.sum(axis=0) * (xs - cx) ** 2).sum()
                             + (Ic.sum(axis=1) * (ys - cy) ** 2).sum()) / pc))
        lobe = {'power_frac': pc / P, 'direction': (tx, ty),
                'centroid': (cx, cy), 'rms_radius': max(sig, dx)}
        if curvature:
            lobe['curvature'] = _lobe_curvature(
                gx, gy, m, boxes[c - 1], Sx, Sy, xs, ys, k, dx, dy)
            if lobe['curvature'] is None:
                continue
        lobes.append(lobe)
    return lobes, int(n)


def _lobe_curvature(gx, gy, m, sl, Sx, Sy, xs, ys, k, dx, dy):
    """Symmetric 2 x 2 curvature fitted inside one lobe (see
    :func:`separated_lobes`), or ``None`` when it cannot be fitted."""
    s0, s1 = sl
    mb = m[s0, s1]
    gxb = gx[s0, s1.start:max(s1.stop - 1, s1.start)]
    gyb = gy[s0.start:max(s0.stop - 1, s0.start), s1]
    mxb = mb[:, 1:] & mb[:, :-1]
    myb = mb[1:, :] & mb[:-1, :]
    if not (mxb.any() and myb.any()):
        return None
    xb = xs[s1]
    yb = ys[s0]
    rows = []
    for g, mm, S, d, px, py in (
            (gxb, mxb, Sx, dx, 0.5 * (xb[1:] + xb[:-1])[None, :], yb[:, None]),
            (gyb, myb, Sy, dy, xb[None, :], 0.5 * (yb[1:] + yb[:-1])[:, None])):
        dev = np.angle(g[mm] * np.conj(S)) / (k * d)
        w = np.abs(g[mm])
        X = np.broadcast_to(px, g.shape)[mm]
        Y = np.broadcast_to(py, g.shape)[mm]
        W = w.sum()
        A = np.stack([X - (w * X).sum() / W, Y - (w * Y).sum() / W], 1)
        b = dev - (w * dev).sum() / W
        try:
            rows.append(np.linalg.lstsq((A * w[:, None]).T @ A,
                                        (A * w[:, None]).T @ b,
                                        rcond=1e-10)[0])
        except np.linalg.LinAlgError:
            return None
    K = np.array(rows)
    return 0.5 * (K + K.T)


def _separated(E, dx, dy, wavelength):
    """Detector D: SPATIALLY SEPARATED congruences.

    Detector C is local, so beams that do not overlap read one congruence per
    tile.  Measured on two corner emitters of a square emitter array (launch
    plane 2 mm): at the DOE the two beams are DISJOINT (two bright components
    of 0.46 of the power each) and C read 0.08 -- yet a GLOBAL model (the
    stationary-phase launch fits one potential to the whole residual) treats
    them as one, and the chain gained power at the fine retrace.  So: the
    lobes of :func:`separated_lobes` (the one lobe reading); two whose
    directions differ by more than ``_SEP_DIFF_FACTOR`` diffraction angles
    ``lambda / (2 pi sigma)`` (sigma the smaller component's rms radius) are
    two congruences.  Same-direction lobes (a Hermite-Gauss mode, separated
    parallel emitters, a clipped beam's rings) do not trip it."""
    out = {'n_major': 0, 'spread_rad': 0.0, 'threshold_rad': None,
           'hit': False}
    lobes, n = separated_lobes(E, dx, dy, wavelength)
    if n < 2:
        out['n_major'] = int(n)
        return out
    comps = [(lb['power_frac'], lb['direction'][0], lb['direction'][1],
              lb['rms_radius']) for lb in lobes]
    out['n_major'] = len(comps)
    best, thr_at_best, ratio = 0.0, None, -1.0
    for i in range(len(comps)):
        for j in range(i + 1, len(comps)):
            d = float(np.hypot(comps[i][1] - comps[j][1],
                               comps[i][2] - comps[j][2]))
            thr = _SEP_DIFF_FACTOR * wavelength / (
                2 * np.pi * min(comps[i][3], comps[j][3]))
            if d / thr > ratio:
                best, thr_at_best, ratio = d, thr, d / thr
    out['spread_rad'] = best
    out['threshold_rad'] = thr_at_best
    out['hit'] = bool(thr_at_best is not None and best > thr_at_best)
    out['components'] = [{'power_frac': c[0], 'direction_rad': (c[1], c[2]),
                          'rms_radius_m': c[3]} for c in comps[:8]]
    return out


def is_multi_congruence(impurity, info):
    """The verdict of detectors C and D together: ``(hit, reason)``."""
    if impurity > SPECTRAL_IMPURITY_THRESH:
        return True, (f"local spectral impurity {impurity:.3f} > "
                      f"{SPECTRAL_IMPURITY_THRESH}")
    sep = (info or {}).get('separated') or {}
    if sep.get('hit'):
        return True, (
            f"{sep['n_major']} spatially separated bright components whose "
            f"mean directions differ by {sep['spread_rad'] * 1e3:.3f} mrad "
            f"(> {sep['threshold_rad'] * 1e3:.3f} mrad = "
            f"{_SEP_DIFF_FACTOR:g} diffraction angles)")
    return False, ''


def _wslope(x, yv, w):
    W = w.sum()
    if not (W > 0.0):
        return 0.0
    mx, my = (w * x).sum() / W, (w * yv).sum() / W
    vx = (w * (x - mx) ** 2).sum()
    if not (vx > 0.0):
        return 0.0
    return float((w * (x - mx) * (yv - my)).sum() / vx)
