"""propagate_traced_carrier_chain: a sphere-frame co-moving leg landing near
its carrier's focus takes the EXACT-TRANSFER output conversion
(s1-landing-frame; :func:`carrier._exact_transfer_conversion`).

THE DEFECT.  A co-moving leg (Collins chirp-z, or the Sziklas step) reads its
input sphere ``S(R_in)`` as the parabola ``P(R_in)``, transports paraxially
and returns its envelope against the parabola of the output radius ``R_out``;
the chain then converted it to the exact sphere AT ``R_out`` in real space.
Far from the focus that is right; within a few Rayleigh ranges it is not (the
conversion's own error is about ``0.25 lambda / |R_out|`` in field): 55.7 %
128.5 um before the focus of an R 100 mm singlet.  The exact-transfer
conversion reads the leg's focal spectrum at ``s' = s / sqrt(1 - s^2)`` (the
leg stores a ray at ``tan(theta)``, the sphere at ``sin(theta)``) with the
Jacobian ``1 / (1 - s^2)`` and applies the exact transfer
``exp(i k R_out (sqrt(1 - s^2) - 1))``.

WHERE IT APPLIES (every leg records why or why not, ``landing_frame``):
(a) ``|R_out| < CHAIN_LANDING_FRAME_GATE_WAVELENGTHS * lambda`` (10000);
(c) ``|R_in| >= 3 |R_out|``; (b) after the leg, the output field is resolved
(alias <= 1e-8) and held by the window (edge <= 1e-3).  A TILTED carrier
keeps the real-space conversion; the exact-transfer one is computed as a check
and ``on_landing_frame_tilt`` disposes a disagreement above
``_FINAL_LEG_FOCUS_TOL``.

REFERENCE.  The exact angular spectrum of the leg's own input field (the
envelope the chain hands the leg times its exact sphere-frame carrier, tilted
when the carrier is), envelope FFT-upsampled by ``f`` so the carrier is
resolved, onto the leg's own output lattice.  Self-check: the same reference
at ``f + 1`` agrees to < 1e-6.  Field = relative L2 after the best complex
scale; phase rms = intensity-weighted rms phase difference where the reference
intensity is above 1e-2 of its peak.  "Off" is the conversion switched off
(``CHAIN_LANDING_FRAME_GATE_WAVELENGTHS = 0``, bitwise the behaviour before).
Every accuracy test also asserts that the same leg with the conversion off
fails its bar.
"""
import warnings

import numpy as np
import pytest
from scipy.signal import resample

import lumenairy as la
from lumenairy.propagators import carrier as C

LAM = 1.31e-6
K = 2.0 * np.pi / LAM
GATE = 'CHAIN_LANDING_FRAME_GATE_WAVELENGTHS'

# warnings these fixtures emit by design (named, not blanket-ignored)
_FIXTURE_WARNINGS = (
    'apply_real_lens_traced', 'apply_real_lens: 1 prescription aperture',
    'deterministic least-squares',
    '_sphere_parab_conversion: the band-limit radius')
# the near-focus guards judge these legs; they never change a field (pinned
# below), so the accuracy fixtures run with them at 'ignore'
_GUARDS_IGNORE = dict(on_final_leg_focus='ignore', on_gap_spread='ignore',
                      on_gap_q_eff='ignore')


def _singlet(R1, R2, t, ap, name):
    def s(r, gb, ga):
        return {'radius': r, 'glass_before': gb, 'glass_after': ga,
                'conic': 0.0, 'radius_y': None, 'conic_y': None,
                'aspheric_coeffs': None, 'aspheric_coeffs_y': None}
    return {'name': name, 'aperture_diameter': ap,
            'surfaces': [s(R1, 'air', 'N-BK7'), s(R2, 'N-BK7', 'air')],
            'thicknesses': [t]}


def _plate(t, ap):
    """A near-identity group (two flat air/air surfaces): the chain needs a
    group, the clean-Gaussian fixtures want no lens."""
    def s():
        return {'radius': np.inf, 'glass_before': 'air', 'glass_after': 'air',
                'conic': 0.0, 'radius_y': None, 'conic_y': None,
                'aspheric_coeffs': None, 'aspheric_coeffs_y': None}
    return [{'prescription': {'name': 'airplate', 'aperture_diameter': ap,
                              'surfaces': [s(), s()], 'thicknesses': [t]},
             'gap_before': 0.0}]


def _gauss(n, dx, w, x0=0.0):
    x = (np.arange(n) - n // 2) * dx
    return np.exp(-((x[None, :] - x0) ** 2 + x[:, None] ** 2) / w ** 2).astype(
        complex)


def _w_true(xf, R, L, M):
    """The chain's exact sphere-frame carrier eikonal (tilted: the displaced
    point source of :func:`carrier._tilt_exactness_phase`)."""
    X, Y = np.meshgrid(xf, xf)
    if L == 0.0 and M == 0.0:
        r2 = X * X + Y * Y
        return np.sign(R) * r2 / (np.sqrt(r2 + R * R) + abs(R))
    N = np.sqrt(1.0 - L * L - M * M)
    return np.sign(R) * (np.sqrt((X + R * L / N) ** 2 + (Y + R * M / N) ** 2
                                 + R * R) - abs(R) / N)


def _exact(env, R, z, dx, n_out, dx_out, L=0.0, M=0.0):
    """Exact angular spectrum of ``env exp(i k W)`` onto the ``n_out`` x
    ``dx_out`` lattice centred on the output chief ray, and the f vs f+1
    self-check.  The chain's lattices are ``(j - n / 2) d``: on an odd lattice
    the input is placed on the ``(j - n // 2) d`` grid, i.e. shifted by
    ``c = d / 2``, so its eikonal is taken at ``x - c`` and the output is read
    ``c`` further along."""
    n = env.shape[-1]
    c_in = (n / 2.0 - n // 2) * dx
    I = np.abs(env) ** 2
    x = (np.arange(n) - n // 2) * dx
    jj, ii = np.nonzero(I > 1e-12 * I.max())
    h = int(max(np.abs(ii - n // 2).max(), np.abs(jj - n // 2).max())) + 3
    i0, i1 = max(n // 2 - h, 0), min(n // 2 + h, n)
    crop = env[i0:i1, i0:i1]
    r_sup = h * dx
    a = r_sup / abs(R) + np.hypot(L, M) + LAM / (2 * dx)
    f = int(np.ceil(dx / (0.45 * LAM / a)))
    Nn = np.sqrt(1 - L * L - M * M)
    cen = (L * z / Nn, M * z / Nn)
    th = float(C._gap_envelope_angular_spread(env, dx, LAM)[0])
    extent = (r_sup * abs(1.0 + z / R) + 1.5 * th * abs(z) + 4 * dx
              + max(abs(cen[0]), abs(cen[1])))
    Lw = 1.2 * max(2 * r_sup + 4 * dx, 0.5 * n_out * dx_out + extent + r_sup)
    c = crop.shape[0]

    def build(ff):
        d_f = dx / ff
        Mg = int(np.ceil(Lw / d_f / 2)) * 2
        up = resample(resample(crop, c * ff, axis=0), c * ff, axis=1)
        xf = x[i0] + np.arange(c * ff) * d_f
        up = up * np.exp(1j * K * _w_true(xf - c_in, R, L, M))
        E = np.zeros((Mg, Mg), complex)
        k0 = int(round(x[i0] / d_f)) + Mg // 2
        E[k0:k0 + c * ff, k0:k0 + c * ff] = up
        return np.asarray(la.angular_spectrum_propagate_mft(
            E, z, LAM, d_f, dx_out, n_out, bandlimit=False,
            centre_out=(cen[0] + c_in, cen[1] + c_in)))
    ref = build(f)
    ref2 = build(f + 1)
    cc = np.vdot(ref2, ref) / np.vdot(ref2, ref2)
    return ref, float(np.linalg.norm(ref - cc * ref2)
                      / np.linalg.norm(cc * ref2))


def _compare(F, ref):
    """(field, intensity, phase rms over the bright part) of F against ref."""
    c = np.vdot(ref, F) / np.vdot(ref, ref)
    e = float(np.linalg.norm(F - c * ref) / np.linalg.norm(c * ref))
    a, b = np.abs(F) ** 2, np.abs(ref) ** 2
    ei = float(np.linalg.norm(a / a.sum() - b / b.sum())
               / np.linalg.norm(b / b.sum()))
    m = b > 1e-2 * b.max()
    d = np.angle(F[m] * np.conj(c * ref[m]))
    ph = float(np.sqrt(np.sum(b[m] * d * d) / np.sum(b[m])))
    return e, ei, ph


class _LegSpy:
    """Records every co-moving leg's input (Collins quadrature, or the Sziklas
    step when no Collins leg wraps it)."""

    def __init__(self, monkeypatch):
        self.legs = []
        self._depth = 0
        oc, op = C._collins_carrier_leg, C.propagate_carrier_referenced

        def collins(env, R, z, wavelength, dx, dy, **kw):
            self._depth += 1
            try:
                cr = oc(env, R, z, wavelength, dx, dy, **kw)
            finally:
                self._depth -= 1
            self.legs.append((np.array(env), R, float(z), float(dx)))
            return cr

        def pcr(E_env, R_carrier, z, wavelength, dx, dy=None, *a, **kw):
            cr = op(E_env, R_carrier, z, wavelength, dx, dy, *a, **kw)
            if self._depth == 0:
                self.legs.append((np.array(E_env), R_carrier, float(z),
                                  float(dx)))
            return cr
        monkeypatch.setattr(C, '_collins_carrier_leg', collins)
        monkeypatch.setattr(C, 'propagate_carrier_referenced', pcr)


def _run(E0, groups, dx, *, gate=None, monkeypatch=None, **kw):
    """The chain with named fixture warnings filtered; ``gate`` sets
    CHAIN_LANDING_FRAME_GATE_WAVELENGTHS for this call (0 = the behaviour
    before)."""
    if gate is not None:
        old = getattr(C, GATE)
        monkeypatch.setattr(C, GATE, float(gate))
    kw.setdefault('n_workers', 1)
    kw.setdefault('final_leg', 'paraxial')
    try:
        with warnings.catch_warnings():
            for m in _FIXTURE_WARNINGS:
                warnings.filterwarnings('ignore', message=m)
            res = la.propagate_traced_carrier_chain(E0, groups, LAM, dx,
                                                    **kw)
    finally:
        if gate is not None:
            monkeypatch.setattr(C, GATE, old)
    return res, la.numerics_fingerprint(res)['resolved']['gap_legs']


def _r100(n=256, dx=40e-6, w=1e-3):
    return _gauss(n, dx, w), [{'prescription': _singlet(
        100e-3, -100e-3, 3e-3, 8e-3, 'g1'), 'gap_before': 0.0}]


def _r_exit(presc, R_in=np.inf):
    return float(C._paraxial_group_r_out(presc, R_in, LAM))


def _dx_out(res):
    return float(res.dx if not isinstance(res.dx, tuple) else res.dx[0])


def _final_vs_exact(res, leg, L=0.0, M=0.0):
    env, R, z, dx = leg
    F = np.asarray(res.field)
    # the reference below is built on ONE pitch
    assert res.dy == res.dx, (res.dx, res.dy)
    dxo = _dx_out(res)
    ref, sc = _exact(env, float(R), z, dx, F.shape[-1], dxo, L, M)
    assert sc < 1e-6, sc
    return _compare(F, ref)


def _on_off(monkeypatch, E0, G, dx, **kw):
    """(error with the conversion, error with it off, records): both legs
    against the exact reference of the same (gate-independent) leg input."""
    spy = _LegSpy(monkeypatch)
    res, recs = _run(E0, G, dx, **kw)
    e_on = _final_vs_exact(res, spy.legs[-1], *_tilt_or_none(res, kw))
    res0, _ = _run(E0, G, dx, gate=0.0, monkeypatch=monkeypatch, **kw)
    e_off = _final_vs_exact(res0, spy.legs[-1], *_tilt_or_none(res0, kw))
    return e_on, e_off, recs


def _tilt_or_none(res, kw):
    r_in = kw.get('r_in')
    return _target_tilt(res) if isinstance(r_in, la.TiltedCarrier) else ()


def _target_tilt(res):
    t = [s for s in res.stages if s.get('target')][-1]
    return float(t['L']), float(t['M'])


# --- (a) clean Gaussian on a converging sphere, no lens (NA 0.1 and 0.16) --------
def _clean(na, w=0.3e-3, n=256):
    """A clean Gaussian of 1/e amplitude radius w on a converging sphere of
    radius w / NA, through the air plate; returns (E0, G, dx, r_in, R_exit,
    zR) with zR the true Rayleigh range of the leg's focus."""
    R_in = -w / na
    dx = 9.0 * w / n
    E0 = _gauss(n, dx, w)
    G = _plate(1e-4 * abs(R_in), 1.5 * n * dx)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        R_ex = float(la.propagate_traced_carrier_chain(
            E0, G, LAM, dx, r_in=R_in, final_distance=0.0, n_workers=1,
            final_leg='paraxial').R)
    a = np.pi * w * w / (LAM * abs(R_ex))
    return E0, G, dx, R_in, R_ex, abs(R_ex) * a / (1 + a * a)


@pytest.mark.parametrize('na, side, c, bar', [
    (0.1, -1, 0.3, 3.2e-4), (0.1, -1, 1.0, 3.2e-4), (0.1, -1, 2.9, 3.2e-4),
    (0.1, +1, 0.3, 3.2e-4), (0.1, +1, 1.0, 3.2e-4), (0.1, +1, 2.9, 3.2e-4),
    (0.16, -1, 0.3, 5.1e-4), (0.16, -1, 1.0, 5.1e-4), (0.16, -1, 2.9, 5.1e-4),
    (0.16, +1, 0.3, 5.1e-4), (0.16, +1, 1.0, 5.1e-4), (0.16, +1, 2.9, 5.1e-4),
])
def test_clean_gaussian_landing(monkeypatch, na, side, c, bar):
    """A clean Gaussian (NA = w / |R_in|) landing c Rayleigh ranges before
    (side -1) or past (side +1) its focus.  Measured with the conversion:
    1.05e-4 (NA 0.1) / 1.7e-4 (NA 0.16) at every c 0.3-10, both sides (the
    input relabel's own residual, 0.24 lambda / |R_in|); bar 3x that.  Off:
    0.103 / 9.4e-3 / 2.6e-3 (NA 0.1) and 0.213 / 2.4e-2 / 6.7e-3 (NA 0.16) at
    c 0.3 / 1 / 2.9 before the focus."""
    E0, G, dx, R_in, R_ex, zR = _clean(na)
    (e, ei, ph), (e0, _, _), recs = _on_off(
        monkeypatch, E0, G, dx, r_in=R_in,
        final_distance=abs(R_ex) + side * c * zR, **_GUARDS_IGNORE)
    assert e < bar and ph < bar, (e, ei, ph)
    assert e0 > bar, e0
    r = recs[-1]
    assert r['landing_frame'] == 'applied: exact transfer', r
    assert r['landing_frame_leg_kernel'] == 'fresnel'
    assert r['landing_frame_alias'] <= 1e-8 and r['landing_frame_edge'] <= 1e-3


@pytest.mark.parametrize('na, side, c, bar, value', [
    (0.1, -1, 0.3, 3.2e-4, 'applied: exact sphere (bridged)'),
    (0.1, -1, 1.0, 3.2e-4, 'applied: exact transfer'),
    (0.1, -1, 2.9, 3.2e-4, 'applied: exact transfer'),
    (0.1, +1, 1.0, 3.2e-4, 'applied: exact sphere (bridged)'),
    (0.1, +1, 2.9, 3.2e-4, 'applied: exact sphere (bridged)'),
    (0.16, -1, 0.3, 5.1e-4, 'applied: exact sphere (bridged)'),
    (0.16, -1, 1.0, 5.1e-4, 'applied: exact transfer'),
    (0.16, +1, 1.0, 5.1e-4, 'applied: exact sphere (bridged)'),
    (0.16, +1, 2.9, 5.1e-4, 'applied: exact sphere (bridged)'),
])
def test_sziklas_landing_near_the_focus(monkeypatch, na, side, c, bar,
                                        value):
    """The Sziklas transport near a focus: a landing or crossing inside the
    near-focus bridge's zone ends on its exact angular-spectrum step, which
    the exact-transfer conversion must not convert again; it hands off with
    the exact-transfer field and its output is re-referenced to the exact
    sphere.  Measured: 1.05e-4 (NA 0.1) / 1.69e-4 (NA 0.16) on every cell,
    against 0.114 / 9.4e-3 / 2.6e-3 / 1.7e-2 / 2.4e-2 (NA 0.1) and 0.242 /
    2.4e-2 / 4.5e-2 / 6.3e-2 (NA 0.16) off; converting the bridged legs
    instead read 1.6e-2 .. 2.0e-2 and 4.2e-2 .. 6.5e-2, WORSE than off past
    the focus."""
    E0, G, dx, R_in, R_ex, zR = _clean(na)
    (e, ei, ph), (e0, _, _), recs = _on_off(
        monkeypatch, E0, G, dx, r_in=R_in, transport='sziklas',
        final_distance=abs(R_ex) + side * c * zR, **_GUARDS_IGNORE)
    assert e < bar and ph < bar, (e, ei, ph)
    assert e0 > bar and e <= e0, (e, e0)
    assert recs[-1]['landing_frame'] == value, recs[-1]


@pytest.mark.parametrize('n', [255, 257])
def test_an_odd_lattice_through_the_chain(monkeypatch, n):
    """An odd lattice through the chain: the NA 0.1 Gaussian 1 zR before its
    focus converts as on the even lattices (1.05e-4 measured at N 255 / 256 /
    257; 9.4e-3 without the conversion).  This round Gaussian's legs are
    square (a Collins leg returns two pitches for an elliptical or decentred
    beam near a focus); dx != dy is pinned at function level below."""
    E0, G, dx, R_in, R_ex, zR = _clean(0.1, n=n)
    (e, ei, ph), (e0, _, _), recs = _on_off(
        monkeypatch, E0, G, dx, r_in=R_in, final_distance=abs(R_ex) - zR,
        **_GUARDS_IGNORE)
    assert e < 3.2e-4 and ph < 3.2e-4, (e, ei, ph)
    assert e0 > 3.2e-3, e0
    assert recs[-1]['landing_frame'] == 'applied: exact transfer'


def test_the_conversion_is_the_same_on_odd_and_even_lattices():
    """The conversion of one sampled Gaussian 1 zR before its waist on the
    chain's lattices ``(j - n / 2) d``: n = 255 / 256 / 257 at pitch d and
    n = 510 at d / 2, which holds every point of the other three.  On the
    common points they agree to 8.3e-9 of the peak (measured; with the odd
    axes' sample n // 2 taken on the axis instead, 7.5e-4 on N 255 / 257)."""
    w0 = 4.17e-6
    zR = np.pi * w0 * w0 / LAM
    q = -zR + 1j * zR
    d = 9.0 * w0 * np.sqrt(2.0) / 256
    out = {}
    for n, dd in ((255, d), (256, d), (257, d), (510, d / 2)):
        x = (np.arange(n) - n / 2.0) * dd
        r2 = x[None, :] ** 2 + x[:, None] ** 2
        env = np.exp(-1j * K * r2 / (2 * q)) * np.exp(1j * K * r2 / (2 * zR))
        a, rd = C._exact_transfer_conversion(env, -zR, dd, dd, LAM)
        assert a is not None, rd
        out[n] = a
    f = out[510]
    pk = float(np.abs(f).max())
    # 510: (j - 255) d / 2; 255: (i - 127.5) d -> j = 2 i; 256: (i - 128) d
    # -> j = 2 i - 1 (i >= 1); 257: (i - 128.5) d -> j = 2 i - 2 (i 1..255).
    assert float(np.abs(out[255] - f[0::2, 0::2]).max()) < 1e-7 * pk
    assert float(np.abs(out[256][1:, 1:] - f[1::2, 1::2]).max()) < 1e-7 * pk
    assert float(np.abs(out[257][1:-1, 1:-1] - f[0::2, 0::2]).max()) \
        < 1e-7 * pk


def test_a_tilted_leg_on_a_coarse_lattice_is_read_without_its_ramp():
    """A tilted carrier on a coarse tracking-frame lattice (dx 20 um,
    L 0.02: k L dx = 1.9 rad; a w 80 um beam on a 15 mm sphere, its own
    spectrum inside 0.8 of Nyquist): the window's transform WITH the lab ramp
    puts the spectrum past the band edge (alias above 1e-8, so the
    conversion would be refused and the tilted check skipped); read without
    the ramp and shifted by (L, M) analytically, the same window passes."""
    dx, n, L, R = 20e-6, 256, 0.02, -15e-3
    x = (np.arange(n) - n / 2.0) * dx
    w = 80e-6
    env = np.exp(-(x[None, :] ** 2 + x[:, None] ** 2) / w ** 2).astype(complex)
    out, rd = C._exact_transfer_conversion(env, R, dx, dx, LAM,
                                           tilt=(L, 0.0))
    assert rd['alias'] <= 1e-8 and rd['reason'] is None, rd
    assert out is not None
    u = env * np.exp(1j * K * ((x[None, :] ** 2 + x[:, None] ** 2) / (2 * R)
                               + L * x[None, :]))
    P = np.abs(np.fft.fft2(u)) ** 2
    f = np.abs(np.fft.fftfreq(n)) <= 0.4
    alias_with_ramp = 1.0 - float(P[np.ix_(f, f)].sum()) / float(P.sum())
    assert alias_with_ramp > 1e-8, alias_with_ramp


# --- (b) the lens fixtures ------------------------------------------------------
_D3KW = dict(ray_subsample=8, traced_kwargs=dict(on_undersample='silent',
                                                  on_noncollimated='silent'))


def _d3(n=512, dx=4e-6):
    gA = _singlet(60e-3, -60e-3, 3e-3, 10e-3, 'gA')
    gB = _singlet(60e-3, -60e-3, 3e-3, 10e-3, 'gB')
    G = [{'prescription': gA, 'gap_before': 0.0},
         {'prescription': gB, 'gap_before': 25e-3}]
    RB = _r_exit(gB, _r_exit(gA) + 25e-3)
    return _gauss(n, dx, 300e-6), G, RB


@pytest.mark.parametrize('case, bar, off, value', [
    ('R100 Collins 128.5 um', 4.0e-4, 0.557, 'applied: exact transfer'),
    ('R100 Sziklas 128.5 um', 1e-5, 0.557, 'applied: exact sphere (bridged)'),
    ('d3 relay Collins 203.2 um', 2.6e-4, 0.439, 'applied: exact transfer'),
])
def test_lens_fixture_landing(monkeypatch, case, bar, off, value):
    """R 100 mm singlet (w 1 mm, zR 4.15 mm, N 256 at 40 um) landing 128.5 um
    before its focus on both transports, and the two-singlet relay (w 300 um,
    N 512 at 4 um) landing 203.2 um before its focus.  Measured: 1.33e-4 /
    3.2e-6 / 8.5e-5 with the conversion, 0.557 / 0.557 / 0.439 off.  The
    Sziklas leg ends on the near-focus bridge's exact angular-spectrum step,
    which now starts from the exact-transfer field at its hand-off plane."""
    if case.startswith('d3'):
        E0, G, RB = _d3()
        dx, kw = 4e-6, dict(r_in=np.inf, final_distance=abs(RB) - 203.2e-6,
                            **_D3KW)
    else:
        E0, G = _r100()
        dx = 40e-6
        kw = dict(r_in=np.inf, final_distance=abs(_r_exit(G[0]['prescription']))
                  - 128.5e-6,
                  transport='sziklas' if 'Sziklas' in case else 'collins')
    (e, ei, ph), (e0, _, _), recs = _on_off(monkeypatch, E0, G, dx, **kw)
    assert e < bar and ph < bar and ei < 3e-4, (e, ei, ph)
    assert abs(e0 - off) < 0.01 and e0 > bar
    assert recs[-1]['landing_frame'] == value


# --- (c) a gap leg landing near a focus, end to end -----------------------------
def _gap_chain(n=256, dx=40e-6, D=200e-6):
    E0, G = _r100(n, dx)
    gap = abs(_r_exit(G[0]['prescription'])) + D
    return E0, G + [{'prescription': _singlet(100e-3, -100e-3, 3e-3, 0.8e-3,
                                               'g2'), 'gap_before': gap}], gap


def test_gap_landing_is_refused_at_the_next_group_by_default():
    """With every default the chain does not reach this gap's output: the
    next group's front vertex is refused by on_multi_congruence (residual
    angular spread 0.243 rad against 0.02), with the conversion or without."""
    E0, G, _ = _gap_chain()
    with pytest.raises(RuntimeError, match='on_multi_congruence'):
        _run(E0, G, 40e-6, r_in=np.inf, final_distance=0.0)


def test_gap_landing_at_the_gap_output(monkeypatch):
    """g1 (R 100 mm) -> gap landing 200 um past its focus, read at the gap
    leg's own output against the exact angular spectrum of its input
    (on_multi_congruence 'warn': the next group's front vertex is refused by
    default, test above).  Measured: 1.38e-4 field, 1.03e-4 intensity,
    4.4e-5 rad with the conversion; 0.217 field off."""
    E0, G, gap = _gap_chain()
    out = {}
    orig = C._landing_frame_leg

    def spy(run, rec, gap_kernel, wavelength):
        env, R, dx, dy, up, dg = orig(run, rec, gap_kernel, wavelength)
        if rec.get('leg') == 'gap':
            out[rec['landing_frame'] if not up else up['landing_frame']] = (
                np.array(env), float(R), float(dx))
        return env, R, dx, dy, up, dg
    legs = _LegSpy(monkeypatch)
    monkeypatch.setattr(C, '_landing_frame_leg', spy)
    kw = dict(r_in=np.inf, final_distance=0.0, on_multi_congruence='warn')
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='propagate_traced_carrier_'
                                'chain: groups.1. .g2. front vertex')
        _run(E0, G, 40e-6, **kw)
        _run(E0, G, 40e-6, gate=0.0, monkeypatch=monkeypatch, **kw)
    env_in = [lg for lg in legs.legs if lg[2] == gap][-1]
    errs = {}
    for lf, (e, R, dxo) in out.items():
        n = e.shape[-1]
        ref, sc = _exact(env_in[0], float(env_in[1]), gap, env_in[3], n, dxo)
        assert sc < 1e-6
        xo = (np.arange(n) - n // 2) * dxo
        errs[lf] = _compare(e * np.exp(1j * K * _w_true(xo, R, 0.0, 0.0)),
                            ref)
    e, ei, ph = errs['applied: exact transfer']
    assert e < 4e-4 and ei < 3e-4 and ph < 1.3e-4, (e, ei, ph)
    assert errs['not applied: beyond the gate'][0] > 0.2


# --- (d) tilted carriers: the real-space conversion stays, checked ------------
def _tilted(L, land, n=256, dx=40e-6):
    E0, G = _r100(n, dx)
    return E0, G, dict(r_in=la.TiltedCarrier(np.inf, L, 0.0),
                       final_distance=abs(_r_exit(G[0]['prescription']))
                       - land)


@pytest.mark.parametrize('L', [0.02, 1e-6])
def test_tilted_landing_near_the_focus_is_refused_by_default(monkeypatch, L):
    """128.5 um from the focus of the R 100 mm singlet: the kept real-space
    output and the exact-transfer check differ by about 0.55 (the real-space
    conversion is 55.7 % off there) whatever the tilt -- also at L = 1e-6 --
    so on_landing_frame_tilt refuses by default and says why; under 'warn'
    the output is bitwise the conversion-off output."""
    E0, G, kw = _tilted(L, 128.5e-6)
    with pytest.raises(RuntimeError, match='on_landing_frame_tilt') as ei:
        _run(E0, G, 40e-6, **kw)
    msg = str(ei.value)
    assert 'TILTED carrier' in msg and 'known to be' in msg
    assert 'not validated on tilted' in msg
    r = la.last_numerics_fingerprint()['resolved']['gap_legs'][-1]
    assert r['landing_frame'] == 'not applied: tilted carrier'
    assert r['landing_frame_tilt_check'] == pytest.approx(0.55, abs=0.03)
    with pytest.warns(RuntimeWarning, match='on_landing_frame_tilt'):
        res, _ = _run(E0, G, 40e-6, on_landing_frame_tilt='warn', **kw)
    res0, _ = _run(E0, G, 40e-6, gate=0.0, monkeypatch=monkeypatch, **kw)
    assert np.array_equal(np.asarray(res.field), np.asarray(res0.field))


def test_tilted_air_plate_landing_runs_silently(monkeypatch):
    """A clean Gaussian on a converging TILTED carrier (NA 0.01, L 0.02)
    landing 3 zR from its focus: the check differs from the kept output by
    about 3e-3, below the tolerance, so the leg runs by default with nothing
    said beyond the record, its output bitwise the conversion-off output."""
    E0, G, dx, R_in, R_ex, zR = _clean(0.01, w=2.1e-3)
    kw = dict(r_in=la.TiltedCarrier(R_in, 0.02, 0.0),
              final_distance=abs(R_ex) - 3.0 * zR)
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        res, recs = _run(E0, G, dx, **kw)
    assert not [w for w in wl if 'on_landing_frame_tilt' in str(w.message)]
    r = recs[-1]
    assert r['landing_frame'] == 'not applied: tilted carrier'
    assert 1e-3 < r['landing_frame_tilt_check'] < 1e-2
    res0, _ = _run(E0, G, dx, gate=0.0, monkeypatch=monkeypatch, **kw)
    assert np.array_equal(np.asarray(res.field), np.asarray(res0.field))


# --- (e) legs the conversion does not act on are bitwise unchanged ------------
def _drop_gate_flag(obj):
    """``obj`` without any key naming the gate constant (the environment
    records the module flags, and the conversion-off run sets it to 0)."""
    if isinstance(obj, dict):
        return {k: _drop_gate_flag(v) for k, v in obj.items() if GATE not in k}
    if isinstance(obj, list):
        return [_drop_gate_flag(v) for v in obj]
    return obj


def _drop_resource_flags(obj):
    """``obj`` with every recorded environment reduced to the module
    constants that can change a returned bit.  Constants of the
    ``'resources'`` tier (:func:`lumenairy._fingerprint.flag_tier`: thread
    counts, caches, and latches that start as ``None`` and are filled on
    first use, such as a regex compiled the first time a guard is named) are
    recorded but never keyed, and their value depends on what ran before.
    Comparing them between two runs made the comparison depend on test
    order."""
    from lumenairy import _fingerprint as F
    if isinstance(obj, list):
        return [_drop_resource_flags(v) for v in obj]
    if not isinstance(obj, dict):
        return obj
    out = {}
    for k, v in obj.items():
        if k == 'environment' and isinstance(v, dict):
            v = dict(v)
            for sec in ('flags', 'snapshot_skipped'):
                if isinstance(v.get(sec), dict):
                    v[sec] = {q: x for q, x in v[sec].items()
                              if F.flag_tier(q.rsplit('.', 1)[-1])
                              != 'resources'}
        out[k] = _drop_resource_flags(v)
    return out


def _strip_landing(fp, extra_guards=(), drop_keys=()):
    """A numerics record without what the landing frame itself writes: the
    ``landing_frame*`` keys of the leg records (and the leg-record keys named
    in ``drop_keys``), its own warnings, the guard notes named in
    ``extra_guards`` (a memory fallback's on_ram_cap), and the gate
    constant's own entry in the recorded environment.  Resource-tier module
    constants are left out of the recorded environment as well
    (:func:`_drop_resource_flags`)."""
    fp = _drop_resource_flags(_drop_gate_flag(dict(fp)))
    res = dict(fp.get('resolved', {}))
    if 'gap_legs' in res:
        res['gap_legs'] = [{k: v for k, v in r.items()
                            if not k.startswith('landing_frame')
                            and k not in drop_keys}
                           for r in res['gap_legs']]
    fp['resolved'] = res
    fp['warnings'] = [w for w in fp.get('warnings', [])
                      if 'landing-frame gate' not in w.get('message', '')]
    fp['guards'] = [g for g in fp.get('guards', [])
                    if g.get('guard') not in extra_guards]
    return fp


def _bitwise(monkeypatch, E0, G, dx, warned=None, extra_guards=(), **kw):
    """The leg with the conversion off and on: field, lattice and the WHOLE
    numerics record identical (params, resolutions, substitutions, guards,
    warnings, FFT counts, children, environment) but for what the landing
    frame itself writes (:func:`_strip_landing`); ``warned`` (a list)
    collects the landing-frame warnings of the second run."""
    r0, recs0 = _run(E0, G, dx, gate=0.0, monkeypatch=monkeypatch, **kw)
    fp0 = _strip_landing(la.numerics_fingerprint(r0), extra_guards)
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        r3, recs3 = _run(E0, G, dx, **kw)
    if warned is not None:
        warned.extend(str(w.message) for w in wl
                      if 'inside the landing-frame gate' in str(w.message))
    assert np.array_equal(np.asarray(r0.field), np.asarray(r3.field))
    assert r0.dx == r3.dx and r0.R == r3.R
    fp3 = _strip_landing(la.numerics_fingerprint(r3), extra_guards)
    assert set(fp0) == set(fp3), set(fp0) ^ set(fp3)
    for k in fp0:
        assert fp0[k] == fp3[k], k
    return recs3


def test_far_legs_are_bitwise_unchanged(monkeypatch):
    """A leg crossing the focus to 200 mm (R_out 101 mm, 77000 lambda) is
    beyond the gate; a production-like relay's gap (|R_out| 48.8 mm) too.
    Output bitwise the conversion-off output."""
    E0, G = _r100()
    recs = _bitwise(monkeypatch, E0, G, 40e-6, r_in=np.inf,
                    final_distance=200e-3)
    assert recs[-1]['landing_frame'] == 'not applied: beyond the gate'
    G2 = G + [{'prescription': _singlet(100e-3, -100e-3, 3e-3, 8e-3, 'g2'),
               'gap_before': 50e-3}]
    recs = _bitwise(monkeypatch, E0, G2, 40e-6, r_in=np.inf,
                    final_distance=20e-3)
    assert recs[0]['landing_frame'] == 'not applied: beyond the gate'


@pytest.mark.parametrize('case, reason, warns', [
    ('starts near a focus', 'not applied: starts near a focus', True),
    ('output not resolved', 'not applied: output not resolved', False),
    ('window truncates', 'not applied: output window truncates the beam',
     True),
    ('no finite reference', 'not applied: no finite reference', False),
    ('explicit gap_kernel', 'not applied: explicit gap_kernel', False),
    ('memory budget', 'not applied: memory budget', True),
])
def test_legs_the_conversion_refuses_are_bitwise_unchanged(monkeypatch, case,
                                                           reason, warns):
    """Inside the gate, each condition that keeps the real-space conversion,
    with its own reason, and the output bitwise the conversion-off output
    (the leg is re-run as on the base when it had run on the paraxial
    kernel): a leg starting 2 zR from its waist landing at 0.75 |R_in|
    (NA 0.1); a leg 20 zR from its focus (alias 6.9e-4, NA 0.1); a
    hard-clipped beam 0.3 zR from its focus (edge 1.5e-2); the d3 relay's
    final leg 40.6 um from its focus, which resolves a flat output
    reference; the R 100 mm singlet's 128.5 um leg with an explicit
    gap_kernel='exact' (the caller's kernel is honoured), and with a budget
    below the conversion's predicted peak.  Field, lattice AND the numerics
    record's guard list equal the conversion-off run's.  A leg that keeps the
    real-space conversion warns once: the a = 1 leg says only that it starts
    near a focus (no estimate is recorded or quoted there); the clipped beam
    lands 0.3 zR from its focus, inside the focal region where no estimate
    is quoted, and is announced without a figure; the memory case is run
    with on_ram_cap='ignore' (the default refuses it, see
    test_a_memory_fallback_goes_through_on_ram_cap: the fallback and a
    warning naming the predicted peak, the budget and set_max_ram, its
    on_ram_cap note the one record difference); none of the others do (their
    estimate is below 1e-3, or they are settled by the plan)."""
    if case == 'starts near a focus':
        wb = LAM / (np.pi * 0.1)
        E0, G, dx, R_in, R_ex, zR = _clean(0.1, w=wb)
        kw = dict(r_in=R_in, final_distance=0.25 * abs(R_ex))
    elif case == 'output not resolved':
        E0, G, dx, R_in, R_ex, zR = _clean(0.1)
        kw = dict(r_in=R_in, final_distance=abs(R_ex) - 20.0 * zR)
    elif case == 'window truncates':
        rho, n = 1e-3, 256
        dx = 2.5 * rho / n
        x = (np.arange(n) - n // 2) * dx
        E0 = ((x[None, :] ** 2 + x[:, None] ** 2) <= rho * rho).astype(complex)
        R_in = -rho / 0.01
        G = _plate(1e-4 * abs(R_in), 1.5 * n * dx)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            R_ex = float(la.propagate_traced_carrier_chain(
                E0, G, LAM, dx, r_in=R_in, final_distance=0.0, n_workers=1,
                final_leg='paraxial').R)
        w = float(C._envelope_amp_radius(E0, dx, dx))
        # the hard-clipped beam's leg near the focus wraps the edge's
        # diffraction (measured 0.33) and is refused by default
        # (on_comoving_window); this case is the landing frame's
        # bookkeeping (identity of two configurations), so it runs under
        # 'warn' with the warning and its reading asserted below
        kw = dict(r_in=R_in, final_distance=abs(R_ex)
                  - 0.3 * LAM * R_ex ** 2 / (np.pi * w * w),
                  on_comoving_window='warn')
        with pytest.raises(RuntimeError, match='on_comoving_window'):
            _run(E0, G, dx, **{**kw, 'on_comoving_window': 'error'},
                 **_GUARDS_IGNORE)
    elif case == 'no finite reference':
        E0, G, RB = _d3(256, 8e-6)
        dx = 8e-6
        kw = dict(r_in=np.inf, final_distance=abs(RB) - 40.6e-6, **_D3KW)
    else:
        E0, G = _r100()
        dx = 40e-6
        kw = dict(r_in=np.inf,
                  final_distance=abs(_r_exit(G[0]['prescription'])) - 128.5e-6)
        if case == 'explicit gap_kernel':
            kw['gap_kernel'] = 'exact'
        else:
            monkeypatch.setattr(C, '_lf_ram_budget', lambda: 1e6)
            kw['on_ram_cap'] = 'ignore'
    warned = []
    if case == 'window truncates':
        with pytest.warns(RuntimeWarning, match='on_comoving_window'):
            recs = _bitwise(monkeypatch, E0, G, dx, warned=warned, **kw,
                            extra_guards=('on_ram_cap',), **_GUARDS_IGNORE)
        assert recs[-1]['wrap']['predicted'] > 0.33, recs[-1]['wrap']
    else:
        recs = _bitwise(monkeypatch, E0, G, dx, warned=warned, **kw,
                        extra_guards=('on_ram_cap',), **_GUARDS_IGNORE)
    r = recs[-1]
    assert r['landing_frame'] == reason, r
    assert r['landing_frame_leg_kernel'] is None
    assert len(warned) == (1 if warns else 0), warned
    if case == 'starts near a focus':
        assert 'neither' in warned[0] and 'about' not in warned[0]
        assert r['landing_frame_old_err_estimate'] is None
    if case == 'window truncates':
        assert 'not estimated' in warned[0] and 'about' not in warned[0]
    if case == 'memory budget':
        assert r['landing_frame_mem_budget'] == 1e6
        assert r['landing_frame_mem_pred'] > 1e6
        assert 'MEMORY-LIMITED' in warned[0] and 'set_max_ram' in warned[0]
        assert 'predicted peak' in warned[0] and 'estimate' in warned[0]


def test_the_memory_budget_is_the_readout_paths_share():
    """The conversion's budget is _FINE_GRID_RAM_FRAC of get_ram_budget, the
    source and share the readout paths' fine grids use (set_max_ram moves
    both)."""
    from lumenairy.memory import get_ram_budget
    assert C._lf_ram_budget() == pytest.approx(
        C._FINE_GRID_RAM_FRAC * get_ram_budget(), rel=1e-3)


def test_the_memory_prediction_bounds_the_measured_peak(monkeypatch):
    """tracemalloc peak of _exact_transfer_conversion on a NA 0.1 leg's
    512^2 output (1 zR before its focus) against _exact_transfer_peak_bytes:
    measured <= predicted <= 3 x measured (measured 64-65 B per pixel at
    1024^2 - 4096^2, predicted 80 B per pixel + 16 MB)."""
    import tracemalloc
    E0, G, dx, R_in, R_ex, zR = _clean(0.1, n=512)
    cap = {}
    orig = C._exact_transfer_conversion

    def spy(env, R_out, dx_, dy_, wl, **kw):
        if not kw.get('readings_only'):
            cap.setdefault('a', (np.array(env), R_out, dx_, dy_, wl, kw))
        return orig(env, R_out, dx_, dy_, wl, **kw)
    monkeypatch.setattr(C, '_exact_transfer_conversion', spy)
    _run(E0, G, dx, r_in=R_in, final_distance=abs(R_ex) - zR,
         **_GUARDS_IGNORE)
    env, R_out, dx_, dy_, wl, kw = cap['a']
    orig(env, R_out, dx_, dy_, wl, **kw)                 # FFT plans warm
    tracemalloc.start()
    try:
        out, rd = orig(env, R_out, dx_, dy_, wl, **kw)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert out is not None
    pred = C._exact_transfer_peak_bytes(*env.shape)
    assert peak <= pred <= 3.0 * peak, (peak, pred)


def test_bridged_sziklas_leg_is_bitwise_unchanged(monkeypatch):
    """CHAIN_BRIDGE_FIX re-envelopes the near-focus Sziklas leg with the exact
    sphere itself: not converted, bitwise unchanged."""
    E0, G = _r100()
    monkeypatch.setattr(C, 'CHAIN_BRIDGE_FIX', True)
    recs = _bitwise(monkeypatch, E0, G, 40e-6, r_in=np.inf,
                    transport='sziklas',
                    final_distance=abs(_r_exit(G[0]['prescription']))
                    - 128.5e-6)
    assert recs[-1]['landing_frame'] == 'not applied: bridged'


def test_gate_zero_switches_the_conversion_off(monkeypatch):
    """CHAIN_LANDING_FRAME_GATE_WAVELENGTHS = 0 leaves every leg as it was (the
    record says 'beyond the gate') and reproduces the defect: 0.557 at
    128.5 um."""
    E0, G = _r100()
    spy = _LegSpy(monkeypatch)
    res, recs = _run(E0, G, 40e-6, gate=0.0, monkeypatch=monkeypatch,
                     r_in=np.inf,
                     final_distance=abs(_r_exit(G[0]['prescription']))
                     - 128.5e-6)
    assert recs[-1]['landing_frame'] == 'not applied: beyond the gate'
    e, ei, ph = _final_vs_exact(res, spy.legs[-1])
    assert abs(e - 0.557) < 0.01 and ei < 3e-4, (e, ei)


# --- (f) continuity at the geometric gate and at the sampling switch ------------
def test_the_geometric_gate_at_na_0p1_is_bitwise_on_both_sides(monkeypatch):
    """At NA 0.1 (w 4 mm on a 40 mm sphere) the leg's output stops being
    sampled for the conversion near 13 zR, long before the geometric gate
    (10000 lambda = 314 zR): at 0.99 of the gate the leg reads 'output not
    resolved', at 1.01 'beyond the gate', both bitwise the conversion-off
    output, whole record included (and no warning: the estimate there is
    2.5e-5)."""
    E0, G, dx, R_in, R_ex, zR = _clean(0.1, w=4e-3)
    X = getattr(C, GATE)
    for f, reason in ((0.99, 'not applied: output not resolved'),
                      (1.01, 'not applied: beyond the gate')):
        warned = []
        recs = _bitwise(monkeypatch, E0, G, dx, warned=warned, r_in=R_in,
                        final_distance=abs(R_ex) - f * X * LAM,
                        **_GUARDS_IGNORE)
        assert recs[-1]['landing_frame'] == reason, recs[-1]
        assert warned == []


@pytest.mark.parametrize('where', ['geometric gate', 'sampling switch'])
def test_the_switch_jumps_by_the_old_conversion_error(monkeypatch, where):
    """At each switch the field jumps by the real-space conversion's own error
    there, which the record states (``landing_frame_old_err_estimate`` =
    0.25 lambda / |R_out|).  Geometric gate: a NA 0.01 Gaussian landing at
    0.99 and 1.01 of 10000 lambda (3.1 zR): applied / beyond the gate; the
    applied leg differs from the conversion-off one by 2.4e-5 against a
    prediction of 2.5e-5.  Sampling switch: a NA 0.1 Gaussian at 12 zR
    (alias below 1e-8, applied) and at 18 zR (above, not applied)."""
    if where == 'geometric gate':
        E0, G, dx, R_in, R_ex, zR = _clean(0.01, w=2.1e-3)
        X = getattr(C, GATE)
        pts = [abs(R_ex) - f * X * LAM for f in (0.99, 1.01)]
    else:
        E0, G, dx, R_in, R_ex, zR = _clean(0.1)
        pts = [abs(R_ex) - c * zR for c in (12.0, 18.0)]
    runs = []
    for fd in pts:
        res, recs = _run(E0, G, dx, r_in=R_in, final_distance=fd,
                         **_GUARDS_IGNORE)
        res0, _ = _run(E0, G, dx, gate=0.0, monkeypatch=monkeypatch,
                       r_in=R_in, final_distance=fd, **_GUARDS_IGNORE)
        runs.append((res, res0, recs[-1]))
    (r_in_, r0_in, rec_in), (r_out, r0_out, rec_out) = runs
    assert rec_in['landing_frame'] == 'applied: exact transfer', rec_in
    assert rec_out['landing_frame'] != 'applied: exact transfer', rec_out
    assert np.array_equal(np.asarray(r_out.field), np.asarray(r0_out.field))
    F, F0 = np.asarray(r_in_.field), np.asarray(r0_in.field)
    jump = float(np.linalg.norm(F - F0) / np.linalg.norm(F0))
    assert jump <= 1.3 * rec_in['landing_frame_old_err_estimate'], (
        jump, rec_in['landing_frame_old_err_estimate'])


# --- (g) records ------------------------------------------------------------------
_LF_KEYS = {'landing_frame', 'landing_frame_gate_wavelengths',
            'landing_frame_R_in', 'landing_frame_R_out',
            'landing_frame_old_err_estimate', 'landing_frame_alias',
            'landing_frame_edge', 'landing_frame_leg_kernel',
            'landing_frame_tilt_check', 'landing_frame_tilt_L',
            'landing_frame_tilt_M', 'landing_frame_mem_pred',
            'landing_frame_mem_budget'}


def test_every_leg_record_carries_the_same_landing_keys(monkeypatch):
    """The same landing-frame key set on every leg record (gap and final,
    applied or not), written before the leg runs: a leg refused by the
    final-leg focus guard (NA 0.1, 1 zR, defaults) carries every key with
    'pending: inside the gate'; the same leg under 'ignore' settles it.  The
    VALUES of a refused leg's record differ from those of the leg that ran
    (only the key set is the same)."""
    E0, G, dx, R_in, R_ex, zR = _clean(0.1)
    kw = dict(r_in=R_in, final_distance=abs(R_ex) - zR)
    with pytest.raises(RuntimeError, match='on_final_leg_focus'):
        _run(E0, G, dx, **kw)
    r_ref = la.last_numerics_fingerprint()['resolved']['gap_legs'][-1]
    lf = {k for k in r_ref if k.startswith('landing_frame')}
    assert lf == _LF_KEYS, lf ^ _LF_KEYS
    assert r_ref['landing_frame'] == C._LANDING_FRAME_PENDING
    _, recs = _run(E0, G, dx, **kw, **_GUARDS_IGNORE)
    assert {k for k in recs[-1] if k.startswith('landing_frame')} == lf
    assert recs[-1]['landing_frame'] == 'applied: exact transfer'
    assert recs[-1]['landing_frame_alias'] is not None
    assert r_ref['landing_frame_alias'] is None
    E1, G1, _ = _gap_chain()
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='propagate_traced_carrier_'
                                'chain: groups.1. .g2. front vertex')
        _, recs = _run(E1, G1, 40e-6, r_in=np.inf, final_distance=20e-3,
                       on_multi_congruence='warn')
    assert all({k for k in r if k.startswith('landing_frame')} == _LF_KEYS
               for r in recs)


_GAP_KNOBS_IGNORE = dict(on_gap_spread='ignore', on_gap_q_eff='ignore',
                         on_gap_focus='ignore', on_gap_paraxial='ignore',
                         on_gap_frame='ignore')


@pytest.mark.parametrize('case', ['gap 200 um past the focus',
                                  'R100 final 128.5 um'])
def test_a_guard_never_changes_a_field_inside_the_gate(monkeypatch, case):
    """The conversion reads only geometry and the leg's output, never the
    gap guards' record.  On a leg inside the gate the output is bitwise the
    same with the gap guards at their defaults, with every on_gap_* at
    'ignore', and with the guards' radius kernel (_gap_amp_radius)
    neutralised."""
    if case == 'R100 final 128.5 um':
        E0, G = _r100()
        dx = 40e-6
        kw = dict(r_in=np.inf,
                  final_distance=abs(_r_exit(G[0]['prescription'])) - 128.5e-6)
    else:
        E0, G, _ = _gap_chain()
        dx, kw = 40e-6, dict(r_in=np.inf, final_distance=0.0,
                             on_multi_congruence='warn')
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='propagate_traced_carrier_'
                                'chain: groups.1. .g2. front vertex')
        r_def, recs = _run(E0, G, dx, **kw)
        r_ign, _ = _run(E0, G, dx, **kw, **_GAP_KNOBS_IGNORE)
        monkeypatch.setattr(C, '_gap_amp_radius',
                            lambda env, dx, step=1: 0.0)
        r_neu, recs_neu = _run(E0, G, dx, **kw)
    assert recs[0]['landing_frame'] == 'applied: exact transfer', recs[0]
    assert recs_neu[0]['landing_frame'] == 'applied: exact transfer'
    if case.startswith('gap'):
        assert recs_neu[0]['w'] == 0.0     # the guards' record saw the stub
    F = np.asarray(r_def.field)
    assert np.array_equal(F, np.asarray(r_ign.field))
    assert np.array_equal(F, np.asarray(r_neu.field))
    assert r_def.dx == r_ign.dx == r_neu.dx and r_def.R == r_neu.R


# --- (h) a leg that ends exactly on the focus -----------------------------------
@pytest.mark.parametrize('L', [0.0, 0.005])
def test_a_leg_ending_exactly_on_the_focus_is_not_converted(monkeypatch, L):
    """final_distance equal to the carrier radius: R_out = 0, the gap scope's
    ends_on_focus key is True, and the plan records 'not applied: ends on the
    focus' with R_out 0 and no prediction.  At the defaults the final-leg
    focus guard refuses the leg ('ends_on_focus'); under 'warn' it runs
    (chirp-z), bitwise the conversion-off output."""
    E0, G = _r100()
    r_in = np.inf if L == 0.0 else la.TiltedCarrier(np.inf, L, 0.0)
    with warnings.catch_warnings():        # the exit plane: no free leg
        warnings.simplefilter('ignore')
        R = float(la.propagate_traced_carrier_chain(
            E0, G, LAM, 40e-6, r_in=r_in, final_distance=0.0, n_workers=1,
            final_leg='paraxial').R)
    with pytest.raises(RuntimeError, match='EXACTLY on the focus'):
        _run(E0, G, 40e-6, r_in=r_in, final_distance=-R)
    rec = la.last_numerics_fingerprint()['resolved']['gap_legs'][-1]
    assert rec['landing_frame'] == 'not applied: ends on the focus'
    assert bool(rec.get('ends_on_focus'))
    kw = dict(r_in=r_in, final_distance=-R, on_final_leg_focus='warn')
    with pytest.warns(RuntimeWarning, match='EXACTLY on the focus'):
        r3, recs = _run(E0, G, 40e-6, **kw)
    with pytest.warns(RuntimeWarning, match='EXACTLY on the focus'):
        r0, _ = _run(E0, G, 40e-6, gate=0.0, monkeypatch=monkeypatch, **kw)
    F = np.asarray(r3.field)
    assert np.all(np.isfinite(F)) and np.abs(F).max() > 0.0
    assert np.array_equal(F, np.asarray(r0.field))
    r = recs[-1]
    assert r['landing_frame'] == 'not applied: ends on the focus'
    assert bool(r.get('ends_on_focus'))
    assert r['landing_frame_R_out'] == 0.0
    assert r['landing_frame_old_err_estimate'] is None
    assert r['landing_frame_tilt_check'] is None


# --- (i) the kernels --------------------------------------------------------------
def test_the_nonuniform_transform_matches_the_direct_sum():
    """_nufft2_type2 against the direct sum it stands for, on a compact
    random field and random points over the whole band: relative error below
    1e-7 (measured 3.6e-8 here; 9e-9 .. 1.5e-7 against the direct sum on the
    conversion's own legs, NA 0.01-0.2)."""
    rng = np.random.default_rng(7)
    My, Mx = 40, 56
    y = np.arange(My) - My // 2
    x = np.arange(Mx) - Mx // 2
    coef = ((rng.standard_normal((My, Mx)) + 1j * rng.standard_normal(
        (My, Mx))) * np.exp(-(x[None, :] ** 2 + y[:, None] ** 2) / 200.0))
    thx = rng.uniform(-np.pi, np.pi, 3000)
    thy = rng.uniform(-np.pi, np.pi, 3000)
    f = C._nufft2_type2(coef, thx, thy)
    ref = np.einsum('ty,yx,tx->t', np.exp(-1j * thy[:, None] * y[None, :]),
                    coef, np.exp(-1j * thx[:, None] * x[None, :]))
    assert float(np.linalg.norm(f - ref) / np.linalg.norm(ref)) < 1e-7


def test_the_conversion_uses_each_axis_own_pitch():
    """dx != dy: the conversion of a field equals the transpose of the
    conversion of its transpose with the pitches swapped (a pitch used on the
    wrong axis breaks this), and differs from the same field converted with
    dy = dx."""
    dx, dy, R = 0.6e-6, 0.9e-6, -150e-6
    ny, nx = 96, 128
    x = (np.arange(nx) - nx // 2) * dx
    y = (np.arange(ny) - ny // 2) * dy
    w = 12e-6
    env = np.exp(-(x[None, :] ** 2 + y[:, None] ** 2) / w ** 2).astype(complex)
    a, ra = C._exact_transfer_conversion(env, R, dx, dy, LAM)
    b, rb = C._exact_transfer_conversion(env.T.copy(), R, dy, dx, LAM)
    assert a is not None and b is not None, (ra, rb)
    assert float(np.abs(a - b.T).max()) < 1e-10 * float(np.abs(a).max())
    c, _ = C._exact_transfer_conversion(env, R, dx, dx, LAM)
    assert float(np.abs(a - c).max()) > 1e-3 * float(np.abs(a).max())


# --- (h) round 10: memory knob, second run, probe pass, hand-off -------------
def _r100_land(um):
    E0, G = _r100()
    return E0, G, dict(r_in=np.inf, final_distance=abs(
        _r_exit(G[0]['prescription'])) - um * 1e-6)


@pytest.mark.parametrize('knob', ['error', 'warn', 'ignore'])
def test_a_memory_fallback_goes_through_on_ram_cap(monkeypatch, knob):
    """A leg the conversion would apply to (R 100 mm singlet, 128.5 um),
    with its predicted peak (conversion plus the second run) over the budget.
    The fallback keeps the real-space conversion, 0.557 off here
    against 1.33e-4 converted, and whether it happens depends on the box's
    free RAM; so on_ram_cap='error' AND the default 'warn' refuse the call
    (MemoryError; 'warn' used to keep the base output with a warning), and
    only 'ignore' keeps the base output, with a warning naming the predicted
    peak, the budget and set_max_ram -- never silently."""
    E0, G, kw = _r100_land(128.5)
    monkeypatch.setattr(C, '_lf_ram_budget', lambda: 1e6)
    if knob in ('error', 'warn'):
        with pytest.raises(MemoryError, match='MEMORY-LIMITED'):
            _run(E0, G, 40e-6, on_ram_cap=knob, **kw)
        with pytest.raises(MemoryError, match='MEMORY-LIMITED'):
            _run(E0, G, 40e-6, **kw)        # the default is 'warn'
        return
    with pytest.warns(RuntimeWarning, match='MEMORY-LIMITED') as wl:
        res, recs = _run(E0, G, 40e-6, on_ram_cap=knob, **kw)
    assert any('set_max_ram' in str(w.message) for w in wl)
    assert recs[-1]['landing_frame'] == 'not applied: memory budget'
    res0, _ = _run(E0, G, 40e-6, gate=0.0, monkeypatch=monkeypatch, **kw)
    assert np.array_equal(np.asarray(res.field), np.asarray(res0.field))


def test_a_refusal_in_the_second_run_keeps_the_base_output(monkeypatch):
    """A refusal raised inside the silent second run (here the Collins leg
    refusing the paraxial kernel) does not reach the caller of a leg the
    base run accepted: the leg keeps the base output (bitwise the
    conversion-off output), records 'not applied: second run refused
    (<guard>)', and warns as any leg kept on the real-space conversion
    (128.5 um is inside 3 Rayleigh ranges of the focus: the warning gives no
    figure; it used to quote the estimate 'about 0.0025' against a measured
    0.557).

    The refusal is the first thing in this test to name a guard, which
    compiles ``carrier._GUARD_NAME_RE``.  The latch is reset here so that
    the comparison meets it unset whatever ran earlier in the process."""
    monkeypatch.setattr(C, '_GUARD_NAME_RE', None)
    E0, G, kw = _r100_land(128.5)
    orig = C._collins_carrier_leg

    def refusing(env, R, z, wavelength, dx, dy, **k):
        if k.get('gap_kernel') == 'fresnel':
            raise RuntimeError('test: on_collins_sampling refuses this leg')
        return orig(env, R, z, wavelength, dx, dy, **k)
    monkeypatch.setattr(C, '_collins_carrier_leg', refusing)
    warned = []
    recs = _bitwise(monkeypatch, E0, G, 40e-6, warned=warned, **kw)
    assert recs[-1]['landing_frame'] == (
        'not applied: second run refused (on_collins_sampling)')
    assert len(warned) == 1 and 'not estimated' in warned[0], warned
    assert 'about 0.0025' not in warned[0]


@pytest.mark.parametrize('exc, msg', [
    (NotImplementedError, 'stand-in programming error'),
    (RuntimeError, 'an unnamed fault'),
    (ValueError, 'shapes do not match'),
])
def test_a_fault_in_the_second_run_propagates(monkeypatch, exc, msg):
    """Only a GUARD's refusal (its message names an on_* policy) is a
    fallback.  A NotImplementedError (a RuntimeError subclass) or a
    RuntimeError / ValueError naming no guard used to be turned into
    'not applied: second run refused (<type>)' and the base output, 0.557
    off on this leg; it now reaches the caller."""
    E0, G, kw = _r100_land(128.5)
    orig = C._collins_carrier_leg

    def fault(env, R, z, wavelength, dx, dy, **k):
        if k.get('gap_kernel') == 'fresnel':
            raise exc(msg)
        return orig(env, R, z, wavelength, dx, dy, **k)
    monkeypatch.setattr(C, '_collins_carrier_leg', fault)
    with pytest.raises(exc, match=msg):
        _run(E0, G, 40e-6, **kw)


def test_a_memory_error_in_the_second_run_propagates(monkeypatch):
    """A MemoryError raised inside the second run is not a fallback."""
    E0, G, kw = _r100_land(128.5)
    orig = C._collins_carrier_leg

    def oom(env, R, z, wavelength, dx, dy, **k):
        if k.get('gap_kernel') == 'fresnel':
            raise MemoryError('test')
        return orig(env, R, z, wavelength, dx, dy, **k)
    monkeypatch.setattr(C, '_collins_carrier_leg', oom)
    with pytest.raises(MemoryError, match='test'):
        _run(E0, G, 40e-6, **kw)


def test_the_second_run_leaves_the_record_as_the_converted_leg_made_it(
        monkeypatch):
    """The second run (and the readings before it) is excluded from the
    record: a converted leg's record equals the conversion-off record but for
    the landing-frame keys, the kernel the returned field ran on
    (``kernel_applied``: the base run's envelope kernel against the
    conversion that made the returned field) and the conversion's own FFTs
    (counted: it made the returned field); its guard notes, warnings and
    resolutions are the base run's."""
    E0, G, kw = _r100_land(128.5)
    r0, recs0 = _run(E0, G, 40e-6, gate=0.0, monkeypatch=monkeypatch, **kw)
    r3, recs = _run(E0, G, 40e-6, **kw)
    assert recs[-1]['landing_frame'] == 'applied: exact transfer'
    assert recs0[-1]['kernel_applied'] == 'exact', recs0[-1]
    assert recs[-1]['kernel_applied'] == (
        'landing frame (applied: exact transfer)'), recs[-1]
    f0 = _strip_landing(la.numerics_fingerprint(r0),
                        drop_keys=('kernel_applied',))
    f3 = _strip_landing(la.numerics_fingerprint(r3),
                        drop_keys=('kernel_applied',))
    for k in f0:
        if k != 'fft':
            assert f0[k] == f3[k], k


def test_excluded_blocks_are_per_thread():
    """lumenairy._fingerprint.excluded() silences the package's warnings in
    its own thread only: a warning issued meanwhile from another thread is
    delivered."""
    import threading
    from lumenairy import _fingerprint as F
    inside, done = threading.Event(), threading.Event()
    got = {}

    def held():
        with F.excluded():
            with warnings.catch_warnings(record=True) as wl:
                warnings.simplefilter('always')
                C._guard_dispose('warn', 'on_test_thread: inside')
                got['inside'] = [str(w.message) for w in wl]
            inside.set()
            done.wait(10)
    t = threading.Thread(target=held)
    t.start()
    try:
        assert inside.wait(10)
        with pytest.warns(RuntimeWarning, match='on_test_main'):
            C._guard_dispose('warn', 'on_test_main: delivered')
    finally:
        done.set()
        t.join(10)
    assert not [m for m in got['inside'] if 'on_test_thread' in m]


def test_the_probe_pass_does_not_repeat_the_landing_frame_warning(
        monkeypatch):
    """propagate_traced_carrier_chain_multi runs each congruence twice when
    readout_tile='auto' and there are several (a period probe, then the real
    pass).  Two congruences, each with a gap leg landing 200 um past the
    R 100 mm singlet's focus whose conversion is over a 1 MB budget, with
    on_ram_cap='ignore' (the default refuses): the memory fallback warns
    once per congruence, not once per pass (pinned: 2 warnings over 4 chain
    calls)."""
    E0, G, gap = _gap_chain()
    monkeypatch.setattr(C, '_lf_ram_budget', lambda: 1e6)
    calls = []
    orig = C.propagate_traced_carrier_chain

    def counting(*a, **k):
        calls.append(1)
        return orig(*a, **k)
    monkeypatch.setattr(C, 'propagate_traced_carrier_chain', counting)
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        la.propagate_traced_carrier_chain_multi(
            [{'field': E0, 'name': 'c0', 'carrier': np.inf},
             {'field': E0, 'name': 'c1', 'carrier': np.inf}], G, LAM, 40e-6,
            output_grid=dict(dx_out=2e-6, N_out=256), n_workers=1,
            final_distance=10e-3, on_multi_congruence='ignore',
            on_ram_cap='ignore', **_GAP_KNOBS_IGNORE)
    lf = [str(w.message) for w in wl
          if 'inside the landing-frame gate' in str(w.message)]
    assert len(calls) == 4, len(calls)
    assert len(lf) == 2, lf


def test_a_declined_hand_off_keeps_the_base_output(monkeypatch):
    """A Sziklas leg the historical bridge carries onto its target (NA 0.1,
    0.3 zR before the focus): when the bridge's hand-off conversion declines,
    the leg is not labelled converted -- it keeps the base output (bitwise
    the conversion-off output), records 'not applied: bridged (hand-off:
    <reason>)' with the hand-off's readings, and warns."""
    E0, G, dx, R_in, R_ex, zR = _clean(0.1)
    orig = C._exact_transfer_conversion

    def declining(env, R_out, dx_, dy_, wl, **k):
        out, rd = orig(env, R_out, dx_, dy_, wl, **k)
        if C._lf_bridge_ctx():
            return None, dict(rd, reason='output not resolved')
        return out, rd
    monkeypatch.setattr(C, '_exact_transfer_conversion', declining)
    warned = []
    recs = _bitwise(monkeypatch, E0, G, dx, warned=warned, r_in=R_in,
                    transport='sziklas', final_distance=abs(R_ex) - 0.3 * zR,
                    **_GUARDS_IGNORE)
    r = recs[-1]
    assert r['landing_frame'] == (
        'not applied: bridged (hand-off: output not resolved)'), r
    assert r['landing_frame_alias'] is not None
    assert len(warned) == 1, warned


def test_the_memory_prediction_bounds_a_converting_leg_end_to_end(
        monkeypatch):
    """tracemalloc peak of a whole converting leg (_landing_frame_leg: the
    base run, the readings, the second run, the conversion) on a NA 0.1
    Gaussian's 512^2 output 1 zR before its focus, against the prediction
    checked before the second run (_exact_transfer_peak_bytes +
    _lf_second_run_bytes): measured <= predicted <= 3 x measured."""
    import tracemalloc
    E0, G, dx, R_in, R_ex, zR = _clean(0.1, n=512)
    kw = dict(r_in=R_in, final_distance=abs(R_ex) - zR, **_GUARDS_IGNORE)
    _run(E0, G, dx, **kw)                                  # FFT plans warm
    orig = C._landing_frame_leg
    cap = {}

    def measured(run, rec, gap_kernel, wavelength):
        tracemalloc.start()
        try:
            base = tracemalloc.get_traced_memory()[0]
            out = orig(run, rec, gap_kernel, wavelength)
            cap['peak'] = tracemalloc.get_traced_memory()[1] - base
        finally:
            tracemalloc.stop()
        cap['env'] = np.asarray(out[0])
        cap['up'] = out[4]
        return out
    monkeypatch.setattr(C, '_landing_frame_leg', measured)
    _run(E0, G, dx, **kw)
    assert cap['up']['landing_frame'] == 'applied: exact transfer'
    env = cap['env']
    pred = (C._exact_transfer_peak_bytes(*env.shape)
            + C._lf_second_run_bytes(env))
    assert cap['peak'] <= pred <= 3.0 * cap['peak'], (cap['peak'], pred)


def test_a_focal_field_past_the_wrap_is_refused():
    """A tilted carrier whose focal field, at -R_out (L, M), lies beyond the
    conversion's (2 n d)-periodic lattice (R_out -0.5 m, L 0.02: 10 mm
    against n d = 5.12 mm; a w 0.8 mm beam, focal spot about 0.26 mm) is
    refused ('focal field outside the window') instead of read from the
    wrong period; the same window at L 0.002 (1 mm) is converted."""
    dx, n, w = 20e-6, 256, 0.8e-3
    x = (np.arange(n) - n / 2.0) * dx
    env = np.exp(-(x[None, :] ** 2 + x[:, None] ** 2) / w ** 2).astype(complex)
    out, rd = C._exact_transfer_conversion(env, -0.5, dx, dx, LAM,
                                           tilt=(0.02, 0.0))
    assert out is None and rd['reason'] == 'focal field outside the window', rd
    out, rd = C._exact_transfer_conversion(env, -0.5, dx, dx, LAM,
                                           tilt=(0.002, 0.0))
    assert out is not None, rd
    assert abs(rd['focal_xc'] - 0.5 * 0.002) < 0.1 * n * dx
