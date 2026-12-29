"""propagate_traced_carrier_chain keeps the y pitch of a leg that returns one.

THE DEFECT.  A Collins leg sizes its output pitch per axis
(``carrier._collins_leg_output_axis``: the co-moving ``|A| d`` floored by the
pitch at which the output window still holds the beam).  Near a focus an
ELLIPTICAL beam, or a beam DECENTRED from its carrier axis (its support radius
about the axis is larger along the decentre), therefore comes back on a
non-square lattice ``(dx, dy)``.  The chain kept ``dy`` as its own variable
but dropped it where it rebuilt the field: the plain final leg's carrier was
rebuilt with ``dy = dx`` and the result stated one pitch; a gap leg's envelope
was handed to the next group as if it were square.  Measured against the exact
angular spectrum of the leg's own input, on the leg's own lattice:

* elliptical Gaussian (w 1.0 x 0.5 mm) behind an R 100 mm singlet, final leg
  2 mm / 0.642 mm before the focus: 1.21 / 2.81 relative L2 before, 6.1e-5 /
  9.7e-5 after;
* Gaussian (w 2.1 mm) on a NA 0.01 carrier, decentred 0.5 / 1.0 / 1.5 beam
  radii, final leg 0.3 Rayleigh ranges before the focus (the "decentred Collins
  leg" report -- the chirp-z quadrature itself agrees with the Fresnel integral
  to 1e-7; the error was this rebuild): 0.107 / 0.236 / 0.364 before,
  3.4e-5 after (3.4e-5 at zero decentre, both);
* the same decentred beam with the leg as a GAP before a second group: the
  field handed to that group's element 0.099 / 0.209 off before, 6.6e-5 /
  7.1e-5 after (the gap output is resampled onto the square lattice of its
  coarser pitch by the library's band-limited chirp-Z resampler, before
  the element).

The transfer-function (Sziklas) step has a separate near-focus limit on the
same fixture (a co-moving window too small for the beam, 1.4e-2 silently);
``on_comoving_window`` refuses it by default (tests at the end).

REFERENCE.  ``_exact_xy`` is ``test_landing_frame._exact`` (untilted) with a
separate output y pitch: the leg's input envelope times its exact sphere-frame
carrier, FFT-upsampled by ``f`` so the carrier is resolved, carried by the
band-limited angular spectrum onto the ``(dx_out, dy_out)`` lattice.
Self-check: the same reference at ``f + 1`` agrees to < 1e-6.
"""
import pickle
import warnings

import numpy as np
import pytest
from scipy.signal import resample

import lumenairy as la
import lumenairy.elements as LE
from lumenairy.propagators import carrier as C

from . import test_landing_frame as TL

LAM, K = TL.LAM, TL.K


def _exact_xy(env, R, z, dx, n_out, dx_out, dy_out, carrier=None):
    """Exact angular spectrum, onto the (dx_out, dy_out) lattice, of the
    input ``env exp(i k W)`` with ``W`` the chain's EXACT SPHERE carrier
    (test_landing_frame._w_true): the input a CHAIN leg models.  Not the
    input of propagate_carrier_referenced, whose carrier is a PARABOLA:
    use :func:`_exact_xy_parabolic_carrier` for that.  Returns the field
    and its f / f + 1 self-check."""
    if carrier is None:
        carrier = TL._w_true
    n = env.shape[-1]
    I = np.abs(env) ** 2
    x = (np.arange(n) - n // 2) * dx
    jj, ii = np.nonzero(I > 1e-12 * I.max())
    h = int(max(np.abs(ii - n // 2).max(), np.abs(jj - n // 2).max())) + 3
    i0, i1 = max(n // 2 - h, 0), min(n // 2 + h, n)
    crop = env[i0:i1, i0:i1]
    r_sup = h * dx
    a = r_sup / abs(R) + LAM / (2 * dx)
    f = int(np.ceil(dx / (0.45 * LAM / a)))
    th = float(C._gap_envelope_angular_spread(env, dx, LAM)[0])
    extent = r_sup * abs(1.0 + z / R) + 1.5 * th * abs(z) + 4 * dx
    Lw = 1.2 * max(2 * r_sup + 4 * dx,
                   0.5 * n_out * max(dx_out, dy_out) + extent + r_sup)
    c = crop.shape[0]

    def build(ff):
        d_f = dx / ff
        Mg = int(np.ceil(Lw / d_f / 2)) * 2
        up = resample(resample(crop, c * ff, axis=0), c * ff, axis=1)
        xf = x[i0] + np.arange(c * ff) * d_f
        up = up * np.exp(1j * K * carrier(xf, R, 0.0, 0.0))
        E = np.zeros((Mg, Mg), complex)
        k0 = int(round(x[i0] / d_f)) + Mg // 2
        E[k0:k0 + c * ff, k0:k0 + c * ff] = up
        return np.asarray(la.angular_spectrum_propagate_mft(
            E, z, LAM, d_f, dx_out, n_out, dy_out=dy_out, bandlimit=False))
    ref = build(f)
    ref2 = build(f + 1)
    cc = np.vdot(ref2, ref) / np.vdot(ref2, ref2)
    return ref, float(np.linalg.norm(ref - cc * ref2)
                      / np.linalg.norm(cc * ref2))


def _parabolic_carrier(xf, R, L, M):
    X, Y = np.meshgrid(xf, xf)
    return (X * X + Y * Y) / (2.0 * R)


def _exact_xy_parabolic_carrier(env, R, z, dx, n_out, dx_out, dy_out):
    """Exact angular spectrum of ``env exp(i k r^2 / 2R)`` -- the input
    propagate_carrier_referenced models (a PARABOLIC carrier) -- onto the
    (dx_out, dy_out) lattice, with its f / f + 1 self-check.  Benchmarked
    against a Gaussian beam's closed form and against a paraxial direct sum
    (2026-12-16)."""
    return _exact_xy(env, R, z, dx, n_out, dx_out, dy_out,
                     carrier=_parabolic_carrier)


class _Legs:
    """Records every Collins leg: (input envelope, R, z, dx_in, output pitch)."""

    def __init__(self, monkeypatch):
        self.legs = []
        oc = C._collins_carrier_leg

        def spy(env, R, z, wavelength, dx, dy, **kw):
            cr = oc(env, R, z, wavelength, dx, dy, **kw)
            self.legs.append((np.array(env), R, float(z), float(dx), cr.dx))
            return cr
        monkeypatch.setattr(C, '_collins_carrier_leg', spy)


def _pitch(p):
    return (float(p[0]), float(p[1])) if isinstance(p, tuple) else (
        float(p), float(p))


def _vs_exact(F, leg):
    env, R, z, dx, p = leg
    dxo, dyo = _pitch(p)
    ref, sc = _exact_xy(env, float(R), z, dx, F.shape[-1], dxo, dyo)
    assert sc < 1e-6, sc
    return TL._compare(F, ref), (dxo, dyo)


def _elliptical(back):
    n, dx = 256, 40e-6
    x = (np.arange(n) - n // 2) * dx
    E0 = np.exp(-(x[None, :] / 1.0e-3) ** 2
                - (x[:, None] / 0.5e-3) ** 2).astype(complex)
    G = [{'prescription': TL._singlet(100e-3, -100e-3, 3e-3, 8e-3, 'g1'),
          'gap_before': 0.0}]
    fd = abs(TL._r_exit(G[0]['prescription'])) - back
    return E0, G, dx, dict(r_in=np.inf, final_distance=fd)


_NA, _W, _N = 0.01, 2.1e-3, 384
_R_IN = -_W / _NA
_DX = 13.5 * _W / _N


def _decentred(off):
    """(E0, plate group, final distance 0.3 zR before the focus, zR)."""
    E0 = TL._gauss(_N, _DX, _W, x0=off * _W)
    G = TL._plate(1e-4 * abs(_R_IN), 1.5 * _N * _DX)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        R_ex = float(la.propagate_traced_carrier_chain(
            E0, G, LAM, _DX, r_in=_R_IN, final_distance=0.0, n_workers=1,
            final_leg='paraxial').R)
    a = np.pi * _W * _W / (LAM * abs(R_ex))
    zR = abs(R_ex) * a / (1 + a * a)
    return E0, G, abs(R_ex), zR


def _run(E0, G, dx, **kw):
    kw.setdefault('n_workers', 1)
    with warnings.catch_warnings():
        for m in TL._FIXTURE_WARNINGS:
            warnings.filterwarnings('ignore', message=m)
        return la.propagate_traced_carrier_chain(E0, G, LAM, dx, **kw)


# --- the plain final leg ------------------------------------------------------
@pytest.mark.parametrize('back, bar', [(2e-3, 2e-4), (642.3e-6, 3e-4)])
def test_an_elliptical_final_leg_is_rebuilt_on_its_own_pitches(
        monkeypatch, back, bar):
    """Elliptical beam, default call, final leg near the singlet's focus: the
    leg returns (dx, dy) with dy 1.5 / 1.8 dx; the result states both and
    matches the exact angular spectrum on that lattice (measured 6.1e-5 /
    9.7e-5; 1.21 / 2.81 with dy = dx), with the intensity cuts along both
    axes inside 3e-5 of the peak."""
    E0, G, dx, kw = _elliptical(back)
    legs = _Legs(monkeypatch)
    with pytest.warns(RuntimeWarning, match='NON-SQUARE lattice') as wr:
        res = _run(E0, G, dx, **kw)
    assert len([w for w in wr if 'NON-SQUARE' in str(w.message)]) == 1
    # the warning this test is about (a chain call now also summarises its
    # groups' envelope readings in a warning of its own)
    _ns = [w for w in wr if 'NON-SQUARE' in str(w.message)]
    assert 'result.dy' in str(_ns[0].message)
    leg = legs.legs[-1]
    dxo, dyo = _pitch(leg[4])
    assert dyo > 1.4 * dxo, (dxo, dyo)
    F = np.asarray(res.field)
    (e, ei, ph), _ = _vs_exact(F, leg)
    assert e < bar and ph < bar and ei < 3e-5, (e, ei, ph)
    assert res.dx == dxo and res.dy == dyo
    assert (res.stages[-1]['final_leg_dx'],
            res.stages[-1]['final_leg_dy']) == (dxo, dyo)
    ref, _ = _exact_xy(leg[0], float(leg[1]), leg[2], leg[3], F.shape[-1],
                       dxo, dyo)
    c = np.vdot(ref, F) / np.vdot(ref, ref)
    n = F.shape[-1]
    peak = float(np.abs(c * ref).max() ** 2)
    for cut, rcut in ((F[n // 2, :], (c * ref)[n // 2, :]),
                      (F[:, n // 2], (c * ref)[:, n // 2])):
        assert float(np.abs(np.abs(cut) ** 2 - np.abs(rcut) ** 2).max()) \
            < 3e-5 * peak


@pytest.mark.parametrize('off', [0.5, 1.0, 1.5])
def test_a_decentred_final_leg_near_the_focus_is_exact(monkeypatch, off):
    """The decentred-leg report: default call, Collins leg 0.3 zR before the
    focus, envelope decentred off * w from the carrier axis.  Measured
    3.41e-5 / 3.45e-5 / 3.45e-5 (0.107 / 0.236 / 0.364 before, the leg's y
    pitch dropped); 3.4e-5 at zero decentre."""
    E0, G, R_ex, zR = _decentred(off)
    legs = _Legs(monkeypatch)
    with pytest.warns(RuntimeWarning, match='NON-SQUARE lattice'):
        res = _run(E0, G, _DX, r_in=_R_IN, final_distance=R_ex - 0.3 * zR)
    leg = legs.legs[-1]
    dxo, dyo = _pitch(leg[4])
    (e, ei, ph), _ = _vs_exact(np.asarray(res.field), leg)
    assert e < 1e-4 and ph < 1e-4 and ei < 3e-5, (e, ei, ph)
    assert dxo > dyo and res.dx == dxo and res.dy == dyo
    rec = la.numerics_fingerprint(res)['resolved']['gap_legs'][-1]
    assert rec['landing_frame'] == 'applied: exact transfer'


def test_a_square_leg_states_equal_pitches(monkeypatch):
    """Zero decentre: the leg returns one pitch, the result's dy is dx and
    nothing warns about the lattice."""
    E0, G, R_ex, zR = _decentred(0.0)
    legs = _Legs(monkeypatch)
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        res = _run(E0, G, _DX, r_in=_R_IN, final_distance=R_ex - 0.3 * zR)
    assert not [w for w in wl if 'NON-SQUARE' in str(w.message)]
    assert not isinstance(legs.legs[-1][4], tuple)
    assert res.stages[-1]['final_leg_dx'] == res.stages[-1]['final_leg_dy']
    assert res.dy == res.dx


def test_the_y_pitch_is_an_attribute_not_a_field():
    """Readers of the 4-tuple are unchanged: len, unpacking, equality,
    pickling; a result built by hand reads dy = dx."""
    E0, G, R_ex, zR = _decentred(0.5)
    with pytest.warns(RuntimeWarning, match='NON-SQUARE lattice'):
        res = _run(E0, G, _DX, r_in=_R_IN, final_distance=R_ex - 0.3 * zR)
    assert len(res) == 4
    field, R, dx, stages = res
    assert dx == res.dx and res.dy != res.dx
    back = pickle.loads(pickle.dumps(res))
    assert back.dy == res.dy and back.dx == res.dx
    hand = la.TracedCarrierChainResult(field, R, dx, stages)
    assert hand.dy == dx


# --- a gap leg before a group ------------------------------------------------
def test_a_gap_leg_on_two_pitches_is_squared_before_the_next_group(
        monkeypatch):
    """Decentred beam (0.5 w), plate, GAP landing 0.3 zR before the focus,
    second plate.  The Collins gap leg returns (dx, dy); the field handed to
    the second group's traced element (square pixels only) matches the exact
    angular spectrum of the gap's input on the lattice it is told: measured
    6.6e-5 (0.099 before, the y samples relabelled at dx).  The stage records
    the resample."""
    E0, G1, R_ex, zR = _decentred(0.5)
    gap = R_ex - 0.3 * zR
    G2 = TL._plate(1e-4 * abs(_R_IN), 1.5 * _N * 0.75e-6)
    G2[0]['gap_before'] = gap
    G2[0]['prescription'] = dict(G2[0]['prescription'], name='plate2')
    legs = _Legs(monkeypatch)
    seen = []
    orig = LE.apply_real_lens_traced

    def spy(E_full, *a, **kw):
        seen.append((np.array(E_full), kw.get('dx'), kw.get('dy')))
        return orig(E_full, *a, **kw)
    monkeypatch.setattr(LE, 'apply_real_lens_traced', spy)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='propagate_traced_carrier_'
                                'chain: groups.1. .plate2. front vertex')
        warnings.filterwarnings('ignore', message='apply_real_lens')
        res = _run(E0, G1 + G2, _DX, r_in=_R_IN, final_distance=0.0,
                   final_leg='paraxial', on_multi_congruence='warn')
    gl = [lg for lg in legs.legs if lg[2] == gap][-1]
    dxo, dyo = _pitch(gl[4])
    assert dxo > dyo
    E2, d2, dy2 = seen[-1]
    assert d2 == dxo and dy2 in (None, dxo)
    ref, sc = _exact_xy(gl[0], float(gl[1]), gap, gl[3], E2.shape[-1], d2, d2)
    assert sc < 1e-6
    e, ei, ph = TL._compare(E2, ref)
    assert e < 2e-4 and ei < 3e-5 and ph < 2e-4, (e, ei, ph)
    sq = res.stages[1]['gap_square_lattice']
    assert sq['axis'] == 'y' and sq['pitch_in'] == dyo and sq['pitch'] == dxo
    assert res.stages[1]['dx'] == res.stages[1]['dy'] == dxo


# --- the square-lattice resample itself ---------------------------------------
@pytest.mark.parametrize('n', [96, 97])
@pytest.mark.parametrize('axis', [0, 1])
@pytest.mark.parametrize('d2', [1.04e-6, 1.3e-6])
def test_the_square_lattice_resample_reads_the_field_at_the_new_pitch(
        n, axis, d2):
    """A chirped, tilted, off-centre Gaussian (edge amplitude 1e-7) on a
    (1, d2) or (d2, 1) um lattice, put on the square d2 lattice by the
    library's chirp-Z resampler, against the analytic field there
    (zero outside the old window): 7.1e-7 of the peak at most (1.04 um,
    the y axis), bar 2e-6.  The unchanged axis is read on its own nodes."""
    d = 1e-6
    dx, dy = (d2, d) if axis == 0 else (d, d2)

    def g(xa, ya):
        X, Y = xa[None, :], ya[:, None]
        return (np.exp(-(X ** 2 + (Y - 3e-6) ** 2) / (12e-6) ** 2)
                * np.exp(1j * (0.3 * X / d + 0.0025 * (Y / d) ** 2)))
    e = g((np.arange(n) - n / 2) * dx, (np.arange(n) - n / 2) * dy)
    out, dd, rd = C._square_lattice(e, dx, dy)
    assert rd['ok'] and dd == d2 and rd['axis'] == ('y' if axis == 0 else 'x')
    xs = (np.arange(n) - n / 2) * d2
    inside = np.abs(xs) <= n / 2 * d
    ref = g(xs, xs) * (inside[:, None] if axis == 0 else inside[None, :])
    assert float(np.abs(out - ref).max()) < 2e-6
    assert out.dtype == e.dtype and out.shape == e.shape


def test_the_square_lattice_resample_refuses_a_jax_envelope_by_name():
    """The resample runs on the host; a JAX envelope is refused with a
    message saying how to convert it -- not copied to the host silently, and
    not a crash.  (A CuPy array takes the same branch; no CuPy here.)"""
    jnp = pytest.importorskip('jax.numpy')
    n = 64
    x = (np.arange(n) - n / 2) * 1e-6
    e = np.exp(-(x[None, :] ** 2 + x[:, None] ** 2) / (8e-6) ** 2)
    with pytest.raises(TypeError, match='to_numpy'):
        C._square_lattice(jnp.asarray(e.astype(complex)), 1.1e-6, 1e-6)


def test_the_square_lattice_refuses_a_lossy_resample():
    """A beam whose finer axis fills its window (power in the outermost
    samples above 1e-6) is not resampled: readings say why and the chain's
    message names the pitches and the remedy."""
    n, dx, dy = 64, 1.0e-6, 0.8e-6
    x = (np.arange(n) - n / 2) * dx
    y = (np.arange(n) - n / 2) * dy
    env = np.exp(-(x[None, :] ** 2) / (8e-6) ** 2
                 - (y[:, None] ** 2) / (12e-6) ** 2).astype(complex)
    out, d, rd = C._square_lattice(env, dx, dy)
    assert out is None and not rd['ok'] and d == dx
    assert rd['axis'] == 'y' and rd['predicted'] > C._SQUARE_LATTICE_TOL
    msg = C._square_lattice_refusal(rd, 'groups[1] (g) front vertex', 'fn')
    assert 'NON-SQUARE' in msg and '0.8 um' in msg and 'farther' in msg
    ok, d2, rd2 = C._square_lattice(TL._gauss(64, dx, 6e-6), dx, dy)
    assert ok is not None and rd2['ok'] and d2 == dx


def test_the_exact_final_leg_retrace_takes_the_y_pitch():
    """The exact final leg's fine retrace (the chain's sibling site): an
    elliptical envelope sampled on (40, 44) um gives the same exit field as
    the same envelope sampled on (44, 44) um (its x axis is resampled onto
    the coarser pitch first): relative L2 < 1e-8, measured 6.2e-10.  dy
    used to be taken equal to dx there (no y pitch argument)."""
    presc = TL._singlet(100e-3, -100e-3, 3e-3, 8e-3, 'g1')
    R_out = TL._r_exit(presc)
    n = 192

    def env(dx, dy):
        x = (np.arange(n) - n / 2) * dx
        y = (np.arange(n) - n / 2) * dy
        return np.exp(-(x[None, :] / 1.0e-3) ** 2
                      - (y[:, None] / 0.5e-3) ** 2).astype(complex)

    def run(dx, dy):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return C._fine_trace_group_exit(
                env(dx, dy), np.inf, dx, presc, LAM, 4, 1, {}, R_out,
                1.0e-3 / abs(R_out), window_factor=7.0, cur_dy=dy)
    a, da = run(40e-6, 44e-6)
    b, db = run(44e-6, 44e-6)
    assert da == db and a.shape == b.shape
    assert float(np.linalg.norm(a - b) / np.linalg.norm(b)) < 1e-8


# --- the Sziklas step's co-moving window (on_comoving_window) ----------------
def test_a_sziklas_leg_with_a_small_comoving_window_is_refused(monkeypatch):
    """transport='sziklas', zero decentre, final leg 0.3 zR before the focus:
    the co-moving window is too small for the beam (the bridge takes over
    only below 1.6 radii) and the leg was 1.4e-2 off the exact angular
    spectrum with no warning.  Predicted 4.5e-2 now, so the default call is
    refused by the final-leg focus guard (tolerance 3e-2) and, with that one
    off, by on_comoving_window (tolerance 1e-3); under 'warn' it runs and is
    as wrong as predicted."""
    E0, G, R_ex, zR = _decentred(0.0)
    kw = dict(r_in=_R_IN, final_distance=R_ex - 0.3 * zR, transport='sziklas')
    with pytest.raises(RuntimeError, match='on_final_leg_focus'):
        _run(E0, G, _DX, **kw)
    kw['on_final_leg_focus'] = 'ignore'
    with pytest.raises(RuntimeError, match='on_comoving_window') as ei:
        _run(E0, G, _DX, **kw)
    assert 'window cannot hold this beam' in str(ei.value)
    assert 'governed by the keyword on_comoving_window' in str(ei.value)
    spy = TL._LegSpy(monkeypatch)
    with pytest.warns(RuntimeWarning, match='on_comoving_window'):
        res = _run(E0, G, _DX, on_comoving_window='warn', **kw)
    env, R, z, dx = spy.legs[-1]
    ref, _ = _exact_xy(env, float(R), z, dx, res.field.shape[-1], res.dx,
                       res.dy)
    assert TL._compare(np.asarray(res.field), ref)[0] > 1e-2


def test_a_sziklas_leg_with_room_runs_silently(monkeypatch):
    """0.5 zR before the focus the window holds 3.37 radii (predicted
    1.2e-5): no refusal, no warning, 5.0e-5 against the exact angular
    spectrum."""
    E0, G, R_ex, zR = _decentred(0.0)
    spy = TL._LegSpy(monkeypatch)
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        res = _run(E0, G, _DX, r_in=_R_IN, final_distance=R_ex - 0.5 * zR,
                   transport='sziklas')
    assert not [w for w in wl if 'on_comoving_window' in str(w.message)]
    env, R, z, dx = spy.legs[-1]
    ref, _ = _exact_xy(env, float(R), z, dx, res.field.shape[-1], res.dx,
                       res.dy)
    assert TL._compare(np.asarray(res.field), ref)[0] < 2e-4


def test_a_sziklas_gap_leg_with_a_small_window_is_refused_at_the_gap():
    """The same window on a GAP leg is refused before the leg runs."""
    E0, G1, R_ex, zR = _decentred(0.0)
    G2 = TL._plate(1e-4 * abs(_R_IN), 1.5 * _N * 0.75e-6)
    G2[0]['gap_before'] = R_ex - 0.3 * zR
    with pytest.raises(RuntimeError, match='on_comoving_window') as ei:
        _run(E0, G1 + G2, _DX, r_in=_R_IN, final_distance=0.0,
             transport='sziklas', final_leg='paraxial',
             on_multi_congruence='warn')
    assert 'gap before groups[1]' in str(ei.value)


def test_the_final_leg_focus_model_reads_the_window(monkeypatch):
    """The final-leg focus guard's 'tf' model had no window term: 0.25 zR
    before the focus (window 1.69 beam radii, field error 4.5e-2 measured)
    it predicted 1.5e-6.  It now takes the larger of its calibrated model and
    the window reading (one implementation, carrier._comoving_window_reading):
    0.134, at or above the measured 4.5e-2 and above its 3e-2 tolerance, so
    the default call is refused by on_final_leg_focus."""
    E0, G, R_ex, zR = _decentred(0.0)
    kw = dict(r_in=_R_IN, final_distance=R_ex - 0.25 * zR,
              transport='sziklas')
    with pytest.raises(RuntimeError, match='on_final_leg_focus'):
        _run(E0, G, _DX, **kw)
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        res = _run(E0, G, _DX, on_final_leg_focus='warn',
                   on_comoving_window='warn', **kw)
    # both guards fire on this leg (measured 4.5e-2); run under 'warn' to
    # read the record, the verdicts asserted
    msgs = [str(w.message) for w in wl]
    assert any('on_final_leg_focus' in m for m in msgs)
    assert any('on_comoving_window' in m for m in msgs)
    pred = res.stages[-1]['final_leg_focus_predicted_field_err']
    assert 4.5e-2 <= pred < 0.2, pred
    assert res.stages[-1]['final_leg_wrap']['predicted'] >= 4.5e-2


def test_every_sziklas_leg_records_its_window_reading():
    """The window reading is on the record of every transfer-function leg,
    wherever it lands (carrier._COMOVING_WINDOW_BAND is open): a final leg
    0.5 zR before the focus, and a gap to half way (m 0.5) with a final leg
    0.1 R further (m 0.8), far from the focus -- each judged, each read far
    under the tolerance on this wide window, none refused."""
    E0, G1, R_ex, zR = _decentred(0.0)
    res = _run(E0, G1, _DX, r_in=_R_IN, final_distance=R_ex - 0.5 * zR,
               transport='sziklas')
    w = res.stages[-1]['final_leg_wrap']
    assert w['judged'] == 'yes' and 0.0 < w['predicted'] < 1e-3, w
    fin = la.numerics_fingerprint(res)['resolved']['gap_legs'][-1]
    assert fin['wrap'] == w
    G2 = TL._plate(1e-4 * abs(_R_IN), 1.5 * _N * _DX)
    G2[0]['gap_before'] = 0.5 * R_ex
    res = _run(E0, G1 + G2, _DX, r_in=_R_IN, final_distance=0.1 * R_ex,
               transport='sziklas', on_multi_congruence='warn')
    recs = la.numerics_fingerprint(res)['resolved']['gap_legs']
    gap = [r for r in recs if r.get('leg') != 'final'][-1]
    for w in (gap['wrap'], res.stages[-1]['final_leg_wrap']):
        assert w['judged'] == 'yes', w
        assert 0.0 <= w['predicted'] < 1e-3, w


def _final_leg_input(c):
    """(envelope, R, z) of the zero-decentre fixture's final leg, c zR
    before the focus (taken from a Collins run, which accepts it)."""
    E0, G, R_ex, zR = _decentred(0.0)
    mp = pytest.MonkeyPatch()
    try:
        spy = TL._LegSpy(mp)
        _run(E0, G, _DX, r_in=_R_IN, final_distance=R_ex - c * zR)
        env, R, z, dx = spy.legs[-1]
    finally:
        mp.undo()
    return env, float(R), z


def test_the_public_sziklas_step_with_a_small_window_is_refused():
    """propagate_carrier_referenced(transport='sziklas') on the same leg,
    0.3 zR before the focus: refused by default (it was silently 1.4e-2 off,
    exactly as inside the chain); 'warn' runs it and the step is as wrong as
    predicted; the Collins transport takes the leg."""
    env, R, z = _final_leg_input(0.3)
    with pytest.raises(RuntimeError, match='on_comoving_window') as ei:
        la.propagate_carrier_referenced(env, R, z, LAM, _DX,
                                        transport='sziklas')
    assert 'carrier_referenced_focus_readout' in str(ei.value)
    with pytest.warns(RuntimeWarning, match='on_comoving_window'):
        cr = la.propagate_carrier_referenced(
            env, R, z, LAM, _DX, transport='sziklas',
            on_comoving_window='warn')
    F = np.asarray(la.carrier_referenced_reconstruct(cr.env, cr.R, LAM,
                                                     cr.dx))
    ref, _ = _exact_xy(env, R, z, _DX, F.shape[-1], cr.dx, cr.dx)
    assert TL._compare(F, ref)[0] > 1e-2
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        la.propagate_carrier_referenced(env, R, z, LAM, _DX)
    assert not [w for w in wl if 'on_comoving_window' in str(w.message)]


def test_a_non_square_input_to_the_scalar_step_warns():
    """The scalar Sziklas step returns the x pitch only; a non-square input
    now says so instead of leaving the y pitch to be dropped."""
    # a window of 1 mm: the 30 um beam diverges to about 140 um over the leg;
    # on 128 um the leg wrapped (1.2 measured) and is refused
    n = 512
    x = (np.arange(n) - n / 2) * 2e-6
    env = np.exp(-(x[None, :] ** 2 + x[:, None] ** 2) / (30e-6) ** 2)
    with pytest.warns(RuntimeWarning, match='NOT SQUARE'):
        la.propagate_carrier_referenced(env.astype(complex), -0.05, 0.01,
                                        LAM, 2e-6, 2.5e-6,
                                        transport='sziklas')


# --- an independent reference: the separable 1-D Fresnel quadrature ---------
def _fresnel_1d(g, d, z, xo, R, lam, up=8):
    """Direct-sum Fresnel quadrature of ``g(x) exp(i k x^2 / 2R)`` over ``z``,
    read at ``xo`` (the input band-limited upsampled by ``up``); shares no
    code with the library's transports."""
    k = 2.0 * np.pi / lam
    n = g.size
    gf = resample(g, n * up)
    df = d / up
    xf = (np.arange(n * up) - n * up / 2) * df
    ph = 0.5 * k * (xf[None, :] ** 2 * (1 / R + 1 / z)
                    - 2 * xo[:, None] * xf[None, :] / z + xo[:, None] ** 2 / z)
    return (np.exp(1j * ph) * gf[None, :]).sum(axis=1) * df / np.sqrt(
        1j * lam * z)


def _rel(F, ref):
    c = np.vdot(ref, F) / np.vdot(ref, ref)
    return float(np.linalg.norm(F - c * ref) / np.linalg.norm(c * ref))


@pytest.mark.parametrize('fill, c, wy_frac, measured', [
    (2.7, 1.0, 1.0, 1.6e-2), (3.0, 1.0, 1.0, 6.5e-3),
    (3.0, 1.41, 1.0, 1.4e-3), (3.3, 1.0, 1.0, 2.4e-3),
    (2.5, 1.41, 1 / 3, 1.45e-1), (2.5, 2.26, 1 / 3, 1.6e-2),
    (3.0, 1.41, 1 / 3, 7.4e-2)])
def test_the_window_reading_is_at_or_above_the_error(fill, c, wy_frac,
                                                     measured):
    """Sziklas legs of an independent check (R -0.1 m, w 3 mm, 1 um, N 256; round and
    elliptical wy = w/3), all passed by the first form of the reading
    (max(w_geom, w0), round radius, x extent only).  The per-axis reading
    with the quadrature-sum beam radius is at or above the error measured
    against an independent Fresnel quadrature on each, and the public step
    refuses each by default."""
    lam, w, R, n = 1.0e-6, 3e-3, -0.1, 256
    w0 = lam * abs(R) / (np.pi * w)
    zr = np.pi * w0 * w0 / lam
    dx = 2 * fill * w / n
    x = (np.arange(n) - n / 2) * dx
    gx = np.exp(-(x ** 2) / w ** 2)
    gy = np.exp(-(x ** 2) / (wy_frac * w) ** 2)
    env = (gy[:, None] * gx[None, :]).astype(complex)
    z = abs(R) - c * zr
    rd = C._comoving_window_reading(env, R, z, lam, dx, dx)
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        cr = la.propagate_carrier_referenced(
            env, R, z, lam, dx, gap_kernel='fresnel', transport='sziklas',
            on_comoving_window='warn',
            # 'ignore': graded against a paraxial direct Fresnel sum of the same input on purpose
            on_paraxial_carrier='ignore')
    assert any('on_comoving_window' in str(w.message) for w in wl)
    xo = (np.arange(n) - n / 2) * float(cr.dx)
    ref = (_fresnel_1d(gy, dx, z, xo, R, lam)[:, None]
           * _fresnel_1d(gx, dx, z, xo, R, lam)[None, :])
    e = _rel(np.asarray(la.carrier_referenced_reconstruct(
        cr.env, cr.R, lam, cr.dx)), ref)
    assert abs(e / measured - 1) < 0.3, e
    assert rd is not None and rd['predicted'] >= e, (rd, e)
    with pytest.raises(RuntimeError, match='on_comoving_window'):
        la.propagate_carrier_referenced(env, R, z, lam, dx,
                                        gap_kernel='fresnel',
                                        transport='sziklas')


def _clipped_leg(n, fill, ap, eps=0.03):
    """A Collins leg 0.3 zR before a NA 0.01 focus on a Gaussian hard-clipped
    at ap beam radii and decentred eps beam radii: (envelope, R_out, dx, dy,
    the two input marginals, the input pitch, z)."""
    lam, w = 1.31e-6, 2.1e-3
    R = -w / 0.01
    a = np.pi * w * w / (lam * abs(R))
    zr = abs(R) * a / (1 + a * a)
    dx = 2 * fill * w / n
    x = (np.arange(n) - n / 2) * dx
    gx = np.exp(-((x - eps * w) ** 2) / w ** 2) * (np.abs(x - eps * w)
                                                   <= ap * w)
    gy = np.exp(-(x ** 2) / w ** 2) * (np.abs(x) <= ap * w)
    env = (gy[:, None] * gx[None, :]).astype(complex)
    z = abs(R) - 0.3 * zr
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        cr = C._collins_carrier_leg(env, R, z, lam, dx, dx,
                                    gap_kernel='fresnel',
                                    on_collins_sampling='ignore')
    dxo, dyo = _pitch(cr.dx)
    return cr.env, cr.R, dxo, dyo, gx, gy, dx, z, R, lam


def test_the_square_lattice_takes_a_clipped_beam_and_refuses_a_lossy_one():
    """An independent check's case: a Gaussian clipped at 2.2 w, decentred 0.03 w (N
    384, window 3.5 radii): the leg returns pitches 1.09:1; the resample was
    refused by the first bars (on 8e-10 of the power near the new Nyquist)
    and is 2.78e-4 from the Fresnel quadrature on the square lattice
    (predicted 2.94e-4; at an edge gain of 2.8 it read 2.76e-4, below the
    error, which is why the gain is 3.0); clipped at 1.5 w the window's
    edge is lit and it is refused."""
    env, Ro, dxo, dyo, gx, gy, d_in, z, R, lam = _clipped_leg(384, 3.5, 2.2)
    sq, d, rd = C._square_lattice(np.asarray(env), dxo, dyo)
    assert rd['ok'] and sq is not None, rd
    n = sq.shape[-1]
    xs = (np.arange(n) - n / 2) * d
    ref = (_fresnel_1d(gy, d_in, z, xs, R, lam)[:, None]
           * _fresnel_1d(gx, d_in, z, xs, R, lam)[None, :])
    e = _rel(np.asarray(la.carrier_referenced_reconstruct(sq, Ro, lam, d,
                                                          d)), ref)
    assert e <= rd['predicted'] and e < 1e-3, (e, rd)
    env2, _, dxo2, dyo2, *_ = _clipped_leg(384, 3.5, 1.5)
    _, _, rd2 = C._square_lattice(np.asarray(env2), dxo2, dyo2)
    # since the Collins route bar (0.98) the clip-1.5 leg takes the
    # transfer-function fallback, whose lattice is near-square: the relabel
    # then holds it.  Where it still comes back on two clearly different
    # pitches, the square step refuses it.
    if abs(_pitch(dyo2)[0] / _pitch(dxo2)[0] - 1.0) > 1e-3:
        assert not rd2['ok'] and rd2['predicted'] > C._SQUARE_LATTICE_TOL, rd2


def test_a_chain_continued_on_two_pitches_matches_the_unsplit_chain(
        monkeypatch):
    """A chain split at a plane where its leg returns two pitches and
    continued from that result (dy=) equals the unsplit chain, whose gap leg
    is squared between the groups by the same resample: decentred 0.5 w,
    plate, 0.3 zR, plate.  The continued input is the result's field taken
    back to the chain's sphere-frame envelope."""
    E0, G1, R_ex, zR = _decentred(0.5)
    gap = R_ex - 0.3 * zR
    G2 = TL._plate(1e-4 * abs(_R_IN), 1.5 * _N * 0.75e-6)
    G2[0]['prescription'] = dict(G2[0]['prescription'], name='plate2')
    kw = dict(n_workers=1, final_leg='paraxial', on_multi_congruence='warn')
    G2u = [dict(G2[0], gap_before=gap)]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        whole = la.propagate_traced_carrier_chain(
            E0, G1 + G2u, LAM, _DX, r_in=_R_IN, final_distance=0.0, **kw)
        first = la.propagate_traced_carrier_chain(
            E0, G1, LAM, _DX, r_in=_R_IN, final_distance=gap, **kw)
    assert first.dy != first.dx
    n = first.field.shape[-1]
    x = (np.arange(n) - n / 2) * first.dx
    y = (np.arange(n) - n / 2) * first.dy
    r2 = x[None, :] ** 2 + y[:, None] ** 2
    Rf = float(first.R)
    S = np.sign(Rf) * r2 / (np.sqrt(r2 + Rf * Rf) + abs(Rf))
    env = np.asarray(first.field) * np.exp(-1j * K * S)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        rest = la.propagate_traced_carrier_chain(
            env, G2, LAM, first.dx, dy=first.dy, r_in=Rf,
            final_distance=0.0, **kw)
    assert rest.dx == whole.dx and rest.dy == whole.dy
    e = _rel(np.asarray(rest.field), np.asarray(whole.field))
    assert e < 1e-6, e
    rec = la.numerics_fingerprint(rest)['resolved']['input_square_lattice']
    assert rec['axis'] == 'y' and rec['pitch'] == first.dx


def test_replace_keeps_the_lattice_attributes():
    """_replace keeps dy, grid_centre and frame; _make (four fields only)
    reads dy = dx and no frame."""
    E0, G, R_ex, zR = _decentred(0.5)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res = _run(E0, G, _DX, r_in=_R_IN, final_distance=R_ex - 0.3 * zR)
    r2 = res._replace(stages=[])
    assert (r2.dy, r2.grid_centre, r2.frame) == (res.dy, res.grid_centre,
                                                res.frame)
    assert r2.stages == [] and r2.dx == res.dx
    r3 = la.TracedCarrierChainResult._make(tuple(res))
    assert r3.dy == r3.dx and r3.frame is None


def test_a_chain_continues_from_its_own_result():
    """The way to split a chain: pass the result object.  Field, both
    pitches and carrier are taken from it (the field taken back to the
    entry's sphere-frame envelope), so the continued chain equals the
    unsplit one.  Released, the documented remedy (res.field with dx / dy)
    read the full field as an envelope: 1.87 off with r_in=res.R, 2.85e-3
    with r_in omitted."""
    E0, G1, R_ex, zR = _decentred(0.5)
    gap = R_ex - 0.3 * zR
    G2 = TL._plate(1e-4 * abs(_R_IN), 1.5 * _N * 0.75e-6)
    G2[0]['prescription'] = dict(G2[0]['prescription'], name='plate2')
    kw = dict(n_workers=1, final_leg='paraxial', on_multi_congruence='warn')
    G2u = [dict(G2[0], gap_before=gap)]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        whole = la.propagate_traced_carrier_chain(
            E0, G1 + G2u, LAM, _DX, r_in=_R_IN, final_distance=0.0, **kw)
        first = la.propagate_traced_carrier_chain(
            E0, G1, LAM, _DX, r_in=_R_IN, final_distance=gap, **kw)
        rest = la.propagate_traced_carrier_chain(first, G2, LAM,
                                                 final_distance=0.0, **kw)
    assert first.dy != first.dx
    assert rest.dx == whole.dx and rest.dy == whole.dy
    assert _rel(np.asarray(rest.field), np.asarray(whole.field)) < 1e-6
    with pytest.raises(ValueError, match='omit r_in'):
        la.propagate_traced_carrier_chain(first, G2, LAM, r_in=first.R, **kw)
    with pytest.raises(ValueError, match='refused'):
        la.propagate_traced_carrier_chain(first, G2, LAM, 2 * first.dx, **kw)


def test_a_focus_readout_result_is_not_continued():
    E0, G1, R_ex, zR = _decentred(0.0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res = _run(E0, G1, _DX, r_in=_R_IN, final_distance=R_ex - 3 * zR,
                   focus_readout={'dx_out': 4e-6, 'N_out': 64})
    assert res.R is None
    with pytest.raises(ValueError, match='read out at a focus'):
        la.propagate_traced_carrier_chain(res, G1, LAM, n_workers=1)


def test_self_check_dx_keeps_an_explicit_square_dy(monkeypatch):
    """self_check='dx' refines dy with dx: an explicit dy = dx stays square
    in the control run (it entered as a non-square input, 221 um against
    156 um, and was resampled at the entrance)."""
    n = 128
    dx = 13.5 * _W / n
    E0 = TL._gauss(n, dx, _W)
    P = TL._plate(1e-4 * abs(_R_IN), 1.5 * n * dx)
    seen = []
    orig = C._square_lattice

    def spy(env, a, b, *k, **kw):
        seen.append((a, b))
        return orig(env, a, b, *k, **kw)
    monkeypatch.setattr(C, '_square_lattice', spy)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        la.propagate_traced_carrier_chain(
            E0, P, LAM, dx, dy=dx, r_in=_R_IN, final_distance=0.15,
            n_workers=1, final_leg='paraxial',
            focus_readout={'dx_out': 4e-6, 'N_out': 128}, self_check='dx')
    assert seen == [], seen


def test_a_near_square_leg_is_relabelled_not_resampled():
    """A pitch ratio of 1.0001: relabelling the samples is predicted about
    5e-5 off, below the resample's reading, so the samples are returned
    untouched (as the chain did before the step existed); a ratio of 1.5
    is resampled."""
    n, d = 128, 2e-6
    x = (np.arange(n) - n / 2) * d

    def beam(w):
        return (np.exp(-(x[None, :] ** 2 + x[:, None] ** 2) / w ** 2)
                * np.exp(1j * 3e4 * x[None, :])).astype(complex)
    # a beam reaching its window's edge (1.8 radii): the resample would cut
    # it off there; relabelling the samples costs about 1e-4
    env = beam(70e-6)
    out, p, rd = C._square_lattice(env, d * 1.0001, d)
    assert rd['mode'] == 'relabel' and rd['ok'] and out is env, rd
    assert p == d * 1.0001 and rd['predicted_relabel'] < 2e-4
    assert rd['predicted_resample'] > rd['predicted_relabel']
    # a contained beam on a 1.5 pitch ratio: resampled
    env = beam(30e-6)
    out, p, rd = C._square_lattice(env, d * 1.5, d)
    assert rd['mode'] == 'resample' and rd['ok'] and out is not env, rd
