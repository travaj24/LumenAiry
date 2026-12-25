"""The public single step models its carrier as a PARABOLA and carries it
paraxially; the carrier's own non-paraxial term is read and said.

THE DEFECT.  ``propagate_carrier_referenced`` takes an envelope on the
carrier ``exp(i k r^2 / 2R)`` and, on both transports and both kernels,
propagates that carrier paraxially (the exact-kernel refinement acts on the
envelope's angles only).  Against the exact angular spectrum of the same
input a smooth Gaussian half-way to its focus came back 8.3e-2 off at NA 0.1
and 0.47 off at NA 0.2, with no warning.

THE CHECK.  ``on_paraxial_carrier`` reads, before the step runs, the
carrier's non-paraxial phase over the beam's own intensity
(``carrier._paraxial_carrier_reading``) -- warned over 1e-3 by default,
refused over 1e-2 under ``'error'``.  The chain's own legs are not judged by
it: its sphere frame carries the carrier.

REFERENCE.  ``test_chain_y_pitch._exact_xy_parabolic_carrier``: the exact
angular spectrum of ``env exp(i k r^2 / 2R)``, the input this step models,
with its own f / f + 1 self-check.
"""
import warnings

import numpy as np
import pytest

import lumenairy as la
from lumenairy.propagators import carrier as C

from . import test_chain_y_pitch as TY
from . import test_landing_frame as TL

LAM = TY.LAM


def _leg(na, w, where, n=256):
    """A Gaussian of 1/e^2 radius ``w`` on a converging carrier of numerical
    aperture ``na`` (``R = -w / na``), ``where`` = 'far' (half-way to the
    focus) or 'near' (0.3 Rayleigh ranges before it); window 8 w."""
    R = -w / na
    a = np.pi * w * w / (LAM * abs(R))
    zr = abs(R) * a / (1 + a * a)
    z = 0.5 * abs(R) if where == 'far' else abs(R) - 0.3 * zr
    dx = 8 * w / n
    x = (np.arange(n) - n / 2) * dx
    g = np.exp(-x ** 2 / w ** 2)
    return (g[:, None] * g[None, :]).astype(complex), R, z, dx


def _rel(F, ref):
    c = np.vdot(ref, F) / np.vdot(ref, ref)
    return float(np.linalg.norm(F - c * ref) / np.linalg.norm(c * ref))


def _vs_exact(cr, env, R, z, dx):
    p = cr.dx
    dxo, dyo = (p if isinstance(p, tuple) else (p, p))
    n = env.shape[-1]
    F = np.asarray(la.carrier_referenced_reconstruct(
        cr.env, cr.R, LAM, float(dxo), float(dyo)))
    X, sc = TY._exact_xy_parabolic_carrier(env, R, z, dx, n, float(dxo),
                                           float(dyo))
    assert sc < 1e-6, sc
    row = n // 2
    return _rel(F, X), _rel(F[row], X[row]), float(dxo), X



@pytest.mark.parametrize('transport', ['collins', 'sziklas'])
def test_a_wide_angle_step_warns_and_its_error_is_the_carrier_term(
        transport):
    """NA 0.1, half-way to the focus: warned at defaults, refused under
    'error', naming the keyword and the chain; its error against the exact
    angular spectrum (field and centre cut) is the carrier reading."""
    env, R, z, dx = _leg(0.1, 0.25e-3, 'far')
    rd = C._paraxial_carrier_reading(env, R, z, LAM, dx, dx)
    assert rd > 5 * C._PARAXIAL_CARRIER_REFUSE, rd
    with pytest.raises(RuntimeError, match='on_paraxial_carrier') as ei:
        la.propagate_carrier_referenced(env, R, z, LAM, dx,
                                        transport=transport,
                                        on_paraxial_carrier='error')
    assert 'propagate_traced_carrier_chain' in str(ei.value)
    with pytest.warns(RuntimeWarning, match='on_paraxial_carrier'):
        cr = la.propagate_carrier_referenced(env, R, z, LAM, dx,
                                             transport=transport)
    err, cut, _, _ = _vs_exact(cr, env, R, z, dx)
    assert err == pytest.approx(rd, rel=0.2), (err, rd)
    assert cut > 0.5 * rd, (cut, rd)


def test_a_moderate_step_warns_and_a_paraxial_one_is_silent():
    """NA 0.02, 0.3 Rayleigh ranges before the focus, reads between the two
    bars (a factor 2 from each): warned at defaults and under 'error'.
    NA 0.002 half-way reads 2e-6: silent."""
    env, R, z, dx = _leg(0.02, 0.5e-3, 'near')
    rd = C._paraxial_carrier_reading(env, R, z, LAM, dx, dx)
    assert (2 * C._PARAXIAL_CARRIER_WARN < rd
            < 0.5 * C._PARAXIAL_CARRIER_REFUSE), rd
    for pol in ('warn', 'error'):
        with pytest.warns(RuntimeWarning, match='on_paraxial_carrier'):
            la.propagate_carrier_referenced(env, R, z, LAM, dx,
                                            on_paraxial_carrier=pol)
    env, R, z, dx = _leg(0.002, 0.5e-3, 'far')
    assert C._paraxial_carrier_reading(env, R, z, LAM, dx, dx) < 1e-5
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        la.propagate_carrier_referenced(env, R, z, LAM, dx)


def test_the_reading_follows_the_beam_as_it_is():
    """The reading weighs the carrier's direction by the beam's own
    intensity: a hard-clipped beam reads less than the Gaussian it was cut
    from, a beam decentred by one radius more."""
    env, R, z, dx = _leg(0.1, 0.25e-3, 'far')
    n = env.shape[-1]
    x = (np.arange(n) - n / 2) * dx
    r0 = C._paraxial_carrier_reading(env, R, z, LAM, dx, dx)
    clip = env * ((np.abs(x) <= 0.25e-3)[:, None]
                  * (np.abs(x) <= 0.25e-3)[None, :])
    dec = np.exp(-((x[None, :] - 0.25e-3) ** 2 + x[:, None] ** 2)
                 / 0.25e-3 ** 2).astype(complex)
    assert C._paraxial_carrier_reading(clip, R, z, LAM, dx, dx) < 0.5 * r0
    assert C._paraxial_carrier_reading(dec, R, z, LAM, dx, dx) > 1.5 * r0


def test_chain_legs_are_not_judged_and_record_their_kernel(monkeypatch):
    """The chain's legs carry the carrier in its sphere frame, so the public
    step's check is not run for them; every gap record names the envelope
    kernel its returned field ran on."""
    calls = []
    orig = C._check_paraxial_carrier

    def spy(*a, **k):
        calls.append(a[-1])
        return orig(*a, **k)
    monkeypatch.setattr(C, '_check_paraxial_carrier', spy)
    E0, G = TL._r100()
    for transport in ('collins', 'sziklas'):
        _, legs = TL._run(E0, G, 40e-6, r_in=np.inf, final_distance=50e-3,
                          transport=transport)
        ran = [lg['kernel_applied'] for lg in legs
               if lg.get('kernel_applied') is not None]
        assert any(lg.get('leg') == 'final' and lg.get('kernel_applied')
                   for lg in legs), legs
        assert all(k in ('exact', 'fresnel', 'exact angular spectrum')
                   or k.startswith('landing frame (applied') for k in ran), ran
    assert calls == []


def test_a_parabola_frame_chain_leg_is_judged_and_a_sphere_frame_leg_is_not():
    """With carrier_reference='parabola' the chain's legs carry a PARABOLIC
    carrier paraxially, as the public step does, and are judged as it is
    (at its default, 'warn'); in the default sphere frame they carry the
    exact sphere and are not judged.  A NA 0.1 Gaussian, the plain final
    leg half-way to its focus: the parabola-frame leg warns once, naming
    the leg and the sphere frame; the sphere-frame chain is silent."""
    E0, G, dx, R_in, R_ex, _zR = TL._clean(0.1)
    kw = dict(r_in=R_in, final_distance=0.5 * abs(R_ex), n_workers=1,
              final_leg='paraxial')
    got = {}
    for ref in ('sphere', 'parabola'):
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter('always')
            la.propagate_traced_carrier_chain(E0, G, LAM, dx,
                                              carrier_reference=ref, **kw)
        got[ref] = [str(w.message) for w in wl
                    if 'on_paraxial_carrier' in str(w.message)]
    assert got['sphere'] == [], got['sphere']
    assert len(got['parabola']) == 1, got['parabola']
    msg = got['parabola'][0]
    assert 'plain final leg treats the beam' in msg, msg
    assert "carrier_reference='sphere'" in msg, msg


def test_a_sziklas_step_ending_on_its_focus_is_refused_before_any_reading():
    """A Sziklas step that ends exactly on a scalar carrier's focus (R + z
    == 0) has no co-moving frame to land in: it is refused with a
    ValueError naming the landing before either reading (carrier or
    window) is taken, so no warning precedes it, here on a NA 0.1 beam whose
    carrier reading alone would warn."""
    n, w, R = 256, 0.3e-3, -3e-3
    dx = 9.0 * w / n
    x = (np.arange(n) - n / 2) * dx
    env = np.exp(-(x[None, :] ** 2 + x[:, None] ** 2) / w ** 2).astype(complex)
    assert C._paraxial_carrier_reading(env, R, 0.5 * abs(R), LAM, dx,
                                       dx) > C._PARAXIAL_CARRIER_WARN
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        with pytest.raises(ValueError, match='ends exactly on the carrier'):
            la.propagate_carrier_referenced(env, R, -R, LAM, dx,
                                            transport='sziklas')
    assert [str(w.message) for w in wl] == []
