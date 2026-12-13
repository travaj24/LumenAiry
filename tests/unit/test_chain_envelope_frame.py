"""A DECENTRED carrier (TiltedCarrier with x0, y0 != 0) names one beam's
position, and the field must agree -- with the convention of the function it
is handed to:

* propagate_traced_carrier_chain: the grid is the CHIEF-RAY-TRACKING frame,
  so the field is centred on the grid;
* apply_real_lens_traced: the grid is centred on the optical axis, so the
  field sits at (x0, y0).

The mistake found on 2026-12-05 in a production run: an emitter envelope
written at its offset on the grid while the carrier also named the offset --
applied twice, launched at 2 x the offset, and dilated with the co-moving
frame to 5.96 x the offset at a collimator's stop (17.5 mrad of image-space
tilt), with nothing reporting it.  Both entry points now refuse it by default
(on_carrier_frame='error', bar 0.005 beam radii) and name the cause.

Fixture: an off-axis diverging emitter (waist 10 um, launched 2 mm out)
through a collimating singlet (f ~ 10 mm), 10 mm on, at two pitches.
See validation/probe_fastpath_field_curvature/chainA_frame_test.py.
"""
import warnings

import numpy as np
import pytest

import lumenairy as la

LAM = 1.31e-6
W0 = 10e-6
Z1 = 2e-3
ZR = np.pi * W0 ** 2 / LAM
W1 = W0 * np.sqrt(1 + (Z1 / ZR) ** 2)
R1 = Z1 * (1 + (ZR / Z1) ** 2)
FD = 10e-3
X0, Y0 = 60e-6, -40e-6
PITCHES = [(512, 3e-6), (768, 2e-6)]


def _lens():
    n = la.get_glass_index('N-BK7', LAM)
    R = 2 * (n - 1) * 10e-3              # f ~ 10 mm
    return la.make_singlet(R, -R, 2e-3, 'N-BK7', aperture=8e-3)


def _env(n, dx, xs=0.0, ys=0.0):
    x = (np.arange(n) - n // 2) * dx
    return np.exp(-(((x[None, :] - xs) ** 2 + (x[:, None] - ys) ** 2)
                    / W1 ** 2)).astype(complex)


def _chain(e0, dx, r_in, **kw):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        res = la.propagate_traced_carrier_chain(
            e0, [{'prescription': _lens(), 'gap_before': 8e-3}], LAM, dx,
            r_in=r_in, ray_subsample=1, n_workers=1, final_distance=FD,
            final_leg='paraxial', on_multi_congruence='ignore', **kw)
    return res, [str(m.message) for m in rec]


def _centroid_and_direction(F, dx):
    n = F.shape[-1]
    x = (np.arange(n) - n // 2) * dx
    I = np.abs(F) ** 2
    cx = float((I.sum(0) * x).sum() / I.sum())
    cy = float((I.sum(1) * x).sum() / I.sum())
    P = np.abs(np.fft.fft2(F)) ** 2
    f = np.fft.fftfreq(n, dx)
    L = float((P.sum(0) * f).sum() / P.sum() * LAM)
    M = float((P.sum(1) * f).sum() / P.sum() * LAM)
    w = float(np.sqrt(2 * (I * ((x[None, :] - cx) ** 2
                                + (x[:, None] - cy) ** 2)).sum() / I.sum()))
    return cx, cy, L, M, w


def _chief_trace(x0, y0):
    """Independent exact trace of the emitter's beam-axis ray (from the
    emitter, parallel to the axis) to the output plane."""
    import dataclasses
    from lumenairy.raytrace import Surface, trace
    from lumenairy.raytrace.trace import _make_bundle, surfaces_from_prescription
    sf = [Surface(radius=np.inf, conic=0.0, semi_diameter=np.inf,
                  glass_before='air', glass_after='air', is_mirror=False,
                  thickness=Z1 + 8e-3, label='launch')]
    lens = surfaces_from_prescription(_lens())
    lens[-1] = dataclasses.replace(lens[-1], thickness=FD)
    sf += lens
    sf.append(Surface(radius=np.inf, conic=0.0, semi_diameter=np.inf,
                      glass_before='air', glass_after='air', is_mirror=False,
                      thickness=0.0, label='out'))
    b = trace(_make_bundle([x0], [y0], [0.0], [0.0], LAM), sf, LAM,
              output_filter='last').image_rays
    return float(b.x[0]), float(b.y[0]), float(b.L[0]), float(b.M[0])


# ---- the chain ------------------------------------------------------------

@pytest.mark.parametrize('n,dx', PITCHES)
@pytest.mark.parametrize('x0,y0', [(0.0, 0.0), (X0, Y0)])
def test_correct_launch_lands_on_the_chief_ray(n, dx, x0, y0):
    """Centred envelope (the contract), on axis and off: the beam's ABSOLUTE
    centroid lands on the traced chief ray and travels along it; nothing is
    refused."""
    res, msgs = _chain(_env(n, dx), dx, la.TiltedCarrier(R1, 0.0, 0.0, x0, y0))
    st = dict(res.stages[-1])
    st.setdefault('x_c', 0.0)            # (0,0,0,0) is the scalar path
    st.setdefault('y_c', 0.0)
    cx, cy, L, M, w = _centroid_and_direction(np.asarray(res.field), res.dx)
    xt, yt, Lt, Mt = _chief_trace(x0, y0)
    assert abs(st['x_c'] - xt) < 0.002 * w and abs(st['y_c'] - yt) < 0.002 * w
    assert abs(st['x_c'] + cx - xt) < 0.01 * w, (st['x_c'] + cx, xt, w)
    assert abs(st['y_c'] + cy - yt) < 0.01 * w, (st['y_c'] + cy, yt, w)
    assert abs(L - Lt) < 2e-4 and abs(M - Mt) < 2e-4, (L, Lt, M, Mt)
    if x0 or y0:
        assert st['envelope_centroid_w'] < 0.005
    assert not any('disagree about where the beam is' in m for m in msgs)


@pytest.mark.parametrize('n,dx', PITCHES)
def test_offset_applied_twice_is_refused(n, dx):
    with pytest.raises(ValueError, match='applied TWICE'):
        _chain(_env(n, dx, X0, Y0), dx, la.TiltedCarrier(R1, 0.0, 0.0, X0, Y0))


def test_offset_applied_twice_was_physically_wrong():
    """Overridden to 'warn': the warning names the cause and the beam really
    is far off its chief ray at the output (the displacement the guard
    reports is not cosmetic)."""
    res, msgs = _chain(_env(512, 3e-6, X0, Y0), 3e-6,
                       la.TiltedCarrier(R1, 0.0, 0.0, X0, Y0),
                       on_carrier_frame='warn')
    assert any('applied TWICE' in m for m in msgs), msgs
    st = res.stages[-1]
    cx, _cy, _L, _M, _w = _centroid_and_direction(np.asarray(res.field), res.dx)
    xt, _yt, _Lt, _Mt = _chief_trace(X0, Y0)
    assert abs(st['x_c'] + cx - xt) > 2 * abs(X0)
    assert st['envelope_centroid_w'] > 0.05


def test_multi_beam_fields_on_undecentred_carriers_are_not_refused():
    """Two beams, centroid between them: legitimate on a scalar carrier and
    on a per-order TiltedCarrier(R, L, M) (x0 = y0 = 0).  Never refused,
    though the centroid is published on the tilted path."""
    e2 = _env(512, 3e-6, 90e-6, 0.0) + 0.5 * _env(512, 3e-6, -60e-6, 30e-6)
    _res, msgs = _chain(e2, 3e-6, R1)
    assert not any('disagree about where the beam is' in m for m in msgs)
    res, msgs = _chain(e2, 3e-6, la.TiltedCarrier(R1, 1e-3, 0.0))
    assert not any('disagree about where the beam is' in m for m in msgs)
    assert res.stages[-1]['envelope_centroid_w'] > 0.005   # published only


# ---- the element ------------------------------------------------------------

def _element(E, dx, car, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return np.asarray(la.apply_real_lens_traced(
            E, prescription=_lens(), wavelength=LAM, dx=dx, carrier=car,
            ray_subsample=4, on_undersample='silent',
            on_noncollimated='silent', on_aperture_beam='silent', **kw))


def _beam_at_lens(n, dx, xs, ys):
    """The emitter's field at the lens (8 mm on), by ASM, placed at
    ``(xs, ys)`` on an axis-centred grid."""
    zR = ZR
    z = Z1 + 8e-3
    w = W0 * np.sqrt(1 + (z / zR) ** 2)
    R = z * (1 + (zR / z) ** 2)
    x = (np.arange(n) - n // 2) * dx
    r2 = (x[None, :] - xs) ** 2 + (x[:, None] - ys) ** 2
    k = 2 * np.pi / LAM
    return (np.exp(-r2 / w ** 2) * np.exp(1j * k * r2 / (2 * R))).astype(complex), R


@pytest.mark.parametrize('n,dx', [(512, 4e-6), (768, 3e-6)])
def test_element_field_at_its_physical_position_passes(n, dx):
    E, R = _beam_at_lens(n, dx, X0, Y0)
    out = _element(E, dx, la.TiltedCarrier(R, 0.0, 0.0, X0, Y0))
    assert np.isfinite(out).all() and np.abs(out).max() > 0


@pytest.mark.parametrize('n,dx', [(512, 4e-6), (768, 3e-6)])
def test_element_field_in_the_chain_frame_is_refused(n, dx):
    E, R = _beam_at_lens(n, dx, 0.0, 0.0)          # centred on the grid
    with pytest.raises(ValueError, match='GRID CENTRE'):
        _element(E, dx, la.TiltedCarrier(R, 0.0, 0.0, X0, Y0))


def test_element_on_axis_and_undecentred_carriers_are_not_checked():
    E, R = _beam_at_lens(512, 4e-6, 0.0, 0.0)
    _element(E, 4e-6, la.TiltedCarrier(R, 0.0, 0.0, 0.0, 0.0))
    _element(E, 4e-6, R)
