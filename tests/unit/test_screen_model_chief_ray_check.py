"""screen_model_chief_ray_error (decision D2 evidence, 2026-12-05).

The one-screen-per-surface lens models mis-land an oblique beam by an amount
cubic in field angle and independent of NA.  The check traces the carrier's
chief ray exactly and through the model (a narrow beamlet) and returns the
landing difference.  Measured on design larch's last group (g4), focus 7.86 mm
behind it (validation/probe_fastpath_field_curvature/screen_chief_check.py;
the full-beam focal-profile scan tf_pointing_scan.py gives 1.512 / 0.182 mrad
for tangent_facet, the same to 0.3 %):

    order (entrance angle)   thin        displaced   tangent_facet
    (0, 0)  (0 mrad)         0           0           0
    (-1,-2) (36.4 mrad)      0.089 mrad  0.098 mrad  0.180 mrad
    (-2,-4) (73.1 mrad)      0.886 mrad  0.581 mrad  1.509 mrad
"""
import dataclasses

import numpy as np
import pytest

import lumenairy as la
from lumenairy.elements._screen_check import (SCREEN_LANDING_MAX_SPOT_FRAC,
                                              screen_model_chief_ray_error)
from tests.support.syspath_guard import import_tree_module, tree_path


def test_on_axis_chief_ray_is_exact_for_every_screen_model():
    """An on-axis carrier through a singlet: every model's chief ray is the
    exact one (landing < 0.05 um, measured 0.00 on g4)."""
    nb = float(la.get_glass_index('N-BK7', 1.31e-6))
    R = 2 * (nb - 1) * 20e-3
    lens = la.make_singlet(R, -R, 3e-3, 'N-BK7', aperture=8e-3)
    car = la.TiltedCarrier(-30e-3, 0.0, 0.0, 0.0, 0.0)
    for sm in ('thin', 'displaced', 'tangent_facet'):
        r = screen_model_chief_ray_error(lens, car, 1.31e-6, sm, dx=4e-6,
                                         N=1024, z_focus=20e-3)
        assert r['landing_abs'] < 5e-8, (sm, r['landing'])


@pytest.fixture(scope='module')
def g4():
    # THIS tree's design runner, with sys.path / LUMENAIRY_ROOT restored after
    # its import (it finds the local design data through
    # LUMENAIRY_PRIVATE_DESIGNS; tests/support/design_data.py).  A runner from another checkout put that
    # checkout's library on sys.path, and every spawn child started later in
    # the session imported it.
    try:
        D = import_tree_module('_d_larch_common', tree_path(
            'validation', 'repro_traced_carrier_larch'))
        _pre, post, _g, period = D.geometry()
        groups, _trail = D.relay_split(post)
    except Exception as exc:          # noqa: BLE001 (scaffolding absent)
        pytest.skip(f'design-larch scaffolding unavailable: {exc}')
    from lumenairy.raytrace import Surface
    from lumenairy.raytrace.surface import RayBundle
    from lumenairy.raytrace.trace import surfaces_from_prescription, trace

    def flat(t):
        return Surface(radius=np.inf, conic=0.0, semi_diameter=np.inf,
                       glass_before='air', glass_after='air',
                       is_mirror=False, thickness=float(t), label='f')
    j = 4
    to_ent = [flat(groups[0]['gap_before'])]
    for i in range(j):
        sf = surfaces_from_prescription(groups[i]['prescription'])
        sf[-1] = dataclasses.replace(
            sf[-1], thickness=float(groups[i + 1]['gap_before']))
        to_ent += sf
    to_ent.append(flat(0.0))

    def ray(x, L, M):
        return RayBundle(x=np.array([x]), y=np.zeros(1), z=np.zeros(1),
                         L=np.array([L]), M=np.array([M]),
                         N=np.sqrt(1 - np.array([L * L + M * M])),
                         wavelength=D.LAM, alive=np.ones(1, bool),
                         opd=np.zeros(1))
    # on-axis paraxial radius of the incoming wavefront (collimated at DOE)
    r = trace(ray(1e-5, 0.0, 0.0), to_ent, D.LAM,
              output_filter='last').image_rays
    Rp = float(r.x[0] / (r.L[0] / r.N[0]))

    def carrier(mx, my):
        L, M = mx * D.LAM / period, my * D.LAM / period
        c = trace(ray(0.0, L, M), to_ent, D.LAM,
                  output_filter='last').image_rays
        return la.TiltedCarrier(Rp, float(c.L[0]), float(c.M[0]),
                                float(c.x[0]), float(c.y[0]))
    return groups[j]['prescription'], carrier, D.LAM


@pytest.mark.parametrize('order, pointing_mrad', [((-2, -4), 1.509),
                                                  ((-1, -2), 0.180)])
def test_tangent_facet_mislanding_on_design_larch_g4(g4, order, pointing_mrad):
    presc, carrier, lam = g4
    r = screen_model_chief_ray_error(presc, carrier(*order), lam,
                                     'tangent_facet', dx=2.67e-6, N=3072,
                                     w_beamlet=60e-6, z_focus=7.86e-3,
                                     # exit beam radius of the scan's w_DOE
                                     # = 1.0 mm case (spot radius 17.33 um)
                                     w_exit=0.189e-3)
    assert abs(r['pointing'] * 1e3 - pointing_mrad) < 0.03 * pointing_mrad, r
    # the corner order is far past the proposed rule at the scan's beam size
    if order == (-2, -4):
        assert r['exceeds_proposed_rule']
        assert r['landing_spot_frac'] > 10 * SCREEN_LANDING_MAX_SPOT_FRAC


def _review_lens():
    """The review's geometry: 1.55 um, N-BK7 biconvex f ~ 10 mm (t 2.5 mm,
    aperture 6 mm), collimated beam, landing 9.2 mm behind the exit."""
    nb = float(la.get_glass_index('N-BK7', 1.55e-6))
    R = 2 * (nb - 1) * 10e-3
    return la.make_singlet(R, -R, 2.5e-3, 'N-BK7', aperture=6e-3)


def test_the_beamlet_width_bias_is_extrapolated_away():
    """Review of b6242622 (A1): with one beamlet width the tangent_facet
    landing of a beam 1.2 mm off axis read -0.046 / -0.086 / -0.293 um at
    w_b 45 / 75 / 150 um (a bias ~ w_b^2 from the lens's own aberration over
    the beamlet) -- on both sides of the proposed rule for one lens and beam.
    The check now evaluates two widths and extrapolates in w_b^2: the result
    must not depend on the width, and the correction is reported."""
    lens = _review_lens()
    car = la.TiltedCarrier(np.inf, 0.0, 0.0, 1.2e-3, 0.0)
    r45 = screen_model_chief_ray_error(lens, car, 1.55e-6, 'tangent_facet', dx=3e-6,
                                       N=1024, w_beamlet=45e-6, z_focus=9.2e-3)
    r75 = screen_model_chief_ray_error(lens, car, 1.55e-6, 'tangent_facet', dx=3e-6,
                                       N=1024, w_beamlet=75e-6, z_focus=9.2e-3)
    raw45, raw75 = np.hypot(*r45['landing_raw']), np.hypot(*r75['landing_raw'])
    assert abs(raw75 - raw45) > 2e-8, (raw45, raw75)          # the bias is there
    assert abs(r75['landing'][0] - r45['landing'][0]) < 0.25 * abs(raw75 - raw45), (r45['landing'], r75['landing'])
    assert 'beamlet_bias' in r45 and r45['beamlet_bias']['w_beamlet'] == 45e-6


def test_the_footprint_number_sees_a_shape_error_the_chief_ray_misses():
    """Review of b6242622 (A3): on axis at 70 mrad the thin model's chief ray
    lands within 0.004 r_spot, yet its focal intensity is 2.1e-2 off at
    w 0.40 mm (a shape error).  The footprint check (four beamlets at +-0.7 w
    about the chief ray) must report a spread far larger than the chief-ray
    landing, while tangent_facet (focal profile 4.7e-3 off) reads smaller."""
    lens = _review_lens()
    car = la.TiltedCarrier(np.inf, 0.07, 0.0, 0.0, 0.0)
    out = {}
    for sm in ('thin', 'tangent_facet'):
        out[sm] = screen_model_chief_ray_error(lens, car, 1.55e-6, sm, dx=3e-6, N=1536,
                                               w_beamlet=45e-6, z_focus=9.2e-3,
                                               w_exit=0.40e-3, w_entrance=0.40e-3)
    t = out['thin']
    assert t['landing_spot_frac'] < 0.02, t['landing_spot_frac']
    assert t['footprint_spot_frac'] > 5 * t['landing_spot_frac'], (t['footprint_spot_frac'], t['landing_spot_frac'])
    assert out['tangent_facet']['footprint_spot_frac'] < t['footprint_spot_frac'], out['tangent_facet']['footprint_spot_frac']
    assert len(t['footprint_landings']) == 4
