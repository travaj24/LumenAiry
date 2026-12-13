"""The synthetic two-group relay of the tilted-carrier tests (niche D1): its
constants, prescriptions, the hand-computed paraxial state and the exact
chief-ray oracle.

ONE definition, used by ``tests/unit/test_niche_d1_tilted_carrier.py`` (which
re-exports every name here, so an importer of that module still finds them) and
by ``tests/unit/test_s1_readout_guards.py``.  Moved here unchanged so that a
test does not import another test module.

Everything is self-contained: two synthetic N-BK7 singlets built inline, no
prescription asset.  ASCII only.
"""
from __future__ import annotations

import dataclasses

import numpy as np

from lumenairy.propagators.carrier import _group_abcd
from lumenairy.raytrace import Surface, make_ray, trace
from lumenairy.raytrace.trace import surfaces_from_prescription

_WL = 1.31e-6
_K0 = 2.0 * np.pi / _WL

# --- synthetic 2-group relay -------------------------------------------------
_N, _DX = 1024, 12e-6          # 12.288 mm window; lambda/(2 dx) = 54.6 mrad,
_W_IN = 1.0e-3                 # so the 46 mrad ramp is RESOLVED -- the scalar
_TILT = 0.046                  # control gets a fair, unaliased input
_GAP = 25e-3
_DXO, _NO = 0.4e-6, 256
_TKW = dict(on_undersample='silent', on_noncollimated='silent')
# The scalar arm's traced kwargs: the historical phasor remap.
_TKW_SCALAR = dict(_TKW, remap_interp='phasor')


def _singlet(R1, R2, d, glass, ap, name):
    surfaces = [
        {'radius': R1, 'glass_before': 'air', 'glass_after': glass,
         'conic': 0.0, 'radius_y': None, 'conic_y': None,
         'aspheric_coeffs': None, 'aspheric_coeffs_y': None},
        {'radius': R2, 'glass_before': glass, 'glass_after': 'air',
         'conic': 0.0, 'radius_y': None, 'conic_y': None,
         'aspheric_coeffs': None, 'aspheric_coeffs_y': None}]
    return {'name': name, 'aperture_diameter': ap,
            'surfaces': surfaces, 'thicknesses': [d]}


def _relay_prescriptions():
    return (_singlet(60e-3, -60e-3, 3.0e-3, 'N-BK7', 10e-3, 'gA'),
            _singlet(60e-3, -60e-3, 3.0e-3, 'N-BK7', 10e-3, 'gB'))


def _paraxial_state(gA, gB, tilt):
    """The PARAXIAL-ABCD version of the D1 closure, computed by hand: ``R`` by
    the Moebius law, ``(x_c, L)`` as a paraxial ray through each GROUP, and the
    exact ``1/cos(theta)`` obliquity on each FREE leg.

    Two of these are still the chain's contract and are pinned as such:
    ``R_A`` / ``R_B`` (the sphere DOES follow the ABCD Moebius law) and the
    exact free-leg obliquity.  The chief-ray entries ``x_A``/``L_A``/
    ``x_B``/``L_B``/``x_img`` are NO LONGER what the chain computes -- since
    niche C3 (2026-07-30) it TRACES the chief ray through each group's own
    surfaces -- so they are kept here as the superseded predictor, used only as
    fail-before witnesses (measured 0.044 um out at gA, 0.288 um at gB and
    0.121 um at the image plane against an exact trace).

    ``x_img_paraxial`` is the same ABCD trace with the paraxial free-leg
    advance ``L z`` instead of ``z L / cos(theta)`` -- kept so the tests can
    show they discriminate the ``z L^3/2`` term."""
    A1, B1, C1, D1 = _group_abcd(gA, _WL)
    A2, B2, C2, D2 = _group_abcd(gB, _WL)
    R_A, x_A, L_A = A1 / C1, B1 * tilt, D1 * tilt        # R_in = inf
    ob_A = 1.0 / np.sqrt(1.0 - L_A ** 2)
    R_g, x_g = R_A + _GAP, x_A + L_A * _GAP * ob_A
    R_B = (A2 * R_g + B2) / (C2 * R_g + D2)
    x_B, L_B = A2 * x_g + B2 * L_A, C2 * x_g + D2 * L_A
    fd = -R_B
    ob_B = 1.0 / np.sqrt(1.0 - L_B ** 2)
    x_par = ((A2 * (x_A + L_A * _GAP) + B2 * L_A)
             + (C2 * (x_A + L_A * _GAP) + D2 * L_A) * fd)
    return dict(R_A=R_A, x_A=x_A, L_A=L_A, R_g=R_g, x_g=x_g,
                R_B=R_B, x_B=x_B, L_B=L_B, fd=fd,
                x_img_abcd=x_B + L_B * fd * ob_B, x_img_paraxial=x_par)


def _relay_surfaces(gA, gB, image_distance):
    """Both groups + the air gap + a flat image surface, as ONE surface list
    for the exact ray trace (the chain sees the gap as a chain-level leg)."""
    sa = surfaces_from_prescription(gA)
    sb = surfaces_from_prescription(gB)
    sa[-1] = dataclasses.replace(sa[-1], thickness=_GAP)
    sb[-1] = dataclasses.replace(sb[-1], thickness=image_distance)
    return sa + sb + [Surface(
        radius=np.inf, conic=0.0, semi_diameter=np.inf, glass_before='air',
        glass_after='air', is_mirror=False, thickness=0.0, label='img')]


def _exact_chief_height(gA, gB, tilt, image_distance):
    """EXACT meridional trace of the chief ray (entrance height 0, direction
    cosine ``tilt``) through the real spherical surfaces -- no paraxial
    approximation anywhere, so it is a genuinely independent oracle for the
    chain's chief-ray bookkeeping."""
    res = trace(make_ray(0.0, 0.0, tilt, 0.0, wavelength=_WL),
                _relay_surfaces(gA, gB, image_distance), _WL)
    return float(res.image_rays.x[0])


def _gauss_env(n=_N, dx=_DX, w=_W_IN):
    x = (np.arange(n) - n // 2) * dx
    return np.exp(-(x[None, :] ** 2 + x[:, None] ** 2) / w ** 2
                  ).astype(np.complex128)
