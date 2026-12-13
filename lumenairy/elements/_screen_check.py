"""Chief-ray check for the one-screen-per-surface lens models (decision D2).

``apply_real_lens`` with ``surface_model`` 'thin', 'displaced' or
'tangent_facet' represents each surface by one phase screen.  For a beam far
off axis that model mislands: measured on design larch's last group (g4, an
oblique diffraction order converging to a focus 7.86 mm behind it), against
the exact ray trace, the landing error of 'tangent_facet' is 11.9 um at the
(-2,-4) order (entrance angle 73 mrad) and 1.42 um at (-1,-2) (36 mrad) --
cubic in field angle and INDEPENDENT of the beam's NA (identical over exit
NA 0.0043-0.017) -- so it is the model's limit in field angle, not in
f-number.  'thin' and 'displaced' mis-land too (0.89 / 0.58 mrad at (-2,-4)).

:func:`screen_model_chief_ray_error` measures that error for one model, one
prescription and one carrier without running the beam itself: it traces the
carrier's chief ray EXACTLY (``lumenairy.raytrace``) and THROUGH THE MODEL (a
narrow tilted beamlet centred on the chief ray, whose exit centroid and mean
direction are the model's chief ray), and returns the exit position and
direction differences, the landing difference at a focal distance and that
landing as a fraction of the diffraction-limited spot radius.  It is a
measurement; refusing is the caller's decision (the proposed rule is
:data:`SCREEN_LANDING_MAX_SPOT_FRAC`).
"""
from __future__ import annotations

import dataclasses
import warnings

import numpy as np

#: PROPOSED refusal rule (not wired here): a screen model whose chief ray
#: lands more than this fraction of the diffraction-limited spot radius
#: ``r_spot = lambda z / (pi w_exit)`` away from the exact chief ray should
#: not be used for that beam.  Basis (design larch g4, tangent_facet, full-beam
#: focal profiles against the exact oracle): landing 0.02 r_spot -> focal
#: intensity rel L2 2.9e-2 (the study83d acceptance bar is 3e-2), 0.04 -> 5.8e-2,
#: 0.08 -> 1.2e-1 (EE1 0.850 vs 0.854), 0.17 -> 2.4e-1, 0.69 -> 8.6e-1 (EE1
#: 0.60 vs 0.85).  The intensity error grows about linearly with the landing
#: fraction, so the bar follows the profile tolerance: 0.02 for a 3 %
#: intensity-profile budget.
SCREEN_LANDING_MAX_SPOT_FRAC = 0.02


def _exact_chief_exit(prescription, x0, y0, L, M, wavelength):
    from ..raytrace import Surface
    from ..raytrace.surface import RayBundle
    from ..raytrace.trace import surfaces_from_prescription, trace
    sf = surfaces_from_prescription(prescription)
    sf[-1] = dataclasses.replace(sf[-1], thickness=0.0)
    sf = sf + [Surface(radius=np.inf, conic=0.0, semi_diameter=np.inf,
                       glass_before='air', glass_after='air', is_mirror=False,
                       thickness=0.0, label='exit')]
    b = RayBundle(x=np.array([x0]), y=np.array([y0]), z=np.zeros(1),
                  L=np.array([L]), M=np.array([M]),
                  N=np.sqrt(1.0 - np.array([L * L + M * M])),
                  wavelength=wavelength, alive=np.ones(1, bool),
                  opd=np.zeros(1))
    r = trace(b, sf, wavelength, output_filter='last').image_rays
    if not bool(np.asarray(r.alive)[0]):
        raise ValueError('the carrier chief ray does not pass the '
                         'prescription (vignetted or TIR)')
    return float(r.x[0]), float(r.y[0]), float(r.L[0]), float(r.M[0])


def _model_chief_exit(prescription, carrier, wavelength, surface_model, N,
                      dx, w_b, at=None):
    """Exit centroid and mean direction of a narrow beamlet through the
    model.  ``at = (x, y, L, M)`` launches it off the chief ray (the model is
    still built with the BEAM's carrier); default the carrier's chief ray."""
    from . import apply_real_lens
    x = (np.arange(N) - N // 2) * dx
    X, Y = np.meshgrid(x, x)
    k = 2.0 * np.pi / wavelength
    xb, yb, Lb, Mb = ((carrier.x0, carrier.y0, carrier.L, carrier.M)
                      if at is None else at)
    E = (np.exp(-((X - xb) ** 2 + (Y - yb) ** 2) / w_b ** 2)
         * np.exp(1j * k * (Lb * X + Mb * Y))).astype(complex)
    # 'displaced' is angle-aware and takes the conjugate distance (it refuses
    # carrier=); the others take the beam's own carrier
    kw = (dict(conjugate=float(carrier.R)) if surface_model == 'displaced'
          else dict(carrier=carrier, on_screen_obliquity='silent'))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        o = np.asarray(apply_real_lens(E, prescription=prescription,
                                       wavelength=wavelength, dx=dx,
                                       surface_model=surface_model, **kw))
    I = np.abs(o) ** 2
    xc = float((I * X).sum() / I.sum())
    yc = float((I * Y).sum() / I.sum())
    gx = np.angle(o[:, 1:] * np.conj(o[:, :-1])) / (k * dx)
    gy = np.angle(o[1:, :] * np.conj(o[:-1, :])) / (k * dx)
    wx = np.abs(o[:, 1:]) * np.abs(o[:, :-1])
    wy = np.abs(o[1:, :]) * np.abs(o[:-1, :])
    return (xc, yc, float((gx * wx).sum() / wx.sum()),
            float((gy * wy).sum() / wy.sum()))


def _extrapolated_exit(prescription, carrier, wavelength, surface_model, N,
                       dx, w_b, at=None):
    """The model's beamlet exit at zero beamlet width: the amplitude-weighted
    mean direction picks up the lens's own aberration over the beamlet, a bias
    ~ b w_b^2 (review of the first version: on a biconvex f 10 mm lens, beam
    1.2 mm off axis, tangent_facet landing -0.046 / -0.086 / -0.293 um at
    w_b 45 / 75 / 150 um, -> -0.02 um at w_b -> 0).  Two widths, w_b and
    sqrt(2) w_b, extrapolated linearly in w_b^2: ``2 e(w_b) - e(sqrt2 w_b)``.
    Returns ``(extrapolated, at_w_b)``."""
    e1 = np.array(_model_chief_exit(prescription, carrier, wavelength,
                                    surface_model, N, dx, w_b, at))
    e2 = np.array(_model_chief_exit(prescription, carrier, wavelength,
                                    surface_model, N, dx, np.sqrt(2.0) * w_b,
                                    at))
    return tuple(float(v) for v in 2.0 * e1 - e2), tuple(float(v) for v in e1)


def _landing(exact, model, z):
    xe, ye, Le, Me = exact
    xs, ys, Ls, Ms = model
    Ne = np.sqrt(1.0 - Le * Le - Me * Me)
    Ns = np.sqrt(max(1.0 - Ls * Ls - Ms * Ms, 1e-12))
    dpos = (xs - xe, ys - ye)
    ddir = (Ls / Ns - Le / Ne, Ms / Ns - Me / Ne)
    land = None if z is None else (dpos[0] + z * ddir[0], dpos[1] + z * ddir[1])
    return dpos, ddir, land


def screen_model_chief_ray_error(prescription, carrier, wavelength,
                                 surface_model, *, dx, N, w_beamlet=None,
                                 z_focus=None, w_exit=None, w_entrance=None):
    """Chief-ray error of a one-screen-per-surface model for one carrier.

    Parameters
    ----------
    prescription : dict
        The lens prescription (as ``apply_real_lens`` takes it).
    carrier : TiltedCarrier
        The beam's own carrier: its ``(x0, y0)`` and ``(L, M)`` are the chief
        ray at the entrance vertex plane, ``R`` its radius.
    wavelength : float
    surface_model : {'thin', 'displaced', 'tangent_facet'}
    dx, N : float, int
        Grid of the beamlet run (centred on the axis; it must contain the
        chief ray with a few beamlet radii to spare).
    w_beamlet : float, optional
        Beamlet 1/e amplitude radius (default ``25 dx``) -- narrow against the
        aperture, resolved on the grid.  The model's exit is evaluated at this
        width and at sqrt(2) times it and EXTRAPOLATED to zero width (the
        beamlet's own-aberration bias, ~ w^2); the size of that correction is
        reported (``beamlet_bias``).
    z_focus : float, optional
        Distance behind the exit vertex at which to report the landing.
    w_exit : float, optional
        The BEAM's 1/e AMPLITUDE radius at the exit (not the diameter, not an
        intensity radius).  With ``z_focus`` it sets ``r_spot = lambda z /
        (pi w_exit)``: the waist of an IDEAL Gaussian of that radius focused
        at that distance -- a SCALE, not the actual spot of an aberrated,
        clipped or non-Gaussian beam (the exact spot of an f 10 mm singlet at
        70 mrad, w 0.4 mm, holds 0.60 of its power inside it).
    w_entrance : float, optional
        The BEAM's 1/e amplitude radius at the entrance.  When given (with
        ``z_focus``), the FOOTPRINT check also runs: the model's landing error
        at four points +-0.7 w_entrance in x and y about the chief ray (each
        launched along the carrier's own direction there), whose spread about
        the chief ray's is the model's field-dependent defocus / astigmatism
        / coma over the beam -- a chief ray that lands right does not mean the
        focal PROFILE is right (review: on axis at 70 mrad the thin model lands
        within 0.004 r_spot yet its focal intensity is 2.1e-2 off).

    Returns
    -------
    dict with ``dpos`` (exit position, model minus exact, m), ``ddir`` (exit
    direction tangents, model minus exact), both at zero beamlet width, and
    ``beamlet_bias`` (the extrapolation: ``dpos`` / ``ddir`` at ``w_beamlet``
    minus the extrapolated ones); when ``z_focus`` is given ``landing`` (m),
    ``landing_abs``, ``pointing`` (rad) and ``landing_raw`` (at
    ``w_beamlet``); with ``w_exit`` also ``r_spot`` (the ideal-Gaussian
    scale, see ``w_exit``), ``landing_spot_frac`` and
    ``exceeds_proposed_rule`` (against :data:`SCREEN_LANDING_MAX_SPOT_FRAC`);
    with ``w_entrance`` also ``footprint_landings`` (the four landing errors,
    m), ``footprint_spread`` (largest distance of one of them from the chief
    ray's, m) and, with ``w_exit``, ``footprint_spot_frac``.  The proposed
    rule is NOT a guard yet: before it becomes one, the footprint number must
    be part of it.
    """
    if surface_model not in ('thin', 'displaced', 'tangent_facet'):
        raise ValueError("surface_model must be 'thin', 'displaced' or "
                         f"'tangent_facet' (got {surface_model!r})")
    w_b = float(w_beamlet) if w_beamlet is not None else 25.0 * float(dx)
    xe, ye, Le, Me = _exact_chief_exit(prescription, carrier.x0, carrier.y0,
                                       carrier.L, carrier.M, wavelength)
    mod, mod_raw = _extrapolated_exit(prescription, carrier, wavelength,
                                      surface_model, int(N), float(dx), w_b)
    z = None if z_focus is None else float(z_focus)
    dpos, ddir, land = _landing((xe, ye, Le, Me), mod, z)
    dpos_r, ddir_r, land_r = _landing((xe, ye, Le, Me), mod_raw, z)
    out = dict(dpos=dpos, ddir=ddir,
               beamlet_bias=dict(dpos=(dpos_r[0] - dpos[0], dpos_r[1] - dpos[1]),
                                 ddir=(ddir_r[0] - ddir[0], ddir_r[1] - ddir[1]),
                                 w_beamlet=w_b),
               exact_exit=(xe, ye, Le, Me), model_exit=mod)
    if z is not None:
        out.update(landing=land, landing_abs=float(np.hypot(*land)),
                   pointing=float(np.hypot(*land) / abs(z)), landing_raw=land_r)
        if w_entrance is not None:
            from ._lens_traced import _tilted_carrier_parts
            d = 0.7 * float(w_entrance)
            lands = []
            for ox, oy in ((d, 0.0), (-d, 0.0), (0.0, d), (0.0, -d)):
                xp, yp = carrier.x0 + ox, carrier.y0 + oy
                _w, Lp, Mp = _tilted_carrier_parts(carrier, np.array([xp]),
                                                   np.array([yp]))
                Lp, Mp = float(np.ravel(Lp)[0]), float(np.ravel(Mp)[0])
                ex_p = _exact_chief_exit(prescription, xp, yp, Lp, Mp,
                                         wavelength)
                md_p, _raw = _extrapolated_exit(prescription, carrier,
                                                wavelength, surface_model,
                                                int(N), float(dx), w_b,
                                                at=(xp, yp, Lp, Mp))
                lands.append(_landing(ex_p, md_p, z)[2])
            spread = max(float(np.hypot(lx - land[0], ly - land[1]))
                         for lx, ly in lands)
            out.update(footprint_landings=lands, footprint_spread=spread)
        if w_exit is not None:
            r_spot = wavelength * abs(z) / (np.pi * float(w_exit))
            frac = out['landing_abs'] / r_spot
            out.update(r_spot=float(r_spot), landing_spot_frac=float(frac),
                       exceeds_proposed_rule=bool(
                           frac > SCREEN_LANDING_MAX_SPOT_FRAC))
            if 'footprint_spread' in out:
                out['footprint_spot_frac'] = float(out['footprint_spread'] / r_spot)
    return out
