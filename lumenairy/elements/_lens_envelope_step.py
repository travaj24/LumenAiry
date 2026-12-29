"""The beam envelope's diffraction inside a traced lens group.

``apply_real_lens_traced(preserve_input_phase='remap')`` -- the route the
traced carrier chain takes -- transports the carrier-de-chirped input
residual ``r = E_in exp(-i k0 W)`` GEOMETRICALLY from the group's front vertex
to its back vertex: the exit field is ``r`` sampled at each exit pixel's
entrance pullback, times ``1/sqrt|det J|`` and ``exp(i k0 OPL)``.  Nothing in
that diffracts the envelope over the span -- the glass and any air space
inside a multi-element group.

What is missing, paraxially, is exact and small.  Write the group's reduced
paraxial matrix front vertex -> back vertex as ``(A B; C D)`` (``A``, ``B``
diagonal per axis) and let the launched congruence have the curvature matrix
``K`` (``1/R_in`` on axis, ``R_in > 0`` diverging).  A ray entering at
``x`` with the residual's angle ``theta`` leaves at
``(A + B K) x + B theta = M (x + Z theta)`` with

    M = A + B K,      Z = M^-1 B,

so the group acting on a field written against that congruence is the
carrier's own map (scale ``M``, its ray-tube amplitude and its OPL -- what the
route already computes) applied to the residual AFTER a Fresnel step over the
reduced-distance quadratic form ``Z`` in entrance-plane coordinates (air
wavelength).  This is an operator identity: it holds for any residual, smooth
or clipped, carried on that congruence.  The matrices are taken ABOUT THE
CHIEF RAY, from the real ray-transfer Jacobian of the ray entering at the
congruence's reference point (:func:`chief_ray_transfer`), in slopes, with
``Z = M^-1 B G`` and ``G`` the slope Jacobian of the chief direction: off the
axis that carries the chief ray's obliquity in every medium (``z / N`` across
its tilt, ``z / N^3`` along it) and the off-axis astigmatism of the surfaces
it crosses; on the axis it is the paraxial matrix.

The congruence is the one the rays are LAUNCHED on, and the modelled mode
carries the input's residual phase either on the rays or in the stepped
field, whichever its error estimate says is smaller (two decompositions of
the same group, both read before the transport, :func:`choose_decomposition`):

* ``'launch_off'`` -- the rays launch along the carrier ``W``; the whole
  residual ``E exp(-i k0 W)`` is stepped about it.  Exact paraxially for
  any residual; what it leaves out grows with the obliquity of a fast beam
  whose envelope the step reshapes strongly.
* ``'launch_kept'`` -- the rays launch along ``W + a_fit``, the smooth fit of
  the input's own phase (the stationary-phase launch); the LEFTOVER
  ``E exp(-i k0 (W + a_fit))`` is stepped about that launched congruence.
  The aberration then travels by geometric optics, which is right for a
  fast beam and wrong where the aberration's own features diffract over
  the span (a slow beam).  It also rides on the ray map, so the
  transport's own error grows with it, and the reading does not see that:
  the launch kept is eligible only inside its measured families
  (:data:`MEASURED_STEP_RANGE`, transport settings included); outside them
  the launch off runs whatever the readings say.

The complex resampler's own guard decides, after the transport, whether
the transported residual is resolved (``on_resample``).  When it refuses
the decomposition that ran and the other one is eligible, the call runs
again with the other (:func:`late_refusal_retry`; the call then costs up
to two transports); when it refuses both, the call is refused with both
measured figures, and every guard record stays on the call's record.

``K`` and the chief direction are read from the launched congruence at its
reference point (the chief ray of a :class:`TiltedCarrier`, else the element
axis).  The fit is frozen radially only outside the disc in which the input
carries all but :data:`SUPPORT_POWER_FRAC` of its power, so the launched
congruence is the fitted wavefront wherever the field is.  Where the launch
has nothing to carry (no engaged carrier, the fit declined, or the launch
switched off) only ``'launch_off'`` exists.  The launch fits the field, so
``'launch_kept'`` is not linear in the input; ``'launch_off'`` is.  What a
single ``Z`` costs a beam whose launched congruence varies across it is an
error of the step, and the reading covers it.

Stops: the entrance stop is applied to the residual BEFORE the step and every
per-surface stop at its own place along the step (the factorisation split
there); the trace then runs without them, so nothing applies a stop twice.

This module holds the plan (:func:`plan_envelope_step`), the reading
(:func:`envelope_readings`), the step (:func:`fresnel_envelope_step`, through
the library's ONE Fresnel transfer-function kernel,
:func:`lumenairy.propagators.fresnel.fresnel_tf_propagate`, whose matrix arm
takes ``Z``), the stops and the element's entry point
(:func:`envelope_residual`).
"""
from __future__ import annotations

import threading
from typing import Any, Dict

import numpy as np

#: The accepted values of ``envelope_diffraction`` (case-sensitive).
#:
#: * ``'geometric'`` -- no step; the envelope is carried along the rays from
#:   the front vertex to the back vertex.
#: * ``'fresnel'`` -- the residual against the launched congruence is
#:   stepped over ``Z`` before it is sampled; the input's residual phase is
#:   carried either on the rays or in the stepped field, whichever the
#:   reading says is smaller (:func:`choose_decomposition`).
ENVELOPE_DIFFRACTION_MODES = ('geometric', 'fresnel')

#: The bar of the ``on_envelope_diffraction`` reading (relative L2 field
#: error, global phase free).
ENVELOPE_DIFFRACTION_TOL = 1e-3

#: The released route's reading against its own error, measured on every
#: known-answer row where both exist: ``(smallest, largest)`` of
#: error / reading.  1.00 on smooth beams, and on aberrated beams whose
#: aberration the launch fits at the default transport settings (with
#: ``inverse_map=False`` or ``ray_subsample=1`` the route's own sampling adds
#: error: 2.7 on a fast aberrated beam); above 1 where the route's ray
#: transport adds its own error (a stop it vignettes geometrically, a carrier
#: far from the beam's wavefront); below 1 where the aberration is of higher
#: order than the fit.
GEOMETRIC_READING_RATIO = (0.71, 3.5)

#: Calibration of the modelled route's reading: the reported reading is this
#: factor times the root-sum-square of its parts.  Set by the rule "the
#: largest raw reading below which every measured row is within the bar,
#: divided by 1.5", over the rows of :data:`MEASURED_STEP_RANGE` as the
#: modelled mode chooses their decomposition: the smallest raw reading of
#: such a row above the bar is 1.0e-3 (first-order magnification 0.15,
#: error 1.2e-3), so the bar sits at a raw 6.7e-4.  See the CHANGELOG
#: entry for the rows.
READING_SCALE = 1.5

#: The range the modelled step was measured in (against exact slabs and
#: converged split-step / wave-propagation references), as the families that
#: were measured, per decomposition, each a box held JOINTLY:
#: ``(s_lo, s_hi, pu_lo, pu_hi, m_lo, m_hi, decomposition, family,
#: transports)`` in the direction cosine of the beam's rays ``s``, the change
#: of the envelope by the step ``pu`` (for the launch kept: of the leftover)
#: and the first-order magnification ``m``, at the transport settings
#: ``transports`` -- the ``(ray_subsample, inverse map engaged)`` pairs the
#: rows were measured at (the map engages only at ``ray_subsample > 1``).
#: Each box is two-sided and only as wide as the rows measured in it,
#: rounded outward in the third decimal; the rows are those on which the
#: mode chose that decomposition (a family of one row is left out).  A call
#: is inside the range when a box of the decomposition it runs holds all
#: three of its values at its transport settings; its reading is then an
#: estimate (at least the measured error wherever that error is above the
#: bar).  Outside every box the reading is a floor of twice the bar, NOT an
#: estimate.  The settings matter for the launch kept: the aberration then
#: rides on the ray map, and on a fast aberrated plate the transport without
#: the inverse map (or at ``ray_subsample=1``) adds an error the reading
#: does not see (1.5e-2 against 4.7e-4 with it).  With the launch off the
#: ray map is the carrier's own, and six rows of its families measured at
#: all three settings moved by at most 8 % (each still under its reading).
#: The tilted-beam family's errors are shape errors (one complex amplitude
#: removed) on the points whose reference resolves them.  A transport pair
#: names the inverse map as REQUESTED (what is known before the transport);
#: for the launch kept the tenth field says, per pair, whether the map
#: ENGAGED on the family's measured rows (``None`` for the launch off,
#: whose ray map is the carrier's own).  The slow-beam launch-kept rows
#: with the map requested were measured with the map refusing to build
#: (their output is the map-off output bit for bit); the fast-plate rows
#: with the map engaged.  A launch-kept call whose map does otherwise is
#: outside the family, judged after the transport
#: (:func:`note_map_engagement`).
_OFF_TRANSPORTS = ((4, False), (4, True), (1, False))
MEASURED_STEP_RANGE = (
    (0.051, 0.352, 0.067, 0.169, 0.867, 0.975, 'launch_off',
     'steep chief rays through a plate', _OFF_TRANSPORTS, None),
    (0.031, 0.041, 0.078, 0.23, 0.1, 0.301, 'launch_off',
     'close to a focus', _OFF_TRANSPORTS, None),
    (0.0, 0.049, 0.023, 0.304, 0.4, 1.0, 'launch_off',
     'singlets, pairs, decentred beams, stops and hard edges',
     _OFF_TRANSPORTS, None),
    (0.101, 0.302, 0.18, 0.188, 0.802, 0.806, 'launch_off',
     'tilted beams off the axis of a singlet', _OFF_TRANSPORTS, None),
    (0.119, 0.239, 0.408, 0.421, 0.684, 0.701, 'launch_off',
     'tilted beams off the axis of an air-spaced pair', _OFF_TRANSPORTS,
     None),
    (0.002, 0.007, 0.306, 0.529, 0.805, 0.89, 'launch_off',
     'slow aberrated beams through a singlet or a plate', _OFF_TRANSPORTS,
     None),
    (0.005, 0.014, 0.101, 0.516, 0.574, 0.814, 'launch_kept',
     'slow aberrated beams whose whole residual the resampler refuses',
     ((4, False), (4, True)), (False, False)),
    (0.093, 0.248, 0.004, 0.011, 0.5, 0.501, 'launch_kept',
     'fast, aberrated beams through a thick plate', ((4, True),), (True,)),
)


def measured_family(s, pu, m, decomposition='launch_off', transport=None):
    """The first family of :data:`MEASURED_STEP_RANGE`, measured for
    ``decomposition`` at ``transport`` (a ``(ray_subsample, inverse map
    requested)`` pair; ``None`` skips that test), whose box holds direction
    cosine ``s``, envelope change ``pu`` and first-order magnification ``m``
    jointly, or ``None``.  The boxes are two-sided and only as wide as the
    rows measured in them; they do not distinguish the group's geometry (a
    curved group whose three numbers fall in a plate family's box is read as
    inside it)."""
    for (s_lo, s_hi, pu_lo, pu_hi, m_lo, m_hi, dec, name,
         transports, _engaged) in MEASURED_STEP_RANGE:
        if (dec == decomposition and s_lo <= s <= s_hi
                and pu_lo <= pu <= pu_hi and m_lo <= m <= m_hi
                and (transport is None or tuple(transport) in transports)):
            return name
    return None


def measured_engagement(family, transport):
    """Whether the inverse map engaged on the measured rows of the
    launch-kept ``family`` at ``transport`` (``None`` where the family does
    not name it: the launch off, or a pair it was not measured at)."""
    for f in MEASURED_STEP_RANGE:
        if f[7] == family and f[9] is not None and transport is not None:
            for t, e in zip(f[8], f[9]):
                if tuple(t) == tuple(transport):
                    return bool(e)
    return None


def engagement_mismatch(family, transport, engaged):
    """Why a launch-kept call in ``family`` at ``transport`` lies outside it
    after the transport, its inverse map having ``engaged`` (or not) unlike
    on the family's measured rows; ``None`` when it matches."""
    want = measured_engagement(family, transport)
    if want is None or bool(engaged) == want:
        return None
    return (f"the inverse map {'engaged' if engaged else 'did not engage'} "
            f"on this call, but on the measured rows of the family "
            f"'{family}' at ray_subsample {int(transport[0])} with the map "
            f"requested it {'engaged' if want else 'refused to build'}")


def _transport_words(f):
    """The transport settings of family ``f`` in words."""
    out = []
    for i, t in enumerate(f[8]):
        w = 'ray_subsample %d %s' % (
            t[0], 'with the inverse map requested' if t[1] else
            'without it')
        if f[9] is not None and t[1]:
            w += (' (on whose rows it engaged)' if f[9][i] else
                  ' (on whose rows it refused to build)')
        out.append(w)
    return ', '.join(out)

#: A real part of an eigenvalue of ``M = A + B K`` (exit or any vertex) at or
#: below this is a focus of the launched congruence: ``Z = M^-1 B`` diverges.
_FOCUS_M_MIN = 1e-6

#: The stepped residual's support (where the traced support hulls and the
#: pullback stop are built): the disc about the element axis outside which it
#: carries at most this fraction of its power.  The field error of discarding
#: that is at most its square root, 1e-5.  The same fraction sets, about the
#: beam centre, how far out the launched congruence's fit is kept unfrozen.
SUPPORT_POWER_FRAC = 1e-10

#: Step of the central differences that read the launched congruence's
#: curvature, in grid pixels (field-free).
_K_STEP_PX = 4.0


def check_envelope_diffraction(value, fn):
    """Validate ``envelope_diffraction`` strictly (no fallback, no case
    folding) and return it unchanged."""
    if not isinstance(value, str) or value not in ENVELOPE_DIFFRACTION_MODES:
        raise ValueError(
            f"{fn}: envelope_diffraction must be one of "
            f"{list(ENVELOPE_DIFFRACTION_MODES)!r} (case-sensitive), got "
            f"{value!r}.  'geometric' carries the beam envelope along the "
            f"rays from the group's front vertex to its back vertex (no "
            f"diffraction over that span); 'fresnel' steps it over the "
            f"group's reduced distance before it is sampled.")
    return value


# ---------------------------------------------------------------------------
# the plan
# ---------------------------------------------------------------------------

def _axis_surfaces(surfaces, axis):
    """The surface list with the ``axis`` radius in ``radius`` (the paraxial
    matrix reads ``radius`` only)."""
    if axis == 'x':
        return surfaces
    import dataclasses
    out = []
    for s in surfaces:
        ry = getattr(s, 'radius_y', None)
        if ry is not None and not (isinstance(ry, float) and np.isnan(ry)):
            s = dataclasses.replace(s, radius=float(ry))
        out.append(s)
    return out


def group_vertex_abcd(prescription, wavelength):
    """Per-vertex reduced paraxial ``(A, B)`` front vertex -> vertex ``k`` on
    each axis, and the whole group's ``(A, B, C, D)``.

    ``A`` and ``B`` at a vertex do not depend on the refraction there, so
    the matrix of the first ``k + 1`` surfaces gives them at vertex ``k``.
    Returns ``{'x': {'A': [...], 'B': [...], 'abcd': (A, B, C, D)}, 'y':
    {...}}``."""
    from ..raytrace.seidel import system_abcd
    from ..raytrace.trace import surfaces_from_prescription
    surfs = surfaces_from_prescription(prescription)
    out: Dict[str, Any] = {}
    for ax in ('x', 'y'):
        sl = _axis_surfaces(surfs, ax)
        A_v, B_v = [1.0], [0.0]
        for k in range(1, len(sl)):
            M = system_abcd(sl[:k + 1], wavelength)[0]
            A_v.append(float(M[0, 0]))
            B_v.append(float(M[0, 1]))
        M = system_abcd(sl, wavelength)[0]
        out[ax] = {'A': A_v, 'B': B_v,
                   'abcd': (float(M[0, 0]), float(M[0, 1]),
                            float(M[1, 0]), float(M[1, 1]))}
    return out


def congruence_reference_point(carrier):
    """The launched congruence's own reference point: the chief ray of a
    :class:`~lumenairy.TiltedCarrier`, else the element axis."""
    x0 = getattr(carrier, 'x0', None)
    y0 = getattr(carrier, 'y0', None)
    if x0 is not None and y0 is not None:
        return float(x0), float(y0)
    return 0.0, 0.0


def congruence_curvature(grad_fn, xc, yc, h):
    """Curvature matrix ``K`` of the launched congruence at ``(xc, yc)`` by
    central differences of the direction cosines it launches rays along,
    over ``+-h``: ``[[Kxx, Kxy], [Kxy, Kyy]]`` (zero without a congruence)."""
    if grad_fn is None or not (h > 0.0):
        return np.zeros((2, 2))
    xq = np.array([xc + h, xc - h, xc, xc], dtype=np.float64)
    yq = np.array([yc, yc, yc + h, yc - h], dtype=np.float64)
    L, M = grad_fn(xq, yq)
    L = np.asarray(L, dtype=np.float64).ravel()
    M = np.asarray(M, dtype=np.float64).ravel()
    kxx = (L[0] - L[1]) / (2.0 * h)
    kyy = (M[2] - M[3]) / (2.0 * h)
    kxy = 0.5 * ((L[2] - L[3]) + (M[0] - M[1])) / (2.0 * h)
    return np.array([[kxx, kxy], [kxy, kyy]])


def _slope_jacobian(L, M):
    """``G = d(u, v) / d(L, M)``: slopes ``u = L/N``, ``v = M/N`` against
    direction cosines, at ``(L, M)`` (the conversion of an entrance spatial
    frequency ``lambda f`` into a slope)."""
    N = np.sqrt(max(1.0 - L * L - M * M, 1e-300))
    return np.array([[1.0 - M * M, L * M], [L * M, 1.0 - L * L]]) / N ** 3


def chief_ray_transfer(prescription, wavelength, x0, y0, L0, M0):
    """The first-order optics of the group ABOUT THE CHIEF RAY: the real
    ray-transfer Jacobian (:func:`lumenairy.raytrace.differential.
    ray_transfer_jacobian`, unreduced slopes) of the ray entering at the
    congruence's reference point ``(x0, y0)`` along its direction
    ``(L0, M0)``, to the back vertex plane, and cumulatively to every
    surface (where a stop sits), with the chief ray's own position and slope
    there.  Off the axis this carries what one on-axis paraxial matrix
    cannot: the chief ray's obliquity in every medium (``z / N`` across its
    tilt, ``z / N^3`` along it, once multiplied by the slope Jacobian ``G``)
    and the off-axis astigmatism of the surfaces it crosses.  On the axis it
    is the paraxial matrix.  ``None`` when the chief ray does not survive."""
    from ..raytrace.differential import ray_transfer_jacobian
    from ..raytrace.trace import _make_bundle, surfaces_from_prescription, trace
    surfs = surfaces_from_prescription(prescription)
    N0 = np.sqrt(max(1.0 - L0 * L0 - M0 * M0, 1e-300))
    u0, v0 = L0 / N0, M0 / N0
    args = (np.array([x0]), np.array([y0]), np.array([u0]), np.array([v0]),
            surfs, wavelength)
    ex = ray_transfer_jacobian(*args, reference='exit_vertex')
    if not bool(np.all(ex.alive)):
        return None
    J = ex.jacobian[0]
    loc = ray_transfer_jacobian(*args, per_surface=True)
    cum = np.eye(4)
    cums = []
    for k in range(loc.jacobian.shape[0]):
        cum = loc.jacobian[k, 0] @ cum
        cums.append(cum.copy())
    b = _make_bundle(np.array([x0]), np.array([y0]), np.array([L0]),
                     np.array([M0]), wavelength)
    hist = trace(b, surfs, wavelength, output_filter='all').ray_history
    h0 = [(float(st.x[0]), float(st.y[0])) for st in hist]
    return {'A': J[0:2, 0:2], 'B': J[0:2, 2:4], 'C': J[2:4, 0:2],
            'D': J[2:4, 2:4], 'A_k': [c[0:2, 0:2] for c in cums],
            'B_k': [c[0:2, 2:4] for c in cums], 'h0_k': h0,
            'chief': (float(x0), float(y0), float(u0), float(v0)),
            'exit_slope': (float(ex.ux[0]), float(ex.uy[0])),
            'G': _slope_jacobian(L0, M0)}


def paraxial_transfer(prescription, wavelength):
    """The on-axis paraxial matrices in the same form as
    :func:`chief_ray_transfer` (the fallback when the chief ray is lost)."""
    v = group_vertex_abcd(prescription, wavelength)
    vx, vy = v['x']['abcd'], v['y']['abcd']
    n = len(v['x']['A'])
    return {'A': np.diag([vx[0], vy[0]]), 'B': np.diag([vx[1], vy[1]]),
            'C': np.diag([vx[2], vy[2]]), 'D': np.diag([vx[3], vy[3]]),
            'A_k': [np.diag([v['x']['A'][k], v['y']['A'][k]])
                    for k in range(n)],
            'B_k': [np.diag([v['x']['B'][k], v['y']['B'][k]])
                    for k in range(n)],
            'h0_k': [(0.0, 0.0)] * n, 'chief': (0.0, 0.0, 0.0, 0.0),
            'exit_slope': (0.0, 0.0), 'G': np.eye(2)}


def _form(A, B, Ku, G):
    """``(M, Z)``: ``M = A + B Ku`` and the reduced-distance form
    ``Z = M^-1 B G`` (symmetrised; the antisymmetric part is a rounding
    residue)."""
    M = A + B @ Ku
    Z = np.linalg.solve(M, B @ G)
    return M, 0.5 * (Z + Z.T)


def plan_envelope_step(T, K):
    """``M`` and ``Z`` at the back vertex from the transfer ``T``
    (:func:`chief_ray_transfer`) and the congruence's curvature ``K``
    (direction cosines per metre; ``G K`` in slopes), and the first focus:
    the first surface ``k >= 1`` at which an eigenvalue of
    ``M_k = A_k + B_k G K`` has a real part at or below :data:`_FOCUS_M_MIN`
    -- ``det M_k`` through zero on either principal axis, rotated or not;
    between surfaces ``M`` is linear in the distance, so a sign change is
    caught at the next one."""
    Ku = T['G'] @ K
    focus = None
    for k in range(1, len(T['A_k'])):
        ev = np.linalg.eigvals(T['A_k'][k] + T['B_k'][k] @ Ku)
        if np.min(ev.real) <= _FOCUS_M_MIN:
            focus = (k, float(np.min(ev.real)))
            break
    if focus is None:
        ev = np.linalg.eigvals(T['A'] + T['B'] @ Ku)
        if np.min(ev.real) <= _FOCUS_M_MIN:
            focus = (len(T['A_k']) - 1, float(np.min(ev.real)))
    out = {'K': K.tolist(), 'Ku': Ku.tolist(),
           'focus_vertex': None if focus is None else int(focus[0]),
           'focus_eig': None if focus is None else focus[1]}
    if focus is not None:
        out.update(M=None, Z=None)
        return out
    M, Z = _form(T['A'], T['B'], Ku, T['G'])
    out.update(M=M.tolist(), Z=Z.tolist())
    return out


# ---------------------------------------------------------------------------
# the reading
# ---------------------------------------------------------------------------

def envelope_readings(r, dx, dy, wavelength, forms, quartic=()):
    """``eps(Z) = sqrt(2 (1 - |<exp(-i pi lambda f^T Z f)>_P|))`` over the
    power spectrum ``P`` of ``r`` for every 2x2 form ``Z`` in ``forms`` (a
    ``None`` form reads ``sqrt(2)``), then for every reduced distance in
    ``quartic`` the same quantity of the first term the Fresnel kernel drops,
    ``pi lambda^3 z |f|^4 / 4`` (``z q^4 / (8 k^3)``; ``n^2`` smaller in a
    medium of index ``n``, so with the air value it is a bound).  ``eps`` is
    the relative L2 field change, global phase free.  The spectrum is the
    library's one angular power spectrum
    (:func:`lumenairy.propagators.carrier._angular_power_spectrum`), read in
    row bands."""
    from ..propagators.carrier import _angular_power_spectrum
    ny, nx = r.shape[-2], r.shape[-1]
    rows = max(1, (1 << 20) // max(nx, 1))
    band, fx, fy = _angular_power_spectrum(r, dx, dy, band_rows=rows)
    lam = float(wavelength)
    live = [np.asarray(Z, dtype=np.float64) for Z in forms if Z is not None]
    acc = [0j] * len(live)
    acc_q = [0j] * len(quartic)
    tot = 0.0
    fx2 = fx * fx
    for r0 in range(0, ny, rows):
        P = band(r0)
        fyb = fy[r0:r0 + P.shape[0]]
        tot += float(P.sum())
        for i, Z in enumerate(live):
            ph = (np.pi * lam) * (Z[0, 0] * fx2[None, :]
                                  + 2.0 * Z[0, 1] * fyb[:, None] * fx[None, :]
                                  + Z[1, 1] * (fyb * fyb)[:, None])
            acc[i] += complex(np.sum(P * np.exp(-1j * ph)))
        if quartic:
            f4 = (fx2[None, :] + (fyb * fyb)[:, None]) ** 2
            for j, zq in enumerate(quartic):
                acc_q[j] += complex(np.sum(
                    P * np.exp(-1j * (np.pi * lam ** 3 * zq / 4.0) * f4)))
            del f4
        del P
    del band

    def _eps(c):
        if not (tot > 0.0):
            return 0.0
        c = abs(c) / tot
        return float(np.sqrt(max(2.0 * (1.0 - min(c, 1.0)), 0.0)))
    out = []
    it = iter(acc)
    for Z in forms:
        out.append(float(np.sqrt(2.0)) if Z is None else _eps(next(it)))
    return out + [_eps(c) for c in acc_q]


def beam_moments(r, dx, dy, org):
    """``(xc, yc, sx, sy)``: the power centroid (absolute, about the element
    axis) and per-axis rms radius of ``|r|^2``, through the library's one
    whole-grid moment pass (:func:`lumenairy.analysis.beam_stats.
    _centroid_and_d4sigma`; ``D4sigma = 4 sigma``)."""
    from ..analysis.beam_stats import _centroid_and_d4sigma
    _I, cx, cy, d4x, d4y = _centroid_and_d4sigma(r, dx, dy)
    del _I
    return cx + org[0], cy + org[1], 0.25 * d4x, 0.25 * d4y


def _slopes(carrier_grad, px, py):
    """The congruence's slopes ``(L/N, M/N)`` at ``(px, py)`` (zero without
    one)."""
    px = np.asarray(px, dtype=np.float64)
    if carrier_grad is None:
        return np.zeros(px.shape), np.zeros(px.shape)
    sh = px.shape
    L, M = carrier_grad(px.ravel(), np.asarray(py, dtype=np.float64).ravel())
    L = np.asarray(L, dtype=np.float64).reshape(sh)
    M = np.asarray(M, dtype=np.float64).reshape(sh)
    N = np.sqrt(np.maximum(1.0 - L * L - M * M, 1e-300))
    return L / N, M / N


def obliquity_of_beam(T, carrier_grad, xc, yc, sx, sy):
    """``(s_max, rel)``: the largest direction cosine the beam's rays carry at
    the group's entrance or exit, out to two rms radii from its centroid (the
    congruence's own directions; at the exit through the chief ray's
    transfer, ``s' = s'_0 + C dx + D ds``), and the largest relative change
    of the obliquity factor ``(1 - s^2)^-1.5`` between those rays and the
    chief ray the step was built on (air values: a bound)."""
    x0, y0, u0, v0 = T['chief']
    px = np.array([xc, xc + 2 * sx, xc - 2 * sx, xc, xc])
    py = np.array([yc, yc, yc, yc + 2 * sy, yc - 2 * sy])
    u, v = _slopes(carrier_grad, px, py)
    d_in = np.stack([px - x0, py - y0])
    d_s = np.stack([u - u0, v - v0])
    eu, ev = T['exit_slope']
    ex = np.array([[eu], [ev]]) + T['C'] @ d_in + T['D'] @ d_s

    def dc(a, b):
        t2 = a * a + b * b
        return np.sqrt(t2 / (1.0 + t2))
    s_in = dc(u, v)
    s_out = dc(ex[0], ex[1])
    c_in = float(dc(u0, v0))
    c_out = float(dc(eu, ev))
    s_max = float(max(s_in.max(), s_out.max(), c_in, c_out))

    def f(s):
        s = np.minimum(np.asarray(s, dtype=np.float64), 0.999999)
        return (1.0 - s * s) ** -1.5
    rel = float(max(np.max(np.abs(f(s_in) - f(c_in)) / f(c_in)),
                    np.max(np.abs(f(s_out) - f(c_out)) / f(c_out))))
    return s_max, rel


def congruence_spread(T, carrier_grad, Z_ref, xc, yc, sx, sy, h,
                      prescription=None, wavelength=None):
    """The largest change of ``Z`` across the beam: ``Z`` at the beam's
    centroid and two rms radii out (field-dependent points -- this is a
    READING), against the field-free ``Z_ref`` the step uses.  At each point
    ``Z`` is built from the congruence's curvature there and, given the
    ``prescription``, from the real-ray transfer of the congruence's own ray
    through that point (its obliquity and the surfaces' off-axis power where
    it crosses them), else from the chief ray's transfer ``T``.  Returns the
    spectral norm of the change (a distance in metres; ``inf`` where a local
    ``M`` is singular)."""
    if carrier_grad is None and prescription is None:
        return 0.0
    worst = 0.0
    for px, py in ((xc, yc), (xc + 2 * sx, yc), (xc - 2 * sx, yc),
                   (xc, yc + 2 * sy), (xc, yc - 2 * sy)):
        K = congruence_curvature(carrier_grad, px, py, h)
        Tp = T
        if prescription is not None:
            Lp = Mp = 0.0
            if carrier_grad is not None:
                _L, _M = carrier_grad(np.array([px]), np.array([py]))
                Lp = float(np.asarray(_L).ravel()[0])
                Mp = float(np.asarray(_M).ravel()[0])
            Tp = chief_ray_transfer(prescription, wavelength, px, py, Lp, Mp)
            if Tp is None:          # that ray does not survive the group
                return np.inf
        try:
            _M, Z = _form(Tp['A'], Tp['B'], Tp['G'] @ K, Tp['G'])
        except np.linalg.LinAlgError:
            return np.inf
        worst = max(worst, float(np.linalg.norm(Z - Z_ref, 2)))
    return worst


# ---------------------------------------------------------------------------
# the step
# ---------------------------------------------------------------------------

def _as_kernel_z(Z):
    """The Fresnel kernel's ``z``: a scalar where ``Z`` is a multiple of the
    identity (the scalar arm's own arithmetic), else the 2x2 form."""
    Z = np.asarray(Z, dtype=np.float64)
    if Z[0, 1] == 0.0 and Z[1, 0] == 0.0 and Z[0, 0] == Z[1, 1]:
        return float(Z[0, 0])
    return Z


def fresnel_envelope_step(r, Z, wavelength, dx, dy):
    """Fresnel step of ``r`` over the reduced-distance form ``Z`` on its own
    grid with the library's ONE Fresnel transfer-function kernel
    (:func:`lumenairy.propagators.fresnel.fresnel_tf_propagate`; scalar arm
    for ``z I``, matrix arm otherwise), the on-axis piston removed (the OPL
    carries the absolute phase)."""
    from ..propagators.fresnel import fresnel_tf_propagate
    Z = np.asarray(Z, dtype=np.float64)
    if not np.any(Z):
        return np.array(r, dtype=np.complex128, copy=True)
    k = 2.0 * np.pi / float(wavelength)
    out = fresnel_tf_propagate(np.asarray(r, dtype=np.complex128),
                               _as_kernel_z(Z), wavelength, dx, dy)
    out *= np.exp(-1j * k * 0.5 * float(Z[0, 0] + Z[1, 1]))
    return out


def step_window_reading(r, Z, wavelength, dx, dy):
    """The existing co-moving window reading
    (``propagators.carrier._leg_wrap_reading``, transfer-function route) of
    the step at the larger magnitude of ``Z``'s eigenvalues on both axes (the
    reading takes one distance; this is the conservative one).  ``None`` for
    a zero step."""
    from ..propagators.carrier import _leg_wrap_reading
    Z = np.asarray(Z, dtype=np.float64)
    ev = np.linalg.eigvalsh(Z)
    z = float(ev[np.argmax(np.abs(ev))])
    if z == 0.0:
        return None
    rd = _leg_wrap_reading(r, np.inf, z, wavelength, dx, dy, route='tf')
    if rd is None:
        return None
    return {'predicted': float(rd['predicted_read']), 'z': z,
            'frac_x': rd.get('frac_x'), 'frac_y': rd.get('frac_y'),
            'frac': float(rd['frac_read'])}


def support_diameter(out, x_axis, y_axis, frac=SUPPORT_POWER_FRAC,
                     centre=(0.0, 0.0)):
    """Diameter of the disc about ``centre`` (the element axis by default)
    outside which ``out`` carries at most ``frac`` of its power (two pixels
    of margin), and the fraction it actually leaves outside.  ``None`` for a
    dark field."""
    d = float(min(abs(x_axis[1] - x_axis[0]), abs(y_axis[1] - y_axis[0])))
    r2 = ((x_axis[None, :] - float(centre[0])) ** 2
          + (y_axis[:, None] - float(centre[1])) ** 2)
    p = (out.real * out.real + out.imag * out.imag).ravel()
    tot = float(p.sum())
    if not (tot > 0.0):
        return None, 0.0
    rr = np.sqrt(r2.ravel())
    del r2
    edges = np.arange(0.0, float(rr.max()) + d, 0.5 * d)
    h, _ = np.histogram(rr, bins=edges, weights=p)
    outside = np.cumsum(h[::-1])[::-1]          # power at or beyond bin i
    ok = np.nonzero(outside <= frac * tot)[0]
    i = int(ok[0]) if ok.size else len(h)
    R = float(edges[min(i, len(edges) - 1)]) + 2.0 * d
    left = float(p[rr > R].sum()) / tot
    return 2.0 * R, left


# ---------------------------------------------------------------------------
# stops
# ---------------------------------------------------------------------------

def strip_internal_stops(prescription):
    """Split the per-surface stops off a prescription.

    The stops are read through the trace's own resolver
    (:func:`lumenairy.raytrace.trace.resolve_semi_diameters`, with the
    prescription's ``aperture_diameter`` default left out): a per-surface
    ``semi_diameter`` or, where the surface has none, the matching
    ``'elements'`` entry (the .zmx / CodeV form).  Returns ``(prescription
    with neither, [(vertex, semi_diameter), ...])``; the stripped
    prescription resolves to no per-surface stop at all (asserted)."""
    from ..raytrace.trace import resolve_semi_diameters
    p = dict(prescription)
    p['aperture_diameter'] = None
    sds = resolve_semi_diameters(p)
    found = [(k, float(sd)) for k, sd in enumerate(sds) if np.isfinite(sd)]
    if not found:
        return prescription, []
    out = dict(prescription)
    out['surfaces'] = [
        {k: v for k, v in s.items() if k != 'semi_diameter'}
        if isinstance(s, dict) else s for s in prescription['surfaces']]
    if prescription.get('elements') is not None:
        out['elements'] = [
            {k: v for k, v in e.items() if k != 'semi_diameter'}
            if isinstance(e, dict) else e for e in prescription['elements']]
    chk = dict(out)
    chk['aperture_diameter'] = None
    if any(np.isfinite(sd) for sd in resolve_semi_diameters(chk)):
        raise RuntimeError(
            "strip_internal_stops: the stripped prescription still resolves "
            "a per-surface stop")
    return out, found


def without_stops(prescription):
    """The prescription with its entrance aperture and every per-surface
    stop removed (for a leg that must not stop the beam again after the step
    has)."""
    out = dict(strip_internal_stops(prescription)[0])
    out['aperture_diameter'] = None
    return out


#: Sub-pixel samples per axis with which a stop's edge pixels are covered.
STOP_SUBSAMPLES = 32

#: The same for the released route's READING (the route itself applies its
#: stops as the 0 / 1 test of the pixel centre and is not changed by this):
#: the reading is an estimate of the envelope's change, and this coarser
#: quadrature keeps its cost within a few per cent of the call.
READING_STOP_SUBSAMPLES = 8

#: The released route's reading is taken on a copy of the residual decimated
#: to at most this many samples a side (the reading only; the route samples
#: the residual as it is).  It agrees with the full-grid reading within 10 %
#: on the measured rows (see the CHANGELOG), and keeps the reading's cost
#: within a few per cent of the call.
READING_GRID_MAX = 512


def stop_fraction(x_axis, y_axis, diameter, mapping=None,
                  ss=STOP_SUBSAMPLES):
    """The fraction of each wave-grid pixel whose points pass a circular stop
    of ``diameter`` about the element axis, after ``mapping`` (``(u, v) ->
    (h_x, h_y)``, the stop's pullback onto the entrance plane; identity for
    the entrance stop).  Pixels whose centre test differs from a neighbour's
    are covered by ``ss x ss`` sub-pixel samples; the others are 0 or 1.  The
    test itself is the element's one stop test (``_rd_stop_passes``), so a
    stop is the same closed disc wherever it is applied; the fraction is
    its area on the pixel, which converges in the pitch where a 0 / 1 mask
    of the same disc does not (a 0 / 1 edge is a different stop on every
    grid)."""
    from ._lens_traced import _rd_stop_passes
    U = np.broadcast_to(x_axis[None, :], (y_axis.size, x_axis.size))
    V = np.broadcast_to(y_axis[:, None], (y_axis.size, x_axis.size))
    if mapping is None:
        def hit(u, v):
            return _rd_stop_passes(u, v, diameter)
        m0 = np.asarray(hit(U, V), dtype=bool)
    else:
        # the mapping is evaluated once, on the pixel centres; inside a
        # pixel it is interpolated bilinearly from the four nearest centres
        # (it is smooth on the pixel scale), so the sub-samples cost no
        # evaluation of the congruence's slopes
        HX, HY = (np.asarray(a, dtype=np.float64) for a in mapping(U, V))
        HX = np.broadcast_to(HX, U.shape)
        HY = np.broadcast_to(HY, U.shape)
        m0 = np.asarray(_rd_stop_passes(HX, HY, diameter), dtype=bool)
        x0a, y0a = float(x_axis[0]), float(y_axis[0])
        pxa = float(x_axis[1] - x_axis[0]) if x_axis.size > 1 else 1.0
        pya = float(y_axis[1] - y_axis[0]) if y_axis.size > 1 else pxa
        nx1, ny1 = x_axis.size - 1, y_axis.size - 1

        def hit(u, v):
            fx = np.clip((u - x0a) / pxa, 0.0, max(nx1, 0))
            fy = np.clip((v - y0a) / pya, 0.0, max(ny1, 0))
            i0 = np.minimum(np.floor(fx).astype(np.intp), max(nx1 - 1, 0))
            j0 = np.minimum(np.floor(fy).astype(np.intp), max(ny1 - 1, 0))
            i1 = np.minimum(i0 + 1, nx1)
            j1 = np.minimum(j0 + 1, ny1)
            tx, ty = fx - i0, fy - j0

            def lerp(A):
                return ((1 - ty) * ((1 - tx) * A[j0, i0] + tx * A[j0, i1])
                        + ty * ((1 - tx) * A[j1, i0] + tx * A[j1, i1]))
            return _rd_stop_passes(lerp(HX), lerp(HY), diameter)
    edge = np.zeros(m0.shape, dtype=bool)
    dh = m0[:, 1:] != m0[:, :-1]
    edge[:, 1:] |= dh
    edge[:, :-1] |= dh
    dv = m0[1:, :] != m0[:-1, :]
    edge[1:, :] |= dv
    edge[:-1, :] |= dv
    frac = m0.astype(np.float64)
    iy, ix = np.nonzero(edge)
    if iy.size:
        px = float(x_axis[1] - x_axis[0]) if x_axis.size > 1 else 1.0
        py = float(y_axis[1] - y_axis[0]) if y_axis.size > 1 else px
        off = (np.arange(ss) + 0.5) / ss - 0.5
        step = max(1, (1 << 18) // (ss * ss))
        for b0 in range(0, iy.size, step):
            jy, jx = iy[b0:b0 + step], ix[b0:b0 + step]
            u = np.broadcast_to(x_axis[jx][:, None, None]
                                + off[None, :, None] * px, (jx.size, ss, ss))
            v = np.broadcast_to(y_axis[jy][:, None, None]
                                + off[None, None, :] * py, (jy.size, ss, ss))
            frac[jy, jx] = np.asarray(hit(u, v), dtype=np.float64).mean(
                axis=(1, 2))
    return frac


def _stops_pullback(stop_plan, x_axis, y_axis, carrier_grad, only=None):
    """The product of the stops' pullbacks onto the entrance plane (area
    fractions, :func:`stop_fraction`): a ray entering at ``p`` along the
    launched congruence (slope ``s(p)``) crosses surface ``k`` at
    ``h_k + A_k (p - p_0) + B_k (s(p) - s_0)`` to first order about the
    chief ray ``(p_0, s_0)``, which crosses it at ``h_k``.  Each stop's
    fraction is computed once per stop plan (kept on its entry) at that
    plan's sub-sampling (``'ss'``, default :data:`STOP_SUBSAMPLES`)."""
    out = np.ones((y_axis.size, x_axis.size))
    for s in (stop_plan if only is None else [only]):
        if s.get('_frac') is None:
            A = np.asarray(s['A'])
            B = np.asarray(s['B'])
            h0 = s['h0']
            x0, y0, u0, v0 = s['chief']

            def mapping(u, v, A=A, B=B, h0=h0, x0=x0, y0=y0, u0=u0, v0=v0):
                su, sv = _slopes(carrier_grad, u, v)
                du, dv = np.asarray(u) - x0, np.asarray(v) - y0
                ds, dt = su - u0, sv - v0
                return (h0[0] + A[0, 0] * du + A[0, 1] * dv
                        + B[0, 0] * ds + B[0, 1] * dt,
                        h0[1] + A[1, 0] * du + A[1, 1] * dv
                        + B[1, 0] * ds + B[1, 1] * dt)
            s['_frac'] = stop_fraction(x_axis, y_axis,
                                       2.0 * s['semi_diameter'],
                                       mapping=mapping,
                                       ss=s.get('ss', STOP_SUBSAMPLES))
        out *= s['_frac']
    return out


def _stepped_through_stops(rs, stop_plan, Z, wavelength, dx, dy, x_axis,
                           y_axis, carrier_grad, windows):
    """Step ``rs`` to each stop's form ``Z_k``, apply that stop (its
    pullback), and on to ``Z``: the factorisation split at each stop.
    Returns the stepped field and the window reading of each leg."""
    out = rs
    done = np.zeros((2, 2))
    wins = []

    def leg(f, dZ):
        if windows:
            wins.append(step_window_reading(f, dZ, wavelength, dx, dy))
        return fresnel_envelope_step(f, dZ, wavelength, dx, dy)
    for s in stop_plan:
        dZ = np.asarray(s['Z']) - done
        out = leg(out, dZ)
        out *= _stops_pullback(stop_plan, x_axis, y_axis, carrier_grad,
                               only=s)
        done = np.asarray(s['Z'])
    out = leg(out, np.asarray(Z) - done)
    return out, wins


def _stop_nonparaxial(rs, stop_plan, Z, wavelength, dx, dy, x_axis, y_axis,
                      carrier_grad):
    """The stops' own edges diffract over what follows them: the
    non-paraxial bound on the stopped envelope over the distance after the
    first stop that actually removes light (0 when none does)."""
    p_in = float(np.vdot(rs, rs).real)
    for s in stop_plan:
        cut = rs * _stops_pullback(stop_plan, x_axis, y_axis, carrier_grad,
                                   only=s)
        if p_in - float(np.vdot(cut, cut).real) > 1e-12 * p_in:
            zq = float(np.max(np.abs(np.linalg.eigvalsh(
                Z - np.asarray(s['Z'])))))
            return envelope_readings(
                rs * _stops_pullback(stop_plan, x_axis, y_axis, carrier_grad),
                dx, dy, wavelength, [], quartic=[zq])[0]
        del cut
    return 0.0


def _phase_free_rel_l2(a, ref):
    """``min_phi ||exp(i phi) a - ref|| / ||ref||``."""
    na = float(np.vdot(a, a).real)
    nr = float(np.vdot(ref, ref).real)
    if not (nr > 0.0):
        return 0.0
    c = abs(complex(np.vdot(a, ref)))
    return float(np.sqrt(max(na + nr - 2.0 * c, 0.0) / nr))


# ---------------------------------------------------------------------------
# the element's one entry point
# ---------------------------------------------------------------------------

#: The modelled mode keeps the input's residual phase in the STEPPED field
#: ('launch_off') unless carrying its smooth part on the RAYS ('launch_kept')
#: reads smaller by more than this fraction.
DECOMPOSITION_MARGIN = 0.03


#: Why the launch kept is not run outside its measured families: its reading
#: does not see the transport's own error, which with the launch kept grows
#: with the aberration the ray map carries.
KEPT_NOT_ELIGIBLE = ('not eligible: the call lies outside the measured '
                     'families of the launch kept (its transport settings '
                     'included)')


def kept_eligible(a):
    """``a`` (the launch kept's assessment) marked not eligible unless the
    call lies inside one of the launch kept's measured families
    (:data:`MEASURED_STEP_RANGE`, transport settings included)."""
    if a is None or a.get('refused') or a.get('family'):
        return a
    return dict(a, refused=KEPT_NOT_ELIGIBLE)


def _runnable(a):
    return (a is not None and not a.get('refused')
            and np.isfinite(a.get('raw', np.inf)))


def choose_decomposition(off, kept):
    """Of the two assessments (:func:`assess_decomposition`) the one the
    modelled mode runs.  The launch kept is eligible only inside its
    measured families (:func:`kept_eligible`); outside them the launch off
    runs.  Among those not refused (an internal focus) and eligible, the
    smaller scaled raw reading, ``'launch_off'`` unless ``'launch_kept'``
    reads smaller by more than :data:`DECOMPOSITION_MARGIN`.  When neither
    can run the returned assessment is the launch off's, carrying its
    ``'refused'``.  The returned assessment carries the other as
    ``'alternative'``."""
    kept = kept_eligible(kept)
    if _runnable(off) and _runnable(kept):
        win = kept if kept['raw'] < (1.0 - DECOMPOSITION_MARGIN) * off['raw'] \
            else off
    elif _runnable(kept) or off is None:
        win = kept
    else:
        win = off          # runnable, or both refused
    other = kept if win is off else off
    return dict(win, alternative=None if other is None else
                {k: v for k, v in other.items() if k != 'alternative'})


def assess_decomposition(r, **kw):
    """The modelled mode's reading of one decomposition before the
    transport: :func:`envelope_residual` with ``assess_only=True`` (nothing
    stepped, recorded or warned).  Called by the modelled mode only."""
    return envelope_residual(r, assess_only=True, **kw)


#: The refusal of a decomposition by the complex resampler's guard AFTER the
#: transport (:func:`late_refusal_retry`).
LATE_REFUSAL = ('refused by the complex resampler after the transport '
                '(its residual under-resolved for the resample)')


def _late_resample_refusal(exc, rec):
    """Whether ``exc`` is the complex resampler's refusal of this call's
    transported residual: its message, and the guard fired at 'error' on
    the call's record.  Returns the guard's measured power change or
    ``None``."""
    if 'under-resolved for this resample' not in str(exc) or rec is None:
        return None
    for g in reversed(rec.guards):
        if (g.get('guard') == 'resample:residual_step' and g.get('fired')
                and g.get('disposition') == 'error'):
            return g.get('value')
    return None


#: The modelled call's envelope warning, held while :func:`late_refusal_retry`
#: may still repeat the call (per thread): given once, after the transport,
#: by the decomposition that produced the output.
_PENDING_WARNING = threading.local()


def held_warn(msg, category=RuntimeWarning, stacklevel=None):
    """A warning of the modelled call's other self-checks (the HALO check):
    held, like the envelope warning, while :func:`late_refusal_retry` may
    still repeat the call, so that only the attempt that produced the output
    warns; given at once otherwise (``stacklevel`` is recomputed here)."""
    held = getattr(_PENDING_WARNING, 'held', None)
    if getattr(_PENDING_WARNING, 'active', False) and held is not None:
        held.append((str(msg), category))
        return
    import warnings

    from ._lens_kernels import caller_stacklevel
    warnings.warn(msg, category, stacklevel=caller_stacklevel())


def late_refusal_retry(fn):
    """Decorator of the traced element (inside its numerics record, outside
    its one logical read): when the complex resampler's guard refuses the
    transported residual of the modelled mode's chosen decomposition and
    the other one is eligible, run the call again with the other one.  The
    call then carries one envelope warning and one envelope guard, those of
    the decomposition that produced the output; the refused attempt's
    reading stays under the record's ``'alternative'`` and
    ``'late_refusal'``, and both resampler verdicts stay on the record.
    ``'decomposition_reason'`` says why the second one ran.  When the guard
    refuses both, the call is refused with both measured figures.  A forced
    decomposition (the tests' argument) is never retried.  The default
    route is never retried: only a modelled call whose record names an
    eligible alternative is."""
    import functools

    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        from .. import _fingerprint as _fpr
        if (kwargs.get('envelope_diffraction') != 'fresnel'
                or kwargs.get('_envelope_decomposition')):
            return fn(*args, **kwargs)
        sink = kwargs.get('_envelope_record_out')
        n0 = len(sink) if isinstance(sink, list) else None
        rec = _fpr.current_record()
        g0 = len(rec.guards) if rec is not None else 0
        prev = (getattr(_PENDING_WARNING, 'active', False),
                getattr(_PENDING_WARNING, 'late', None),
                getattr(_PENDING_WARNING, 'msg', None),
                getattr(_PENDING_WARNING, 'held', None))
        _PENDING_WARNING.active, _PENDING_WARNING.msg = True, None
        _PENDING_WARNING.late, _PENDING_WARNING.held = None, []
        try:
            try:
                out = fn(*args, **kwargs)
            except ValueError as exc:
                out = _retry(fn, args, kwargs, exc, rec, sink, n0, g0)
            msg, held = _PENDING_WARNING.msg, list(_PENDING_WARNING.held)
        finally:
            (_PENDING_WARNING.active, _PENDING_WARNING.late,
             _PENDING_WARNING.msg, _PENDING_WARNING.held) = prev
        if held or msg is not None:
            import warnings

            from ._lens_kernels import caller_stacklevel
            for m, cat in held:
                warnings.warn(m, cat, stacklevel=caller_stacklevel())
            if msg is not None:
                warnings.warn(msg, RuntimeWarning,
                              stacklevel=caller_stacklevel())
        return out
    return wrapped


def _retry(fn, args, kwargs, exc, rec, sink, n0, g0):
    """The second attempt of :func:`late_refusal_retry` (or the refusal)."""
    from .. import _fingerprint as _fpr
    env = (rec.resolved.get('envelope_diffraction')
           if rec is not None else None) or {}
    alt = env.get('alternative') or {}
    first = _late_resample_refusal(exc, rec)
    if (first is None or env.get('mode') == 'geometric'
            or not alt.get('decomposition') or alt.get('refused')):
        raise exc
    ran = env.get('decomposition')
    if n0 is not None:
        del sink[n0:]
    # the refused attempt's envelope and HALO guards, records and warnings
    # are not the call's (its resampler verdicts are)
    rec.guards[g0:] = [g for g in rec.guards[g0:]
                       if g.get('guard') not in (
                           'traced:envelope_diffraction',
                           'traced:ray_density_halo')]
    rec.resolved.pop('ray_density_halo_stepped', None)
    _PENDING_WARNING.msg = None
    _PENDING_WARNING.held = []
    kw2 = dict(kwargs, _envelope_decomposition=alt['decomposition'])
    _PENDING_WARNING.late = {'decomposition': ran, 'power_change': first}
    try:
        out = fn(*args, **kw2)
    except ValueError as exc2:
        second = _late_resample_refusal(exc2, rec)
        if second is None:
            raise
        raise ValueError(
            f"apply_real_lens_traced: envelope_diffraction='fresnel': "
            f"the complex resampler refuses the transported residual "
            f"of both decompositions -- {ran}: power change "
            f"{float(first):.3g}; {alt['decomposition']}: "
            f"{float(second):.3g} (its bar "
            f"{_bar():.0e}).  Its diagnosis of the second: "
            f"{str(exc2)}") from exc2
    env2 = dict(rec.resolved.get('envelope_diffraction') or {})
    first_a = dict(env.get('assessment') or {}, refused=LATE_REFUSAL,
                   late_power_change=first,
                   late_reading=env.get('reading'))
    reason = (f"the {alt['decomposition'].replace('_', ' ')} ran; "
              f"the {str(ran).replace('_', ' ')} was {LATE_REFUSAL}, "
              f"power change {float(first):.3g}")
    env2.update(alternative=first_a, decomposition_reason=reason,
                late_refusal={'decomposition': ran, 'power_change': first,
                              'reading': env.get('reading')})
    _fpr.note_resolved(envelope_diffraction=env2)
    if isinstance(sink, list) and sink:
        sink[-1] = dict(sink[-1], alternative=first_a,
                        decomposition_reason=reason,
                        late_refusal=env2['late_refusal'])
    return out


def _bar():
    from .._math.field_resample import DEFICIT_BAR
    return float(DEFICIT_BAR)


def _stepped_message(rec, who, mode, e_win):
    """The modelled mode's warning text, from its record ``rec``."""
    return (f"{who}: envelope_diffraction={mode!r}: the parts "
            f"of the envelope's diffraction over the group that one "
            f"paraxial Fresnel step does not carry are read at "
            f"{rec['reading']:.3e} (relative L2 field error; tolerance "
            f"{ENVELOPE_DIFFRACTION_TOL:.0e}): window wrap "
            f"{e_win:.2e}, change of the step across the beam "
            f"{rec['predicted_congruence_spread']:.2e}, non-paraxial bound "
            f"{rec['predicted_nonparaxial_bound']:.2e}, "
            f"obliquity bound {rec['predicted_obliquity_bound']:.2e} at "
            f"direction cosine {rec['obliquity']:.3g} "
            f"({rec['decomposition_reason']}).  Enlarge "
            f"the grid if the wrap dominates; "
            f"the other parts grow with how fast, tilted, decentred, "
            f"aberrated or hard-edged the beam is"
            + (f"; OUTSIDE the measured range: "
               f"{'; '.join(rec['outside_measured_range'])} -- the "
               f"value is a floor, NOT an estimate, and the error may "
               f"be larger"
               if rec.get('outside_measured_range') else "")
            + ".  on_envelope_diffraction='ignore' silences this "
            "reading (it stays recorded).")


def note_map_engagement(engaged, *, label=None, fn='apply_real_lens_traced',
                        sink=None):
    """After the transport of a modelled call that ran the launch kept:
    record whether its inverse map ``engaged`` and compare that with the
    measured state of the family the call was eligible in
    (:func:`measured_engagement`; eligibility before the transport can
    only read the map as requested).  On a mismatch the call is outside
    the measured family: ``'measured_family'`` becomes ``False`` (the
    family its numbers name stays under ``'measured_family_by_numbers'``),
    the reason joins ``'outside_measured_range'``, the reading is floored
    at twice the bar and is not an estimate, and the call's one envelope
    warning and guard say so, as for every call outside the families.
    The call is neither refused nor repeated for it (the reading's policy
    still applies).  Returns the reason or ``None``."""
    from .. import _fingerprint as _fpr
    frec = _fpr.current_record()
    env = (frec.resolved.get('envelope_diffraction')
           if frec is not None else None)
    if (not env or env.get('mode') == 'geometric'
            or env.get('decomposition') != 'launch_kept'):
        return None
    env = dict(env, inverse_map_engaged=bool(engaged))
    fam = env.get('measured_family')
    tr = env.get('transport')
    why = engagement_mismatch(fam, tr, engaged) if fam else None
    env['inverse_map_engaged_measured'] = (measured_engagement(fam, tr)
                                           if fam else None)
    if why is not None:
        reading = max(float(env['reading']), 2.0 * ENVELOPE_DIFFRACTION_TOL)
        env.update(measured_family=False, measured_family_by_numbers=fam,
                   outside_measured_range=(
                       list(env.get('outside_measured_range') or []) + [why]),
                   reading=reading, reading_is_estimate=False)
        env['message'] = _stepped_message(
            env, label or fn, env.get('mode'),
            float(env.get('predicted_window_wrap') or 0.0))
        for g in reversed(frec.guards):
            if g.get('guard') == 'traced:envelope_diffraction':
                g.update(fired=bool(reading > ENVELOPE_DIFFRACTION_TOL),
                         value=reading, message=env['message'])
                break
    _fpr.note_resolved(envelope_diffraction=env)
    if isinstance(sink, list) and sink:
        sink[-1] = dict(sink[-1], **{
            k: env[k] for k in (
                'inverse_map_engaged', 'inverse_map_engaged_measured',
                'measured_family', 'outside_measured_range', 'reading',
                'reading_is_estimate', 'message') if k in env},
            **({'measured_family_by_numbers': fam, 'fired': True}
               if why is not None else {}))
    if why is None:
        return None
    policy = env.get('policy')
    if policy == 'error':
        raise ValueError(env['message'])
    if policy == 'warn' and sink is None:
        if getattr(_PENDING_WARNING, 'active', False):
            _PENDING_WARNING.msg = env['message']
        else:
            import warnings

            from ._lens_kernels import caller_stacklevel
            warnings.warn(env['message'], RuntimeWarning,
                          stacklevel=caller_stacklevel())
    return why


def envelope_residual(r, *, mode, policy, prescription, wavelength, dx, dy,
                      x_axis, y_axis, org, stop_diameter, carrier_grad,
                      carrier_ref, stops=None, exit_stop=None,
                      fn='apply_real_lens_traced', label=None, sink=None,
                      support_out=None, assess_only=False,
                      decomposition='launch_off', alternative=None,
                      assessment=None, alt_residual=None, transport=None):
    """Read -- and in the modelled mode apply -- the envelope step on the
    de-chirped residual ``r`` the 'remap' route is about to sample.

    ``r`` is the call's own complex array; in the modelled mode it is stopped
    in place (the entrance stop, BEFORE the step: the caller does not apply
    it again) and the stepped array is returned; ``support_out`` (a dict)
    then receives the stepped residual's support diameter
    (:data:`SUPPORT_POWER_FRAC`).  In ``'geometric'`` mode ``r`` is returned
    untouched.

    Recorded on every call: ``resolved['envelope_diffraction']`` and the
    guard ``traced:envelope_diffraction``, whose value is the reading of the
    envelope diffraction the call does NOT model, against
    :data:`ENVELOPE_DIFFRACTION_TOL`:

    * ``'geometric'``: the step's change of the envelope (with per-surface
      stops: the stepped field split at each stop against the stops applied
      undiffracted), taken on a copy decimated to at most
      :data:`READING_GRID_MAX` samples a side with the stops' edge pixels
      sub-sampled :data:`READING_STOP_SUBSAMPLES` a side -- an estimate of
      the route's error, which is
      :data:`GEOMETRIC_READING_RATIO` times it on the measured rows (equal
      to it on aberrated beams only at the element's default transport
      settings: with ``inverse_map=False`` or ``ray_subsample=1`` the
      route's own sampling adds error the reading does not see); where it
      fires, the record's ``'stepped_mode'`` holds the measured family
      this call's own numbers fall in (the launch kept's when the launch
      engages and the call lies in one, else the launch off's, its envelope
      change read on the whole residual; nothing is assessed on this
      route), and the modelled mode is named as the remedy only inside one;
    * ``'fresnel'``: what one paraxial step leaves out -- the window wrap,
      the change of ``Z`` across the beam (the congruence's curvature and
      the real-ray transfer of its rays two rms radii out, against the chief
      ray's), the dropped non-paraxial term, the obliquity bound -- their
      root-sum-square times :data:`READING_SCALE`, and at least twice
      the bar outside :data:`MEASURED_STEP_RANGE`.

    Both readings are of the field's SHAPE error: relative L2 with one
    complex amplitude removed.  The global amplitude is not read: the
    element carries the input's sum ``|E|^2`` to the exit, not its z-flux
    (the scalar interface convention), and on the steepest measured rows
    the reference's power differs from the route's by about 0.5 %.

    With ``assess_only`` nothing is stepped or recorded: the modelled
    mode's reading for ``decomposition`` is returned (the window wrap of
    the whole step stands for the legs between stops), ``raw`` infinite
    where the decomposition is refused.

    Disposed by ``policy`` ('error' / 'warn' / 'ignore'); with ``sink`` (a
    list) the record is appended there and the warning left to the caller
    (the chain summarises its groups).  A focus of the launched congruence
    inside the group is refused by name in the modelled mode."""
    from .. import _fingerprint as _fpr
    step = mode != 'geometric'
    r_route = r          # what this call returns (the reading may decimate)
    h_ref = _K_STEP_PX * float(min(dx, dy))
    x0, y0 = carrier_ref
    K = congruence_curvature(carrier_grad, x0, y0, h_ref)
    L0 = M0 = 0.0
    if carrier_grad is not None:
        _L, _M = carrier_grad(np.array([x0]), np.array([y0]))
        L0 = float(np.asarray(_L).ravel()[0])
        M0 = float(np.asarray(_M).ravel()[0])
    # the group's first-order optics about the chief ray (field-free)
    p_free = without_stops(prescription)
    T = chief_ray_transfer(p_free, wavelength, x0, y0, L0, M0)
    transfer = 'chief ray'
    if T is None:
        T = paraxial_transfer(p_free, wavelength)
        transfer = 'paraxial (the chief ray is lost)'
    plan = plan_envelope_step(T, K)
    focus = plan['focus_vertex'] is not None
    Z = None if focus else np.asarray(plan['Z'])
    ss_q = STOP_SUBSAMPLES if step else READING_STOP_SUBSAMPLES
    f_d = 1
    if not step and max(np.shape(r)) > READING_GRID_MAX:
        # the released route's reading on a copy decimated to at most
        # READING_GRID_MAX samples a side (the route itself samples ``r``
        # as it is, untouched): the reading only, at a cost within a few per
        # cent of the call
        f_d = -(-max(np.shape(r)) // READING_GRID_MAX)
        r = np.ascontiguousarray(np.asarray(r)[::f_d, ::f_d])
        x_axis = np.asarray(x_axis)[::f_d]
        y_axis = np.asarray(y_axis)[::f_d]
        dx, dy = dx * f_d, dy * f_d
    if stop_diameter is not None:
        msk = stop_fraction(x_axis, y_axis, stop_diameter, ss=ss_q)
        if step and not assess_only:
            r *= msk.astype(r.real.dtype, copy=False)
            rs = r
        else:
            rs = r * msk
        del msk
    else:
        rs = r
    stop_plan = []
    if stops and not focus:
        Ku = np.asarray(plan['Ku'])
        for k, sd in sorted(stops):
            _Mk, Zk = _form(T['A_k'][k], T['B_k'][k], Ku, T['G'])
            stop_plan.append({'vertex': int(k), 'semi_diameter': float(sd),
                              'ss': ss_q,
                              'Z': (Zk if k > 0 else 0.0 * Zk).tolist(),
                              'A': T['A_k'][k].tolist(),
                              'B': T['B_k'][k].tolist(),
                              'h0': T['h0_k'][k], 'chief': T['chief']})
    # the field enters the READING only
    xc, yc, sx, sy = beam_moments(rs, dx, dy, org)
    s_ob, tb = obliquity_of_beam(T, carrier_grad, xc, yc, sx, sy)
    forms = [Z]
    quartic = []
    dZ = 0.0
    if step and not focus:
        zmax = float(np.max(np.abs(np.linalg.eigvalsh(Z))))
        dZ = congruence_spread(T, carrier_grad, Z, xc, yc, sx, sy, h_ref,
                               prescription=(p_free if transfer == 'chief ray'
                                             else None),
                               wavelength=wavelength)
        forms += [(dZ if np.isfinite(dZ) else 0.0) * np.eye(2),
                  tb * zmax * np.eye(2)]
        quartic = [zmax]
    eps = envelope_readings(rs, dx, dy, wavelength, forms, quartic=quartic)
    if step and not focus and not np.isfinite(dZ):
        eps[1] = float(np.sqrt(2.0))
    if stop_plan:
        r_st, _w = _stepped_through_stops(rs, stop_plan, Z, wavelength, dx, dy,
                                          x_axis, y_axis, carrier_grad,
                                          windows=False)
        r_geo = rs * _stops_pullback(stop_plan, x_axis, y_axis, carrier_grad)
        eps[0] = _phase_free_rel_l2(r_st, r_geo)
        del r_st, r_geo
    rec = {'mode': mode, 'policy': policy, 'call': label,
           'Z': None if Z is None else Z.tolist(),
           'z_eff_x': None if Z is None else float(Z[0, 0]),
           'z_eff_y': None if Z is None else float(Z[1, 1]),
           'z_eff_xy': None if Z is None else float(Z[0, 1]),
           'M': plan['M'], 'K': plan['K'], 'reference_point': [x0, y0],
           'chief_direction': [L0, M0], 'transfer': transfer,
           'focus_vertex': plan['focus_vertex'],
           'beam_centre': [xc, yc], 'beam_rms_radius': [sx, sy],
           'stop_applied_before_step': bool(step and stop_diameter is not None),
           'internal_stops': [{k: v for k, v in s.items()
                               if k in ('vertex', 'semi_diameter', 'Z')}
                              for s in stop_plan],
           'exit_stop_semi_diameter': (None if exit_stop is None
                                       else float(exit_stop)),
           'predicted_unstepped': eps[0]}
    why = None
    if focus:
        k = plan['focus_vertex']
        why = (f"the launched congruence comes to a focus inside the group "
               f"(an eigenvalue of its first-order magnification A + B G K "
               f"reaches {plan['focus_eig']:.3g} at vertex {k}), where the "
               f"envelope step's reduced distance (A + B G K)^-1 B G diverges")
        rec['focus'] = why
    if assess_only:
        # the modelled mode's reading for this decomposition, without the
        # step: the window reading of the whole step stands for the legs
        if focus:
            return {'decomposition': decomposition, 'refused': 'internal focus',
                    'raw': float('inf'), 'family': None}
        win = step_window_reading(rs, Z, wavelength, dx, dy)
        e_w = 0.0 if win is None else float(win['predicted'])
        f_out = 0.0 if win is None else float(win['frac'])
        if stop_plan:
            eps[3] = max(eps[3], _stop_nonparaxial(
                rs, stop_plan, Z, wavelength, dx, dy, x_axis, y_axis,
                carrier_grad))
        raw = float(np.sqrt(e_w ** 2 + eps[1] ** 2 + eps[2] ** 2
                            + eps[3] ** 2))
        m_first = float(np.min(np.linalg.eigvals(np.asarray(plan['M'])).real))
        return {'decomposition': decomposition, 'raw': raw,
                'reading': READING_SCALE * raw, 'window': e_w,
                'outside_window': f_out,
                'spread': eps[1], 'obliquity_bound': eps[2],
                'nonparaxial': eps[3], 'obliquity': s_ob,
                'predicted_unstepped': eps[0],
                'first_order_magnification': m_first,
                'family': measured_family(s_ob, eps[0], m_first,
                                          decomposition, transport)}
    out = r_route
    e_win = 0.0
    if step:
        if focus:
            msg = (f"{label or fn}: envelope_diffraction={mode!r} cannot model "
                   f"this group: {why}.  The step is a paraxial factorisation "
                   f"of the group about that congruence and has no finite "
                   f"distance there.  Split the group at the focus (the "
                   f"chain's free legs carry a focus between groups), or use "
                   f"envelope_diffraction='geometric', which does not "
                   f"diffract the envelope over the group at all.")
            rec['refused'] = 'internal focus'
            _fpr.note_resolved(envelope_diffraction=rec)
            _fpr.note_guard('traced:envelope_diffraction', fired=True,
                            disposition='error', value=None,
                            threshold=ENVELOPE_DIFFRACTION_TOL, message=msg)
            raise ValueError(msg)
        if stop_plan:
            out, wins = _stepped_through_stops(
                rs, stop_plan, Z, wavelength, dx, dy, x_axis, y_axis,
                carrier_grad, windows=True)
            e_win = float(np.sqrt(sum(
                float(w['predicted']) ** 2 for w in wins if w is not None)))
            f_out = float(sum(float(w['frac']) for w in wins
                              if w is not None))
            win = {'predicted': e_win, 'legs': wins}
            eps[3] = max(eps[3], _stop_nonparaxial(
                rs, stop_plan, Z, wavelength, dx, dy, x_axis, y_axis,
                carrier_grad))
        else:
            win = step_window_reading(rs, Z, wavelength, dx, dy)
            out = fresnel_envelope_step(rs, Z, wavelength, dx, dy)
            e_win = 0.0 if win is None else float(win['predicted'])
            f_out = 0.0 if win is None else float(win['frac'])
        rec['predicted_outside_window'] = f_out
        raw = float(np.sqrt(e_win ** 2 + eps[1] ** 2 + eps[2] ** 2
                            + eps[3] ** 2))
        reading = READING_SCALE * raw
        m_first = float(np.min(np.linalg.eigvals(np.asarray(plan['M'])).real))
        family = measured_family(s_ob, eps[0], m_first, decomposition,
                                 transport)
        out_of_range = []
        if family is None:
            out_of_range.append(
                f"direction cosine {s_ob:.3g}, envelope change {eps[0]:.3g} "
                f"and first-order magnification {m_first:.3g}"
                + ("" if transport is None else
                   f" at ray_subsample {transport[0]} with the inverse map "
                   f"{'requested' if transport[1] else 'off'}")
                + f" together lie in no family measured for the "
                f"{decomposition.replace('_', ' ')} ("
                + "; ".join(
                    f"{f[7]}: {f[0]}-{f[1]}, {f[2]}-{f[3]}, {f[4]}-{f[5]}, "
                    f"at {_transport_words(f)}"
                    for f in MEASURED_STEP_RANGE if f[6] == decomposition)
                + ")")
        rec['measured_family'] = family
        rec['transport'] = (None if transport is None else
                            [int(transport[0]), bool(transport[1])])
        rec['first_order_magnification'] = m_first
        rec['decomposition'] = decomposition
        # the two readings the decomposition was chosen by (taken before the
        # transport; with stops the assessment reads the window wrap of the
        # whole step, the step itself that of its legs)
        late = getattr(_PENDING_WARNING, 'late', None)
        if (late and alternative is not None
                and alternative.get('decomposition') == late['decomposition']):
            # the second attempt of a refused call: the other one was refused
            # after its transport, not merely not run
            alternative = dict(alternative, refused=LATE_REFUSAL,
                               late_power_change=late['power_change'])
        rec['assessment'] = assessment
        rec['alternative'] = alternative
        # why this decomposition ran, in words (recorded and in the warning)
        _this = decomposition.replace('_', ' ')
        if alternative is None:
            why_dec = (f"the {_this} ran: the launch carries nothing on this "
                       f"call (no engaged carrier, the fit declined, or the "
                       f"launch switched off)")
        elif alternative.get('refused'):
            why_dec = (f"the {_this} ran; the "
                       f"{alternative['decomposition'].replace('_', ' ')} is "
                       f"{alternative['refused']}")
        else:
            why_dec = (f"the {_this} ran: its reading is the smaller of the "
                       f"two")
        rec['decomposition_reason'] = why_dec
        if out_of_range:
            reading = max(reading, 2.0 * ENVELOPE_DIFFRACTION_TOL)
        rec['reading_is_estimate'] = not out_of_range
        rec.update(window=win, predicted_window_wrap=e_win,
                   congruence_spread=dZ,
                   predicted_congruence_spread=eps[1],
                   obliquity=s_ob, obliquity_bound_rel=tb,
                   predicted_obliquity_bound=eps[2],
                   predicted_nonparaxial_bound=eps[3], raw_reading=raw,
                   reading_scale=READING_SCALE,
                   outside_measured_range=out_of_range)
        if support_out is not None:
            D, left = support_diameter(out, x_axis, y_axis)
            support_out['diameter'] = D
            support_out['power_outside'] = left
            rec['support_diameter'] = D
            rec['support_power_outside'] = left
    else:
        reading = eps[0]
        # at an internal focus there is no step distance to read: the value
        # is a placeholder that fires the reading, not an estimate
        rec['reading_is_estimate'] = not focus
    rec['reading'] = reading
    fired = bool(reading > ENVELOPE_DIFFRACTION_TOL)
    msg = None
    if fired:
        if step:
            msg = _stepped_message(rec, label or fn, mode, e_win)
        elif focus:
            msg = (f"{label or fn}: the beam envelope's diffraction between "
                   f"the group's front and back vertex is not modelled on this "
                   f"call (envelope_diffraction='geometric') and its size is "
                   f"NOT COMPUTED: {why}.  The recorded value {reading:.3g} "
                   f"is a placeholder, not an estimate.  Split the group at "
                   f"the focus to read it; on_envelope_diffraction='ignore' "
                   f"silences this reading (it stays recorded).")
        else:
            # the modelled mode is named as the remedy only where it is
            # measured to be better: inside one of its measured families,
            # read from this call's own numbers (no decomposition is
            # assessed, stepped or transported on this route).  When the
            # launch engages, the residual this route samples is the
            # launch kept's leftover (its families); outside them the
            # modelled mode would run the launch off, whose envelope change
            # is read on the whole residual (the same reading, on the same
            # copy, without per-surface stops)
            m_j = float(np.min(np.linalg.eigvals(np.asarray(plan['M'])).real))
            dec_j, pu_j = 'launch_off', eps[0]
            fam_j = None
            if alt_residual is not None:
                fam_j = measured_family(s_ob, eps[0], m_j, 'launch_kept',
                                        transport)
                if fam_j:
                    dec_j = 'launch_kept'
                elif not stop_plan:
                    r_off = np.asarray(alt_residual())[::f_d, ::f_d]
                    if stop_diameter is not None:
                        r_off = r_off * stop_fraction(
                            x_axis, y_axis, stop_diameter, ss=ss_q)
                    pu_j = envelope_readings(r_off, dx, dy, wavelength,
                                             [Z])[0]
                    del r_off
                    fam_j = measured_family(s_ob, pu_j, m_j, 'launch_off',
                                            transport)
            else:
                fam_j = measured_family(s_ob, eps[0], m_j, 'launch_off',
                                        transport)
            rec['stepped_mode'] = {'decomposition': dec_j, 'family': fam_j,
                                   'obliquity': s_ob,
                                   'predicted_unstepped': pu_j,
                                   'first_order_magnification': m_j}
            lo, hi = GEOMETRIC_READING_RATIO
            if fam_j:
                remedy = ("envelope_diffraction='fresnel' models it: this "
                          f"call lies inside its measured range ({fam_j}), "
                          f"where it is measured more accurate than this "
                          f"route.")
            else:
                remedy = ("No remedy is named: this call (direction cosine "
                          f"{s_ob:.3g}, envelope change {pu_j:.3g}, "
                          f"first-order magnification {m_j:.3g}) lies "
                          f"outside the range in which "
                          f"envelope_diffraction='fresnel' is measured, so "
                          f"it is not known to do better here.")
            msg = (f"{label or fn}: the beam envelope's diffraction between "
                   f"the group's front and back vertex is not modelled on this "
                   f"call (envelope_diffraction='geometric'): that part alone "
                   f"changes the exit field by {reading:.3e} (relative L2, "
                   f"global phase free; tolerance "
                   f"{ENVELOPE_DIFFRACTION_TOL:.0e}) -- an estimate of the "
                   f"route's error (measured: the error is {lo:.2g} to "
                   f"{hi:.2g} times this reading), over the reduced distance "
                   f"z_eff = {float(Z[0, 0]) * 1e3:.4g} mm (x) / "
                   f"{float(Z[1, 1]) * 1e3:.4g} mm (y).  " + remedy
                   + "  on_envelope_diffraction='ignore' silences this "
                   "reading (it stays recorded).")
    rec['message'] = msg
    _fpr.note_resolved(envelope_diffraction=rec)
    _fpr.note_guard('traced:envelope_diffraction', fired=fired,
                    disposition=policy, value=reading,
                    threshold=ENVELOPE_DIFFRACTION_TOL, message=msg,
                    mode=mode)
    if sink is not None:
        sink.append(dict(rec, fired=fired))
    if fired and policy == 'error':
        raise ValueError(msg)
    if fired and policy == 'warn' and sink is None:
        if getattr(_PENDING_WARNING, 'active', False):
            # a modelled call the retry may repeat: its warning is given
            # once, after the transport, by the decomposition that ran
            _PENDING_WARNING.msg = msg
        else:
            import warnings

            from ._lens_kernels import caller_stacklevel
            warnings.warn(msg, RuntimeWarning, stacklevel=caller_stacklevel())
    return out
