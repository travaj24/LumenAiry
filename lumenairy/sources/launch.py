"""
Launch a Gaussian emitter into a carrier-referenced chain, correctly framed.
===========================================================================

Refactor decision D8 (``REFACTOR_BRIEF.md`` section 9): a caller describes
the physics in LAB coordinates -- where the emitter is, which way it points,
how far away the launch plane is -- and the library owns every internal
frame.  :func:`launch_gaussian_beam` returns a :class:`LaunchedBeam`, an
object that carries its samples, its pitch, its wavelength, the lab position
of its grid centre and its carrier TOGETHER.  Hand the object itself to
:func:`~lumenairy.propagate_traced_carrier_chain`,
:func:`~lumenairy.propagate_traced_carrier_chain_multi` or
:func:`~lumenairy.apply_real_lens_traced`; each converts it to the frame it
works in.  Nobody builds an (array, carrier) pair by hand.

WHY.  ``propagate_traced_carrier_chain(E, ..., r_in=TiltedCarrier(R, L, M,
x0, y0))`` reads ``E`` in the CHIEF-RAY-TRACKING frame: the grid is centred on
the chief ray at ``(x0, y0)`` and the carrier phase is divided out, so the
beam sits at the CENTRE of the array.  ``apply_real_lens_traced(E,
carrier=TiltedCarrier(...))`` reads ``E`` as the FULL field on a grid centred
on the optical axis, with the beam at its real offset.  Two design runners
built each emitter at its lab position on an axis-centred grid AND passed the
same offset in the carrier, so every off-centre emitter was launched at
TWICE its offset; nothing refused.  With the object there is one frame per
consumer and the consumer picks it.

BEAM MODEL.  A PARAXIAL Gaussian beam about its own chief ray, with an EXACT
spherical wavefront (the carrier).  The waist radius ``w0`` is the radius at
which the AMPLITUDE falls to 1/e, i.e. the field is ``exp(-r^2 / w0^2)`` --
the same ``w0`` is the 1/e^2 INTENSITY radius (half the 1/e^2 mode-field
diameter).  This is the library's own convention.  Checked against an exact
angular-spectrum propagation of the waist: relative L2 field error 5.5e-5 to
3e-4 for w0 = 20 um (``tests/unit/test_launch_gaussian_beam.py``), 7.7e-3 for
a w0 = 4 um (about 3 wavelengths) emitter at 2 mm, where the paraxial model
itself is the limit.

NORMALISATION.  The envelope has PEAK AMPLITUDE 1 at the launch plane,
whatever the distance and waist.  The launched power is therefore
``pi w^2 / 2`` (``w`` the beam radius at the launch plane) and depends on
the distance and the waist: emitters with different waists or distances are
NOT power-matched.  Use ``weights=`` of :func:`register_launched_beams` (or
scale the result) when they must be.

Author: Andrew Traverso
"""

from __future__ import annotations

import math
from typing import NamedTuple, Optional, Sequence, Tuple

import numpy as np

__all__ = ['LaunchedBeam', 'LabField', 'TrackingFrameEnvelope',
           'launch_gaussian_beam', 'register_launched_beams',
           'LAUNCH_EDGE_AMPLITUDE_MAX']

#: Largest amplitude (relative to the beam's peak) a launched or lab field may
#: have on the border pixels of its grid.  Above it the beam does not fit the
#: grid: the array would silently truncate it, and the FFT legs of the chain
#: would wrap the truncated tail around.  1e-3 in amplitude is 1e-6 in
#: intensity, i.e. a grid half-width of at least 2.63 beam radii.
LAUNCH_EDGE_AMPLITUDE_MAX = 1e-3


class TrackingFrameEnvelope(np.ndarray):
    """Marker type of :attr:`LaunchedBeam.envelope`.

    The array is the beam's ENVELOPE in the chain's chief-ray-tracking frame
    (carrier phase divided out, grid centred on the chief ray) -- it is not a
    lab field and it has no meaning without the carrier, pitch and grid centre
    it was built with.  ``propagate_traced_carrier_chain``,
    ``propagate_traced_carrier_chain_multi`` and ``apply_real_lens_traced``
    REFUSE it as a bare array (pass the :class:`LaunchedBeam` itself), and the
    type survives arithmetic, so the sum of two envelopes is refused too.
    Do NOT strip the marker (``np.asarray``) to get an array: a stripped
    envelope paired with a scalar radius lands the beam on the axis with
    nothing to refuse it.  For an array, call
    :meth:`LaunchedBeam.lab_field` (the full field on a stated lab grid)."""

    def __array_finalize__(self, obj):          # noqa: D401 - numpy hook
        pass


class LabField(NamedTuple):
    """A full (carrier-included) field on a stated lab grid.

    ``field[i, j]`` is the field at the lab point
    ``(grid_centre_lab[0] + (j - N/2) dx, grid_centre_lab[1] + (i - N/2) dx)``.
    """

    field: np.ndarray
    dx: float
    grid_centre_lab: Tuple[float, float]


class _Emitter:
    """One Gaussian emitter, described in lab coordinates (internal)."""

    __slots__ = ('waist_radius', 'wavelength', 'x_e', 'y_e', 'L', 'M',
                 'axial_distance', 'N', 'x0', 'y0', 's', 'w', 'R_ray',
                 'carrier')

    def __init__(self, waist_radius, wavelength, x_e, y_e, L, M,
                 axial_distance):
        from ..elements._lens_traced import TiltedCarrier
        self.waist_radius = waist_radius
        self.wavelength = wavelength
        self.x_e, self.y_e = x_e, y_e
        self.L, self.M = L, M
        self.axial_distance = axial_distance
        self.N = math.sqrt(1.0 - L * L - M * M)
        d, N = axial_distance, self.N
        # chief ray at the launch plane, and the path length along it
        self.x0 = x_e + d * L / N
        self.y0 = y_e + d * M / N
        self.s = d / N
        zR = math.pi * waist_radius * waist_radius / wavelength
        self.w = waist_radius * math.sqrt(1.0 + (self.s / zR) ** 2)
        self.R_ray = self.s * (1.0 + (zR / self.s) ** 2)
        # TiltedCarrier.R is the AXIAL source distance: R_ray * N
        self.carrier = TiltedCarrier(self.R_ray * N, L, M, self.x0, self.y0)

    def footprint(self, u, v):
        """Real amplitude at offsets ``(u, v)`` from the chief-ray landing
        point in the launch plane: the transverse Gaussian, stretched by
        ``1/N`` along the tilt azimuth (the plane cuts the beam obliquely)."""
        s2 = self.L * self.L + self.M * self.M
        if s2 > 0.0:
            st = math.sqrt(s2)
            tx, ty = self.L / st, self.M / st
            par = u * tx + v * ty
            perp = -u * ty + v * tx
            rho2 = (par * self.N) ** 2 + perp ** 2
        else:
            rho2 = u * u + v * v
        return np.exp(-rho2 / (self.w * self.w))

    def lab_field(self, X, Y):
        """Full field (envelope x own carrier) at lab points ``(X, Y)``."""
        from ..elements._lens_traced import _tilted_carrier_parts
        W = _tilted_carrier_parts(self.carrier, X, Y)[0]
        k0 = 2.0 * math.pi / self.wavelength
        return self.footprint(X - self.x0, Y - self.y0) * np.exp(1j * k0 * W)


def _edge_amplitude(a):
    a = np.abs(np.asarray(a))
    return float(max(a[0, :].max(), a[-1, :].max(), a[:, 0].max(),
                     a[:, -1].max()))


def _check_fits(arr, peak, grid_n, dx, centre, edge_max, what, fn):
    edge = _edge_amplitude(arr) / peak if peak > 0 else 0.0
    if edge > edge_max:
        half = 0.5 * grid_n * dx
        raise ValueError(
            f"{fn}: {what} does not fit its grid: the amplitude on the grid "
            f"border is {edge:.3g} of the peak (bar {edge_max:g}; grid "
            f"{grid_n} x {grid_n} at {dx * 1e6:.4g} um, half-width "
            f"{half * 1e6:.4g} um about the lab point ({centre[0] * 1e6:+.4g}, "
            f"{centre[1] * 1e6:+.4g}) um).  The array would truncate the beam "
            f"and the chain's FFT legs would wrap the tail.  Use a larger "
            f"grid_n or dx (a half-width of >= 2.63 beam radii meets the "
            f"default bar), or pass edge_amplitude_max to move the bar.")


def _check_grid(grid_n, dx, fn):
    if isinstance(grid_n, bool) or int(grid_n) != grid_n:
        raise ValueError(f"{fn}: grid_n must be an integer, got {grid_n!r}.")
    grid_n = int(grid_n)
    if grid_n < 2 or grid_n % 2:
        raise ValueError(
            f"{fn}: grid_n must be an EVEN integer >= 2, got {grid_n}.  The "
            f"chain's pixel coordinate is (i - N/2) dx; on an odd grid the "
            f"centre pixel of the array (N//2) sits half a pixel from it, so "
            f"the beam would be launched half a pixel off its chief ray.")
    dx = float(dx)
    if not (np.isfinite(dx) and dx > 0.0):
        raise ValueError(f"{fn}: dx must be finite and > 0, got {dx!r}.")
    return grid_n, dx


class LaunchedBeam:
    """An emitter's field at its launch plane, held TOGETHER with its carrier,
    pitch, wavelength and the lab position of its grid -- pass the OBJECT.

    Give the object itself to :func:`~lumenairy.propagate_traced_carrier_chain`
    (``propagate_traced_carrier_chain(beam, groups, wavelength)``),
    :func:`~lumenairy.propagate_traced_carrier_chain_multi` (as a congruence)
    or :func:`~lumenairy.apply_real_lens_traced` (``apply_real_lens_traced(
    beam, prescription=..., wavelength=...)``); each takes the field, pitch,
    carrier and grid position from it and converts frames itself.

    What NOT to do with its array.  :attr:`envelope` is the ENVELOPE in the
    chain's chief-ray-tracking frame -- carrier phase divided out, grid
    centred on the chief ray -- and NOT a lab field.  Do not hand it to a
    function as a bare array, do not pair it with a scalar radius or with any
    carrier, and do not add two of them: two beams are combined only by
    :func:`register_launched_beams`, which puts them on one lab grid and one
    carrier.  ``beam_a + beam_b`` raises, and the library's entry points
    refuse a bare :class:`TrackingFrameEnvelope`.  For the lab field use
    :meth:`lab_field`.

    Attributes
    ----------
    envelope : TrackingFrameEnvelope (grid_n x grid_n, read-only)
        See above.
    carrier : TiltedCarrier
        The carrier the envelope is written against.  Its ``(x0, y0)`` is
        :attr:`grid_centre_lab` and its ``R`` is AXIAL.
    dx : float
        Pitch [m] (square pixels).
    wavelength : float
        Vacuum wavelength [m].
    grid_centre_lab : (float, float)
        LAB position of the array's centre pixel ``envelope[N/2, N/2]`` [m].
        For one emitter on its own carrier it is the chief ray's landing point.
    beam_radius : float or None
        Radius at which the amplitude falls to 1/e (the field goes as
        ``exp(-r^2 / w^2)``; the same ``w`` is the 1/e^2 INTENSITY radius),
        transverse to the ray, at the launch plane [m].  ``None`` for a
        registered set of several emitters (see :attr:`components`).
    wavefront_radius_along_ray : float or None
        Wavefront radius of curvature measured ALONG the chief ray [m].  For
        a tilted beam it differs from ``carrier.R``, which is the AXIAL
        source distance (``R_ray * N``).  ``None`` for a registered set.
    frame : {'own', 'common'}
        ``'own'``: one emitter on its own carrier, grid centred on its chief
        ray.  ``'common'``: emitter(s) registered on a shared carrier and grid.
    """

    __slots__ = ('_envelope', 'carrier', 'dx', 'wavelength',
                 'grid_centre_lab', 'beam_radius',
                 'wavefront_radius_along_ray', 'frame', '_components')

    def __init__(self, envelope, carrier, dx, wavelength, grid_centre_lab,
                 beam_radius, wavefront_radius_along_ray, frame, components):
        env = np.array(envelope, copy=True)
        env.flags.writeable = False
        object.__setattr__(self, '_envelope', env)
        object.__setattr__(self, 'carrier', carrier)
        object.__setattr__(self, 'dx', float(dx))
        object.__setattr__(self, 'wavelength', float(wavelength))
        object.__setattr__(self, 'grid_centre_lab',
                           (float(grid_centre_lab[0]),
                            float(grid_centre_lab[1])))
        object.__setattr__(self, 'beam_radius', beam_radius)
        object.__setattr__(self, 'wavefront_radius_along_ray',
                           wavefront_radius_along_ray)
        object.__setattr__(self, 'frame', frame)
        object.__setattr__(self, '_components', tuple(components))

    def __setattr__(self, name, value):
        raise AttributeError(
            "LaunchedBeam is immutable: its envelope, carrier, pitch and grid "
            "position are consistent only together.  Launch a new beam.")

    # -- the array --------------------------------------------------------
    @property
    def envelope(self):
        """Read-only :class:`TrackingFrameEnvelope` view (see the class
        docstring: not a lab field; do not pass it as a bare array)."""
        return self._envelope.view(TrackingFrameEnvelope)

    @property
    def field(self):
        raise AttributeError(
            "LaunchedBeam has no 'field': the array is the ENVELOPE in the "
            "chain's chief-ray-tracking frame (beam.envelope), not a lab "
            "field.  Pass the LaunchedBeam itself to "
            "propagate_traced_carrier_chain / apply_real_lens_traced, or call "
            "beam.lab_field(grid_centre_lab=...) for the full field on a lab "
            "grid.")

    @property
    def grid_n(self):
        """Grid size (the array is ``grid_n x grid_n``)."""
        return int(self._envelope.shape[0])

    @property
    def components(self):
        """The single-emitter, own-carrier beams this object was built from
        (one entry for a plain launch), with their registration weights:
        a tuple of ``(LaunchedBeam, weight)``."""
        out = []
        for em, wt in self._components:
            out.append((_own_beam(em, self.grid_n, self.dx,
                                  np.inf, 'LaunchedBeam.components'), wt))
        return tuple(out)

    @property
    def n_emitters(self):
        return len(self._components)

    # -- the lab field ----------------------------------------------------
    def lab_field(self, *, grid_centre_lab, grid_n=None, dx=None,
                  edge_amplitude_max=LAUNCH_EDGE_AMPLITUDE_MAX):
        """The FULL field (carrier included) on a stated lab grid.

        Parameters (keyword-only)
        ----------
        grid_centre_lab : (x, y)
            Lab position [m] of the grid's centre pixel ``[N/2, N/2]``.
            ``(0.0, 0.0)`` is the optical axis -- the grid
            :func:`~lumenairy.apply_real_lens_traced` uses by default.
        grid_n, dx : int, float, optional
            Grid size (even) and pitch [m]; default this beam's own.
        edge_amplitude_max : float
            The beam must fit the grid: refused when the border amplitude
            exceeds this fraction of the peak.

        Returns
        -------
        LabField
            ``(field, dx, grid_centre_lab)``.  The field is evaluated from
            the beam's physical description (not resampled from the
            envelope), so any grid gives the same physical field.
        """
        fn = 'LaunchedBeam.lab_field'
        n, d = _check_grid(self.grid_n if grid_n is None else grid_n,
                           self.dx if dx is None else dx, fn)
        gx, gy = (float(c) for c in grid_centre_lab)
        k = np.arange(n) - n / 2
        X = gx + k[None, :] * d
        Y = gy + k[:, None] * d
        E = np.zeros((n, n), dtype=np.complex128)
        peak = 0.0
        for em, wt in self._components:
            E += complex(wt) * em.lab_field(X, Y)
            peak = max(peak, abs(complex(wt)))
        _check_fits(E, peak, n, d, (gx, gy), float(edge_amplitude_max),
                    'the lab field', fn)
        return LabField(E, d, (gx, gy))

    # -- what is refused --------------------------------------------------
    def _refuse_arith(self, *_a, **_k):
        raise TypeError(
            "LaunchedBeam objects cannot be added, subtracted or scaled: each "
            "envelope is written against its OWN carrier and grid, so the "
            "arrays do not describe the same lab points (two beams at +-x "
            "have bitwise identical envelopes).  Combine beams with "
            "lumenairy.register_launched_beams([...], common_carrier=..., "
            "grid_n=..., dx=..., weights=...), which puts them on one lab "
            "grid and one carrier.")

    __add__ = __radd__ = __sub__ = __rsub__ = _refuse_arith
    __mul__ = __rmul__ = __truediv__ = _refuse_arith

    def __array__(self, *_a, **_k):
        raise TypeError(
            "A LaunchedBeam is not an array.  Pass the object itself to "
            "propagate_traced_carrier_chain / _multi / apply_real_lens_traced, "
            "or call beam.lab_field(grid_centre_lab=...) for the full field on "
            "a stated lab grid.")

    # -- pickling and copying (immutable: rebuilt through __init__) -----
    def __reduce__(self):
        return (LaunchedBeam,
                (np.array(self._envelope), self.carrier, self.dx,
                 self.wavelength, self.grid_centre_lab, self.beam_radius,
                 self.wavefront_radius_along_ray, self.frame,
                 self._components))

    def __copy__(self):
        return self                      # immutable: a copy IS the object

    def __deepcopy__(self, memo):
        import copy as _copy
        fn, args = self.__reduce__()
        return fn(*_copy.deepcopy(args, memo))

    def __repr__(self):
        return (f"LaunchedBeam(frame={self.frame!r}, emitters="
                f"{self.n_emitters}, grid_n={self.grid_n}, dx={self.dx!r}, "
                f"grid_centre_lab={self.grid_centre_lab!r}, "
                f"carrier={self.carrier!r})")


def _own_beam(em, grid_n, dx, edge_max, fn):
    k = (np.arange(grid_n) - grid_n / 2) * dx
    env = em.footprint(k[None, :], k[:, None]).astype(np.complex128)
    if np.isfinite(edge_max):
        _check_fits(env, 1.0, grid_n, dx, (em.x0, em.y0), edge_max,
                    'the launched beam', fn)
    return LaunchedBeam(env, em.carrier, dx, em.wavelength, (em.x0, em.y0),
                        em.w, em.R_ray, 'own', ((em, 1.0),))


def _register(components, common_carrier, grid_n, dx, grid_centre_lab,
              edge_max, fn):
    """Engine of the common-carrier launch: every component's lab field on
    ONE grid, divided by ``exp(i k0 W_common)``.  The envelope therefore
    carries each emitter's RESIDUAL wavefront (own sphere minus the common
    one) -- what a bare Gaussian at the emitter's offset would lack."""
    from ..elements._lens_traced import TiltedCarrier, _tilted_carrier_parts
    lam = components[0][0].wavelength
    if isinstance(common_carrier, TiltedCarrier):
        car_c = common_carrier
        if grid_centre_lab is not None and (
                float(grid_centre_lab[0]) != float(car_c.x0)
                or float(grid_centre_lab[1]) != float(car_c.y0)):
            raise ValueError(
                f"{fn}: grid_centre_lab {tuple(grid_centre_lab)!r} differs "
                f"from the common TiltedCarrier's (x0, y0) = "
                f"({car_c.x0!r}, {car_c.y0!r}).  The chain reads the grid "
                f"centre AS the carrier's (x0, y0); give one, not both.")
        gx, gy = float(car_c.x0), float(car_c.y0)
    else:
        R = float(common_carrier)
        if R == 0.0 or np.isnan(R):
            raise ValueError(f"{fn}: common_carrier radius must be non-zero "
                             f"and not NaN, got {common_carrier!r}.")
        gx, gy = ((0.0, 0.0) if grid_centre_lab is None else
                  (float(grid_centre_lab[0]), float(grid_centre_lab[1])))
        car_c = TiltedCarrier(R, 0.0, 0.0, gx, gy)
    k = np.arange(grid_n) - grid_n / 2
    X = gx + k[None, :] * dx
    Y = gy + k[:, None] * dx
    k0 = 2.0 * math.pi / lam
    W_com = _tilted_carrier_parts(car_c, X, Y)[0]
    env = np.zeros((grid_n, grid_n), dtype=np.complex128)
    for i, (em, wt) in enumerate(components):
        foot = em.footprint(X - em.x0, Y - em.y0)
        if np.isfinite(edge_max):
            _check_fits(foot, 1.0, grid_n, dx, (gx, gy), edge_max,
                        f"emitter {i} (lab position ({em.x_e * 1e6:+.4g}, "
                        f"{em.y_e * 1e6:+.4g}) um)", fn)
        W_own = _tilted_carrier_parts(em.carrier, X, Y)[0]
        env += complex(wt) * foot * np.exp(1j * k0 * (W_own - W_com))
    if len(components) == 1:
        em = components[0][0]
        w, R_ray = em.w, em.R_ray
    else:
        w = R_ray = None
    return LaunchedBeam(env, car_c, dx, lam, (gx, gy), w, R_ray, 'common',
                        components)


def launch_gaussian_beam(*, waist_radius: float, wavelength: float,
                         lab_position: Tuple[float, float],
                         direction_cosines: Tuple[float, float],
                         axial_distance: float, grid_n: int, dx: float,
                         n_medium: float = 1.0,
                         common_carrier=None,
                         grid_centre_lab: Optional[Tuple[float, float]] = None,
                         edge_amplitude_max: float = LAUNCH_EDGE_AMPLITUDE_MAX
                         ) -> LaunchedBeam:
    """Launch one Gaussian emitter, described in lab coordinates, and return
    it as a :class:`LaunchedBeam` -- the object the chain and the traced
    element take directly (do not unpack it; see :class:`LaunchedBeam`).

    GEOMETRY.  The emitter is a Gaussian waist of radius ``waist_radius`` at
    lab ``(x, y, z=0)`` with chief-ray direction cosines ``(L, M)``.  The
    launch plane is the plane ``z = axial_distance``.  The chief ray meets it
    at ``(x + d L/N, y + d M/N)``, ``N = sqrt(1 - L^2 - M^2)``, after a path
    ``s = d/N``; there the beam radius is ``w(s)`` and the wavefront radius
    along the ray ``R(s)`` (paraxial Gaussian-beam formulas, in vacuum).  The
    carrier is the exact point-source congruence :class:`TiltedCarrier` with
    AXIAL source distance ``R(s) N`` through that point with direction
    ``(L, M)``.  The envelope is the Gaussian's footprint on the launch plane:
    the cross-section transverse to the ray, stretched by ``1/N`` along the
    tilt azimuth.  It is real (the wavefront is the carrier's) and has PEAK
    AMPLITUDE 1 at any distance (so the power, ``pi w^2 / 2``, depends on the
    distance and the waist).  Beam model: see the module docstring.

    Parameters (all keyword-only; the physics has no defaults)
    ----------
    waist_radius : float
        Radius [m] of the waist at which the AMPLITUDE falls to 1/e: the
        field is ``exp(-r^2 / waist_radius^2)``.  The same number is the
        1/e^2 INTENSITY radius, i.e. HALF the 1/e^2 mode-field diameter.  Not
        a diameter.
    wavelength : float
        Vacuum wavelength [m].
    lab_position : (x, y)
        Lab position [m] of the waist in the emitter plane ``z = 0``.
    direction_cosines : (L, M)
        Lab direction cosines of the chief ray: ``(0, 0)`` is along +z, and
        ``L > 0`` points toward +x, ``M > 0`` toward +y.
    axial_distance : float
        AXIAL distance [m] from the emitter plane to the launch plane, > 0
        (measured along z, not along a tilted ray).  ``<= 0`` is not
        supported: there is no launch AT the waist and no beam converging to
        a waist beyond the launch plane.
    grid_n : int
        Grid size, EVEN (the array is ``grid_n x grid_n``; an odd grid would
        put the beam half a pixel off its chief ray).
    dx : float
        Pitch [m], square pixels (there is no separate y pitch: the chain
        takes one).
    n_medium : float, default 1.0
        Only ``1.0`` is accepted.  An emitter in a medium (and the interface
        into air before the launch plane) is not defined or tested yet; a
        Rayleigh range scaled by ``n`` alone, with the carrier still applied
        at the vacuum wavenumber, describes a different field (reviewed
        2026-12-05: relative L2 0.43 against an exact propagation in glass).
    common_carrier : None, float or TiltedCarrier
        ``None`` (default): the emitter rides its OWN carrier and the grid is
        centred on its chief ray (one chain call per emitter;
        ``frame='own'``).  Otherwise the emitter is registered on a SHARED
        grid and carrier (``frame='common'``) -- the single-emitter case of
        :func:`register_launched_beams`, which see.  A float is a scalar
        (untilted) carrier of that axial radius centred on
        ``grid_centre_lab``.
    grid_centre_lab : (x, y), optional
        Lab position [m] of the shared grid's centre pixel; only with
        ``common_carrier`` (default ``(0, 0)``, or the common TiltedCarrier's
        own ``(x0, y0)``, which it must equal if given).
    edge_amplitude_max : float, default :data:`LAUNCH_EDGE_AMPLITUDE_MAX`
        The beam must fit the grid: refused when the envelope's amplitude on
        the border pixels exceeds this fraction of its peak.

    Returns
    -------
    LaunchedBeam
    """
    fn = 'launch_gaussian_beam'
    w0 = float(waist_radius)
    lam = float(wavelength)
    d = float(axial_distance)
    for nm, v, raw in (('waist_radius', w0, waist_radius),
                       ('wavelength', lam, wavelength)):
        if not (np.isfinite(v) and v > 0.0):
            raise ValueError(f"{fn}: {nm} must be finite and > 0, got "
                             f"{raw!r}.")
    if not (np.isfinite(d) and d > 0.0):
        raise ValueError(
            f"{fn}: axial_distance must be finite and > 0, got "
            f"{axial_distance!r}.  A launch at the waist (0) or before it "
            f"(< 0, a beam converging to a waist beyond the launch plane) is "
            f"not supported.")
    if float(n_medium) != 1.0:
        raise ValueError(
            f"{fn}: n_medium={n_medium!r} is not supported; only 1.0.  An "
            f"emitter in a medium -- and the refraction into air before the "
            f"launch plane, the usual case of an emitter under a window -- is "
            f"not defined or tested yet: scaling the Rayleigh range by n "
            f"while the chain applies the carrier at the vacuum wavenumber "
            f"describes a different field.  Launch in air at the window's "
            f"exit face instead.")
    L, M = (float(v) for v in direction_cosines)
    if not (np.isfinite(L) and np.isfinite(M) and L * L + M * M < 1.0):
        raise ValueError(
            f"{fn}: direction_cosines {direction_cosines!r} are not a "
            f"forward direction (L^2 + M^2 must be < 1).")
    x_e, y_e = (float(v) for v in lab_position)
    if not (np.isfinite(x_e) and np.isfinite(y_e)):
        raise ValueError(f"{fn}: lab_position must be finite, got "
                         f"{lab_position!r}.")
    grid_n, dx = _check_grid(grid_n, dx, fn)
    edge_max = float(edge_amplitude_max)
    if not edge_max > 0.0:
        raise ValueError(f"{fn}: edge_amplitude_max must be > 0, got "
                         f"{edge_amplitude_max!r}.")
    em = _Emitter(w0, lam, x_e, y_e, L, M, d)
    if common_carrier is None:
        if grid_centre_lab is not None:
            raise ValueError(
                f"{fn}: grid_centre_lab is only meaningful with "
                f"common_carrier= (an emitter on its own carrier is launched "
                f"on a grid centred on its chief ray).")
        return _own_beam(em, grid_n, dx, edge_max, fn)
    return _register(((em, 1.0),), common_carrier, grid_n, dx,
                     grid_centre_lab, edge_max, fn)


def register_launched_beams(beams: Sequence[LaunchedBeam], *,
                            common_carrier, grid_n: int, dx: float,
                            grid_centre_lab: Optional[Tuple[float, float]]
                            = None,
                            weights: Optional[Sequence[complex]] = None,
                            edge_amplitude_max: float
                            = LAUNCH_EDGE_AMPLITUDE_MAX) -> LaunchedBeam:
    """Combine launched beams on ONE lab grid and ONE carrier -- the only way
    to add :class:`LaunchedBeam` objects.

    Each beam's envelope is written against its own carrier on its own
    chief-ray-centred grid, so summing the arrays sums fields at DIFFERENT
    lab points (two emitters at +-x have bitwise identical envelopes).  Here
    every emitter is re-evaluated from its physical description on the
    shared grid and divided by the shared carrier, so the result's envelope
    carries each emitter's RESIDUAL wavefront (its own sphere minus the
    common one).  WHY the residual matters (the pitfall a position check
    cannot catch): on one on-axis carrier, a bare Gaussian placed at an
    emitter's offset with NO residual phase is a beam diverging from the AXIS
    source -- legitimate physics for a different emitter, landing far out of
    place.

    Parameters
    ----------
    beams : sequence of LaunchedBeam
        Same wavelength.  A registered set may itself be registered again.
    common_carrier : float or TiltedCarrier
        The shared carrier.  A float is a scalar (untilted) carrier of that
        axial radius [m] centred on ``grid_centre_lab``.
    grid_n, dx : int, float
        The shared grid (``grid_n`` even).
    grid_centre_lab : (x, y), optional
        Lab position [m] of the shared grid's centre pixel (default
        ``(0, 0)``; for a TiltedCarrier its ``(x0, y0)``, which it must equal
        if given).
    weights : sequence of complex, optional
        Complex amplitude per beam (default 1).  Each launched envelope has
        PEAK amplitude 1, so emitters of different waist or distance carry
        different powers; scale here when they must be power-matched.
    edge_amplitude_max : float
        Every emitter must fit the shared grid (border amplitude bar).

    Returns
    -------
    LaunchedBeam
        ``frame='common'``.  Several emitters on one carrier are several
        beams in one array: the chain and the traced element publish but do
        not enforce their beam-position check on such an object.
    """
    fn = 'register_launched_beams'
    beams = list(beams)
    if not beams:
        raise ValueError(f"{fn}: no beams given.")
    for i, b in enumerate(beams):
        if not isinstance(b, LaunchedBeam):
            raise TypeError(
                f"{fn}: beams[{i}] is a {type(b).__name__}, not a "
                f"LaunchedBeam.  Only launched beams carry the physical "
                f"description this function re-evaluates on the shared grid.")
    if weights is None:
        weights = [1.0] * len(beams)
    weights = [complex(w) for w in weights]
    if len(weights) != len(beams):
        raise ValueError(f"{fn}: {len(weights)} weights for {len(beams)} "
                         f"beams.")
    lam = beams[0].wavelength
    for i, b in enumerate(beams):
        if abs(b.wavelength - lam) > 1e-12 * lam:
            raise ValueError(
                f"{fn}: beams[{i}] has wavelength {b.wavelength!r}, beams[0] "
                f"{lam!r}; one carrier cannot be shared across wavelengths.")
    comps = []
    for b, wt in zip(beams, weights):
        for em, w_in in b._components:
            comps.append((em, complex(w_in) * wt))
    grid_n, dx = _check_grid(grid_n, dx, fn)
    edge_max = float(edge_amplitude_max)
    return _register(tuple(comps), common_carrier, grid_n, dx,
                     grid_centre_lab, edge_max, fn)


# ---------------------------------------------------------------------------
# Entry-point adapters (used by the chain and the traced element)
# ---------------------------------------------------------------------------
def _refuse_bare_envelope(fn, what='E_in'):
    raise TypeError(
        f"{fn}: {what} is a LaunchedBeam's envelope (a TrackingFrameEnvelope) "
        f"passed as a bare array.  That array is in the chain's "
        f"chief-ray-tracking frame with the carrier divided out; on its own "
        f"it has no frame, and paired with a hand-picked carrier (a scalar "
        f"radius, or the element's axis-centred grid) it describes a "
        f"different beam.  Pass the LaunchedBeam itself.  (To combine beams "
        f"use register_launched_beams; for a lab field beam.lab_field(...).)")


def _check_wavelength(beam, wavelength, fn):
    if wavelength is None:
        return
    if abs(float(wavelength) - beam.wavelength) > 1e-12 * beam.wavelength:
        raise ValueError(
            f"{fn}: wavelength={wavelength!r} but the LaunchedBeam was "
            f"launched at {beam.wavelength!r}.")


def _check_pitch(beam, dx, fn):
    if dx is not None and abs(float(dx) - beam.dx) > 1e-12 * beam.dx:
        raise ValueError(
            f"{fn}: dx={dx!r} but the LaunchedBeam's pitch is {beam.dx!r}.  "
            f"Omit dx: the beam carries its own.")


def field_array_of(E_in):
    """The array an entry point's 2-D field guard should inspect: a
    LaunchedBeam's envelope, or ``E_in`` itself."""
    return E_in._envelope if isinstance(E_in, LaunchedBeam) else E_in


def resolve_chain_input(E_in, dx, r_in, wavelength, fn):
    """Adapter for the chain: ``(envelope, dx, r_in, multi_beam)``.

    A :class:`LaunchedBeam` gives its envelope (tracking frame), pitch and
    carrier; ``r_in`` must then be omitted.  A bare
    :class:`TrackingFrameEnvelope` is refused.  A bare array is passed
    through (the compatibility path; its frame is checked by the chain's
    beam-position guard) and needs ``dx``.  ``multi_beam`` is True for a
    ``'common'`` frame object, whose beam-position check is not enforced."""
    if isinstance(E_in, LaunchedBeam):
        if r_in is not None:
            raise TypeError(
                f"{fn}: r_in given together with a LaunchedBeam.  The beam "
                f"carries its own carrier (beam.carrier); a second one would "
                f"re-frame its envelope.  Omit r_in.")
        _check_pitch(E_in, dx, fn)
        _check_wavelength(E_in, wavelength, fn)
        return (np.array(E_in._envelope), E_in.dx, E_in.carrier,
                E_in.frame == 'common')
    if isinstance(E_in, TrackingFrameEnvelope):
        _refuse_bare_envelope(fn)
    if dx is None:
        raise TypeError(
            f"{fn}: dx is required with a bare array (only a LaunchedBeam "
            f"carries its own pitch).")
    return E_in, dx, (np.inf if r_in is None else r_in), False


def resolve_element_input(E_in, dx, dy, carrier, origin, beam_centre,
                          wavelength, fn):
    """Adapter for :func:`apply_real_lens_traced`:
    ``(full_field, dx, carrier, multi_beam)``.

    A :class:`LaunchedBeam` is evaluated as its FULL lab field on the
    element's grid -- ``grid_n x grid_n`` at the beam's pitch, centred on
    ``origin`` (the optical axis by default) -- with the beam at its real
    position, and handed over with its own carrier (or, for several
    registered emitters, the shared one).  ``carrier``, ``beam_centre`` and
    a different ``dx`` / ``dy`` are refused with it."""
    if isinstance(E_in, LaunchedBeam):
        if carrier is not None:
            raise TypeError(
                f"{fn}: carrier given together with a LaunchedBeam.  The beam "
                f"carries its own carrier; omit carrier.")
        if beam_centre is not None:
            raise TypeError(
                f"{fn}: beam_centre given together with a LaunchedBeam; the "
                f"beam knows where it is.  Omit beam_centre.")
        _check_pitch(E_in, dx, fn)
        if dy is not None and abs(float(dy) - E_in.dx) > 1e-12 * E_in.dx:
            raise ValueError(f"{fn}: dy={dy!r} differs from the "
                             f"LaunchedBeam's pitch {E_in.dx!r}.")
        _check_wavelength(E_in, wavelength, fn)
        org = (0.0, 0.0) if origin is None else origin
        lab = E_in.lab_field(grid_centre_lab=org)
        if E_in.n_emitters == 1:
            car = E_in._components[0][0].carrier
        else:
            car = E_in.carrier
        return lab.field, E_in.dx, car, E_in.n_emitters > 1
    if isinstance(E_in, TrackingFrameEnvelope):
        _refuse_bare_envelope(fn)
    if dx is None:
        raise TypeError(
            f"{fn}: dx is required with a bare array (only a LaunchedBeam "
            f"carries its own pitch).")
    return E_in, dx, carrier, False
