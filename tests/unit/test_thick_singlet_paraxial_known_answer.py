"""A known answer for the exit field of a thick singlet that no lens engine
computes: a paraxial Gaussian beam through the element by the complex-q ABCD
law.

Fixture: a w = 61.4 um Gaussian at its waist through an f = 49.6 mm N-BK7
biconvex (R +-50 mm, 2 mm), field at the exit vertex plane, 1 um.  The
paraxial law is exact here to the order of the neglected aberration: the
fourth-order wavefront term over the beam (r about 2 w) is below 1e-6 waves,
and the angles stay below 0.02.  The q-law sign convention is checked
against the exact angular spectrum in free space (10 mm), where it agrees to
2e-5.

Measured (relative L2 with the best complex scale removed, i.e. piston and
amplitude scale free): split-step element 1.5e-5 on 64 x 8, 128 x 4 and
256 x 2 um; the traced element 1.1e-2 / 6.1e-2 / 8.5e-2 -- GROWING as the
grid is refined.  Its residual is not piston, tilt or defocus: it is a
pixel-scale phase ripple equal, to 3e-6 rad, to minus the edge-diffraction
ripple of the traced element's own plane-wave reference (the split-step
element run on a unit field over the full grid, clipped by the aperture,
whose phase is subtracted before the traced OPL is added).  The default
reference is now stop-free with a soft stop and a taper in a pad outside the
grid (4.8e-5 on 128 x 4 um) is an OPTION
(``lumenairy.override(traced_plane_wave_reference='soft_stop_pad')``); the
DEFAULT is still the released reference, which keeps the ripple -- a known
defect, pinned below with its cause.
"""
from __future__ import annotations

import numpy as np
import pytest

import lumenairy as la

LAM = 1e-6
K = 2 * np.pi / LAM
W = 61.44e-6


def _setup(n, dx):
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    R2 = X ** 2 + Y ** 2
    E0 = np.exp(-R2 / W ** 2).astype(complex)
    presc = la.make_singlet(R1=0.05, R2=-0.05, d=2e-3, glass='N-BK7',
                           aperture=0.8 * 64 * 8e-6)
    return R2, E0, presc


#: N-BK7 Sellmeier coefficients (Schott data sheet), wavelength in um --
#: the reference's index from literal numbers, not the library's own table
#: (a table error would otherwise move both sides).
_SELLMEIER_NBK7 = ((1.03961212, 0.00600069867), (0.231792344, 0.0200179144),
                   (1.01046945, 103.560653))


def _n_bk7(lam_m):
    l2 = (lam_m * 1e6) ** 2
    return float(np.sqrt(1.0 + sum(b * l2 / (l2 - c)
                                   for b, c in _SELLMEIER_NBK7)))


def _abcd_singlet(R1, R2, d, n):
    """Thick-lens ABCD from the surfaces (air - glass - air), written out."""
    r1 = np.array([[1.0, 0.0], [-(n - 1.0) / R1, 1.0]])
    t = np.array([[1.0, d / n], [0.0, 1.0]])
    r2 = np.array([[1.0, 0.0], [-(1.0 - n) / R2, 1.0]])
    return r2 @ t @ r1


def test_the_reference_index_matches_the_library_table():
    assert abs(_n_bk7(LAM) - float(np.real(la.get_glass_index('N-BK7', LAM)))
               ) < 1e-6


def _q_law(R2, A, B, C, D):
    zR = np.pi * W ** 2 / LAM
    q1 = -1j * zR
    q2 = (A * q1 + B) / (C * q1 + D)
    return (1.0 / (A + B / q1)) * np.exp(1j * K * R2 / (2 * q2))


def _rel_s(p, q):
    c = np.vdot(q, p) / np.vdot(q, q)
    return float(np.linalg.norm(p - c * q) / np.linalg.norm(c * q))


def _known(n, dx):
    R2, E0, presc = _setup(n, dx)
    M = _abcd_singlet(0.05, -0.05, 2e-3, _n_bk7(LAM))
    return E0, presc, _q_law(R2, float(M[0, 0]), float(M[0, 1]),
                             float(M[1, 0]), float(M[1, 1]))


def test_the_q_law_convention_matches_exact_free_space():
    R2, E0, _ = _setup(128, 4e-6)
    z = 10e-3
    ref = np.asarray(la.angular_spectrum_propagate(E0, z, LAM, 4e-6))
    assert _rel_s(_q_law(R2, 1.0, z, 0.0, 1.0), ref) < 1e-4


@pytest.mark.parametrize('n,dx', [(64, 8e-6), (128, 4e-6)])
def test_split_step_element_matches_the_known_answer(n, dx):
    E0, presc, Kf = _known(n, dx)
    out = np.asarray(la.apply_real_lens(E0, prescription=presc,
                                        wavelength=LAM, dx=dx))
    assert _rel_s(out, Kf) < 1e-4                  # measured 1.5e-5


def test_traced_element_matches_the_known_answer_on_a_refined_grid():
    """The stop-free plane-wave reference OPTION (soft stop, taper in a pad
    outside the grid) leaves no edge ripple: 4.8e-5 measured on 128 x 4 um,
    where the released reference left 6.1e-2."""
    E0, presc, Kf = _known(128, 4e-6)
    with la.override(traced_plane_wave_reference='soft_stop_pad'):
        out = np.asarray(la.apply_real_lens_traced(
            E0, prescription=presc, wavelength=LAM, dx=4e-6, ray_subsample=1))
        rec = (la.last_numerics_fingerprint() or {}).get('resolved', {})
    assert _rel_s(out, Kf) < 1e-4                  # measured 4.8e-5
    assert rec['traced_plane_wave_reference']['window'] == 'soft_stop_pad'


@pytest.mark.xfail(
    strict=True, raises=AssertionError,
    reason='the traced element at its DEFAULT plane-wave reference (the '
           'released one, run through the stops) subtracts the stop\'s edge-'
           'diffraction ripple from every field: 6.1e-2 relative L2 off the '
           'complex-q known answer on 128 x 4 um (1.1e-2 / 8.5e-2 on 64 x 8 / '
           '256 x 2 um), where the split-step element is at 1.5e-5.  The '
           'stop-free option leaves 4.8e-5.  Reproducer: this test')
def test_traced_element_default_matches_the_known_answer():
    E0, presc, Kf = _known(128, 4e-6)
    out = np.asarray(la.apply_real_lens_traced(
        E0, prescription=presc, wavelength=LAM, dx=4e-6, ray_subsample=1))
    assert _rel_s(out, Kf) < 1e-3


def test_traced_residual_is_its_reference_ripple():
    """The cause, pinned on the released reference (still reachable through
    the override): the traced residual against the known answer is minus the
    phase ripple of its plane-wave reference."""
    n, dx = 128, 4e-6
    R2, _, _ = _setup(n, dx)
    E0, presc, Kf = _known(n, dx)
    with la.override(traced_plane_wave_reference='legacy'):
        out = np.asarray(la.apply_real_lens_traced(
            E0, prescription=presc, wavelength=LAM, dx=dx, ray_subsample=1))
    ref = np.angle(np.asarray(la.apply_real_lens(
        np.ones((n, n), complex), prescription=presc, wavelength=LAM,
        dx=dx)))
    m = np.abs(Kf) > 1e-2 * np.abs(Kf).max()
    wg = np.abs(Kf[m]) ** 2
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)

    def detrend(ph):
        ph = ph[m]
        ph = np.angle(np.exp(1j * (ph - np.angle(np.sum(wg * np.exp(1j * ph))))))
        A = np.stack([np.ones_like(ph), X[m], Y[m], R2[m], R2[m] ** 2], 1)
        sw = np.sqrt(wg)
        c = np.linalg.lstsq(A * sw[:, None], ph * sw, rcond=None)[0]
        return ph - A @ c
    rt = detrend(np.angle(out * np.conj(Kf)))
    rr = detrend(ref)
    rms = lambda v: float(np.sqrt(np.sum(wg * v ** 2) / np.sum(wg)))  # noqa: E731
    assert rms(rt) > 1e-2                              # the defect is there
    assert rms(rt + rr) < 1e-4                         # measured 2.8e-6
