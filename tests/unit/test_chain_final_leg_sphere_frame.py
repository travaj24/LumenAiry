"""propagate_traced_carrier_chain: the plain final leg after a FAST group
(2026-12-05, found by the invariants review).

The chain stores its envelope against the EXACT sphere; before the final leg
it converted it back to a parabola, which made the leg the Fresnel
propagation of the full field -- paraxial in the carrier's own angles.  After
an f = 8 mm singlet (f/5, exit NA 0.14) the chain was 0.12 off the exact
composition after 2 mm and 0.31 after 6.2 mm (a defocus-like phase), at every
pitch, transport and gap_kernel.  The leg is now carried in the sphere frame
(the stored envelope transported by the co-moving step, the parabola
conversion at the output), as the chain's gap legs already were.

Reference: the element (tangent_facet, fine 1.95 um grid) carried by the
exact angular spectrum onto the chain's own output lattice.  Measured
(N = 1024): 2 mm 1.24e-1 -> 1.07e-2; 6.2 mm 3.1e-1 -> 2.4e-2.
See validation/probe_fastpath_field_curvature/free_leg_sphere_frame.py and
chain_free_leg_fast.py.
"""
import warnings

import numpy as np
import pytest

import lumenairy as la
import lumenairy.propagators.carrier as C

LAM = 1.31e-6


def _gauss(N, dx, w):
    x = (np.arange(N) - N // 2) * dx
    return (np.exp(-(x[None, :] ** 2 + x[:, None] ** 2) / w ** 2)).astype(complex)


def _lens():
    nb = float(la.get_glass_index('N-BK7', LAM))
    R = 2 * (nb - 1) * 8e-3
    return la.make_singlet(R, -R, 2e-3, 'N-BK7', aperture=4e-3)


@pytest.fixture(scope='module')
def element_field():
    Nr, dr = 2048, 4.0e-3 / 2048
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        Eb = np.asarray(la.apply_real_lens(
            _gauss(Nr, dr, 0.8e-3), prescription=_lens(), wavelength=LAM, dx=dr,
            surface_model='tangent_facet', carrier=la.TiltedCarrier(np.inf, 0.0, 0.0),
            on_screen_obliquity='silent'))
    return Eb, dr


def _err(N, fd, element_field, sphere=True):
    dx = 4.0e-3 / N
    old = C.CHAIN_FINAL_LEG_SPHERE_FRAME
    C.CHAIN_FINAL_LEG_SPHERE_FRAME = sphere
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            r = la.propagate_traced_carrier_chain(
                _gauss(N, dx, 0.8e-3), [{'prescription': _lens(), 'gap_before': 0.0}],
                LAM, dx, final_distance=fd, n_workers=1)
    finally:
        C.CHAIN_FINAL_LEG_SPHERE_FRAME = old
    F = np.asarray(r.field)
    Eb, dr = element_field
    ref = np.asarray(la.angular_spectrum_propagate_mft(Eb, fd, LAM, dr, r.dx, F.shape[0],
                                                       bandlimit=False))
    c = np.vdot(ref, F) / np.vdot(ref, ref)
    return float(np.linalg.norm(F - c * ref) / np.linalg.norm(F))


@pytest.mark.parametrize('N', [1024, 2048])   # 512 (7.8 um) under-samples the f/5 exit wavefront itself
@pytest.mark.parametrize('fd,bar', [(2e-3, 2.5e-2), (6.2e-3, 4e-2)])
def test_final_leg_matches_the_exact_composition(N, fd, bar, element_field):
    e = _err(N, fd, element_field)
    assert e < bar, e                      # parabola frame: 0.12 / 0.31


def test_the_parabola_frame_was_the_defect(element_field):
    assert _err(1024, 2e-3, element_field, sphere=False) > 0.08
