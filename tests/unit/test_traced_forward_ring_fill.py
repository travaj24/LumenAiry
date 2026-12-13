"""The FORWARD Newton path's ring fill (2026-12-05).

``apply_real_lens_traced`` with a hard-masked concentric fit disc
(``fit_radius_beam_factor``, the chain's 2.0) fits its polynomial forward map
on the rays launched inside the disc but Newton-inverts it at every exit pixel
the traced rays reach.  Beyond the disc's image that is an extrapolation, and
with the niche-C6 stationary-phase launch engaged (a real singlet's output
engages it) Newton stops converging there; the unconverged pixels kept their
last iterate, whose entrance point carries the beam's own amplitude -- a ghost
ring.  The inverse-characteristic path already filled that band from the
traced map (audit D1); the forward path -- every ``ray_subsample=1`` call and
the carrier chain's ordinary legs (``inverse_map=False``) -- now does too.

Fixture: the plate of a two-group chain, i.e. an f = 8 mm N-BK7 singlet
(exact ``apply_real_lens``), a 2 mm angular-spectrum gap, and a 3.2 mm N-BK7
plate through the traced element with the chain's leg kwargs.  Exact
reference: the angular spectrum in glass of the same gap field.  Scored on the
complex field and on the |E| PROFILE (not on power).

Measured (N = 1536, ray_subsample 4, inverse_map=False):

    arm                      field     max ||E|-|E_ref||     radial |E|
                             error     beyond 1.5 w / peak   profile / peak
    ring fill (shipped)      3.47e-03  1.18e-03              7.2e-04
    ring fill off            1.23e-01  3.41  (the ghost)     1.50e-02
    inverse map (reference)  2.88e-03  1.18e-03              7.2e-04
"""
import warnings

import numpy as np
import pytest

import lumenairy as la
import lumenairy.elements._lens_traced as LT

LAM = 1.31e-6
N = 1536
CARRIER = -5.653e-3


@pytest.fixture(scope='module')
def plate_case():
    nb = float(la.get_glass_index('N-BK7', LAM))
    R = 2 * (nb - 1) * 8e-3
    lens = la.make_singlet(R, -R, 2e-3, 'N-BK7', aperture=4e-3)
    plate = la.make_singlet(np.inf, np.inf, 3.2e-3, 'N-BK7', aperture=4e-3)
    dx = 4e-3 / N
    x = (np.arange(N) - N // 2) * dx
    r2 = x[None, :] ** 2 + x[:, None] ** 2
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        El = np.asarray(la.apply_real_lens(
            np.exp(-r2 / 0.8e-3 ** 2).astype(complex), prescription=lens,
            wavelength=LAM, dx=dx, surface_model='tangent_facet',
            on_screen_obliquity='silent'))
        Eg = np.asarray(la.angular_spectrum_propagate(El, 2e-3, LAM, dx))
        Es = np.asarray(la.angular_spectrum_propagate(Eg, 3.2e-3, LAM / nb,
                                                      dx))
    I = np.abs(Eg) ** 2
    w_in = float(np.sqrt(2 * np.sum(r2 * I) / np.sum(I)))
    return plate, dx, Eg, Es, np.sqrt(r2), w_in


def _run(plate_case, **kw):
    plate, dx, Eg, _Es, _rr, _w = plate_case
    diag = {}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        Eo = np.asarray(la.apply_real_lens_traced(
            Eg, prescription=plate, wavelength=LAM, dx=dx, carrier=CARRIER,
            ray_subsample=4, n_workers=1, amplitude_model='ray_density',
            preserve_input_phase='remap', fit_radius_beam_factor=2.0,
            remap_sampling='full', _remap_launch_out=diag, **kw))
    return Eo, diag


def _scores(Eo, plate_case):
    _p, _dx, _Eg, Es, rr, w_in = plate_case
    c = np.vdot(Eo, Es) / np.vdot(Eo, Eo)
    err = float(np.linalg.norm(c * Eo - Es) / np.linalg.norm(Es))
    pk = float(np.abs(Es).max())
    off = rr > 1.5 * w_in
    ghost = float(np.max(np.abs(np.abs(c * Eo[off]) - np.abs(Es[off]))) / pk)
    # radial |E| profile (azimuthal mean in 20 um annuli out to 1.3 mm)
    edges = np.arange(0.0, 1.3e-3, 20e-6)
    ia = np.digitize(rr.ravel(), edges)
    prof = np.array([np.abs(c * Eo).ravel()[ia == i].mean()
                     for i in range(1, edges.size)])
    pref = np.array([np.abs(Es).ravel()[ia == i].mean()
                     for i in range(1, edges.size)])
    prof_err = float(np.max(np.abs(prof - pref)) / pk)
    return err, ghost, prof_err


@pytest.fixture(scope='module')
def shipped(plate_case):
    return _run(plate_case, inverse_map=False)


def test_forward_ring_matches_the_exact_slab(plate_case, shipped):
    """The shipped forward path lands on the exact slab, field AND profile.
    Bars ~1.7-4x the measured values (3.47e-3 / 1.18e-3 / 7.2e-4)."""
    Eo, diag = shipped
    assert diag['forward_ring']['engaged']
    assert diag['forward_ring']['n_filled'] > 0
    err, ghost, prof_err = _scores(Eo, plate_case)
    assert err < 6e-3, err
    assert ghost < 3e-3, ghost
    assert prof_err < 3e-3, prof_err


def test_forward_ring_agrees_with_the_inverse_map(plate_case, shipped):
    """One physics, two sources: the forward path with its ring and the
    inverse-characteristic path (which fills the same band from the same
    traced map) return the same exit field to the polynomial-vs-model
    difference inside the disc (measured 3.5e-3 of the field; bar 2x)."""
    Eo, _ = shipped
    Ei, _ = _run(plate_case)
    c = np.vdot(Eo, Ei) / np.vdot(Eo, Eo)
    rel = float(np.linalg.norm(c * Eo - Ei) / np.linalg.norm(Ei))
    assert rel < 7e-3, rel


def test_without_the_ring_the_ghost_returns(plate_case, monkeypatch):
    """Fail-before: REMAP_FORWARD_RING_FILL=False restores the extrapolated
    forward Newton, and the ghost ring (3.4x the true peak) with it."""
    monkeypatch.setattr(LT, 'REMAP_FORWARD_RING_FILL', False)
    Eo, diag = _run(plate_case, inverse_map=False)
    assert not diag['forward_ring']['engaged']
    err, ghost, _ = _scores(Eo, plate_case)
    assert err > 0.08, err
    assert ghost > 1.0, ghost


def _fake_cupy():
    """A NumPy-backed stand-in for the CuPy module: every numpy attribute,
    plus ``asnumpy``.  It is a DIFFERENT object from numpy, so the element's
    ``_newton_xp is np`` tests take their GPU branches -- which is all this
    test needs.  NO REAL GPU RUNS HERE."""
    import types
    ns = types.SimpleNamespace(**{k: getattr(np, k) for k in dir(np)
                                  if not k.startswith('__')})
    ns.asnumpy = np.asarray
    return ns


def test_forward_ring_is_applied_on_the_gpu_newton_path(plate_case,
                                                        monkeypatch):
    """use_gpu=True puts the Newton on the device and switches the inverse
    map off, so the forward path decides the field.  The ring is solved on
    the HOST from the traced-map spline either way; it used to be gated on
    the Newton backend (review 2026-12-05).  Backend identity is mocked (see
    ``_fake_cupy``): NO REAL GPU RUN.

    What the GPU path can run: ``remap`` needs ``ray_density`` and
    ``ray_density`` is CPU-only, so the ghost this fill removes cannot arise
    there (asserted below: the combination raises).  On the configurations it
    does run (preserve_input_phase=True, 'screen' amplitude) the ring now
    engages and places pixels; measured GPU vs CPU 3.7e-4 (field rel L2),
    the same with or without the ring, because the ring band carries almost
    no amplitude on that model."""
    plate, dx, Eg, _Es, _rr, _w = plate_case
    kw = dict(prescription=plate, wavelength=LAM, dx=dx, carrier=CARRIER,
              ray_subsample=4, n_workers=1, preserve_input_phase=True,
              fit_radius_beam_factor=2.0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        cpu = np.asarray(la.apply_real_lens_traced(Eg, **kw))
    monkeypatch.setattr(LT, 'CUPY_AVAILABLE', True)
    monkeypatch.setattr(LT, 'cp', _fake_cupy())
    d = {}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        gpu = np.asarray(la.apply_real_lens_traced(Eg, use_gpu=True,
                                                   _remap_launch_out=d, **kw))
    assert d['forward_ring']['engaged']
    assert d['forward_ring']['n_filled'] > 0
    c = np.vdot(gpu, cpu) / np.vdot(gpu, gpu)
    rel = float(np.linalg.norm(c * gpu - cpu) / np.linalg.norm(cpu))
    assert rel < 1e-3, rel
    with pytest.raises(ValueError, match='CPU path'):
        la.apply_real_lens_traced(Eg, use_gpu=True,
                                  amplitude_model='ray_density',
                                  **dict(kw, preserve_input_phase=True))
