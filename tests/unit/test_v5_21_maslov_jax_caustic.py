"""apply_real_lens_maslov_jax caustic-phase fix (v5.21).

The differentiable Maslov phase-screen previously counted ``det(J)`` sign flips
along a radial scan, which could not see an axial focus and missed even-
multiplicity caustics (both eigenvalues flip -> det unchanged) -- so the output
was wrong by pi past an axial point focus.  It now uses the Morse / Maslov index
at the pixel (number of negative eigenvalues of the forward ray-map Jacobian J):
index 2 past an axial focus (-> -pi Gouy shift), index 1 past an off-axis fold.
"""
import numpy as np
import pytest


# The complex resampler's verdict on the Maslov input read of a lens wider than
# the sub-millimetre grid (its targets lie past the grid): site and cause.
_OUTSIDE = (r'^apply_real_lens_maslov \(input read\): the complex residual is under-resolved'
            r'(?s:.*)Most of it is OUTSIDE THE SAMPLED FIELD')


def _jax_ok():
    try:
        import jax  # noqa: F401
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _jax_ok(), reason='jax not installed')
def test_maslov_jax_applies_minus_pi_past_axial_focus():
    """The Maslov phase screen equals the plain traced screen times
    ``exp(-i pi/2 * n_neg)``: identical before focus (n_neg=0), and negated
    (n_neg=2 -> factor -1, the -pi Gouy shift) past an axial focus."""
    import jax
    jax.config.update('jax_enable_x64', True)
    from lumenairy.backend.array import to_numpy
    from lumenairy.elements._lens_jax import (
        apply_real_lens_maslov_jax,
        apply_real_lens_traced_jax,
    )
    lam = 0.633e-6

    def _singlet(det):
        # 3-surface: plano-convex N-BK7 (f ~ 48.5 mm) + a flat detector plane a
        # distance ``det`` past the lens, so the forward map propagates through
        # focus (trace applies the gap to the detector surface).
        return {'aperture_diameter': 8e-3, 'surfaces': [
            {'radius': 25e-3, 'glass_before': 'air', 'glass_after': 'N-BK7'},
            {'radius': float('inf'), 'glass_before': 'N-BK7',
             'glass_after': 'air'},
            {'radius': float('inf'), 'glass_before': 'air',
             'glass_after': 'air'}],
            'thicknesses': [3e-3, det, 0.0]}
    N, dx = 96, 5e-6
    xs = (np.arange(N) - N // 2) * dx
    X, Y = np.meshgrid(xs, xs)
    E = np.exp(-(X ** 2 + Y ** 2) / (2.5e-3) ** 2).astype(np.complex128)

    def _ratio(det):
        Fm = to_numpy(apply_real_lens_maslov_jax(
            E, prescription=_singlet(det), wavelength=lam, dx=dx))
        Ft = to_numpy(apply_real_lens_traced_jax(
            E, prescription=_singlet(det), wavelength=lam, dx=dx))
        m = np.abs(Ft) > 0.2 * np.abs(Ft).max()
        return np.mean(Fm[m] / Ft[m])

    r_before = _ratio(30e-3)     # before focus: no caustic
    r_past = _ratio(70e-3)       # past focus: both eigenvalues flipped
    assert abs(r_before - 1.0) < 1e-3
    assert abs(r_past - (-1.0)) < 1e-3       # the -pi Maslov/Gouy shift


@pytest.mark.skipif(not _jax_ok(), reason='jax not installed')
def test_maslov_jax_still_differentiable():
    """The caustic-phase fix keeps the propagator jax.grad / jit friendly."""
    import jax
    import jax.numpy as jnp
    jax.config.update('jax_enable_x64', True)
    from lumenairy.elements._lens_jax import apply_real_lens_maslov_jax
    lam = 0.633e-6
    presc = {'aperture_diameter': 8e-3, 'surfaces': [
        {'radius': 25e-3, 'glass_before': 'air', 'glass_after': 'N-BK7'},
        {'radius': float('inf'), 'glass_before': 'N-BK7', 'glass_after': 'air'},
        {'radius': float('inf'), 'glass_before': 'air', 'glass_after': 'air'}],
        'thicknesses': [3e-3, 70e-3, 0.0]}
    N, dx = 64, 6e-6
    xs = (np.arange(N) - N // 2) * dx
    X, Y = np.meshgrid(xs, xs)
    E = jnp.asarray(np.exp(-(X ** 2 + Y ** 2) / (2.0e-3) ** 2)
                    .astype(np.complex128))

    def loss(a):
        F = apply_real_lens_maslov_jax(a * E, prescription=presc,
                                       wavelength=lam, dx=dx)
        return jnp.sum(jnp.abs(F) ** 2)

    g = float(jax.grad(loss)(1.0))
    assert np.isfinite(g) and g != 0.0


# v5.32.1 marker inversion (AUDIT_CI_TEST_TIME_2026_08_03 §4/chunk 6): this
# file's THREE pure-NumPy tests are 174.6 s of its 190 s; the jax tests its
# name advertises are the cheap ones (6.9 + 3.5 s).  Nothing here was marked,
# so the heavy 92% ran on the 4-Python fast gate.  The claims are byte-identity
# / equivalence of NumPy integration paths -- not Python-version-sensitive --
# which is exactly what the single-Python slow gate exists for.
@pytest.mark.slow
def test_maslov_integration_method_auto_matches_and_is_fast():
    """integration_method='auto' resolves to the concrete integrator from the
    chart's v2-oscillation count and is byte-identical to it: uniform
    'quadrature' when well-resolved (low-NA), an asymptotic evaluator when
    uniform quadrature would over-run its sample cap (high-NA oscillatory).
    This holds when the concrete calls get the same chart (``input_na``
    stated) and output sampling, and 'auto' stays in the automatic count range
    (``n_v2_auto_cap`` at the automatic limit, 256): a raised count, or the
    kernel-sized chart of an automatic count, is a call no concrete method
    at its own defaults makes.

    v5.46 (audit S2): the asymptotic arm is now ``'stationary_phase'``, not
    ``'local_quadrature'``.  Measured on an f = 6 mm N-BK7 biconvex at its
    exit plane against a converged uniform quadrature (n_v2 = 320,
    self-converged to 8.5e-04 at 256): ``stationary_phase`` relL2 0.84 vs
    ``local_quadrature`` 2.58 at its shipped defaults.  The oscillation
    estimate that picks between them also changed, from the coefficient sum
    to the TOTAL VARIATION ``sum |c_k| * max(k3, k4)`` (up to 2.47x larger),
    so the low-NA fixture may now resolve differently too -- which is why
    this test checks byte-identity against one of the THREE concrete
    methods rather than naming the arm.
    """
    from lumenairy.elements.lenses_maslov import apply_real_lens_maslov
    lam = 0.633e-6

    def _singlet(back, ap):
        return {'aperture_diameter': ap, 'surfaces': [
            {'radius': 25e-3, 'glass_before': 'air', 'glass_after': 'N-BK7'},
            {'radius': float('inf'), 'glass_before': 'N-BK7',
             'glass_after': 'air'}], 'thicknesses': [3e-3, back]}
    N, dx = 64, 4e-6
    xs = (np.arange(N) - N // 2) * dx
    X, Y = np.meshgrid(xs, xs)
    # a beam dark at the grid edge: w 50 um on the 0.256 mm grid (edge 1.4e-3 of peak); the
    # former w 2 mm filled it (edge 0.996), where stationary phase quantises the hard edge
    E = np.exp(-(X ** 2 + Y ** 2) / (0.05e-3) ** 2).astype(np.complex128)
    # The chart is stated as the field-sized one (the element's own
    # statistic, bit for bit) and 'auto' is kept to the automatic count range
    # (n_v2_auto_cap=256): the subject is that 'auto' IS one concrete method,
    # and with the default kernel-sized chart and raise this pair of calls
    # took 726 s instead of under a minute (measured).
    from lumenairy.elements.lenses_maslov import _measured_input_na
    # The output sampling is stated too: the automatic one applies to the
    # uniform quadrature only, so 'auto' resolving to an asymptotic
    # evaluator would otherwise run on a coarser grid than that evaluator
    # called by name.
    same = dict(wavelength=lam, dx=dx, output_subsample=1,
                input_na=_measured_input_na(E, lam, dx, dx, N)[0])
    for ap, back in [(3e-3, 40e-3), (10e-3, 48e-3)]:
        Fa = apply_real_lens_maslov(E, prescription=_singlet(back, ap),
                                    integration_method='auto',
                                    n_v2_auto_cap=256, **same)
        Fq = apply_real_lens_maslov(E, prescription=_singlet(back, ap),
                                    integration_method='quadrature', **same)
        Fl = apply_real_lens_maslov(E, prescription=_singlet(back, ap),
                                    integration_method='local_quadrature',
                                    **same)
        Fs = apply_real_lens_maslov(E, prescription=_singlet(back, ap),
                                    integration_method='stationary_phase',
                                    **same)
        # auto must be byte-identical to exactly one concrete method
        deltas = {'quadrature': float(np.max(np.abs(Fa - Fq))),
                  'local_quadrature': float(np.max(np.abs(Fa - Fl))),
                  'stationary_phase': float(np.max(np.abs(Fa - Fs)))}
        assert min(deltas.values()) < 1e-12, (
            f'ap={ap}: auto matched no concrete integrator byte-for-byte; '
            f'max |dE| per method = {deltas}')


def _folded_rx(mirror_R):
    """Plano-convex lens, fold mirror, then a 2 mm N-BK7 window.

    RE-RECORDED (no power rescaling by default, conventions audit item 9).
    The leg after the fold used to be ONE air/air flat dummy surface.  A
    Maslov call on that identity leg returns essentially nothing -- MEASURED
    raw power 1.7e-19 against 5.8e+03 entering it (P/Pin 2.9e-23; strict
    expected failure ``test_maslov_identity_leg_keeps_its_power`` in
    test_maslov_no_rescale_default.py) -- and the old default
    ``normalize_output='power'`` scaled that residue back up by ~1e11, which
    is the only reason the curved-vs-flat assertion below ever saw a
    difference above 1e-2 (raw: 9.1e-12).  The window makes the last leg a
    real refracting leg, so the test checks the fold plumbing on fields that
    mean something: raw P/Pin after the three legs 0.938 / 0.918 / 0.904
    (flat fold; the 0.4 mm grid clips the 2 mm beam), fold_split vs the manual
    chain max|dE| = 0 exactly, curved vs flat fold max|dE| = 2.17 (0.85 of
    max|E|)."""
    d_in, d_out = 20e-3, 15e-3
    elements = [
        {'element_type': 'surface', 'radius': 50e-3, 'conic': 0.,
         'glass_before': 'air', 'glass_after': 'N-BK7'},
        {'element_type': 'surface', 'radius': float('inf'), 'conic': 0.,
         'glass_before': 'N-BK7', 'glass_after': 'air'},
        {'element_type': 'mirror', 'radius': mirror_R, 'conic': 0.},
        {'element_type': 'surface', 'radius': float('inf'), 'conic': 0.,
         'glass_before': 'air', 'glass_after': 'N-BK7'},
        {'element_type': 'surface', 'radius': float('inf'), 'conic': 0.,
         'glass_before': 'N-BK7', 'glass_after': 'air'}]
    return {'elements': elements,
            'surfaces': [e for e in elements if e['element_type'] == 'surface'],
            'thicknesses': [3e-3, d_in + d_out, 2e-3],
            'all_thicknesses': [3e-3, d_in, d_out, 2e-3],
            'aperture_diameter': 8e-3, 'name': 'f'}


@pytest.mark.slow            # v5.32.1: see the marker-inversion note above
def test_maslov_fold_split_matches_manual_chain():
    """apply_real_lens_maslov(fold_split=True) on a folded prescription equals
    the documented manual pattern (split_prescription_at_mirrors + alternate
    Maslov per refractive leg with free-space + apply_mirror per fold), and a
    curved fold applies the R/2 focus (differs from a flat fold)."""
    from lumenairy.elements.elements import apply_mirror
    from lumenairy.elements.lenses_maslov import apply_real_lens_maslov
    from lumenairy.io.prescriptions_transforms import (
        split_prescription_at_mirrors,
    )
    from lumenairy.propagators.asm import angular_spectrum_propagate
    lam = 0.633e-6
    N, dx = 80, 5e-6
    xs = (np.arange(N) - N // 2) * dx
    X, Y = np.meshgrid(xs, xs)
    E = np.exp(-(X ** 2 + Y ** 2) / (2.0e-3) ** 2).astype(np.complex128)
    # the subject is the fold plumbing; the grid's outside charge only warns
    kw = dict(wavelength=lam, dx=dx, integration_method='auto', on_resample='warn')

    folded = _folded_rx(float('inf'))
    with pytest.warns(RuntimeWarning, match=_OUTSIDE):
        Ff = apply_real_lens_maslov(E, prescription=folded, fold_split=True, **kw)
    assert np.isfinite(Ff).all()
    # manual documented chain, same method
    Em = E
    for lg in split_prescription_at_mirrors(folded):
        if lg['kind'] == 'refractive':
            with pytest.warns(RuntimeWarning, match=_OUTSIDE):
                Em = apply_real_lens_maslov(Em, prescription=lg['prescription'], **kw)
        else:
            m = lg['element']
            Em = angular_spectrum_propagate(Em, lg['distance_in'], lam, dx)
            Em = apply_mirror(Em, wavelength=lam, dx=dx, radius=m.get('radius'),
                              conic=0., aperture_diameter=None)
            Em = angular_spectrum_propagate(Em, lg['distance_out'], lam, dx)
    assert np.max(np.abs(Ff - Em)) < 1e-12          # faithful to the pattern
    # a curved fold (R=-100mm, f=50mm) applies the mirror focus
    with pytest.warns(RuntimeWarning, match=_OUTSIDE):
        Fc = apply_real_lens_maslov(E, prescription=_folded_rx(-100e-3),
                                    fold_split=True, **kw)
    assert np.isfinite(Fc).all()
    assert np.max(np.abs(Fc - Ff)) > 1e-2           # focus phase changed it


@pytest.mark.slow            # v5.32.1: see the marker-inversion note above
def test_maslov_fold_split_noop_on_unfolded():
    """fold_split=True reduces to the single-call path on a prescription with
    no fold (byte-identical to fold_split=False)."""
    from lumenairy.elements.lenses_maslov import apply_real_lens_maslov
    presc = {'aperture_diameter': 8e-3, 'surfaces': [
        {'radius': 50e-3, 'glass_before': 'air', 'glass_after': 'N-BK7'},
        {'radius': float('inf'), 'glass_before': 'N-BK7', 'glass_after': 'air'}],
        'thicknesses': [3e-3, 40e-3]}
    N, dx = 64, 5e-6
    xs = (np.arange(N) - N // 2) * dx
    X, Y = np.meshgrid(xs, xs)
    E = np.exp(-(X ** 2 + Y ** 2) / (1.8e-3) ** 2).astype(np.complex128)
    # the subject is the no-op; the grid's outside charge only warns
    with pytest.warns(RuntimeWarning, match=_OUTSIDE):
        F0 = apply_real_lens_maslov(E, prescription=presc, wavelength=0.633e-6,
                                    dx=dx, fold_split=False, on_resample='warn')
        F1 = apply_real_lens_maslov(E, prescription=presc, wavelength=0.633e-6,
                                    dx=dx, fold_split=True, on_resample='warn')
    assert np.array_equal(F0, F1)


def test_maslov_vector_polarization():
    """apply_real_lens_maslov_vector applies the base-ray Fresnel Jones (reusing
    the GBD polarization ray tracing) then propagates each mixed component with
    the caustic-safe scalar Maslov: an x-polarized beam through a singlet stays
    x-polarized (cross-pol at the symmetry floor) and carries the two-surface
    Fresnel transmission T1*T2."""
    from lumenairy.elements.lenses_maslov import (
        apply_real_lens_maslov,
        apply_real_lens_maslov_vector,
    )
    lam = 0.633e-6
    singlet = {'aperture_diameter': 10e-3, 'surfaces': [
        {'radius': 50e-3, 'glass_before': 'air', 'glass_after': 'N-BK7'},
        {'radius': -50e-3, 'glass_before': 'N-BK7', 'glass_after': 'air'}],
        'thicknesses': [4e-3, 45e-3]}
    N, dx = 72, 6e-6
    xs = (np.arange(N) - N // 2) * dx
    X, Y = np.meshgrid(xs, xs)
    E0 = np.exp(-(X ** 2 + Y ** 2) / (2.0e-3) ** 2).astype(np.complex128)
    Evec = np.stack([E0, np.zeros_like(E0)])       # x-polarized
    # the subject is the Jones transfer; the grid's outside charge only warns
    with pytest.warns(RuntimeWarning, match=_OUTSIDE):
        out = apply_real_lens_maslov_vector(
            Evec, prescription=singlet, wavelength=lam, dx=dx,
            integration_method='auto', on_resample='warn')
    assert out.shape == (2, N, N) and np.isfinite(out).all()
    Px = float(np.sum(np.abs(out[0]) ** 2))
    Py = float(np.sum(np.abs(out[1]) ** 2))
    assert Py < 1e-6 * Px                          # cross-pol at symmetry floor
    with pytest.warns(RuntimeWarning, match=_OUTSIDE):
        scal = apply_real_lens_maslov(E0, prescription=singlet, wavelength=lam,
                                      dx=dx, integration_method='auto', on_resample='warn')
    ng = 1.515
    T1 = ng * (2.0 / (1.0 + ng)) ** 2
    T2 = (1.0 / ng) * (2.0 * ng / (ng + 1.0)) ** 2
    assert abs(Px / float(np.sum(np.abs(scal) ** 2)) - T1 * T2) < 5e-3
