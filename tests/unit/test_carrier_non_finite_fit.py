"""A non-finite sample in a field given to any public carrier entry is
refused, with its index, before anything reads the field; the private
reductions read NaN for such a field (0 only for a dark one).

THE DEFECT.  The curvature fit reduces the field to two moments; one NaN or
inf sample anywhere (here in the dark tail, at about 1e-8 of the peak
intensity) made both non-finite, and the fit read that as "no curvature":
``carrier_referenced_fit_radius`` returned ``+inf`` (both forms) for a beam
whose radius is -50 mm, and ``carrier_referenced_aperture(refit_carrier=True)``
kept the old carrier as if the residual were flat.  Measured on the released
code; now both refuse through the library's one non-finite guard
(``lumenairy._guards.refuse_non_finite``), naming the count and the first
index, and the private fit returns NaN (not computable) rather than 0.0.

THE SAME PATTERN ELSEWHERE.  Every other public entry that takes a field
returned a non-finite result without a word (propagate_carrier_referenced,
reconstruct / envelope, the aperture without a refit, the three focus
readouts); the multi-congruence chain refused only inside its per-congruence
chain call, under that function's name.  The chain-entry congruence
statistics read (0, 0, 0, 0) -- "one clean on-axis beam" -- for a field with
one NaN in its dark tail, and the envelope mean direction read (0, 0).
"""
import numpy as np
import pytest

import lumenairy as la
from lumenairy.propagators import carrier as C

LAM = 1e-6
K = 2 * np.pi / LAM
N, DX = 128, 3e-6


def _field():
    x = (np.arange(N) - N / 2) * DX
    X, Y = np.meshgrid(x, x)
    return (np.exp(-(X ** 2 + Y ** 2) / (60e-6) ** 2)
            * np.exp(1j * K * (0.01 * X + (X ** 2 + Y ** 2) / (2 * -0.05)))
            ).astype(complex)


def _poke(F, v, where=(2, 3)):
    G = F.copy()
    G[where] = v
    return G


def test_the_finite_field_fits_its_radius():
    assert la.carrier_referenced_fit_radius(_field(), LAM, DX) == \
        pytest.approx(-0.05, rel=1e-9)


@pytest.mark.parametrize('bad', [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize('astig', [False, True])
def test_fit_radius_refuses_a_non_finite_sample(bad, astig):
    """Released: +inf (both forms) for each of these."""
    with pytest.raises(ValueError, match=r'1 non-finite sample.*index \(2, 3\)'):
        la.carrier_referenced_fit_radius(_poke(_field(), bad), LAM, DX,
                                         astigmatic=astig)


def test_aperture_refuses_a_non_finite_sample_with_or_without_a_refit():
    """The refit reads the whole envelope (a NaN outside the aperture stays
    NaN under the mask); without a refit the NaN used to be passed through
    where it was.  Both refuse now."""
    x = (np.arange(N) - N / 2) * DX
    env = np.exp(-(x[None, :] ** 2 + x[:, None] ** 2) / (60e-6) ** 2)
    bad = _poke(env.astype(complex), np.nan)
    for refit in (True, False):
        with pytest.raises(ValueError, match=r'index \(2, 3\)'):
            la.carrier_referenced_aperture(bad, -0.05, LAM, DX,
                                           radius=150e-6, refit_carrier=refit)


def test_the_private_fit_reads_not_computable_not_flat():
    """_fit_carrier_inv: NaN for a non-finite field (it read 0.0, a flat
    wavefront); 0.0 still for an all-zero field."""
    assert np.isnan(C._fit_carrier_inv(_poke(_field(), np.nan), LAM, DX, DX))
    assert C._fit_carrier_inv(np.zeros((N, N), complex), LAM, DX, DX) == 0.0
    assert C._fit_carrier_inv(_field(), LAM, DX, DX) == pytest.approx(
        1.0 / -0.05, rel=1e-7)


def _singlet():
    def s(r, gb, ga):
        return {'radius': r, 'glass_before': gb, 'glass_after': ga,
                'conic': 0.0, 'radius_y': None, 'conic_y': None,
                'aspheric_coeffs': None, 'aspheric_coeffs_y': None}
    return {'name': 'g1', 'aperture_diameter': 8e-3,
            'surfaces': [s(100e-3, 'air', 'N-BK7'),
                         s(-100e-3, 'N-BK7', 'air')],
            'thicknesses': [3e-3]}


_R = -0.05


def _entries(E):
    G = [{'prescription': _singlet(), 'gap_before': 0.0}]
    return {
        'propagate_carrier_referenced':
            lambda: la.propagate_carrier_referenced(E, _R, 0.01, LAM, DX),
        'carrier_referenced_reconstruct':
            lambda: la.carrier_referenced_reconstruct(E, _R, LAM, DX),
        'carrier_referenced_envelope':
            lambda: la.carrier_referenced_envelope(E, _R, LAM, DX),
        'carrier_referenced_fit_radius':
            lambda: la.carrier_referenced_fit_radius(E, LAM, DX),
        'carrier_referenced_aperture':
            lambda: la.carrier_referenced_aperture(E, _R, LAM, DX,
                                                   radius=150e-6),
        'carrier_referenced_focus_readout':
            lambda: la.carrier_referenced_focus_readout(
                E, _R, 0.0495, LAM, DX, dx_out=1e-6, N_out=64),
        'carrier_referenced_exact_focus_readout':
            lambda: la.carrier_referenced_exact_focus_readout(
                E, _R, 0.0495, LAM, DX, dx_out=1e-6, N_out=64),
        'carrier_referenced_exact_focus_readout_frames':
            lambda: C.carrier_referenced_exact_focus_readout_frames(
                E, _R, 0.0495, LAM, DX, dx_out=1e-6, N_out=64,
                centres_out=[(0.0, 0.0)]),
        'propagate_traced_carrier_chain':
            lambda: la.propagate_traced_carrier_chain(
                E, G, LAM, DX, r_in=np.inf, final_distance=0.01,
                n_workers=1),
        'propagate_traced_carrier_chain_multi':
            lambda: la.propagate_traced_carrier_chain_multi(
                [{'field': E, 'name': 'c0', 'carrier': np.inf}], G, LAM, DX,
                output_grid=dict(dx_out=2e-6, N_out=64), n_workers=1,
                final_distance=0.01),
    }


_ENTRY_NAMES = sorted(_entries(None))


def test_every_public_entry_taking_a_field_is_listed():
    """The list above is every name in carrier.__all__ that is a function
    taking a field (the three result classes are not entries)."""
    funcs = {n for n in C.__all__ if callable(getattr(C, n))
             and not isinstance(getattr(C, n), type)}
    assert funcs - {'carrier_referenced_exact_focus_readout_frames'} \
        <= set(_ENTRY_NAMES), funcs - set(_ENTRY_NAMES)


@pytest.mark.parametrize('bad', [np.nan, np.inf])
@pytest.mark.parametrize('name', _ENTRY_NAMES)
def test_every_public_entry_refuses_a_non_finite_sample(name, bad):
    """One NaN / inf sample in the dark tail (about 1e-8 of the peak
    intensity).  Released: the chain refused; the multi-congruence chain
    refused under the per-congruence chain's name; every other entry
    returned a non-finite result silently."""
    E = _poke(_field(), bad)
    with pytest.raises(ValueError,
                       match=r'1 non-finite sample.*index \(2, 3\)') as ei:
        _entries(E)[name]()
    assert str(ei.value).startswith(name), str(ei.value)[:80]


@pytest.mark.parametrize('bad', [np.nan, np.inf])
def test_the_two_reductions_read_nan_not_one_clean_beam(bad):
    """_chain_entry_congruence_stats read (0, 0, 0, 0) and
    _envelope_mean_direction (0, 0) for a field with one bad sample; both
    read NaN now.  A finite two-beam field reads non-zero statistics, and a
    dark field still reads 0 in both."""
    x = (np.arange(N) - N / 2) * DX
    X, Y = np.meshgrid(x, x)
    g = np.exp(-(X ** 2 + Y ** 2) / (60e-6) ** 2)
    E2 = g * (np.exp(1j * K * 0.02 * X) + 0.9 * np.exp(-1j * K * 0.02 * X))
    ok = C._chain_entry_congruence_stats(E2, DX, LAM)
    assert all(np.isfinite(v) for v in ok) and ok[0] > 0.0 and ok[2] > 0.0
    st = C._chain_entry_congruence_stats(_poke(E2, bad), DX, LAM)
    assert all(np.isnan(v) for v in st), st
    th = C._envelope_mean_direction(_poke(_field(), bad), DX, LAM, dy=DX)
    assert all(np.isnan(v) for v in th), th
    Z = np.zeros((N, N), complex)
    assert C._chain_entry_congruence_stats(Z, DX, LAM) == (0.0, 0.0, 0.0, 0.0)
    assert C._envelope_mean_direction(Z, DX, LAM, dy=DX) == (0.0, 0.0)
    # the zero is read only from a FINITE field: a dark row set
    assert C._envelope_mean_direction(_field(), DX, LAM, dy=DX)[0] == \
        pytest.approx(0.01, rel=1e-9)


@pytest.mark.parametrize('bad', [np.nan, np.inf])
def test_no_caller_turns_the_nan_into_a_default(bad):
    """The callers of the two reductions refuse a NaN reading, naming the
    first bad index, rather than compare it against their bars (every
    comparison False read as one clean beam / a centred stop / a focal field
    outside the window).  _predicted_beam_landing only words a refusal that
    is raised anyway; it carries the NaN into that message."""
    E = _poke(_field(), bad)
    with pytest.raises(ValueError, match=r'index \(2, 3\)'):
        C._check_chain_entry_congruence(E, DX, LAM, 'warn', 0.5, 'probe')
    with pytest.raises(ValueError, match=r'index \(2, 3\)'):
        C._unwrapped_centre_check('probe', 'warn', E, _R, 0.04, LAM, DX,
                                  (0.0, 0.0), (64, 64), 1e-6)
    with pytest.raises(ValueError, match=r'index \(2, 3\)'):
        C._exact_transfer_conversion(E, -1e-3, DX, DX, LAM)
    x, y, _ = C._predicted_beam_landing(E, _R, 0.04, LAM, DX, DX)
    assert np.isnan(x) and np.isnan(y)


def test_a_traced_non_finite_field_never_comes_back_finite():
    """Under jax.jit no value can be read, so the refusal is skipped; the
    pointwise entries return the NaN in place and the transfer-function
    step spreads it to an all-NaN output.  Nothing comes back finite."""
    jax = pytest.importorskip('jax')
    jax.config.update('jax_enable_x64', True)
    jnp = jax.numpy
    E = jnp.asarray(_poke(_field(), np.nan))
    rec = jax.jit(lambda e: la.carrier_referenced_reconstruct(e, _R, LAM, DX))(E)
    assert not bool(np.isfinite(np.asarray(rec)).all())
    out = jax.jit(lambda e: la.propagate_carrier_referenced(
        e, _R, 0.01, LAM, DX, transport='sziklas',
        gap_kernel='fresnel').env)(E)
    assert not bool(np.isfinite(np.asarray(out)).any())
