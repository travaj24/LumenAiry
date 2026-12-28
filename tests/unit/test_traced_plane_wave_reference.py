"""The traced element's plane-wave reference (``_plane_wave_reference_phase``):
the stop forms it handles and the edge of a surface's sag domain.

The default window removes every stop from the reference and replaces it by a
soft stop per declared stop (unit inside, rolled off over three in-glass
Fresnel widths outside, zero beyond), so the reference never lights a surface
beyond its stop.  Two edge cases are pinned here: a stop within one roll-off
of where a sphere's sag stops being defined (the roll-off is shrunk to the
domain and recorded, not refused), and a stop larger than its surface (no
finite reference exists: refused).  Decentred stops are centred on their own
surface, and the record names every stop it used.
"""
from __future__ import annotations

import numpy as np
import pytest

import lumenairy as la
from lumenairy.elements import _lens_traced as LT

LAM = 1e-6


def _unit(n):
    return np.ones((n, n), complex)


def _steep(aperture):
    p = la.make_singlet(R1=0.3e-3, R2=-0.3e-3, d=0.4e-3, glass='N-BK7',
                        aperture=0.41e-3)
    p = dict(p)
    p['aperture_diameter'] = aperture
    return p


def test_stop_near_the_sag_domain_falls_back_to_the_stopped_reference():
    """Sphere R 0.3 mm, stop radius 0.29 mm: the roll-off would light the
    surface where it is not defined (r > 0.3 mm); what is left (under 10 um)
    is below the three in-glass Fresnel widths a soft edge needs, so the
    reference falls back, recorded, to the released stopped reference."""
    with pytest.warns(RuntimeWarning, match='falls back'):
        ph, rec = LT._plane_wave_reference_phase(
            _unit(64), _steep(0.58e-3), LAM, 10e-6, dict(bandlimit=True),
            window='soft_stop_pad')
    assert np.all(np.isfinite(ph))
    assert rec['window'] == 'legacy' and rec['requested'] == 'soft_stop_pad'
    assert 'ends there' in rec['fallback']


def test_a_runaway_surface_beyond_the_stop_falls_back_too():
    """An even asphere whose high orders run away just beyond the stop:
    the roll-off ends where the surface leaves its own continuation, short
    of three Fresnel widths -- recorded fallback, not a shortened edge."""
    rs = 0.256e-3
    p = dict(la.make_singlet(R1=0.05, R2=-0.05, d=2e-3, glass='N-BK7',
                             aperture=2 * rs))
    p['surfaces'] = [dict(s) for s in p['surfaces']]
    p['surfaces'][0]['aspheric_coeffs'] = {8: 2e-6 / rs ** 8,
                                           12: 1e-6 / rs ** 12}
    with pytest.warns(RuntimeWarning, match='falls back'):
        _, rec = LT._plane_wave_reference_phase(
            _unit(128), p, LAM, 6e-6, dict(bandlimit=True),
            window='soft_stop_pad')
    assert rec['window'] == 'legacy'
    assert 'continuation' in rec['fallback']


def test_a_stop_larger_than_its_surface_is_refused():
    with pytest.raises(ValueError, match='no finite plane-wave reference'):
        LT._plane_wave_reference_phase(
            _unit(64), _steep(0.62e-3), LAM, 10e-6, dict(bandlimit=True),
            window='soft_stop_pad')


def test_a_legitimate_stop_keeps_the_nominal_rolloff():
    p = la.make_singlet(R1=0.05, R2=-0.05, d=2e-3, glass='N-BK7',
                        aperture=0.3e-3)
    ph, rec = LT._plane_wave_reference_phase(
        _unit(64), p, LAM, 10e-6, dict(bandlimit=True),
        window='soft_stop_pad')
    (st,) = rec['stops']
    assert not st['rolloff_shrunk_to_sag_domain']
    assert st['rolloff'] == rec['rolloff_nominal']


def test_a_decentred_surface_falls_back_to_the_stopped_reference():
    """The stop-free option is measured wrong on a decentred surface (image
    spot 1.7x the released reference's, not grid-converged): a prescription
    with any decentred surface keeps the released stopped reference,
    recorded and warned."""
    p = dict(la.make_singlet(R1=0.05, R2=-0.05, d=2e-3, glass='N-BK7',
                             aperture=0.3e-3))
    p['surfaces'] = [dict(s) for s in p['surfaces']]
    p['surfaces'][0]['decenter'] = (60e-6, 0.0)
    p['stop_index'] = 0
    with pytest.warns(RuntimeWarning, match=r'surface\(s\) \[0\] are decentred'):
        ph, rec = LT._plane_wave_reference_phase(
            _unit(64), p, LAM, 10e-6, dict(bandlimit=True),
            window='soft_stop_pad')
    assert rec['window'] == 'legacy' and rec['requested'] == 'soft_stop_pad'
    assert 'decentred' in rec['fallback']
    assert np.all(np.isfinite(ph))


def test_every_clear_aperture_is_a_stop_and_a_tilted_one_says_so():
    p = dict(la.make_singlet(R1=0.05, R2=-0.05, d=2e-3, glass='N-BK7',
                             aperture=0.5e-3))
    p['surfaces'] = [dict(s) for s in p['surfaces']]
    p['surfaces'][1]['clear_aperture'] = 0.4e-3
    p['surfaces'][1]['tilt'] = (0.01, 0.0)
    _, rec = LT._plane_wave_reference_phase(
        _unit(64), p, LAM, 10e-6, dict(bandlimit=True),
        window='soft_stop_pad')
    kinds = [s['kind'] for s in rec['stops']]
    assert kinds[0] == 'entrance aperture'
    assert 'inscribed circle' in kinds[1]


def test_the_window_is_in_the_record_and_the_fingerprint():
    n, dx = 64, 8e-6
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    E = np.exp(-(X ** 2 + Y ** 2) / 120e-6 ** 2).astype(complex)
    p = la.make_singlet(R1=0.05, R2=-0.05, d=2e-3, glass='N-BK7',
                        aperture=0.4e-3)
    la.apply_real_lens_traced(E, prescription=p, wavelength=LAM, dx=dx,
                              ray_subsample=1)
    fp = la.last_numerics_fingerprint()
    assert fp['resolved']['traced_plane_wave_reference']['window'] == \
        'legacy'                                        # the default
    with la.override(traced_plane_wave_reference='soft_stop_pad'):
        la.apply_real_lens_traced(E, prescription=p, wavelength=LAM, dx=dx,
                                  ray_subsample=1)
        fp2 = la.last_numerics_fingerprint()
        key = la.numerics_cache_key()
    assert fp2['resolved']['traced_plane_wave_reference']['window'] == \
        'soft_stop_pad'
    # the option is part of the record's environment and of the cache key
    # (its owner module is a key-knob owner)
    assert fp2['environment']['knobs']['traced_plane_wave_reference'] == \
        'soft_stop_pad'
    assert key['knobs']['traced_plane_wave_reference'] == 'soft_stop_pad'


def _call(**kw):
    n, dx = 64, 8e-6
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    E = np.exp(-(X ** 2 + Y ** 2) / 120e-6 ** 2).astype(complex)
    p = la.make_singlet(R1=0.05, R2=-0.05, d=2e-3, glass='N-BK7',
                        aperture=0.4e-3)
    return np.asarray(la.apply_real_lens_traced(
        E, prescription=p, wavelength=LAM, dx=dx, ray_subsample=1, **kw))


def _plate_call(**kw):
    """A 1 mm N-BK7 flat plate behind a 50 um stop, 64 x 2 um, 633 nm: the
    call the published code ran under every propagator (the stop-free
    reference through the Fresnel propagator was refused by the resampler,
    2.4 % of the power predicted lost)."""
    p = {'surfaces': [{'radius': float('inf'), 'glass_before': 'AIR',
                       'glass_after': 'N-BK7'},
                      {'radius': float('inf'), 'glass_before': 'N-BK7',
                       'glass_after': 'AIR'}],
         'thicknesses': [1e-3], 'aperture_diameter': 5e-5}
    return np.asarray(la.apply_real_lens_traced(
        np.ones((64, 64), complex), prescription=p, wavelength=633e-9,
        dx=2e-6, ray_subsample=4, parallel_amp=False,
        min_coarse_samples_per_aperture=0, **kw))


# ('sas' takes the same branch; on this 64-pixel plate the resampler refuses
# its residual with the released reference too, so it is not a fixture here)
@pytest.mark.parametrize('prop', ['fresnel', 'rs', 'rayleigh_sommerfeld'])
def test_a_non_asm_propagator_keeps_the_stopped_reference_and_says_so(prop):
    """The stop-free reference is measured with the angular-spectrum
    propagator only: any other one keeps the released stopped reference,
    bit-for-bit, recorded with the reason, and warns."""
    with pytest.warns(RuntimeWarning, match=f"wave_propagator='{prop}' keeps"), \
            la.override(traced_plane_wave_reference='soft_stop_pad'):
        out = _plate_call(wave_propagator=prop)
    rec = la.last_numerics_fingerprint()['resolved']['traced_plane_wave_reference']
    assert rec['window'] == 'legacy' and rec['requested'] == 'soft_stop_pad'
    assert "measured for 'asm' only" in rec['fallback']
    with la.override(traced_plane_wave_reference='legacy'):
        ref = _plate_call(wave_propagator=prop)
    assert np.array_equal(out, ref)


def test_the_asm_propagator_takes_the_stop_free_reference():
    import warnings
    with warnings.catch_warnings(record=True) as caught, \
            la.override(traced_plane_wave_reference='soft_stop_pad'):
        warnings.simplefilter('always')
        _call(wave_propagator='asm')
    assert not any('falls back' in str(c.message) for c in caught)
    rec = la.last_numerics_fingerprint()['resolved']['traced_plane_wave_reference']
    assert rec['window'] == 'soft_stop_pad' and 'fallback' not in rec


@pytest.mark.parametrize('kw,why', [({'preserve_input_phase': False}, 'preserve_input_phase'),
                                    ({'fast_analytic_phase': True}, 'fast_analytic_phase')])
def test_the_option_requested_but_not_used_is_recorded(kw, why):
    with la.override(traced_plane_wave_reference='soft_stop_pad'):
        _call(**kw)
        rec = la.last_numerics_fingerprint()['resolved']['traced_plane_wave_reference']
    assert rec['requested'] == 'soft_stop_pad' and rec['window'] is None
    assert why in rec['not_used']
