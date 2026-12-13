"""scale_prescription scales every LENGTH the .zmx loader returns
(s1-apertures, coordinator ruling: this package introduced the metre keys,
so it owns their scaling -- a scaled prescription with an unscaled stop or
source offset is a quiet wrong answer).

Scaled: object_offset_m and configurations['object_offset_m_by_config'],
the STOP block's radii and centre, every surface_apertures entry and the
same per-surface keys on surfaces / elements (with mechanical_radius_m),
the per-surface tilt / decenter records' decenters, the off-axis lists'
offsets, object_to_first_vertex_m and object_distance_as_loaded.  Not
scaled: frame_roll_deg, tilts, rolls, flags, surface numbers.  An unknown
length-like key (or a known key with an unknown structure) is REFUSED,
never warned about and left.
"""
import math
import os
import tempfile
import warnings

import pytest

from lumenairy.io.prescriptions_transforms import scale_prescription
from lumenairy.io.prescriptions_zemax import load_zemax_zmx

from .test_zemax_loader_keeps_file_records import _two_singlets, _with_lines
from .test_zemax_loader_object_offset import D_CEDAR_ZMX, _insert_cb

_NEEDS_D_CEDAR = pytest.mark.skipif(not os.path.isfile(D_CEDAR_ZMX),
                                reason='design-cedar .zmx not present (local)')

_APERTURE_LINES = {
    2: ['SQAP 3.5 2.5 0', 'OBDC 0.3 -0.2', 'MEMA 6.5 0 0 0 1 ""'],
    3: ['ELAP 4 3 0', 'MEMA 6.5 0 0 0 1 ""'],
    5: ['OBSC 0.25 1.2 0', 'CLAP 0.1 5.5 0'],
    6: ['SQOB 1.5 0.5 0', 'ELOB 1 0.5 0', 'FLAP 0 6 0'],
}


def _write(lines):
    fd, path = tempfile.mkstemp(suffix='.zmx', text=True)
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    return path


def _load(lines, **kw):
    path = _write(lines)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return load_zemax_zmx(path, **kw)
    finally:
        os.unlink(path)


def _aperture_file():
    """Two singlets with a source decenter and square, elliptical, circular
    apertures, obscurations, a floating aperture, an aperture decenter and
    MEMA on several surfaces (the STOP on the dummy carries a CLAP)."""
    lines = _two_singlets()
    for sn, recs in _APERTURE_LINES.items():
        lines = _with_lines(lines, sn, recs)
    return _insert_cb(lines, 2, {1: 0.15, 2: 0.6})


# --- every length key, gathered by path ------------------------------------

_SURFACE_LENGTH_KEYS = (
    'semi_diameter', 'clear_aperture_min_radius_m', 'clear_aperture_radius_m',
    'obscuration_min_radius_m', 'obscuration_radius_m',
    'rectangular_aperture_half_width_x_m',
    'rectangular_aperture_half_width_y_m',
    'rectangular_obscuration_half_width_x_m',
    'rectangular_obscuration_half_width_y_m',
    'elliptical_aperture_half_width_x_m',
    'elliptical_aperture_half_width_y_m',
    'elliptical_obscuration_half_width_x_m',
    'elliptical_obscuration_half_width_y_m', 'floating_aperture_radius_m',
    'aperture_decenter_x_m', 'aperture_decenter_y_m', 'mechanical_radius_m')


def _lengths(rx):
    """{path: value} for every length the loader returns (finite or not)."""
    out = {}
    for k in ('object_distance', 'object_distance_as_loaded',
              'object_to_first_vertex_m', 'aperture_diameter'):
        out[k] = rx[k]
    if rx['object_offset_m'] is not None:
        out['object_offset_m.x'], out['object_offset_m.y'] = \
            rx['object_offset_m']
    byc = (rx.get('configurations') or {}).get('object_offset_m_by_config')
    for c, v in (byc or {}).items():
        if v is not None:
            out[f'by_config[{c}].x'], out[f'by_config[{c}].y'] = v
    st = rx.get('stop')
    if st:
        for k in ('diam_radius_m', 'clear_aperture_radius_m'):
            if st[k] is not None:
                out[f'stop.{k}'] = st[k]
        if st['centre_m'] is not None:
            out['stop.centre.x'], out['stop.centre.y'] = st['centre_m']
    for lk in ('surfaces', 'elements', 'surface_apertures'):
        for i, d in enumerate(rx.get(lk) or ()):
            for k in _SURFACE_LENGTH_KEYS:
                if d.get(k) is not None:
                    out[f'{lk}[{i}].{k}'] = d[k]
    for i, cb in enumerate(rx['coord_breaks']):
        for k in ('decenter_x_m', 'decenter_y_m', 'thickness_m'):
            out[f'coord_breaks[{i}].{k}'] = cb[k]
    for i, t in enumerate(rx['thicknesses']):
        out[f'thicknesses[{i}]'] = t
    for i, d in enumerate(rx['diffractives']):
        out[f'diffractives[{i}].origin.x'], out[f'diffractives[{i}].origin.y'] \
            = d['origin']
        out[f'diffractives[{i}].period'] = d['period']
    return out


def _angles(rx):
    out = {'frame_roll_deg': rx['frame_roll_deg']}
    for i, cb in enumerate(rx['coord_breaks']):
        for k in ('tilt_x_deg', 'tilt_y_deg', 'tilt_z_deg', 'order'):
            out[f'coord_breaks[{i}].{k}'] = cb[k]
        out[f'coord_breaks[{i}].expressed_by'] = cb.get('expressed_by')
    for i, d in enumerate(rx['diffractives']):
        out[f'diffractives[{i}].angle_deg'] = d['angle_deg']
    out['object_at_infinity'] = rx['object_at_infinity']
    for i, a in enumerate(rx['surface_apertures']):
        out[f'surface_apertures[{i}].surf_num'] = a['surf_num']
        out[f'surface_apertures[{i}].pickup'] = a.get('aperture_pickup_surf')
    return out


def _assert_scaled(rx, sc, f):
    a, b = _lengths(rx), _lengths(sc)
    assert set(a) == set(b)
    for k, v in a.items():
        w = b[k]
        if not math.isfinite(v):
            assert w == v, k
            continue
        want = f * v
        assert abs(w - want) <= math.ulp(want), (k, v, w, want)
    assert _angles(sc) == _angles(rx)


def _scale(rx, f):
    with warnings.catch_warnings():
        warnings.simplefilter('error')          # no "left UNSCALED" warning
        return scale_prescription(rx, f)


@pytest.mark.parametrize('f', [0.5, 2.0])
def test_every_loader_length_scales_on_the_aperture_file(f):
    rx = _load(_aperture_file())
    assert rx['object_offset_m'] != (0.0, 0.0)
    assert len(rx['surface_apertures']) >= 4
    _assert_scaled(rx, _scale(rx, f), f)


@_NEEDS_D_CEDAR
@pytest.mark.parametrize('f', [0.5, 2.0])
def test_every_loader_length_scales_on_design_cedar(f):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        rx = load_zemax_zmx(D_CEDAR_ZMX)
    _assert_scaled(rx, _scale(rx, f), f)


def test_scaling_by_one_is_the_identity():
    rx = _load(_aperture_file())
    assert _scale(rx, 1.0) == rx


def _chief_y_at_first_lens(rx, with_cb):
    from lumenairy.raytrace import make_ray, trace
    from lumenairy.raytrace.trace import surfaces_from_prescription
    ss = surfaces_from_prescription(rx, include_coord_breaks=with_cb)
    y0 = 0.0 if with_cb else rx['object_offset_m'][1]
    x0 = 0.0 if with_cb else rx['object_offset_m'][0]
    t = trace(make_ray(x0, y0, 0.0, 0.0, wavelength=1.31e-6), ss, 1.31e-6)
    k = 1 if with_cb else 0
    return float(t.ray_history[k].x[0]), float(t.ray_history[k].y[0])


@pytest.mark.parametrize('f', [0.5, 2.0])
def test_the_scaled_offset_lands_the_chief_ray_at_factor_times(f):
    """One trace each: the chief ray launched at the scaled object_offset_m
    lands at f x the unscaled landing at the first lens surface -- and the
    marked coordinate break, scaled too, still describes the same
    displacement (it lands on the same point)."""
    rx = _load(_aperture_file())
    sc = _scale(rx, f)
    x0, y0 = _chief_y_at_first_lens(rx, False)
    x1, y1 = _chief_y_at_first_lens(sc, False)
    assert (x1, y1) == (pytest.approx(f * x0, rel=1e-12),
                        pytest.approx(f * y0, rel=1e-12))
    xc, yc = _chief_y_at_first_lens(sc, True)      # the marked break instead
    assert (xc, yc) == (pytest.approx(x1, rel=1e-12),
                        pytest.approx(y1, rel=1e-12))


def test_an_unknown_length_key_is_refused_not_warned():
    rx = _load(_two_singlets())
    rx['surfaces'][0]['bevel_width_m'] = 1e-3
    with pytest.raises(ValueError, match="bevel_width_m"):
        _scale(rx, 0.5)


def test_a_known_key_with_an_unknown_structure_is_refused():
    rx = _load(_aperture_file())
    rx['object_offset_m'] = 0.5e-3
    with pytest.raises(ValueError, match='object_offset_m'):
        _scale(rx, 0.5)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    'ledgered for step 3: _lens_traced._reverse_prescription (the traced '
    "engine's backward-trace OPL inversion) carries every other top-level "
    'key through unchanged, so a reversed loaded prescription keeps the '
    'FORWARD object_offset_m / object_to_first_vertex_m / STOP centre -- '
    'stale on the reversed system (no engine reads them there today)'))
def test_a_reversed_prescription_does_not_keep_the_forward_source_keys():
    from lumenairy.elements._lens_traced import _reverse_prescription
    rx = _load(_aperture_file())
    rev = _reverse_prescription(rx)
    if rev['surfaces'][0]['radius'] != -rx['surfaces'][-1]['radius']:
        pytest.fail('premise: _reverse_prescription reverses the surfaces')
    assert 'object_offset_m' not in rev
    assert 'object_to_first_vertex_m' not in rev
