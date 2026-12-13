"""The loader's object keys describe the surface list AS LOADED.

s1-layout review R1.  ``load_zemax_zmx`` returns the object conjugate
(``object_to_first_vertex_m`` / ``object_at_infinity``), its legacy twin
(``object_distance_as_loaded``) and the source offset (``object_offset_m``)
for the WHOLE system.  A caller who copies the prescription and cuts its
surface list to a sub-system -- the in-tree validation scripts
``make_layout_birch.py`` / ``make_layout_larch.py`` keep only the relay after
the DOE -- used to carry those keys onto the slice, and ``plot_lens_layout``
drew an "object" plane 47.80 mm in front of the relay where there is none.

Now the loader records which list the keys describe
(``as_loaded_surfaces``: the number of surfaces and the first and last
surface), and every consumer checks it: ``eval_image_plane_wfe`` and
``field_of_view`` refuse a stale prescription, ``plot_lens_layout`` draws
the elements, no object plane, and warns once.  Scaling, save / load and
``normalize_prescription`` keep the record consistent; a prescription
without it (built by hand, ``.txt``-loaded) behaves as before.
"""
import copy
import json
import os
import tempfile
import warnings

import numpy as np
import pytest

matplotlib = pytest.importorskip('matplotlib')
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from lumenairy.analysis.image_plane_wfe import eval_image_plane_wfe  # noqa
from lumenairy.analysis.plotting import plot_lens_layout  # noqa: E402
from lumenairy.io.prescriptions_zemax import load_zemax_zmx  # noqa: E402
from lumenairy.raytrace.paraxial import field_of_view  # noqa: E402

from tests.support.design_data import design_data_path  # noqa: E402

from .test_zemax_loader_keeps_file_records import _two_singlets  # noqa: E402

WL = 1.31e-6
STALE = "surfaces were changed after loading"
_RSA = design_data_path('designs')
DESIGN_BIRCH = os.path.join(_RSA,
                            r'birch\birch.zmx')
DESIGN_LARCH = os.path.join(
    _RSA, r'larch\larch_doe.zmx')
DOE_ELEM = 6        # both scripts' DOE index in rx['elements'] (asserted there)


def _load_lines(lines):
    fd, path = tempfile.mkstemp(suffix='.zmx', text=True)
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return load_zemax_zmx(path)
    finally:
        os.unlink(path)


def _local(path):
    if not os.path.isfile(path):
        pytest.skip('design file not present (local)')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return load_zemax_zmx(path)


def _slice_like_make_layout_larch(rx):
    """VERBATIM the slicing of validation/repro_traced_carrier_larch/
    make_layout_larch.py (read-only, not in the repository)."""
    rx_post = copy.deepcopy(rx)
    for k in ('elements', 'all_thicknesses', 'surfaces', 'thicknesses'):
        if k in rx:
            rx_post[k] = rx[k][DOE_ELEM + 1:]
    if 'stop_index' in rx_post:
        rx_post['stop_index'] = None
    return rx_post


def _slice_like_make_layout_birch(rx):
    """VERBATIM the slicing of validation/repro_traced_carrier_birch/
    make_layout_birch.py."""
    rx_post = copy.deepcopy(rx)
    for k in ('elements', 'all_thicknesses', 'surfaces', 'thicknesses'):
        if k in rx:
            rx_post[k] = rx[k][DOE_ELEM:]
    return rx_post


def _layout(rx, **kw):
    kw.setdefault('show_rays', False)
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        fig, ax = plot_lens_layout(rx, wavelength=WL, **kw)
    msgs = [str(w.message) for w in wl
            if str(w.message).startswith('plot_lens_layout')]
    objs = [ln for ln in ax.lines if ln.get_gid() == 'object_plane']
    surfs = [ln for ln in ax.lines
             if (ln.get_gid() or '').startswith('surface_')]
    plt.close(fig)
    return msgs, objs, surfs


def _assert_stale_everywhere(rx_post):
    msgs, objs, surfs = _layout(rx_post)
    assert objs == [], 'an object plane was drawn for a sliced prescription'
    assert len(surfs) == len(rx_post['surfaces'])
    hits = [m for m in msgs if STALE in m]
    assert len(hits) == 1, msgs
    assert 'No object plane drawn' in hits[0]
    for fn in (lambda p: eval_image_plane_wfe(p, WL, n_pupil=5),
               lambda p: field_of_view(p, WL)):
        with pytest.raises(ValueError, match=STALE):
            fn(rx_post)


# --- the scripts' own pattern, on the design files (local) -----------------


@pytest.mark.parametrize('which', ['birch', 'larch'])
def test_the_scripts_relay_slice_is_detected(which):
    if which == 'larch':
        rx = _local(DESIGN_LARCH)
        rx_post = _slice_like_make_layout_larch(rx)
    else:
        rx = _local(DESIGN_BIRCH)
        rx_post = _slice_like_make_layout_birch(rx)
    assert rx_post['object_to_first_vertex_m'] == rx['object_to_first_vertex_m']
    _assert_stale_everywhere(rx_post)


@pytest.mark.parametrize('path', [DESIGN_BIRCH, DESIGN_LARCH],
                         ids=['birch', 'larch'])
def test_the_uncut_design_is_unchanged(path):
    rx = _local(path)
    msgs, objs, _ = _layout(rx)
    assert not [m for m in msgs if STALE in m]
    assert len(objs) == 1
    z = float(objs[0].get_xdata()[0])
    assert z == pytest.approx(-rx['object_to_first_vertex_m'], rel=1e-12)


# --- synthetic (always runs) ------------------------------------------------


def test_a_callers_slice_is_detected():
    rx = _load_lines(_two_singlets())
    rx_post = copy.deepcopy(rx)
    for k in ('surfaces', 'thicknesses'):
        rx_post[k] = rx[k][2:]
    _assert_stale_everywhere(rx_post)


def test_removing_the_object_keys_from_a_slice_is_the_remedy():
    rx = _load_lines(_two_singlets())
    rx_post = copy.deepcopy(rx)
    for k in ('surfaces', 'thicknesses'):
        rx_post[k] = rx[k][2:]
    for k in ('object_to_first_vertex_m', 'object_at_infinity',
              'object_distance_as_loaded', 'object_offset_m'):
        rx_post.pop(k)
    rx_post['object_distance'] = 0.0
    msgs, objs, _ = _layout(rx_post)
    assert not [m for m in msgs if STALE in m]
    assert objs == []
    field_of_view(rx_post, WL)


def test_the_uncut_prescription_is_unchanged():
    rx = _load_lines(_two_singlets())
    msgs, objs, _ = _layout(rx)
    assert not [m for m in msgs if STALE in m]
    assert len(objs) == 1
    eval_image_plane_wfe(rx, WL, n_pupil=5)
    field_of_view(rx, WL)


def test_the_record_describes_the_loaded_list():
    rx = _load_lines(_two_singlets())
    rec = rx['as_loaded_surfaces']
    assert rec['n_surfaces'] == len(rx['surfaces'])
    assert rec['first']['radius'] == rx['surfaces'][0]['radius']
    assert rec['first']['glass_after'] == rx['surfaces'][0]['glass_after']
    assert rec['last']['radius'] == rx['surfaces'][-1]['radius']


@pytest.mark.parametrize('f', [0.5, 2.0, 1e3])
def test_scaling_does_not_trip_the_check(f):
    from lumenairy.io.prescriptions_transforms import scale_prescription
    rx = _load_lines(_two_singlets())
    sc = scale_prescription(rx, f)
    assert sc['as_loaded_surfaces']['first']['radius'] == pytest.approx(
        f * rx['as_loaded_surfaces']['first']['radius'], rel=1e-15)
    msgs, objs, _ = _layout(sc)
    assert not [m for m in msgs if STALE in m]
    assert len(objs) == 1
    field_of_view(sc, WL)
    eval_image_plane_wfe(sc, WL, n_pupil=5)


def test_save_load_and_normalize_keep_the_record():
    from lumenairy.io.prescriptions_transforms import normalize_prescription
    from lumenairy.user_library import (
        _deserialize_prescription,
        _serialize_prescription,
    )
    rx = _load_lines(_two_singlets())
    back = _deserialize_prescription(json.loads(json.dumps(
        _serialize_prescription(rx))))
    for p in (back, normalize_prescription(rx)):
        assert p['as_loaded_surfaces'] == rx['as_loaded_surfaces']
        field_of_view(p, WL)


def test_a_reversed_prescription_is_detected():
    """_lens_traced._reverse_prescription (the traced engine's backward
    pass) still carries the forward keys (ledgered strict xfail in
    test_scale_prescription_loader_keys.py); the consumers now refuse them
    as stale."""
    from lumenairy.elements._lens_traced import _reverse_prescription
    rx = _load_lines(_two_singlets())
    rev = _reverse_prescription(rx)
    assert rev['surfaces'][0]['radius'] == -rx['surfaces'][-1]['radius']
    assert 'object_to_first_vertex_m' in rev
    with pytest.raises(ValueError, match=STALE):
        field_of_view(rev, WL)
    with pytest.raises(ValueError, match=STALE):
        eval_image_plane_wfe(rev, WL, n_pupil=5)


def test_a_hand_built_prescription_is_unchanged():
    from lumenairy.io.prescriptions_builders import thorlabs_lens
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        rx = thorlabs_lens('AC254-100-C')
    rx['object_distance'] = 0.5
    rx['surfaces'] = rx['surfaces'][1:]
    rx['thicknesses'] = rx['thicknesses'][1:]
    msgs, objs, _ = _layout(rx)
    assert not [m for m in msgs if STALE in m]
    assert len(objs) == 1
    assert np.isfinite(field_of_view(rx, WL)[0])


# --- last pass, L1: only the object side (the first surface) decides --------

DESIGN_CEDAR = os.path.join(_RSA, r'cedar\cedar.zmx')


def _cut(rx, sl):
    """The review's cut (r1_probe.py): every list sliced the same way."""
    p = copy.deepcopy(rx)
    for k in ('elements', 'all_thicknesses', 'surfaces', 'thicknesses'):
        if k in p:
            p[k] = p[k][sl]
    return p


def _middle_removed(rx):
    n = len(rx['surfaces'])
    keep = list(range(0, 5)) + list(range(n - 6, n))
    p = copy.deepcopy(rx)
    p['surfaces'] = [rx['surfaces'][i] for i in keep]
    p['thicknesses'] = [rx['thicknesses'][i] for i in keep[:-1]]
    p['elements'] = [rx['elements'][i] for i in keep]
    return p


@pytest.mark.parametrize('case', ['d_larch_first_12', 'd_cedar_runner_cut_16',
                                  'd_larch_middle_group_removed'])
def test_a_cut_that_keeps_the_object_side_is_not_stale(case):
    """The object keys describe the object side only: a tail cut (design
    larch's first 12 surfaces; the design-cedar runners' own surfaces[:16]) or a
    removed middle group keeps them valid.  They used to be refused."""
    from lumenairy.raytrace.paraxial import _object_conjugate
    if case == 'd_cedar_runner_cut_16':
        rx = _local(DESIGN_CEDAR)
        p = _cut(rx, slice(0, 16))
    else:
        rx = _local(DESIGN_LARCH)
        p = (_cut(rx, slice(0, 12)) if case == 'd_larch_first_12'
             else _middle_removed(rx))
    assert len(p['surfaces']) < len(rx['surfaces'])
    assert _object_conjugate(p, 't') == _object_conjugate(rx, 't')
    msgs, objs, _ = _layout(p)
    assert not [m for m in msgs if STALE in m], msgs
    assert len(objs) == 1
    assert float(objs[0].get_xdata()[0]) == pytest.approx(
        -rx['object_to_first_vertex_m'], rel=1e-12)
    field_of_view(p, WL, sensor_half_height_m=2e-3)
    try:
        eval_image_plane_wfe(p, WL, n_pupil=5)
    except ValueError as exc:      # only the stale refusal is under test
        assert STALE not in str(exc), exc


@pytest.mark.parametrize('case', ['front_cut', 'first_glass_changed',
                                  'reversed', 'element_added_in_front'])
def test_a_changed_object_side_is_still_caught(case):
    rx = _load_lines(_two_singlets())
    if case == 'front_cut':
        p = _cut(rx, slice(2, None))
    elif case == 'first_glass_changed':
        p = copy.deepcopy(rx)
        p['surfaces'][0] = dict(p['surfaces'][0], glass_after='N-SF1')
    elif case == 'reversed':
        p = copy.deepcopy(rx)
        p['surfaces'] = [dict(s, radius=-s['radius'],
                              glass_before=s['glass_after'],
                              glass_after=s['glass_before'])
                         for s in reversed(rx['surfaces'])]
        p['thicknesses'] = list(reversed(rx['thicknesses']))
    else:
        # a different element (R 30 / -30 mm N-SF1) put in front
        p = copy.deepcopy(rx)
        p['surfaces'] = [
            {'radius': 0.03, 'conic': 0.0, 'glass_before': 'air',
             'glass_after': 'N-SF1', 'semi_diameter': 3e-3},
            {'radius': -0.03, 'conic': 0.0, 'glass_before': 'N-SF1',
             'glass_after': 'air', 'semi_diameter': 3e-3}] + rx['surfaces']
        p['thicknesses'] = [2e-3, 5e-3] + rx['thicknesses']
    _assert_stale_everywhere(p)


def test_an_exact_copy_of_the_first_element_in_front_is_not_stale():
    """By the ruling only the first surface decides.  An exact copy of the
    first element put in front keeps the first surface (and the object to
    first-vertex distance the keys state) unchanged, so it is not flagged;
    documented with the front-cut defeat in the loader docstring."""
    rx = _load_lines(_two_singlets())
    p = copy.deepcopy(rx)
    p['surfaces'] = rx['surfaces'][:2] + rx['surfaces']
    p['thicknesses'] = rx['thicknesses'][:1] + [5e-3] + rx['thicknesses']
    msgs, objs, _ = _layout(p)
    assert not [m for m in msgs if STALE in m]
    assert len(objs) == 1
