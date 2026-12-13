"""The Zemax loader keeps what the file says (refactor s1-apertures, step 1).

User decision (2026-12-05): "If the aperture is in the zemax, then it should"
be in the simulation -- so the loader must not drop what the file says.  Step 1
is the loader only (``load_zemax_zmx``); the engines that APPLY the records
are later steps.  Each section below was written as a reproducer first and
failed on refactor/option-c d1894095:

a. STOP block.  ``prescription['stop']`` keeps the stop's Zemax surface number,
   its DIAM radius and its CLAP radius, also when the surface window excludes
   the stop (then with its own warning).  ``stop_index`` /
   ``aperture_diameter`` are unchanged for compatibility.
b. Surface apertures.  CLAP / OBSC / SQAP / SQOB / ELAP / ELOB / FLAP / OBDC /
   MEMA were dropped with no warning; they now land on per-surface keys whose
   names say radius / half-width and metres, plus a top-level
   ``'surface_apertures'`` list that also keeps the ones outside the window.
   An aperture record the loader cannot decode warns and is listed.
c. Per-surface tilt / decenter (``SCBD``).  The transverse part (a roll about
   z and a decenter) is IMPLEMENTED: it is folded into the DGRATING frames and
   checked against the flat prescription's axis like a COORDBRK.  Checked on
   the review's OpticStudio-saved variant (30 deg roll on the second grating)
   against its ZOS-API landings with the exact ray tracer, to 1 nm.  Tilt x / y
   stays refused.  A-4: OpticStudio 2023 writes the after-surface record as
   ``SCBD 2``; it is decoded and labelled "after".
d. A-5.  A COORDBRK (or SCBD) decenter / tilt that leaves a lens surface off
   the flat prescription's axis used to vanish from ``surfaces`` /
   ``thicknesses`` with no warning; it is now refused unless the caller
   passes ``ignore_lens_decenter_tilt=True``.  Pure rolls and proper mirror
   folds are not affected.
e. A-6.  Multi-configuration rows in the OpticStudio 2022+ layout (one row per
   operand, named after it: ``PRAM 10 2 -4 ...``) are captured; the warning
   used to say "0 MCON operand row(s)".
f. ``object_distance`` is not summed from a STOP that lies after the first
   lens surface.

The design file and the review's variant files are local only (skipped when
absent); every record type also has an in-memory .zmx so CI runs it.
"""
import json
import math
import os
import tempfile
import warnings

import numpy as np
import pytest

from lumenairy.io.prescriptions_zemax import (
    load_zemax_prescription_data_txt,
    load_zemax_zmx,
)

from tests.support.design_data import design_data_path

from .test_niche_d4_dgrating import LAM, _crossed_doe_zmx

DESIGN_ZMX = os.environ.get('LUMENAIRY_DGRATING_DESIGN_ZMX', design_data_path(
    'designs', 'larch',
    'larch_doe.zmx'))
REVIEW_REPRO = os.environ.get('LUMENAIRY_S1_REVIEW_REPRO', design_data_path(
    'designs', 'larch', 'reports',
    'review_s1_dgrating_ee', 'repro'))
ZOS_OUT = os.path.join(REVIEW_REPRO, 'zos_out')
ZOS_REC = os.path.join(REVIEW_REPRO, 'zos_rec')

_NEEDS_DESIGN = pytest.mark.skipif(
    not os.path.isfile(DESIGN_ZMX),
    reason='design .zmx not present (local-only check)')
_NEEDS_TILT_VARIANT = pytest.mark.skipif(
    not os.path.isfile(os.path.join(ZOS_OUT, 'zos_variants.json')),
    reason='review ZOS-API variant files not present (local-only check)')
_NEEDS_REC = pytest.mark.skipif(
    not os.path.isfile(os.path.join(ZOS_REC, 'rec_aperture_decenter.zmx')),
    reason='review OpticStudio-saved record files not present (local only)')

_HEADER = [
    'VERS 210000 0 123 0 0',
    'MODE SEQ',
    'NAME s1_apertures_test',
    'UNIT MM X W X CM MR CPMM',
    'ENPD 10.0',
    'WAVM 1 1.310000 1.0',
    'PWAV 1',
]


def _two_singlets():
    """Object 20 mm -- flat dummy 5 mm -- singlet -- 10 mm -- STOP plane
    (DIAM 4.5, CLAP 4.8) -- 10 mm -- singlet -- 40 mm -- image.  The STOP lies
    AFTER the first lens surface (as in design larch)."""
    return _HEADER + [
        'SURF 0',
        '  TYPE STANDARD', '  CURV 0.0', '  DISZ 20.0', '  DIAM 1.0',
        'SURF 1',
        '  TYPE STANDARD', '  CURV 0.0', '  DISZ 5.0', '  DIAM 2.0',
        'SURF 2',
        '  TYPE STANDARD', '  CURV 0.01 0 0 0 0 ""', '  DISZ 3.0',
        '  GLAS N-BK7 0 0 1.5 50.0', '  DIAM 6.0',
        'SURF 3',
        '  TYPE STANDARD', '  CURV -0.01 0 0 0 0 ""', '  DISZ 10.0',
        '  DIAM 6.0',
        'SURF 4',
        '  STOP',
        '  TYPE STANDARD', '  CURV 0.0', '  DISZ 10.0', '  DIAM 4.5',
        '  CLAP 0 4.7999999999999998 0',
        'SURF 5',
        '  TYPE STANDARD', '  CURV 0.008 0 0 0 0 ""', '  DISZ 3.0',
        '  GLAS N-BK7 0 0 1.5 50.0', '  DIAM 6.0',
        'SURF 6',
        '  TYPE STANDARD', '  CURV -0.008 0 0 0 0 ""', '  DISZ 40.0',
        '  DIAM 6.0',
        'SURF 7',
        '  TYPE STANDARD', '  CURV 0.0', '  DISZ 0.0', '  DIAM 3.0',
        'BLNK',
    ]


def _with_lines(lines, surf, extra, after='  TYPE '):
    """Insert ``extra`` record lines into SURF ``surf`` (after its TYPE)."""
    out, cur = [], None
    for ln in lines:
        if ln.startswith('SURF '):
            cur = int(ln.split()[1])
        out.append(ln)
        if cur == surf and ln.startswith(after):
            out.extend('  ' + e for e in extra)
    return out


def _set_parm(lines, surf, k, value):
    out, cur, done = [], None, False
    for ln in lines:
        if ln.startswith('SURF '):
            cur = int(ln.split()[1])
        if cur == surf and ln.startswith(f'  PARM {k} '):
            ln = f'  PARM {k} {value}'
            done = True
        out.append(ln)
    assert done, (surf, k)
    return out


def _write(lines):
    fd, path = tempfile.mkstemp(suffix='.zmx', text=True)
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    return path


def _load(lines, **kw):
    path = _write(lines)
    try:
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter('always')
            rx = load_zemax_zmx(path, **kw)
    finally:
        os.unlink(path)
    return rx, [str(w.message) for w in wl]


def _refusal(lines, **kw):
    path = _write(lines)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            with pytest.raises(NotImplementedError) as ei:
                load_zemax_zmx(path, **kw)
    finally:
        os.unlink(path)
    return str(ei.value)


def _load_path(path, **kw):
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        rx = load_zemax_zmx(path, **kw)
    return rx, [str(w.message) for w in wl]


def _elem(rx, sn):
    (e,) = [e for e in rx['elements'] if e['surf_num'] == sn]
    return e


def _lens_surface(rx, sn):
    """The lens-only ``surfaces`` entry of Zemax surface ``sn``."""
    refr = [e for e in rx['elements'] if e['element_type'] == 'surface']
    (i,) = [k for k, e in enumerate(refr) if e['surf_num'] == sn]
    return rx['surfaces'][i]


# ==========================================================================
# a. STOP block
# ==========================================================================


def test_stop_block_keeps_surface_diam_and_clap():
    rx, _ = _load(_two_singlets())
    assert rx['stop'] == {
        'surf_num': 4, 'declared_surf_num': 4, 'in_window': True,
        'diam_radius_m': pytest.approx(4.5e-3, rel=1e-15),
        'clear_aperture_radius_m': pytest.approx(4.8e-3, rel=1e-15),
        'element_index': 2, 'lens_index': 2, 'on_mirror': False,
        # where the stop is centred (rulings revision): on the lens axis here
        'centre_m': (0.0, 0.0),
        'centre_frame': 'lens axis of the returned prescription'}
    # compatibility keys unchanged
    assert rx['stop_index'] == 2
    assert rx['aperture_diameter'] == pytest.approx(9.0e-3, rel=1e-15)


def test_stop_block_kept_when_the_window_excludes_the_stop():
    rx, msgs = _load(_two_singlets(), surface_range=(5, 6))
    st = rx['stop']
    assert (st['surf_num'], st['in_window']) == (4, False)
    assert st['element_index'] is None and st['lens_index'] is None
    assert st['diam_radius_m'] == pytest.approx(4.5e-3, rel=1e-15)
    assert st['clear_aperture_radius_m'] == pytest.approx(4.8e-3, rel=1e-15)
    assert rx['stop_index'] is None
    hits = [m for m in msgs if 'STOP' in m and 'SURF 4' in m
            and "prescription['stop']" in m]
    assert hits, msgs


def test_no_stop_gives_none():
    lines = [ln for ln in _two_singlets() if ln.strip() != 'STOP']
    rx, _ = _load(lines)
    assert rx['stop'] is None


@_NEEDS_DESIGN
@pytest.mark.parametrize('window, in_window, lens_index', [
    (None, True, 5), ((1, 14), True, 8), ((4, 8), False, None)])
def test_design_file_stop_block(window, in_window, lens_index):
    kw = {} if window is None else {'surface_range': window}
    if window == (1, 14):
        # s1-apertures step 2: this window holds the file's surface 2, a
        # user-defined (DLL) surface the loader cannot import with its
        # effect -- refused by default; this test is about the STOP block,
        # so it imports that surface as its base conic on purpose
        with pytest.raises(NotImplementedError,
                           match=r'surface 2 TYPE USERSURF'):
            _load_path(DESIGN_ZMX, **kw)
        kw['ignore_surface_types'] = ['USERSURF']
    rx, msgs = _load_path(DESIGN_ZMX, **kw)
    st = rx['stop']
    assert st['surf_num'] == 9
    assert st['in_window'] is in_window
    assert st['lens_index'] == lens_index
    assert rx['stop_index'] == lens_index
    assert st['diam_radius_m'] == pytest.approx(9.7220319728041265e-3,
                                                rel=1e-15)
    assert st['clear_aperture_radius_m'] == pytest.approx(9.8e-3, rel=1e-15)
    if not in_window:
        assert any("prescription['stop']" in m and 'SURF 9' in m
                   for m in msgs)


# ==========================================================================
# b. surface apertures
# ==========================================================================

_APERTURE_CASES = [
    ('CLAP 0.5 4.8 0', {'clear_aperture_min_radius_m': 0.5e-3,
                        'clear_aperture_radius_m': 4.8e-3}, True),
    ('OBSC 0 1.2 0', {'obscuration_min_radius_m': 0.0,
                      'obscuration_radius_m': 1.2e-3}, True),
    ('SQAP 3.5 2.5 0', {'rectangular_aperture_half_width_x_m': 3.5e-3,
                        'rectangular_aperture_half_width_y_m': 2.5e-3}, True),
    ('SQOB 1.5 0.5 0', {'rectangular_obscuration_half_width_x_m': 1.5e-3,
                        'rectangular_obscuration_half_width_y_m': 0.5e-3},
     True),
    ('ELAP 4 3 0', {'elliptical_aperture_half_width_x_m': 4e-3,
                    'elliptical_aperture_half_width_y_m': 3e-3}, True),
    ('ELOB 1 0.5 0', {'elliptical_obscuration_half_width_x_m': 1e-3,
                      'elliptical_obscuration_half_width_y_m': 0.5e-3}, True),
    ('FLAP 0 6 0', {'floating_aperture_radius_m': 6e-3}, True),
    ('OBDC 3.000000000000E-01 4.000000000000E-01',
     {'aperture_decenter_x_m': 0.3e-3, 'aperture_decenter_y_m': 0.4e-3},
     True),
    ('MEMA 6.5 0 0 0 1 ""', {'mechanical_radius_m': 6.5e-3}, False),
]


@pytest.mark.parametrize('record, want, clips', _APERTURE_CASES,
                         ids=[c[0].split()[0] for c in _APERTURE_CASES])
def test_each_aperture_record_lands_on_named_metre_keys(record, want, clips):
    rx, msgs = _load(_with_lines(_two_singlets(), 5, [record]))
    for where in (_elem(rx, 5), _lens_surface(rx, 5)):
        for k, v in want.items():
            assert where[k] == pytest.approx(v, rel=1e-12, abs=0.0), (k, where)
    listed = {a['surf_num']: a for a in rx['surface_apertures']}
    if clips:
        a = listed[5]
        assert a['in_window'] is True
        assert record in a['raw']
        for k, v in want.items():
            assert a[k] == pytest.approx(v, rel=1e-12, abs=0.0)
    else:
        # MEMA is mechanical, not a ray-clipping aperture
        assert 5 not in listed
    assert not any(record.split()[0] in m for m in msgs), msgs


def test_pickup_field_is_recorded():
    lines = _with_lines(_two_singlets(), 5, ['SQAP 3 3 0'])
    lines = _with_lines(lines, 6, ['SQAP 3 3 5'])
    rx, _ = _load(lines)
    assert _elem(rx, 6)['aperture_pickup_surf'] == 5
    assert 'aperture_pickup_surf' not in _elem(rx, 5)


@pytest.mark.parametrize('record', ['UDAP myaperture.uda 0',
                                    'CLAP 0 abc 0', 'SQAP 3'])
def test_an_aperture_record_that_cannot_be_decoded_warns_and_is_listed(
        record):
    rx, msgs = _load(_with_lines(_two_singlets(), 5, [record]))
    tok = record.split()[0]
    assert any(tok in m and 'surface 5' in m for m in msgs), msgs
    (a,) = [a for a in rx['surface_apertures'] if a['surf_num'] == 5]
    assert record in a['unparsed_records']


def test_an_aperture_outside_the_window_is_kept_and_named():
    rx, msgs = _load(_with_lines(_two_singlets(), 7, ['CLAP 0 2.5 0']))
    (a,) = [a for a in rx['surface_apertures'] if a['surf_num'] == 7]
    assert a['in_window'] is False
    assert a['clear_aperture_radius_m'] == pytest.approx(2.5e-3, rel=1e-15)
    assert any('SURF 7' in m and 'CLAP' in m for m in msgs), msgs


def test_no_aperture_records_add_no_surface_keys():
    """Files without aperture records keep their per-surface key sets."""
    rx, _ = _load(_two_singlets())
    assert set(_elem(rx, 5)) == {
        'element_type', 'radius', 'conic', 'aspheric_coeffs', 'glass_before',
        'glass_after', 'semi_diameter', 'surf_num', 'comment', 'is_stop'}
    assert set(_lens_surface(rx, 5)) == {
        'radius', 'conic', 'aspheric_coeffs', 'glass_before', 'glass_after',
        'is_stop', 'semi_diameter'}
    # the stop surface carries its CLAP
    assert set(_elem(rx, 4)) == {
        'element_type', 'radius', 'conic', 'aspheric_coeffs', 'glass_before',
        'glass_after', 'semi_diameter', 'surf_num', 'comment', 'is_stop',
        'clear_aperture_min_radius_m', 'clear_aperture_radius_m'}


@_NEEDS_DESIGN
def test_design_file_apertures_round_trip():
    rx, msgs = _load_path(DESIGN_ZMX)
    hw = 12.709694822356928e-3
    s9, s15, s16 = _elem(rx, 9), _elem(rx, 15), _elem(rx, 16)
    assert s9['clear_aperture_radius_m'] == pytest.approx(9.8e-3, rel=1e-15)
    assert s9['mechanical_radius_m'] == pytest.approx(11.227983652559095e-3,
                                                      rel=1e-15)
    for e in (s15, s16):
        assert e['rectangular_aperture_half_width_x_m'] == pytest.approx(
            hw, rel=1e-15)
        assert e['rectangular_aperture_half_width_y_m'] == pytest.approx(
            hw, rel=1e-15)
    assert s16['aperture_pickup_surf'] == 15
    assert 'aperture_pickup_surf' not in s15
    for sn in (29, 30):
        assert _elem(rx, sn)['floating_aperture_radius_m'] == pytest.approx(
            12.7e-3, rel=1e-15)
    listed = sorted(a['surf_num'] for a in rx['surface_apertures'])
    assert listed == [9, 15, 16, 29, 30]
    assert all(a['in_window'] for a in rx['surface_apertures'])
    # the lens-only surfaces carry them too
    assert _lens_surface(rx, 15)['rectangular_aperture_half_width_x_m'] == \
        pytest.approx(hw, rel=1e-15)
    # nothing about an aperture went unread
    assert not any('could not be decoded' in m for m in msgs)


@_NEEDS_DESIGN
def test_design_file_window_excluding_apertures_still_lists_them():
    # surface 2 (a user-defined DLL surface) is inside this window: refused
    # by default since s1-apertures step 2, imported as its base conic here
    # because the test is about the aperture records
    rx, msgs = _load_path(DESIGN_ZMX, surface_range=(1, 14),
                          ignore_surface_types=['USERSURF'])
    assert [(d['surf_num'], d['type']) for d in
            rx['ignored_surface_types']] == [(2, 'USERSURF')]
    by = {a['surf_num']: a for a in rx['surface_apertures']}
    assert sorted(by) == [9, 15, 16, 29, 30]
    assert by[9]['in_window'] is True
    assert all(by[sn]['in_window'] is False for sn in (15, 16, 29, 30))


@_NEEDS_REC
def test_opticstudio_saved_aperture_decenter():
    rx, _ = _load_path(os.path.join(ZOS_REC, 'rec_aperture_decenter.zmx'))
    e = _elem(rx, 14)
    assert e['clear_aperture_radius_m'] == pytest.approx(5e-3, rel=1e-15)
    assert e['aperture_decenter_x_m'] == pytest.approx(0.3e-3, rel=1e-12)
    assert e['aperture_decenter_y_m'] == pytest.approx(0.4e-3, rel=1e-12)


# ==========================================================================
# c. per-surface tilt / decenter (SCBD)
# ==========================================================================


def _crossed_with(surf, *records):
    return _with_lines(_crossed_doe_zmx(), surf, list(records))


def _kick_orders(rx, orders):
    from lumenairy.propagators.carrier import _normalise_doe_entry
    step = LAM / rx['diffractives'][0]['period']
    dL = dM = 0.0
    for k, (spec, m) in enumerate(zip(rx['diffractives'], orders)):
        out = _normalise_doe_entry(
            {'doe': spec, 'order': m, 'gap_before': 0.0, 'gap_after': 0.0},
            k, LAM, 'test')
        dL += out[3]
        dM += out[4]
    return dL / step, dM / step


def test_a_roll_about_z_on_a_dgrating_is_applied():
    rx, _ = _load(_crossed_with(6, 'SCBD 1 0 0 0 0 0 0 30'))
    # negative lines/um (270) inside the +90 roll, plus the surface's own 30
    assert [d['angle_deg'] for d in rx['diffractives']] == \
        [90.0, pytest.approx(30.0, abs=1e-12)]
    assert _kick_orders(rx, (0, -2)) == pytest.approx(
        (-math.sqrt(3.0), -1.0), abs=1e-12)
    (r,) = [r for r in rx['surface_tilt_decenter'] if r['surf_num'] == 6]
    assert (r['record'], r['position'], r['status']) == \
        ('SCBD', 'before', 'applied')
    assert r['tilt_z_deg'] == 30.0
    assert rx['ignored_tilt_decenter_records'] == []


def test_the_after_surface_record_is_scbd_2_and_says_after():
    """A-4: OpticStudio 2023 writes the after-surface record as ``SCBD 2``."""
    rx, _ = _load(_crossed_with(6, 'SCBD 2 0 0 0 0 0 0 -30'))
    (r,) = [r for r in rx['surface_tilt_decenter'] if r['surf_num'] == 6]
    assert (r['record'], r['position'], r['status']) == \
        ('SCBD', 'after', 'applied')
    # an AFTER record does not turn its own surface
    assert rx['diffractives'][1]['angle_deg'] == 0.0
    msg = _refusal(_crossed_with(6, 'SCBD 2 0 0 0 0 5 0 0'))
    assert 'after surface 6' in msg and 'SCBD 2' in msg
    rx2, _ = _load(_crossed_with(6, 'SCBD 2 0 0 0 0 5 0 0'),
                   ignore_surface_tilt_decenter=True)
    (r2,) = rx2['ignored_tilt_decenter_records']
    assert (r2['surf_num'], r2['record'], r2['position']) == \
        (6, 'SCBD', 'after')


def test_a_per_surface_tilt_x_stays_refused():
    msg = _refusal(_crossed_with(6, 'SCBD 1 0 0 0 0 2 0 0'))
    assert 'surface 6' in msg and 'tilt x 2' in msg
    assert 'ignore_surface_tilt_decenter=True' in msg


def test_a_per_surface_decenter_in_front_of_a_lens_is_refused():
    msg = _refusal(_crossed_with(9, 'SCBD 1 0 0 0.5 0 0 0 0'))
    assert 'surface 9' in msg and 'decenter x 0.5' in msg
    assert 'ignore_lens_decenter_tilt=True' in msg


def test_a_decenter_on_a_dgrating_undone_after_it_is_applied():
    rx, _ = _load(_crossed_with(6, 'SCBD 1 0 0 0.2 0 0 0 0',
                                'SCBD 2 0 0 -0.2 0 0 0 0'))
    # decenter x 0.2 mm in the +90-rolled frame = global +y 0.2 mm
    ox, oy = rx['diffractives'][1]['origin']
    assert ox == pytest.approx(0.0, abs=1e-18)
    assert oy == pytest.approx(0.2e-3, rel=1e-12)
    assert rx['ignored_lens_decenter_tilt'] == []


def _net_roll_deg(rx):
    """Net roll of the frame after every coordinate break and every applied
    per-surface record (all pure rolls in the variants used here)."""
    tot = sum(cb['tilt_z_deg'] for cb in rx['coord_breaks'])
    tot += sum(r['tilt_z_deg'] for r in rx['surface_tilt_decenter']
               if r['status'] == 'applied')
    return tot


@_NEEDS_TILT_VARIANT
# (review N8: the '_undone' file had the same content as this one -- the
# coordinate-return edit was never stored -- so it is not a second case)
@pytest.mark.parametrize('variant', ['v_roll0_s12_tiltz30'])
def test_the_opticstudio_saved_roll_variant_lands_on_zemax(
        zemax_glasses, variant):
    """The 30 deg roll before the second grating, as OpticStudio saved it,
    against its ZOS-API landings: the loader's kicks, rotated into the
    relay's own frame (the roll is not undone, so the relay and the image
    surface turn with it), traced through the file's post-DOE relay with the
    exact ray tracer.  Zemax reports landings in the image surface's local
    frame."""
    from lumenairy.raytrace import make_ray, trace

    from .test_dgrating_zemax_landing import LANDING_TOL_MM, _kick, _relay
    with open(os.path.join(ZOS_OUT, 'zos_variants.json')) as f:
        rows = {v['variant']: v for v in json.load(f)}['v_roll0_s12_tiltz30']
    rx, _ = _load_path(os.path.join(ZOS_OUT, variant + '.zmx'))
    assert [d['angle_deg'] for d in rx['diffractives']] == \
        [90.0, pytest.approx(300.0, abs=1e-12)]
    th = math.radians(_net_roll_deg(rx))
    assert math.degrees(th) == pytest.approx(30.0, abs=1e-12)
    n = 0
    for row in rows['rows']:
        dL, dM = _kick(rx['diffractives'], row['orders'])
        # global direction cosines -> the relay's frame (rolled by +th)
        lL = math.cos(th) * dL + math.sin(th) * dM
        lM = -math.sin(th) * dL + math.cos(th) * dM
        t = trace(make_ray(0.0, 0.0, lL, lM, wavelength=LAM), _relay(rx), LAM)
        x, y = float(t.image_rays.x[0]) * 1e3, float(t.image_rays.y[0]) * 1e3
        miss = math.hypot(x - row['x_mm'], y - row['y_mm'])
        assert miss < LANDING_TOL_MM, (
            f"{variant} orders {row['orders']}: ({x:+.9f}, {y:+.9f}) mm vs "
            f"Zemax ({row['x_mm']:+.9f}, {row['y_mm']:+.9f}) mm, miss "
            f"{miss * 1e6:.3f} nm")
        n += 1
    assert n == 5


@pytest.fixture
def zemax_glasses(monkeypatch):
    from .test_dgrating_zemax_landing import ZEMAX_INDEX_1310
    from lumenairy.glass import GLASS_REGISTRY
    for g, nidx in ZEMAX_INDEX_1310.items():
        monkeypatch.setitem(GLASS_REGISTRY, 'zmx1310:' + g,
                            (lambda wl, nidx=nidx: nidx))


# ==========================================================================
# d. A-5: COORDBRK decenter / tilt in front of lens surfaces
# ==========================================================================


def test_a_coordbreak_decenter_in_front_of_lenses_is_refused():
    lines = _set_parm(_crossed_doe_zmx(), 7, 1, '0.5')
    msg = _refusal(lines)
    assert 'surface 9' in msg and 'COORDBRK 7' in msg
    assert 'ignore_lens_decenter_tilt=True' in msg


def test_a_coordbreak_decenter_ignored_on_request_is_listed():
    lines = _set_parm(_crossed_doe_zmx(), 7, 1, '0.5')
    rx, msgs = _load(lines, ignore_lens_decenter_tilt=True)
    got = {r['surf_num']: r for r in rx['ignored_lens_decenter_tilt']}
    assert sorted(got) == [9, 10]
    for r in got.values():
        assert math.hypot(r['offset_x_m'], r['offset_y_m']) == \
            pytest.approx(0.5e-3, rel=1e-12)
        assert r['tilt_deg'] == pytest.approx(0.0, abs=1e-9)
    assert any('IGNORED on request' in m and 'surface 9' in m for m in msgs)
    # the flat prescription is the centred one, as before
    rx0, _ = _load(_crossed_doe_zmx())
    assert rx['thicknesses'] == rx0['thicknesses']


def test_an_uncancelled_roll_is_not_refused():
    rx, _ = _load(_set_parm(_crossed_doe_zmx(), 7, 5, '-60'))
    assert rx['ignored_lens_decenter_tilt'] == []


def _tilt_pair(gap_mm):
    """Base fixture with COORDBRK tilt x +2 deg (DISZ gap) and -2 deg (DISZ
    0) inserted between the stop plane and the second singlet."""
    out = []
    for ln in _two_singlets():
        if ln == 'SURF 5':
            out += ['SURF 5', '  TYPE COORDBRK', '  PARM 3 2.0',
                    f'  DISZ {gap_mm}',
                    'SURF 6', '  TYPE COORDBRK', '  PARM 3 -2.0', '  DISZ 0',
                    'SURF 7']
            continue
        if ln.startswith('SURF ') and int(ln.split()[1]) > 5:
            ln = f'SURF {int(ln.split()[1]) + 2}'
        out.append(ln)
    return out


def test_a_tilt_pair_undone_in_place_is_not_refused():
    rx, _ = _load(_tilt_pair(0.0))
    assert rx['ignored_lens_decenter_tilt'] == []


def test_a_tilt_pair_with_a_gap_between_decenters_the_lens_and_is_refused():
    msg = _refusal(_tilt_pair(5.0))
    assert 'surface 7' in msg and 'ignore_lens_decenter_tilt=True' in msg


def _periscope():
    """Singlet -- 50 mm -- 45 deg fold mirror -- 30 mm -- singlet, in the
    OpticStudio form (COORDBRK tilt, MIRROR, COORDBRK tilt, negative DISZ)."""
    return _HEADER + [
        'SURF 0', '  TYPE STANDARD', '  DISZ INFINITY', '  DIAM 1.0',
        'SURF 1', '  TYPE STANDARD', '  CURV 0.01', '  DISZ 3.0',
        '  GLAS N-BK7 0 0 1.5 50.0', '  DIAM 6.0',
        'SURF 2', '  TYPE STANDARD', '  CURV -0.01', '  DISZ 50.0',
        '  DIAM 6.0',
        'SURF 3', '  TYPE COORDBRK', '  PARM 3 45', '  DISZ 0',
        'SURF 4', '  TYPE STANDARD', '  GLAS MIRROR', '  DISZ 0',
        '  DIAM 10.0',
        'SURF 5', '  TYPE COORDBRK', '  PARM 3 45', '  DISZ -30.0',
        'SURF 6', '  TYPE STANDARD', '  CURV -0.01', '  DISZ -3.0',
        '  GLAS N-BK7 0 0 1.5 50.0', '  DIAM 6.0',
        'SURF 7', '  TYPE STANDARD', '  CURV 0.01', '  DISZ -40.0',
        '  DIAM 6.0',
        'SURF 8', '  TYPE STANDARD', '  DISZ 0', '  DIAM 3.0',
    ]


def test_a_proper_mirror_fold_is_not_refused():
    rx, _ = _load(_periscope())
    assert rx['ignored_lens_decenter_tilt'] == []
    assert len(rx['coord_breaks']) == 2


def test_a_fold_with_a_decenter_after_the_mirror_is_refused():
    out, cur = [], None
    for ln in _periscope():
        if ln.startswith('SURF '):
            cur = int(ln.split()[1])
        out.append(ln)
        if cur == 5 and ln == '  TYPE COORDBRK':
            out.append('  PARM 1 0.25')
    msg = _refusal(out)
    assert 'surface 6' in msg and 'COORDBRK 5' in msg


@_NEEDS_DESIGN
def test_design_file_a5_reproducer_is_refused(tmp_path):
    """The review's recheck_a_cb_lens.py: decenter x 0.5 mm on S13 (after the
    gratings, not undone) used to leave the relay unchanged with no
    warning."""
    with open(DESIGN_ZMX, encoding='utf-16') as f:
        text = f.read().replace('\r', '').split('\n')
    rx0, _ = _load_path(DESIGN_ZMX)
    assert rx0['ignored_lens_decenter_tilt'] == []
    out, cur = [], None
    for ln in text:
        if ln.startswith('SURF '):
            cur = int(ln.split()[1])
        if cur == 13 and ln.startswith('  PARM 1 '):
            ln = '  PARM 1 0.5'
        out.append(ln)
    p = tmp_path / 'probe_cb.zmx'
    p.write_text('\n'.join(out), encoding='utf-8')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(NotImplementedError) as ei:
            load_zemax_zmx(str(p))
    # S14 is a flat air-air plane (not a lens surface); S15 is the first
    # glass surface the decenter moves (global +y: the decenter acts in the
    # frame S11 rolled by +90 deg)
    msg = str(ei.value)
    assert 'surface 15' in msg and 'COORDBRK 13' in msg
    assert '+0.500000000) mm' in msg


# ==========================================================================
# e. A-6: multi-configuration rows, OpticStudio 2022+ layout
# ==========================================================================

_MCE_ROWS = [
    'MNUM 2 1',
    'PRAM  4   1 0.000000000000E+00 0 2 0 1 1 1.000000000000E+00 '
    '0.000000000000E+00 0 "" 0',
    'PRAM  4   2 -4.000000000000E+00 0 2 0 2 1 1.000000000000E+00 '
    '0.000000000000E+00 0 "" 0',
    'THIC  8   1 7.000000000000E+00 0 0 0 1 1 1.000000000000E+00 '
    '0.000000000000E+00 0 "" 0',
    'CONI  10   2 -1.000000000000E+00 0 0 0 1 1 1.000000000000E+00 '
    '0.000000000000E+00 0 "" 0',
]


def test_named_multiconfig_rows_are_captured():
    lines = [ln for ln in _crossed_doe_zmx() if ln != 'BLNK'] + _MCE_ROWS
    rx, msgs = _load(lines)
    cfg = rx['configurations']
    assert cfg['n_configs'] == 2
    ops = cfg['operands']
    assert [o['operand'] for o in ops] == ['PRAM', 'PRAM', 'THIC', 'CONI']
    assert [o['raw'] for o in ops] == _MCE_ROWS[1:]
    assert [(o['index'], o['config'], o['value']) for o in ops] == [
        (4, 1, 0.0), (4, 2, -4.0), (8, 1, 7.0), (10, 2, -1.0)]
    hits = [m for m in msgs if 'MULTI-CONFIGURATION' in m]
    assert hits and '4 operand row(s)' in hits[0], hits


def test_a_named_coni_row_does_not_overwrite_the_last_surface_conic():
    """The named rows follow the last SURF block; a row named after a surface
    keyword (``CONI``) used to be read as that last surface's conic."""
    lines = [ln for ln in _crossed_doe_zmx() if ln != 'BLNK'] + _MCE_ROWS
    # an explicit window that includes the last surface (SURF 11)
    rx, _ = _load(lines, surface_range=(1, 11))
    rx0, _ = _load(_crossed_doe_zmx(), surface_range=(1, 11))
    assert _elem(rx, 11)['conic'] == 0.0
    assert [e['conic'] for e in rx['elements']] == \
        [e['conic'] for e in rx0['elements']]


@_NEEDS_DESIGN
def test_design_file_multiconfig_rows():
    rx, msgs = _load_path(DESIGN_ZMX)
    ops = rx['configurations']['operands']
    pram = [(o['index'], o['config'], o['value']) for o in ops
            if o['operand'] == 'PRAM']
    assert pram == [(10, 1, 0.0), (10, 2, -4.0), (12, 1, 0.0), (12, 2, -2.0)]
    assert len(ops) == 18
    assert not any('0 MCON operand row' in m for m in msgs)


# ==========================================================================
# f. object_distance and a STOP after the first lens
# ==========================================================================


def test_object_distance_not_taken_from_a_stop_after_the_first_lens():
    rx, _ = _load(_two_singlets())
    # SURF 0 (20 mm) + SURF 1 (5 mm), as for a file without a STOP
    assert rx['object_distance'] == pytest.approx(25e-3, rel=1e-15)


def test_object_distance_from_a_stop_before_the_first_lens_is_unchanged():
    lines = [ln for ln in _two_singlets() if ln.strip() != 'STOP']
    lines = _with_lines(lines, 1, ['STOP'], after='SURF 1')
    rx, _ = _load(lines)
    assert rx['object_distance'] == pytest.approx(5e-3, rel=1e-15)


def test_txt_loader_object_distance_is_unchanged_for_a_later_stop(tmp_path):
    """Re-routed in review round 1: the .txt loader's values must not change
    in this package (its callers live outside the library), so it keeps its
    own rule -- a STOP after the first lens gives 0 -- while the .zmx loader
    sums from SURF 0."""
    rows = [
        'SURFACE DATA SUMMARY:',
        '',
        'Surf\tType\tRadius\tThickness\tGlass\tClear Diam\tChip Zone'
        '\tMech Diam\tConic\tComment',
        'OBJ\tSTANDARD\tInfinity\t20\t\t2\t0\t2\t0\t',
        '1\tSTANDARD\tInfinity\t5\t\t4\t0\t4\t0\t',
        '2\tSTANDARD\t100\t3\tN-BK7\t12\t0\t12\t0\t',
        '3\tSTANDARD\t-100\t10\t\t12\t0\t12\t0\t',
        'STO\tSTANDARD\tInfinity\t10\t\t9\t0\t9\t0\t',
        '5\tSTANDARD\t125\t3\tN-BK7\t12\t0\t12\t0\t',
        '6\tSTANDARD\t-125\t40\t\t12\t0\t12\t0\t',
        'IMA\tSTANDARD\tInfinity\t0\t\t2\t0\t2\t0\t',
    ]
    p = tmp_path / 'later_stop.txt'
    p.write_text('\n'.join(rows) + '\n', encoding='utf-8')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        rx = load_zemax_prescription_data_txt(str(p))
    assert rx['object_distance'] == 0.0


@_NEEDS_DESIGN
def test_design_file_object_distance():
    rx, _ = _load_path(DESIGN_ZMX)
    # SURF 0..3 DISZ = 0 + 0 + 0 + 47.803651596662547 mm
    assert rx['object_distance'] == pytest.approx(47.803651596662547e-3,
                                                  rel=1e-15)
    assert np.isfinite(rx['object_distance'])
