"""A surface TYPE the loader imports without its optical effect is REFUSED
when it lies inside the imported window (s1-apertures step 2, coordinator
ruling on dropped surface types).

The default for an unknown type is refusal: only the types in
``_ZEMAX_FULLY_IMPORTED_TYPES`` (STANDARD, EVENASPH, QBFS, QCON, COORDBRK,
DGRATING) import silently, so a new type stays refused until someone adds
it.  One keyword, ``ignore_surface_types=[...]``, imports the named types as
their base conic; the prescription then lists each such surface with the
PARM / XDAT rows that were NOT read.  Outside the window: only the existing
window warning.  DGRATING: unchanged (its grating data is carried in
``'diffractives'``).

Each refusal test failed before this change (the surface was imported as a
plain conic with a warning).
"""
import os
import tempfile
import warnings

import pytest

from lumenairy.io.prescriptions_zemax import load_zemax_zmx

from tests.support.design_data import design_data_path

from .test_niche_d4_dgrating import _crossed_doe_zmx
from .test_zemax_loader_keeps_file_records import _two_singlets

_ACHROMAT_DIR = design_data_path('designs', 'larch',
                                 'candidates')
ACHROMATS = ['study45_H2q_achromat', 'study45_H2x_achromat', 'study45_H5b_achromat',
             'study45_H5frozen_achromat', 'study45_H5q_achromat',
             'study45_ladder_R1', 'study45_ladder_R1g', 'study45_ladder_RB',
             'test_asph', 'test_H1_pass1', 'test_H2q_step4']
_RSA = design_data_path('designs')
RUNNER_FILES = {
    'cedar': r'cedar\cedar.zmx',
    'willow': r'willow\willow.zmx',
    'birch':
        r'birch\birch.zmx',
    'larch': r'larch\larch_doe.zmx',
}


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


def _retype(lines, surf, type_line, extra=()):
    """Give SURF ``surf`` the TYPE line ``type_line`` and extra rows."""
    out, cur = [], None
    for ln in lines:
        if ln.startswith('SURF '):
            cur = int(ln.split()[1])
        if cur == surf and ln.startswith('  TYPE '):
            out.append('  ' + type_line)
            out.extend('  ' + e for e in extra)
            continue
        out.append(ln)
    return out


# (type line, extra rows, words the message must carry about what is lost)
_CASES = [
    ('TYPE BINARY_2', ['PARM 0 1', 'XDAT 1 3 0 0 1 0 0 ""',
                       'XDAT 2 3.3 0 0 1 0 0 ""', 'XDAT 3 -1624 0 0 1 0 0 ""'],
     'BINARY_2', 'radial diffractive phase'),
    ('TYPE PARAXIAL', ['PARM 1 100'], 'PARAXIAL', 'focal length'),
    ('TYPE TOROIDAL', ['PARM 1 100'], 'TOROIDAL', 'second radius'),
    ('TYPE BICONICX', ['PARM 1 0.02'], 'BICONICX', 'x radius'),
    ('TYPE QED_TYPE', ['PARM 1 0.001'], 'QED_TYPE', 'Q-type asphere'),
    ('TYPE GRINSUR1', ['PARM 1 6'], 'GRINSUR1', 'gradient-index'),
    ('TYPE USERSURF us_gskew.dll', ['PARM 1 0.004'], 'USERSURF',
     'user-defined'),
    ('TYPE MADE_UP_TYPE', ['PARM 1 1'], 'MADE_UP_TYPE', 'does not decode'),
]
_IDS = [c[2] for c in _CASES]


@pytest.mark.parametrize('type_line, extra, t, lost', _CASES, ids=_IDS)
def test_a_dropped_type_inside_the_window_is_refused(type_line, extra, t,
                                                     lost):
    msg = _refusal(_retype(_two_singlets(), 5, type_line, extra))
    assert f'surface 5 TYPE {t}' in msg
    assert lost in msg
    assert f"ignore_surface_types=['{t}']" in msg


@pytest.mark.parametrize('type_line, extra, t, lost', _CASES, ids=_IDS)
def test_the_override_imports_it_and_records_what_was_not_read(
        type_line, extra, t, lost):
    rx, _ = _load(_retype(_two_singlets(), 5, type_line, extra),
                  ignore_surface_types=[t])
    (r,) = rx['ignored_surface_types']
    assert (r['surf_num'], r['type']) == (5, t)
    assert lost in r['lost']
    n_xdat = sum(1 for e in extra if e.startswith('XDAT'))
    n_parm = sum(1 for e in extra if e.startswith('PARM'))
    assert r['unread'] == {'PARM': n_parm, 'XDAT': n_xdat}


def test_a_dropped_type_outside_the_window_only_warns():
    """SURF 1 (a flat dummy before the first glass, outside the automatic
    window) carries the type: only the window warning names it."""
    rx, msgs = _load(_retype(_two_singlets(), 1, 'TYPE USERSURF us_gskew.dll',
                             ['PARM 1 0.004']))
    assert rx['ignored_surface_types'] == []
    assert any('EXCLUDES' in m and 'SURF 1 (TYPE USERSURF' in m
               for m in msgs)


def test_dgrating_is_unchanged():
    rx, _ = _load(_crossed_doe_zmx())
    assert len(rx['diffractives']) == 2
    assert rx['ignored_surface_types'] == []


def test_fully_imported_types_load_without_the_keyword():
    lines = _retype(_two_singlets(), 5, 'TYPE EVENASPH', ['PARM 2 1e-5'])
    rx, _ = _load(lines)
    assert rx['ignored_surface_types'] == []


def test_the_keyword_is_case_insensitive_and_names_only_its_types():
    lines = _retype(_two_singlets(), 5, 'TYPE BINARY_2', ['PARM 0 1'])
    lines = _retype(lines, 6, 'TYPE TOROIDAL', ['PARM 1 100'])
    msg = _refusal(lines, ignore_surface_types=['binary_2'])
    assert 'surface 6 TYPE TOROIDAL' in msg
    assert 'surface 5' not in msg
    rx, _ = _load(lines, ignore_surface_types=['binary_2', 'toroidal'])
    assert [r['type'] for r in rx['ignored_surface_types']] == [
        'BINARY_2', 'TOROIDAL']


# --- local files ------------------------------------------------------------


@pytest.mark.skipif(not os.path.isdir(_ACHROMAT_DIR),
                    reason='achromat candidates not present (local)')
@pytest.mark.parametrize('name', ACHROMATS)
def test_the_candidates_refuse_and_load_with_the_override(name):
    path = os.path.join(_ACHROMAT_DIR, name + '.zmx')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(NotImplementedError) as ei:
            load_zemax_zmx(path)
        rx = load_zemax_zmx(path, ignore_surface_types=['BINARY_2'])
    msg = str(ei.value)
    assert 'TYPE BINARY_2' in msg and 'radial diffractive phase' in msg
    assert "ignore_surface_types=['BINARY_2']" in msg
    recs = rx['ignored_surface_types']
    assert recs and all(r['type'] == 'BINARY_2' for r in recs)
    assert sum(r['unread']['XDAT'] for r in recs) > 0


@pytest.mark.parametrize('design', sorted(RUNNER_FILES))
def test_the_runner_calls_still_load(design):
    """The design runners' call, load_zemax_zmx(file) with no keyword, on
    designs cedar / willow / birch / larch (the USERSURF surfaces of birch / larch lie
    outside the automatic window)."""
    path = os.path.join(_RSA, RUNNER_FILES[design])
    if not os.path.isfile(path):
        pytest.skip('design file not present (local)')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        rx = load_zemax_zmx(path)
    assert rx['ignored_surface_types'] == []


# --- review conditions (s1-surface-types review, C1-C3 and the marker) ------

_ZHEAD = ['VERS 221221 15 20120530 20120530', 'MODE SEQ', 'NAME ',
          'UNIT MM X W X CM MR CPMM', 'ENPD 10', 'WAVM 1 0.55 1', 'PWAV 1']


def _air_type_singlet(type_name, where):
    """An f ~ 50 mm N-BK7 singlet (object at infinity) with an air surface of
    TYPE ``type_name`` carrying PARM 1 1 / PARM 2 5 BEHIND the glass (as in
    the review's OpticStudio file: SURF 3, 20 mm after the singlet) or IN
    FRONT of it (SURF 1, 10 mm before)."""
    air = ['  TYPE ' + type_name, '  CURV 0.0', '  PARM 1 1', '  PARM 2 5',
           '  DIAM 2.75']
    glass = [['  TYPE STANDARD', '  STOP', '  CURV 0.02', '  DISZ 5',
              '  GLAS N-BK7 0 0 1.5 40', '  DIAM 5'],
             ['  TYPE STANDARD', '  CURV -0.02', '  DIAM 4.85']]
    if where == 'behind':
        rows = [glass[0], glass[1] + ['  DISZ 20'], air + ['  DISZ 60']]
    else:
        rows = [air + ['  DISZ 10'], glass[0], glass[1] + ['  DISZ 60']]
    out = list(_ZHEAD) + ['SURF 0', '  TYPE STANDARD', '  CURV 0.0',
                          '  DISZ INFINITY']
    for k, r in enumerate(rows, start=1):
        out += [f'SURF {k}'] + r
    out += [f'SURF {len(rows) + 1}', '  TYPE STANDARD', '  CURV 0.0',
            '  DISZ 0', 'BLNK']
    return out


_OS_AIR_TYPES = ['PARAX_XY', 'HOLOGRM1', 'GRID_PHA', 'SZERNPHA', 'FZERNPHA',
                 'RGRATING', 'ZONEPLAT']


@pytest.mark.parametrize('t', _OS_AIR_TYPES)
def test_an_opticstudio_air_phase_type_behind_the_glass_is_refused(t):
    """C2.  The air-powered names that extend the automatic window are the
    ones OpticStudio 2023 R1 WRITES.  Before, a PARAX_XY 20 mm behind a
    singlet (OpticStudio: marginal ray at the image -3.46 mm without it,
    -828.8 mm with it) fell outside the window: the singlet loaded alone,
    with only the window warning.  Now the surface joins the window and the
    type rule refuses it."""
    msg = _refusal(_air_type_singlet(t, 'behind'))
    assert f'surface 3 TYPE {t}' in msg
    assert f"ignore_surface_types=['{t}']" in msg


def test_an_opticstudio_air_phase_type_in_front_of_the_glass_is_refused():
    msg = _refusal(_air_type_singlet('PARAX_XY', 'in_front'))
    assert 'surface 1 TYPE PARAX_XY' in msg
    assert 'x / y focal lengths' in msg


@pytest.mark.parametrize('t', ['PARAXIALXY', 'HOLOGRAM1', 'GRID_PHASE',
                               'ZERNPHASE'])
def test_the_old_air_type_spellings_still_extend_the_window(t):
    msg = _refusal(_air_type_singlet(t, 'behind'))
    assert f'surface 3 TYPE {t}' in msg


# Review C2, second round (coordinator ruling: invert the list).  Measured in
# OpticStudio 2023 R1 in air 20 mm behind a singlet (largest real-ray change
# at the image): ABCDSURF 7.97 mm, ELLIGRAT / ELLIGRA2 17.26 mm, VARLSGRT
# 0.166 mm; the rest are phase / grating / hologram types by definition (not
# measured: the review's parameters did nothing or failed the ray).
_ACTING_IN_AIR = ['ABCDSURF', 'ELLIGRAT', 'ELLIGRA2', 'VARLSGRT', 'HOLOGRM2',
                  'AZERNPHA', 'TOROGRAT', 'TOROGRAX', 'TOROHOLO', 'OFABHOL1']


@pytest.mark.parametrize('t', _ACTING_IN_AIR)
def test_a_type_not_known_inert_behind_the_glass_is_refused(t):
    """Before, these loaded with only the window warning (not on the old
    'acting in air' list); now every type not on the inert list extends the
    window and the type rule refuses it."""
    msg = _refusal(_air_type_singlet(t, 'behind'))
    assert f'surface 3 TYPE {t}' in msg
    assert f"ignore_surface_types=['{t}']" in msg


def test_an_invented_type_name_in_air_is_refused():
    msg = _refusal(_air_type_singlet('NO_SUCH_TYPE', 'behind'))
    assert 'surface 3 TYPE NO_SUCH_TYPE' in msg
    msg = _refusal(_air_type_singlet('NO_SUCH_TYPE', 'in_front'))
    assert 'surface 1 TYPE NO_SUCH_TYPE' in msg


# The pure-sag types on the inert list (review final pass): each measured
# with non-zero parameters both in air (no effect) and as the front surface
# of the glass lens (a visible effect).  The evidence is vendored in
# data/zemax_inert_in_air_measured.json (built from the review's logs).
_INERT_TYPES = ['ALTERNAO', 'AZERNSAG', 'CONJUGAT', 'CUSPLINE', 'EVENASPH',
                'FZERNSAG', 'GRID_SAG', 'IRREGULA', 'ODDASPHE', 'ODDCOSIN',
                'POLYNOMI', 'QED_TYPE', 'QFREEFORM', 'RADNURBS', 'SUPERCON',
                'SZERNSAG', 'TILTSURF', 'XCUSPLIN']
# Off the list: measured only with zero coefficients (no coefficient cell
# reached in either of the review's runs), or (PERIODIC) a glass effect of
# 3.3e-6 mm that does not show the parameters acted -- refused in air.
_NOT_SHOWN_INERT = ['XASPHERE', 'XOSPHERE', 'XPOLYNOM', 'OFFAXISCF',
                    'PERIODIC']

_INERT_DATA = os.path.join(os.path.dirname(__file__), 'data',
                           'zemax_inert_in_air_measured.json')
_REVIEW_LOGS = os.path.join(
    _RSA, r'larch\reports\review_s1_surface_types\logs')


def _vendored():
    import json
    with open(_INERT_DATA, encoding='ascii') as f:
        return json.load(f)


def test_the_loader_inert_list_is_the_measured_one():
    """The loader's list equals the vendored evidence's listed types; each
    carries an air change at round-off level (<= 1.8e-15 mm) AND a glass
    change >= 1e-4 mm (the parameters acted), and the loader's stored pair
    is the file's to 4 significant figures.  Never skipped."""
    from lumenairy.io import prescriptions_zemax as pz
    data = _vendored()['listed']
    got = pz._ZEMAX_INERT_IN_AIR_MEASURED_MM
    assert sorted(data) == _INERT_TYPES
    assert sorted(got) == sorted(data)
    assert pz._ZEMAX_INERT_IN_AIR_TYPES == (
        {'STANDARD', 'COORDBRK'} | set(data))
    assert not set(_NOT_SHOWN_INERT) & pz._ZEMAX_INERT_IN_AIR_TYPES
    for t, row in data.items():
        assert row['air_mm'] <= 1.8e-15, t
        assert row['glass_mm'] >= 1e-4, t
        assert row['parameters_set'] > 0, t
        assert got[t][0] == pytest.approx(row['air_mm'], rel=1e-3), t
        assert got[t][1] == pytest.approx(row['glass_mm'], rel=1e-3), t


@pytest.mark.skipif(
    not os.path.isfile(os.path.join(_REVIEW_LOGS, 'zos_inert_check.json')),
    reason="the review's measurement logs are not present (local)")
def test_the_vendored_evidence_matches_the_reviews_logs():
    """The vendored file is the review's second run (zos_inert_check.json:
    base radius 30 mm, every free parameter set; ODDCOSIN from
    zos_inert_check2.json, coefficients 1e-7, because 1e-3 failed a ray in
    air), exactly."""
    import json
    data = _vendored()
    rows = dict(data['listed'])
    rows.update(data['not_listed'])
    by_os = {r['opticstudio_type']: (t, r) for t, r in rows.items()}
    with open(os.path.join(_REVIEW_LOGS, 'zos_inert_check.json')) as f:
        run_a = {d['want']: d for d in json.load(f)}
    with open(os.path.join(_REVIEW_LOGS, 'zos_inert_check2.json')) as f:
        run_b = {d['want']: d for d in json.load(f)}
    assert set(by_os) <= set(run_a)
    for os_name, (t, r) in by_os.items():
        d = run_b[os_name] if r['source_run'].startswith('run 2b') else (
            run_a[os_name])
        assert r['air_mm'] == d['air']['max_change_mm'], t
        assert r['glass_mm'] == d['glass']['max_change_mm'], t


@pytest.mark.parametrize('t', _NOT_SHOWN_INERT)
def test_a_type_not_shown_inert_in_air_is_refused(t):
    msg = _refusal(_air_type_singlet(t, 'behind'))
    assert f'surface 3 TYPE {t}' in msg


@pytest.mark.parametrize('t', _INERT_TYPES)
def test_a_type_measured_inert_in_air_is_left_out_with_the_warning(t):
    """The inert list: pure-sag types the review measured with non-zero
    parameters -- no effect in air, a visible one in glass.  Behind the glass
    such a surface stays outside the window, named by the window warning
    only."""
    rx, msgs = _load(_air_type_singlet(t, 'behind'))
    assert [e['surf_num'] for e in rx['elements']] == [1, 2]
    assert any('EXCLUDES' in m and f'SURF 3 (TYPE {t}' in m for m in msgs)


def test_the_usersurf_exception_in_air_is_left_out_with_the_warning():
    """The one named exception (coordinator, pending the user's answer on
    the us_gskew surfaces of designs birch / larch): a USERSURF outside the glass
    span is left out with the window warning."""
    rx, msgs = _load(_air_type_singlet('USERSURF us_gskew.dll', 'behind'))
    assert [e['surf_num'] for e in rx['elements']] == [1, 2]
    assert rx['ignored_surface_types'] == []
    assert any('EXCLUDES' in m and 'SURF 3 (TYPE USERSURF' in m for m in msgs)


@pytest.mark.parametrize('surf', [5, 6], ids=['glass_after', 'glass_before'])
def test_a_sag_type_with_glass_on_one_side_falls_under_the_type_rule(surf):
    """A sag type that is inert in AIR is not inert at a glass boundary:
    with glass on one side (S5 enters the second singlet, S6 leaves it) the
    surface is inside the glass span and the type rule refuses it."""
    msg = _refusal(_retype(_two_singlets(), surf, 'TYPE ODDASPHE',
                           ['PARM 1 0.001']))
    assert f'surface {surf} TYPE ODDASPHE' in msg


def test_the_air_phase_override_loads_the_surface_inside_the_window():
    rx, _ = _load(_air_type_singlet('PARAX_XY', 'behind'),
                  ignore_surface_types=['PARAX_XY'])
    assert [e['surf_num'] for e in rx['elements']] == [1, 2, 3]
    assert [(r['surf_num'], r['type']) for r in
            rx['ignored_surface_types']] == [(3, 'PARAX_XY')]


def test_each_ignored_surface_carries_a_marker_through_scale_and_save_load():
    """The override flags each imported surface itself, not only the
    top-level list, so code that iterates the surfaces cannot take the base
    conic for the whole surface.  The marker is the TYPE name (not a length):
    scale_prescription and the library's JSON save / load keep it."""
    import json

    from lumenairy.io.prescriptions_transforms import scale_prescription
    from lumenairy.user_library import (
        _deserialize_prescription,
        _serialize_prescription,
    )
    rx, _ = _load(_retype(_two_singlets(), 5, 'TYPE BINARY_2',
                          ['PARM 0 1', 'XDAT 1 3 0 0 1 0 0 ""']),
                  ignore_surface_types=['BINARY_2'])

    def marked(p):
        el = {e['surf_num']: e.get('ignored_surface_type')
              for e in p['elements']}
        su = [s.get('ignored_surface_type') for s in p['surfaces']]
        return el, su

    el, su = marked(rx)
    assert el[5] == 'BINARY_2'
    assert [k for k, v in el.items() if v is not None] == [5]
    assert su.count('BINARY_2') == 1 and su.count(None) == len(su) - 1
    for p in (scale_prescription(rx, 0.5),
              _deserialize_prescription(json.loads(json.dumps(
                  _serialize_prescription(rx))))):
        assert marked(p) == (el, su)


def test_a_fully_decoded_load_carries_no_marker():
    rx, _ = _load(_two_singlets())
    assert all('ignored_surface_type' not in e for e in rx['elements'])
    assert all('ignored_surface_type' not in s for s in rx['surfaces'])


@pytest.mark.parametrize('t', ['QBFS', 'QCON'])
def test_qbfs_qcon_load_by_the_library_convention_with_a_warning_and_a_key(t):
    """C1.  OpticStudio 2023 R1 never writes QBFS / QCON (its Q types are
    QED_TYPE and QFREEFORM, both refused).  These names are decoded by this
    library's own convention, not verified against OpticStudio: they keep
    loading (no behaviour change), with ONE warning saying so and a result
    key naming the surfaces."""
    rx, msgs = _load(_retype(_two_singlets(), 5, 'TYPE ' + t,
                             ['PARM 0 3', 'PARM 1 0.001']))
    assert rx['library_convention_surface_types'] == [
        {'surf_num': 5, 'type': t}]
    hits = [m for m in msgs if f'surface 5 TYPE {t}' in m
            and "library's own convention" in m]
    assert len(hits) == 1
    assert 'not verified against OpticStudio' in hits[0]
    assert rx['ignored_surface_types'] == []


def test_no_library_convention_surface_means_an_empty_key_and_no_warning():
    rx, msgs = _load(_two_singlets())
    assert rx['library_convention_surface_types'] == []
    assert not any("library's own convention" in m for m in msgs)


def test_review_wording_binary2_and_qed_type():
    """C3: BINARY_2 also loses its even-asphere PARM terms; QED_TYPE is the
    rotationally symmetric Q-type asphere (not a freeform)."""
    m = _refusal(_retype(_two_singlets(), 5, 'TYPE BINARY_2', ['PARM 0 1']))
    assert 'radial diffractive phase' in m and 'even-asphere' in m
    m = _refusal(_retype(_two_singlets(), 5, 'TYPE QED_TYPE',
                         ['PARM 1 0.001']))
    assert 'rotationally symmetric Q-type asphere' in m
    assert 'freeform' not in m


def test_a_lone_gradient_index_surface_is_named_in_the_error():
    """GRINSUR1 carries its medium in the PARM table, not a GLAS row, so a
    file whose only lens surface is one finds no glass span; the error now
    names the surface and its type instead of the generic text."""
    lines = list(_ZHEAD) + [
        'SURF 0', '  TYPE STANDARD', '  CURV 0.0', '  DISZ INFINITY',
        'SURF 1', '  TYPE GRINSUR1', '  CURV 0.02', '  PARM 1 6',
        '  PARM 2 1e-05', '  DISZ 5', '  DIAM 6',
        'SURF 2', '  STOP', '  TYPE STANDARD', '  CURV -0.02', '  DISZ 90',
        '  DIAM 6',
        'SURF 3', '  TYPE STANDARD', '  CURV 0.0', '  DISZ 0', 'BLNK']
    path = _write(lines)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            with pytest.raises(ValueError) as ei:
                load_zemax_zmx(path)
    finally:
        os.unlink(path)
    assert 'surface 1 TYPE GRINSUR1' in str(ei.value)
