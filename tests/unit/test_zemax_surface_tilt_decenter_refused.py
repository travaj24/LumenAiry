"""A Zemax per-surface tilt / decenter is never silently dropped.

UPDATE (s1-apertures step 1): the transverse part of a record -- a roll about
z and a decenter -- is now IMPLEMENTED (folded into the DGRATING frames and
judged by the lens-axis check; tests in
``test_zemax_loader_keeps_file_records.py``, including the OpticStudio-saved
roll variant against its ZOS-API landings to 1 nm).  What the loader cannot
carry (a tilt about x / y, an undecoded flag, ...) stays refused, and a
decenter that leaves a lens surface off the flat axis is refused by the
lens-axis check.  OpticStudio 2023 writes the after-surface record as
``SCBD 2`` (finding A-4); ``SCAD`` is read as an after-surface record too.
The history below is kept as written.

OpticStudio lets any surface carry its own tilt and decenter (the surface's
Tilt/Decenter tab), saved as an ``SCBD`` record (before the surface) and an
``SCAD`` record (after it).  ``load_zemax_zmx`` does not implement them: it
used to import such a surface untilted and undecentred with no warning, so
every ray, grating order and landing after it was wrong with no symptom.  On
the review's OpticStudio-saved variant with a 30 deg tilt about z on the second
DGRATING (``SCBD 1 0 0 0 0 0 0 30``), Zemax moves the first grating's order -4
by 30 deg -- a 0.99 mm landing miss at the image -- while the loader's
azimuths stayed (90, 270).

Now a NON-ZERO record anywhere in the file raises ``NotImplementedError``
naming the surface and the record, unless the caller passes
``ignore_surface_tilt_decenter=True``; the prescription then lists every
ignored record under ``'ignored_tilt_decenter_records'`` (and a warning says
so).  An all-zero record changes nothing and is not refused.

Record layout: ``SCBD <3 flags> <decenter x> <decenter y> <tilt x> <tilt y>
<tilt z>`` (decenters in lens units, tilts in degrees).  The tilt-z position is
confirmed on an OpticStudio-written file; the refusal fires on ANY non-zero of
the five values, so it does not depend on the names of the other four.
"""
import os
import tempfile
import warnings

import pytest

from lumenairy.io.prescriptions_zemax import load_zemax_zmx

from tests.support.design_data import design_data_path

from .test_niche_d4_dgrating import _crossed_doe_zmx

KEY = 'ignored_tilt_decenter_records'

#: The review's OpticStudio-saved variant (local only).
TILTZ_ZMX = os.environ.get('LUMENAIRY_DGRATING_TILTZ_ZMX', design_data_path(
    'designs', 'larch', 'reports', 'review_s1_dgrating_ee',
    'repro', 'zos_out', 'v_roll0_s12_tiltz30.zmx'))


def _with_record(surf, record):
    """The crossed-pair fixture with one record line added to SURF ``surf``."""
    out, cur = [], None
    for ln in _crossed_doe_zmx():
        if ln.startswith('SURF '):
            cur = int(ln.split()[1])
        out.append(ln)
        if cur == surf and ln.startswith('  TYPE '):
            out.append('  ' + record)
    return out


def _load(lines, **kw):
    fd, path = tempfile.mkstemp(suffix='.zmx', text=True)
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    try:
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter('always')
            rx = load_zemax_zmx(path, **kw)
    finally:
        os.unlink(path)
    return rx, [str(w.message) for w in wl]


def test_tilt_about_z_on_a_dgrating_is_applied_by_default():
    """Was refused; now implemented (s1-apertures step 1): the roll turns the
    grating, 0 (negative lines/um inside the +90 roll) + 30 = 30 deg."""
    rx, warns = _load(_with_record(6, 'SCBD 1 0 0 0 0 0 0 30'))
    assert [d['angle_deg'] for d in rx['diffractives']] == [
        90.0, pytest.approx(30.0, abs=1e-12)]
    assert rx[KEY] == []
    (r,) = rx['surface_tilt_decenter']
    assert (r['surf_num'], r['record'], r['position'], r['status']) == (
        6, 'SCBD', 'before', 'applied')


def test_tilt_about_x_on_a_dgrating_is_refused_by_default():
    with pytest.raises(NotImplementedError) as ei:
        _load(_with_record(6, 'SCBD 1 0 0 0 0 0.5 0 0'))
    msg = str(ei.value)
    assert 'surface 6' in msg and 'SCBD' in msg and 'tilt x 0.5' in msg
    assert 'ignore_surface_tilt_decenter=True' in msg


def test_decenter_after_a_lens_surface_is_refused_by_default():
    # now refused by the lens-axis check: the decenter after surface 1 moves
    # the singlet's back surface (2) off the flat prescription's axis
    with pytest.raises(NotImplementedError) as ei:
        _load(_with_record(1, 'SCAD 1 0 0 0 0.5 0 0 0'))
    msg = str(ei.value)
    assert 'surface 1' in msg and 'SCAD' in msg and 'decenter y 0.5' in msg
    assert 'surface 2 (vertex offset' in msg
    assert 'ignore_lens_decenter_tilt=True' in msg


def test_ignored_on_request_and_recorded():
    rx, warns = _load(_with_record(6, 'SCBD 1 0 0 0 0 0 0 30'),
                      ignore_surface_tilt_decenter=True)
    rec = rx[KEY]
    assert len(rec) == 1
    r = rec[0]
    assert (r['surf_num'], r['record'], r['position']) == (6, 'SCBD',
                                                           'before')
    assert r['tilt_z_deg'] == 30.0
    assert (r['decenter_x_m'], r['decenter_y_m'], r['tilt_x_deg'],
            r['tilt_y_deg']) == (0.0, 0.0, 0.0, 0.0)
    assert r['raw'] == 'SCBD 1 0 0 0 0 0 0 30'
    assert any('IGNORED' in w and 'surface 6' in w for w in warns)
    # the rest of the import is the ordinary one: the record changed nothing
    assert [d['angle_deg'] for d in rx['diffractives']] == [90.0, 0.0]


def test_decenter_is_recorded_in_metres():
    rx, _ = _load(_with_record(1, 'SCAD 1 0 0 0 0.5 0 0 0'),
                  ignore_surface_tilt_decenter=True)
    (r,) = rx[KEY]
    assert (r['surf_num'], r['record'], r['position']) == (1, 'SCAD',
                                                           'after')
    assert r['decenter_y_m'] == pytest.approx(0.5e-3, rel=1e-15)


@pytest.mark.parametrize('surf, record', [
    (6, 'SCBD 1 0 0 0 0 0 0 0'),
    (1, 'SCAD 1 0 0 0.000000000000E+00 0.000000000000E+00 '
        '0.000000000000E+00 0.000000000000E+00 0.000000000000E+00'),
])
def test_zero_records_are_not_refused(surf, record):
    rx, warns = _load(_with_record(surf, record))
    assert rx[KEY] == []
    assert not any('tilt/decenter' in w for w in warns)


def test_no_records_gives_an_empty_list():
    rx, _ = _load(_crossed_doe_zmx())
    assert rx[KEY] == []


@pytest.mark.skipif(not os.path.isfile(TILTZ_ZMX),
                    reason='review variant .zmx not present (local-only check)')
def test_the_opticstudio_saved_tilt_variant_is_applied_or_ignored():
    """Was refused; the roll is now applied (its landings are checked against
    ZOS-API in test_zemax_loader_keeps_file_records.py), and the opt-out still
    imports the file as if the record were absent."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        rx = load_zemax_zmx(TILTZ_ZMX)
        rx_ign = load_zemax_zmx(TILTZ_ZMX, ignore_surface_tilt_decenter=True)
    assert rx[KEY] == []
    assert [d['angle_deg'] for d in rx['diffractives']] == [
        90.0, pytest.approx(300.0, abs=1e-12)]
    (r,) = rx_ign[KEY]
    assert (r['surf_num'], r['record'], r['position'], r['tilt_z_deg']) == (
        12, 'SCBD', 'before', 30.0)
    assert [d['angle_deg'] for d in rx_ign['diffractives']] == [90.0, 270.0]
