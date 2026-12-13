"""An off-axis SOURCE is not a misaligned lens (s1-apertures step 1, rulings).

Design cedar has its object, then the STOP 4 mm later (SURF 1), then a COORDBRK
(SURF 2) that decenters everything after it by +0.6 mm in y and is never
undone, with one on-axis field.  That is an off-axis source in front of a
centred lens, not a misalignment.  The loader (step 1, first commit) refused
it as "lens surfaces off the flat axis".  Now:

* a pure transverse decenter between the object and the first lens surface,
  never undone, is ACCEPTED.  The returned prescription is centred on the
  lens (correct and complete); the offset is returned as
  ``prescription['object_offset_m']`` -- the object's (x, y) relative to the
  lens axis, in metres, in the frame of the returned prescription -- and
  warned once.  SIGN, measured with ZOS-API on design cedar (not assumed): the
  lens is shifted +0.6 mm in y, so ``object_offset_m == (0.0, -0.0006)``; the
  Zemax chief ray (on-axis field, pupil centre) crosses the first lens
  surface at local y = -0.600000000 mm.
* a lens-to-lens decenter / tilt, a tilt of the whole lens from the object
  (alone or with a decenter) stays REFUSED (``ignore_lens_decenter_tilt``).
* the STOP block says where the stop is centred: ``'centre_m'`` (x, y) in
  ``'centre_frame'`` = the lens axis of the returned prescription.  Design
  cedar's stop lies on the source side of the decenter, so its centre is the
  source's, (0, -0.6) mm.  Inside the surface window such a stop would
  become a lens-only surface that apply_real_lens centres on the axis, so
  that is refused instead.
* DGRATING frames are expressed in the same (lens) frame: design cedar's grating
  origin was (0, +0.6) mm (the object's frame); it is (0, 0) now.

Evidence (local; ZOS-API values embedded): the library's chief ray, launched
at ``object_offset_m`` through the centred prescription, lands on the ZOS-API
chief-ray points at the first lens surface, after the grating, through both
mirror passes and at the image, to round-off; launched on axis it misses the
first lens surface by exactly the offset.
"""
import os
import tempfile
import warnings

import numpy as np
import pytest

from lumenairy.io.prescriptions_zemax import load_zemax_zmx

from tests.support.design_data import design_data_path

from .test_niche_d4_dgrating import LAM, _crossed_doe_zmx
from .test_zemax_loader_keeps_file_records import _two_singlets

D_CEDAR_ZMX = os.environ.get('LUMENAIRY_D_CEDAR_ZMX', design_data_path(
    'designs', 'cedar', 'cedar.zmx'))
_NEEDS_D_CEDAR = pytest.mark.skipif(not os.path.isfile(D_CEDAR_ZMX),
                                reason='design-cedar .zmx not present (local)')

#: ZOS-API (OpticStudio 2023 R1) chief ray of design cedar, on-axis field, pupil
#: centre, wave 1 (1.31 um): REAX / REAY [mm] at Zemax surfaces (local
#: coordinates of each surface).  S4 = first lens surface, S9 = last surface
#: before the DGRATING (S10), S26 / S30 = after the retro mirror (S19) and
#: around the fold (S27-S29), S39 = image.
ZOS_CHIEF_D_CEDAR = {
    4: (0.0, -0.6), 9: (0.0, -0.3167501670874462),
    26: (0.0, 1.8183032748431627), 30: (0.0, 0.7805674595982383),
    39: (0.0, -1.8731057238602895)}
#: INDX of F_SILICA at 1.31 um as OpticStudio reports it (design cedar).
D_CEDAR_F_SILICA_1310 = 1.4468043175079375
#: design cedar's last gap, SURF 38 DISZ (to the image, SURF 39) [mm]; the flat
#: prescription leaves the trailing gap to the caller.
D_CEDAR_IMAGE_GAP_MM = 8.5036621407684514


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


def _insert_cb(lines, before_surf, parms, disz=0.0):
    """Insert a COORDBRK in front of SURF ``before_surf``, renumbering."""
    out = []
    for ln in lines:
        if ln.startswith('SURF '):
            n = int(ln.split()[1])
            if n == before_surf:
                out += [f'SURF {n}', '  TYPE COORDBRK']
                out += [f'  PARM {k} {v}' for k, v in sorted(parms.items())]
                out += [f'  DISZ {disz}']
            if n >= before_surf:
                ln = f'SURF {n + 1}'
        out.append(ln)
    return out


def _move_stop(lines, to_surf):
    out = []
    for ln in lines:
        if ln.strip() == 'STOP':
            continue
        out.append(ln)
        if ln == f'SURF {to_surf}':
            out.append('  STOP')
    return out


# ==========================================================================
# case b: a pure source decenter in front of the first lens surface
# ==========================================================================


def test_a_source_decenter_is_accepted_and_returned():
    base, _ = _load(_two_singlets())
    rx, msgs = _load(_insert_cb(_two_singlets(), 2, {2: 0.6}))
    assert rx['object_offset_m'] == (0.0, pytest.approx(-0.6e-3, rel=1e-12))
    assert rx['ignored_lens_decenter_tilt'] == []
    # the returned prescription is the centred one
    assert rx['thicknesses'] == base['thicknesses']
    assert [s['radius'] for s in rx['surfaces']] == \
        [s['radius'] for s in base['surfaces']]
    hits = [m for m in msgs if 'object_offset_m' in m]
    assert len(hits) == 1 and '-0.600000) mm' in hits[0]
    assert 'Launch the source at that offset' in hits[0]
    # the stop (after the first lens) is centred on the lens axis
    assert rx['stop']['centre_m'] == (0.0, 0.0)
    assert rx['stop']['centre_frame'] == \
        'lens axis of the returned prescription'


def test_a_coaxial_file_returns_a_zero_offset():
    rx, msgs = _load(_two_singlets())
    assert rx['object_offset_m'] == (0.0, 0.0)
    assert not any('object_offset_m' in m for m in msgs)


def test_a_stop_on_the_source_side_is_centred_on_the_source():
    lines = _insert_cb(_move_stop(_two_singlets(), 1), 2, {1: 0.25, 2: 0.6})
    rx, _ = _load(lines)                       # auto window: S3..S7
    st = rx['stop']
    assert (st['surf_num'], st['in_window']) == (1, False)
    assert st['centre_m'] == (pytest.approx(-0.25e-3, rel=1e-12),
                              pytest.approx(-0.6e-3, rel=1e-12))
    assert st['centre_m'] == rx['object_offset_m']


def test_a_source_side_stop_inside_the_window_is_refused():
    lines = _insert_cb(_move_stop(_two_singlets(), 1), 2, {2: 0.6})
    msg = _refusal(lines, surface_range=(1, 7))
    assert 'STOP on SURF 1' in msg and '-0.600000) mm' in msg
    assert 'centred on the lens axis' in msg
    rx, msgs = _load(lines, surface_range=(1, 7),
                     ignore_lens_decenter_tilt=True)
    assert rx['stop']['centre_m'] == (0.0, pytest.approx(-0.6e-3, rel=1e-12))
    assert any('IGNORED on request' in m and 'STOP on SURF 1' in m
               for m in msgs)


def test_dgrating_frames_are_in_the_lens_frame():
    """A source decenter in front of the first lens does not move the
    grating relative to the lens: origin (0, 0), azimuths unchanged."""
    rx0, _ = _load(_crossed_doe_zmx())
    rx, _ = _load(_insert_cb(_crossed_doe_zmx(), 1, {1: 0.3}))
    assert rx['object_offset_m'] == (pytest.approx(-0.3e-3, rel=1e-12), 0.0)
    for d, d0 in zip(rx['diffractives'], rx0['diffractives']):
        assert d['angle_deg'] == d0['angle_deg']
        assert d['origin'] == pytest.approx((0.0, 0.0), abs=1e-18)


# ==========================================================================
# cases a / d stay refused
# ==========================================================================


def test_a_whole_system_tilt_from_the_object_is_refused():
    msg = _refusal(_insert_cb(_two_singlets(), 2, {3: 1.0}))
    assert 'whole lens is tilted' in msg
    assert 'ignore_lens_decenter_tilt=True' in msg


def test_a_decenter_with_a_tilt_in_front_of_the_lens_is_refused():
    msg = _refusal(_insert_cb(_two_singlets(), 2, {2: 0.6, 4: 0.5}))
    assert 'whole lens is tilted' in msg and 'COORDBRK 2' in msg


def test_a_decenter_after_the_first_lens_surface_is_refused():
    msg = _refusal(_insert_cb(_two_singlets(), 4, {2: 0.6}))
    assert 'off the axis of the first lens surface' in msg
    assert 'surface 6' in msg


def test_a_source_decenter_undone_after_the_first_lens_is_refused():
    lines = _insert_cb(_two_singlets(), 2, {2: 0.6})      # before the lens
    lines = _insert_cb(lines, 5, {2: -0.6})               # after it
    msg = _refusal(lines)
    assert 'off the axis of the first lens surface' in msg


# ==========================================================================
# design cedar (local)
# ==========================================================================


def _d_cedar():
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        rx = load_zemax_zmx(D_CEDAR_ZMX)
    return rx, [str(w.message) for w in wl]


@_NEEDS_D_CEDAR
def test_design_cedar_loads_with_its_source_offset_and_stop_centre():
    rx, msgs = _d_cedar()
    assert rx['object_offset_m'] == (0.0, pytest.approx(-0.6e-3, rel=1e-12))
    assert sum('object_offset_m' in m for m in msgs) == 1
    st = rx['stop']
    assert (st['surf_num'], st['in_window']) == (1, False)
    assert st['centre_m'] == (0.0, pytest.approx(-0.6e-3, rel=1e-12))
    assert st['centre_frame'] == 'lens axis of the returned prescription'
    (d,) = rx['diffractives']
    assert d['origin'] == pytest.approx((0.0, 0.0), abs=1e-18)
    # the design-cedar runners' window (1, 13) holds the source-side stop
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(NotImplementedError, match='STOP on SURF 1'):
            load_zemax_zmx(D_CEDAR_ZMX, surface_range=(1, 13))


def _d_cedar_chief_landings(rx, x0, y0):
    """Exact trace of the chief ray through the loader's centred elements
    (mirrors included, the fold's COORDBRKs 27 / 29 as coordinate breaks;
    NOT the source decenter, which is object_offset_m), launched parallel to
    the axis at (x0, y0) on the stop plane (the stop is centred on the
    source and the on-axis field's chief ray crosses it there, travelling
    along the object axis), with the grating's order kick at its plane."""
    import copy

    from lumenairy.propagators.carrier import _normalise_doe_entry
    from lumenairy.raytrace import Surface, make_ray, trace
    from lumenairy.raytrace.trace import _coord_break_surface

    def g(name):
        return 'air' if (name or 'air').lower() == 'air' \
            else 'zmx1310:' + name

    def flat(t, label):
        return Surface(radius=np.inf, semi_diameter=np.inf,
                       glass_before='air', glass_after='air', thickness=t,
                       label=label)

    els, th = rx['elements'], rx['all_thicknesses']
    medium, seq = 'air', []
    for i, e in enumerate(els):
        t = float(th[i]) if i < len(th) else D_CEDAR_IMAGE_GAP_MM * 1e-3
        if e['element_type'] == 'mirror':
            gb = ga = medium
        else:
            gb, ga = g(e['glass_before']), g(e['glass_after'])
            medium = ga
        seq.append((e['surf_num'], Surface(
            radius=float(e['radius']), conic=float(e.get('conic') or 0.0),
            semi_diameter=np.inf, glass_before=gb, glass_after=ga,
            is_mirror=e['element_type'] == 'mirror', thickness=t,
            label=str(e['surf_num'])), e.get('diffractive')))
    for cb in rx['coord_breaks']:
        # the source decenter is object_offset_m: the loader marks its
        # coordinate break (review B1), so it is selected by the mark, not
        # by a surface number written into the test
        if 'object_offset_m' not in (cb.get('expressed_by') or ()):
            seq.append((cb['surf_num'], _coord_break_surface(cb, 'air'),
                        None))
    seq.sort(key=lambda x: x[0])
    segs, cur = [], [flat(rx['object_distance'], 'stop')]
    for _sn, srf, doe in seq:
        if doe is None:
            cur.append(srf)
            continue
        s0 = copy.copy(srf)
        s0.thickness = 0.0
        segs.append((cur + [s0], doe))
        cur = [flat(srf.thickness, 'g')]
    segs.append((cur + [flat(0.0, '39')], None))
    ray, land, k = make_ray(x0, y0, 0.0, 0.0, wavelength=LAM), {}, 0
    for surfs, doe in segs:
        res = trace(ray, surfs, LAM)
        for j, srf in enumerate(surfs):
            if srf.label.isdigit() and int(srf.label) in ZOS_CHIEF_D_CEDAR:
                rb = res.ray_history[j]
                land[int(srf.label)] = (float(rb.x[0]) * 1e3,
                                        float(rb.y[0]) * 1e3)
        ir = res.image_rays
        L, M = float(ir.L[0]), float(ir.M[0])
        if doe is not None:
            o = _normalise_doe_entry({'doe': doe, 'gap_before': 0.0,
                                      'gap_after': 0.0}, k, LAM, 'd_cedar')
            L, M, k = L + o[3], M + o[4], k + 1
        ray = make_ray(float(ir.x[0]), float(ir.y[0]), L, M, wavelength=LAM)
    return land


@_NEEDS_D_CEDAR
def test_design_cedar_chief_ray_lands_on_zos_api_with_the_offset(monkeypatch):
    from lumenairy.glass import GLASS_REGISTRY
    monkeypatch.setitem(GLASS_REGISTRY, 'zmx1310:F_SILICA',
                        (lambda wl: D_CEDAR_F_SILICA_1310))
    rx, _ = _d_cedar()
    land = _d_cedar_chief_landings(rx, *rx['object_offset_m'])
    assert sorted(land) == sorted(ZOS_CHIEF_D_CEDAR)
    for sn, (zx, zy) in ZOS_CHIEF_D_CEDAR.items():
        miss = float(np.hypot(land[sn][0] - zx, land[sn][1] - zy))
        assert miss < 1e-6, (sn, land[sn], (zx, zy), miss)   # 1 nm
    # launched on axis (the offset dropped), the ray misses the first lens
    # surface by exactly the offset
    land0 = _d_cedar_chief_landings(rx, 0.0, 0.0)
    assert land0[4] == pytest.approx((0.0, 0.0), abs=1e-12)
    assert np.hypot(land0[4][0] - ZOS_CHIEF_D_CEDAR[4][0],
                    land0[4][1] - ZOS_CHIEF_D_CEDAR[4][1]) == \
        pytest.approx(0.6, rel=1e-12)
    assert abs(land0[39][1] - ZOS_CHIEF_D_CEDAR[39][1]) > 1e-2


def _two_mirror_telescope():
    """An all-mirror, off-axis (tilted) two-mirror system in the OpticStudio
    form (the layout of rayoptics' HoO-V2C18 test files): no lens surface,
    so the frame is the object's and each mirror's tilt is its fold."""
    return [
        'VERS 210000 0 123 0 0', 'MODE SEQ', 'NAME mirrors',
        'UNIT MM X W X CM MR CPMM', 'ENPD 10.0', 'WAVM 1 1.31 1.0', 'PWAV 1',
        'SURF 0', '  TYPE STANDARD', '  DISZ INFINITY',
        'SURF 1', '  TYPE STANDARD', '  DISZ 70',
        'SURF 2', '  TYPE COORDBRK', '  PARM 3 16.44', '  DISZ 0',
        'SURF 3', '  TYPE STANDARD', '  CURV 0.0063', '  GLAS MIRROR',
        '  DISZ 0', '  DIAM 20',
        'SURF 4', '  TYPE COORDBRK', '  PARM 3 16.44', '  DISZ -71.21',
        'SURF 5', '  TYPE COORDBRK', '  PARM 3 -12', '  DISZ 0',
        'SURF 6', '  STOP', '  TYPE STANDARD', '  CURV 0.0054',
        '  GLAS MIRROR', '  DISZ 0', '  DIAM 15',
        'SURF 7', '  TYPE COORDBRK', '  PARM 3 -12', '  DISZ 74.25',
        'SURF 8', '  TYPE STANDARD', '  DISZ 0',
    ]


def test_an_all_mirror_folded_system_is_judged_in_the_object_frame():
    """Regression: with no lens surface the reference must not be the first
    (tilted) mirror's frame -- that refused every later mirror."""
    rx, _ = _load(_two_mirror_telescope())
    assert rx['object_offset_m'] == (0.0, 0.0)
    assert rx['ignored_lens_decenter_tilt'] == []
