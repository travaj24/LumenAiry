"""An imported Zemax DGRATING must deflect where Zemax deflects (conventions
audit #3, fixed on the user's decision).

Zemax rules a DGRATING's lines parallel to the LOCAL x axis, so its grating
vector -- and every order -- is along local y.  The loader used to import it
with azimuth 0 (+180 for negative lines/um) + roll, i.e. along local x: the
whole imported fan was Zemax's rotated by -90 deg.  It now imports azimuth 90
(+180 for negative lines/um) + the coordinate-break roll.

TWO CONVENTIONS, PINNED SEPARATELY.  The design file has one sign pattern only
(positive lines/um unrolled, negative lines/um inside a +90 deg roll), on which
the negative-lines/um flip and the roll's sign enter only as a PRODUCT: a
review broke both together and every test written against that pattern alone
still passed.  The oracle table below therefore also covers a negative first
grating, a positive second grating inside the roll, rolls of 0, +30, -90 and
-135 deg in front of the second grating and rolls of +30, +90 and -90 deg in
front of the first.

Oracle: ZOS-API chief-ray landings (OpticStudio 2023 R1, REAX / REAY at the
image surface, on-axis field) on the design file and on variants of it, one
edit each, saved by OpticStudio itself (the review's ``zos_out`` folder; the
design file's surfaces: S10 DGRATING +0.008793067 lines/um, S11 COORDBRK roll
+90, S12 DGRATING = S10 x -1, S13 COORDBRK roll -90).

How a landing is compared.  The loader's kicks (the chain's own grating
equation, ``_normalise_doe_entry``) are traced from the DOE centre through the
SAME file's post-DOE relay with the library's exact ray tracer, every glass at
the index Zemax itself reports (INDX at 1.31 um).  That trace lands on all 50
order cases of the ten variants to 3e-9 nm (round-off), so the tests hold it to
1 nm.  (A paraxial B (dL, dM) prediction misses by up to 0.34 um at four
pitches: third-order distortion of the comparison, not the loader.)  Those
tests need the review's files and run locally; on CI the same table pins the
loader's kicks exactly (in units of one order, lambda / period), and each kick
in the table is the one whose real-ray trace lands on Zemax's point.

Before / after the axis fix, design file (kicks in orders):

    S10 order -4: before azimuth   0 -> (dL, dM) = (-4, 0); after 90 -> (0, -4);
                  Zemax lands at (0, -1.915160) mm
    S12 order -2: before azimuth 270 -> (dL, dM) = (0, +2); after  0 -> (-2, 0);
                  Zemax lands at (-0.957444, 0) mm

Mutation-checked: the axis (azimuth 0 / 180), the sign (90 <-> 270), the
negative-lines/um flip alone, the roll's sign alone, and the flip and the roll
together each make these tests fail.
"""
import json
import os
import warnings

import numpy as np
import pytest

from lumenairy.glass import GLASS_REGISTRY
from lumenairy.io.prescriptions_zemax import load_zemax_zmx
from lumenairy.propagators.carrier import _normalise_doe_entry
from lumenairy.raytrace import Surface, make_ray, trace
from tests.support.design_data import design_data_path

from .test_niche_d4_dgrating import LAM, _crossed_doe_zmx, _load

_S3 = float(np.sqrt(3.0))

#: The design file's lines/um, exactly as the .zmx carries it.
_DESIGN_LPUM = '0.0087930669999999999'

#: Glass indices at 1.31 um as OpticStudio reports them (INDX operand) on the
#: design file -- the relay is traced with these, not with a catalogue.
ZEMAX_INDEX_1310 = {
    'H-ZK9B': 1.6044410024462246, 'H-ZF7LA': 1.7674985353253554,
    'F_SILICA': 1.4468043175079375, 'N-SF1': 1.687219932261427,
    'H-FK61B': 1.4877047616216175, 'H-LAK53B': 1.733385852641592,
    'H-BAK7': 1.5536650718439526, 'H-ZF3': 1.6872250672641533,
    'H-ZLAF55D': 1.8080532998026753, 'N-BK7': 1.5035829054102239,
}

#: Real-ray landing tolerance [mm] (1 nm; the trace agrees to round-off).
LANDING_TOL_MM = 1e-6

#: The design file and the review's OpticStudio-saved variants (local only;
#: CI runs the in-memory half of every check below).
DESIGN_ZMX = os.environ.get('LUMENAIRY_DGRATING_DESIGN_ZMX', design_data_path(
    'designs', 'larch',
    'larch_doe.zmx'))
ZOS_VARIANTS_DIR = os.environ.get('LUMENAIRY_DGRATING_ZOS_VARIANTS', design_data_path(
    'designs', 'larch', 'reports',
    'review_s1_dgrating_ee', 'repro', 'zos_out'))

#: (variant, (first-grating order, second-grating order), Zemax landing [mm],
#: kick (dL, dM) in orders).  Landings: ZOS-API, on axis.
ORACLE = [
    ('v_base', (-4, 0), (0.0, -1.9151596569212068), (0.0, -4.0)),
    ('v_base', (0, -2), (-0.957443597914019, 0.0), (-2.0, 0.0)),
    ('v_base', (-4, -2), (-0.9576349468269939, -1.915269893653988),
     (-2.0, -4.0)),
    # the negative-lines/um flip, without a roll (S12 follows as S10 x -1)
    ('v_s10_neg', (-4, 0), (0.0, 1.9151596569212068), (0.0, 4.0)),
    # the roll, on a POSITIVE grating
    ('v_s12_pos_only', (0, -2), (0.957443597914019, 0.0), (2.0, 0.0)),
    # rolls in front of the second (negative) grating
    ('v_roll11_+30', (0, -2), (-0.4787217989570095, 0.8291704784843139),
     (-1.0, _S3)),
    ('v_roll11_+0', (0, -2), (0.0, 0.957443597914019), (0.0, 2.0)),
    ('v_roll11_-90', (0, -2), (0.957443597914019, 0.0), (2.0, 0.0)),
    ('v_roll11_-135', (0, -2), (0.6770148606886487, -0.6770148606886492),
     (np.sqrt(2.0), -np.sqrt(2.0))),
    # rolls in front of the first (positive) grating
    ('v_front_roll_+30', (-4, 0), (0.9575798284606034, -1.6585769151968548),
     (2.0, -2.0 * _S3)),
    ('v_front_roll_+90', (-4, 0), (1.9151596569212068, 0.0), (4.0, 0.0)),
    ('v_front_roll_-90', (-4, 0), (-1.9151596569212068, 0.0), (-4.0, 0.0)),
]
_IDS = [f"{v}{o}" for v, o, _z, _k in ORACLE]


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def _design_island_zmx():
    """The crossed-pair fixture with the design file's lines/um (same roll
    pattern as the design file: S4 = its S10, S5 = S11, S6 = S12, S7 = S13)."""
    return [ln.replace('0.0087899999999999992', _DESIGN_LPUM)
            for ln in _crossed_doe_zmx()]


def _split_surfaces(lines):
    head, blocks = [], []
    for ln in lines:
        if ln.startswith('SURF '):
            blocks.append([ln])
        elif blocks:
            blocks[-1].append(ln)
        else:
            head.append(ln)
    return head, blocks


def _join_surfaces(head, blocks):
    out = list(head)
    for n, b in enumerate(blocks):
        out.append(f'SURF {n}')
        out.extend(b[1:])
    return out


def _set_parm(block, k, value):
    for i, ln in enumerate(block):
        if ln.startswith(f'  PARM {k} '):
            block[i] = f'  PARM {k} {value}'
            return
    raise AssertionError(f'no PARM {k} in {block[0]}')


def _roll_block(deg):
    return ['SURF ?', '  TYPE COORDBRK', '  CURV 0.0', '  PARM 1 0',
            '  PARM 2 0', '  PARM 3 0', '  PARM 4 0', f'  PARM 5 {deg}',
            '  PARM 6 0', '  DISZ 0.0', '  DIAM 0.0']


def _island_variant(name):
    """In-memory copy of one of the review's OpticStudio variants (the same
    single edit, applied to the design-file island)."""
    head, b = _split_surfaces(_design_island_zmx())
    if name == 'v_s10_neg':
        _set_parm(b[4], 1, '-' + _DESIGN_LPUM)
        _set_parm(b[6], 1, _DESIGN_LPUM)        # S12 is a pickup of S10 x -1
    elif name == 'v_s12_pos_only':
        _set_parm(b[6], 1, _DESIGN_LPUM)
    elif name.startswith('v_roll11_'):
        deg = float(name[len('v_roll11_'):])
        _set_parm(b[5], 5, f'{deg:g}')
        _set_parm(b[7], 5, f'{-deg:g}')
    elif name.startswith('v_front_roll_'):
        deg = float(name[len('v_front_roll_'):])
        b = b[:4] + [_roll_block(f'{deg:g}'), b[4],
                     _roll_block(f'{-deg:g}')] + b[5:]
    elif name != 'v_base':
        raise AssertionError(name)
    return _join_surfaces(head, b)


def _kick(diffractives, orders):
    """Total (dL, dM) of the loader's gratings at the given orders."""
    dL = dM = 0.0
    for k, (spec, m) in enumerate(zip(diffractives, orders)):
        out = _normalise_doe_entry(
            {'doe': spec, 'order': m, 'gap_before': 0.0, 'gap_after': 0.0},
            k, LAM, 'test')
        dL += out[3]
        dM += out[4]
    return dL, dM


@pytest.fixture
def zemax_glasses(monkeypatch):
    """Register every relay glass at the index OpticStudio reports."""
    for g, n in ZEMAX_INDEX_1310.items():
        monkeypatch.setitem(GLASS_REGISTRY, 'zmx1310:' + g,
                            (lambda wl, n=n: n))


def _glass(g):
    g = g or 'air'
    return 'air' if g.lower() == 'air' else 'zmx1310:' + g


def _relay(rx):
    """Sequential surfaces DOE plane -> image from the loader's own elements.
    The design file's surfaces after the imported window (its S33..S40) sum to
    zero thickness, so the image is at the last element's exit."""
    els, th = rx['elements'], rx['all_thicknesses']
    last = max(i for i, e in enumerate(els) if e.get('diffractive'))
    surfs = [Surface(radius=np.inf, conic=0.0, semi_diameter=np.inf,
                     glass_before='air', glass_after='air', is_mirror=False,
                     thickness=float(th[last]), label='doe')]
    for i in range(last + 1, len(els)):
        e = els[i]
        surfs.append(Surface(
            radius=float(e['radius']), conic=float(e.get('conic') or 0.0),
            semi_diameter=np.inf, glass_before=_glass(e['glass_before']),
            glass_after=_glass(e['glass_after']), is_mirror=False,
            thickness=float(th[i]) if i < len(th) else 0.0,
            label=str(e['surf_num'])))
    surfs.append(Surface(radius=np.inf, conic=0.0, semi_diameter=np.inf,
                         glass_before='air', glass_after='air',
                         is_mirror=False, thickness=0.0, label='img'))
    return surfs


def _real_ray_landing_mm(rx, orders):
    dL, dM = _kick(rx['diffractives'], orders)
    t = trace(make_ray(0.0, 0.0, dL, dM, wavelength=LAM), _relay(rx), LAM)
    return float(t.image_rays.x[0]) * 1e3, float(t.image_rays.y[0]) * 1e3


def _load_file(path):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return load_zemax_zmx(path)


def _assert_lands(got, zemax, label):
    miss = float(np.hypot(got[0] - zemax[0], got[1] - zemax[1]))
    assert miss < LANDING_TOL_MM, (
        f"{label}: real-ray landing ({got[0]:+.9f}, {got[1]:+.9f}) mm, Zemax "
        f"({zemax[0]:+.9f}, {zemax[1]:+.9f}) mm, miss {miss * 1e6:.3f} nm")


_NEEDS_VARIANTS = pytest.mark.skipif(
    not os.path.isfile(os.path.join(ZOS_VARIANTS_DIR, 'zos_variants.json')),
    reason='review ZOS-API variant files not present (local-only check)')


# --------------------------------------------------------------------------
# CI: the loader's kicks, exactly
# --------------------------------------------------------------------------


def test_imported_orders_land_where_zemax_lands_them():
    rx, _ = _load(_crossed_doe_zmx())
    d = rx['diffractives']
    pitch = LAM / d[0]['period']            # direction-cosine step per order
    out = []
    for k, spec in enumerate(d):
        _n, _gb, _ga, dL, dM, _a, _o, order = _normalise_doe_entry(
            {'doe': spec}, k, LAM, 'test')
        out.append((order, dL, dM))
    (o0, dL0, dM0), (o1, dL1, dM1) = out
    # the chain reports the order as (m along the grating vector, 0)
    assert (tuple(o0), tuple(o1)) == ((-4, 0), (-2, 0))
    # first grating, order -4: y = -4 pitches, nothing in x
    assert dL0 == pytest.approx(0.0, abs=1e-12)
    assert dM0 == pytest.approx(-4 * pitch, rel=1e-9)
    # second grating (rolled +90 deg, negative lines/um), order -2:
    # x = -2 pitches, nothing in y
    assert dL1 == pytest.approx(-2 * pitch, rel=1e-9)
    assert dM1 == pytest.approx(0.0, abs=1e-12)
    assert np.isfinite([dL0, dM0, dL1, dM1]).all()


def test_imported_azimuths_are_zemax_local_y():
    rx, _ = _load(_design_island_zmx())
    d = rx['diffractives']
    # unrolled, positive lines/um: local y = azimuth 90
    assert d[0]['angle_deg'] == 90.0
    # negative lines/um (+180) inside a +90 roll: 90 + 180 + 90 = 360 -> 0
    assert d[1]['angle_deg'] == 0.0


@pytest.mark.parametrize('variant, orders, zemax, kick', ORACLE, ids=_IDS)
def test_kick_is_the_one_that_lands_on_zemax(variant, orders, zemax, kick):
    """In-memory copy of each OpticStudio variant: the loader's kick, in
    orders, must be the table's -- the kick whose real-ray trace lands on
    Zemax's point (checked by the local test below)."""
    rx, _ = _load(_island_variant(variant))
    step = LAM / rx['diffractives'][0]['period']
    dL, dM = _kick(rx['diffractives'], orders)
    assert (dL / step, dM / step) == pytest.approx(kick, abs=1e-9), (
        f"{variant} orders {orders}: kick ({dL / step:+.6f}, "
        f"{dM / step:+.6f}) orders; Zemax's landing {zemax} mm needs {kick}")


# --------------------------------------------------------------------------
# local: real-ray landings against the ZOS-API landings, to 1 nm
# --------------------------------------------------------------------------


@_NEEDS_VARIANTS
@pytest.mark.parametrize('variant, orders, zemax, kick', ORACLE, ids=_IDS)
def test_real_ray_landing_matches_zemax(zemax_glasses, variant, orders, zemax,
                                        kick):
    rx = _load_file(os.path.join(ZOS_VARIANTS_DIR, variant + '.zmx'))
    step = LAM / rx['diffractives'][0]['period']
    dL, dM = _kick(rx['diffractives'], orders)
    assert (dL / step, dM / step) == pytest.approx(kick, abs=1e-9)
    _assert_lands(_real_ray_landing_mm(rx, orders), zemax,
                  f'{variant} orders {orders}')


@_NEEDS_VARIANTS
def test_real_ray_landings_match_every_zemax_variant(zemax_glasses):
    """Every order case of every COORDBRK variant the review traced (the
    per-surface roll variants turn the relay and the image surface with them,
    so their landings are checked in the relay's own frame in
    test_zemax_loader_keeps_file_records.py)."""
    with open(os.path.join(ZOS_VARIANTS_DIR, 'zos_variants.json')) as f:
        variants = json.load(f)
    n = 0
    for v in variants:
        if 'tiltz' in v['variant']:
            continue
        rx = _load_file(os.path.join(ZOS_VARIANTS_DIR, v['variant'] + '.zmx'))
        for row in v['rows']:
            _assert_lands(_real_ray_landing_mm(rx, row['orders']),
                          (row['x_mm'], row['y_mm']),
                          f"{v['variant']} orders {row['orders']}")
            n += 1
    assert n == 50


@pytest.mark.skipif(not os.path.isfile(DESIGN_ZMX),
                    reason='design .zmx not present (local-only check)')
def test_the_design_file_itself_lands_on_the_zos_api_landings(zemax_glasses):
    """The real file (its PARM 2 holds configuration 1's order 0; the orders
    come from the multi-configuration editor, so they are passed here)."""
    rx = _load_file(DESIGN_ZMX)
    d = {x['surf_num']: x for x in rx['diffractives']}
    assert sorted(d) == [10, 12]
    assert (d[10]['angle_deg'], d[12]['angle_deg']) == (90.0, 0.0)
    for variant, orders, zemax, _kick_orders in ORACLE:
        if variant == 'v_base':
            _assert_lands(_real_ray_landing_mm(rx, orders), zemax,
                          f'design file orders {orders}')
