# Shared design-birch setup -- the CDGM re-glass of the design-willow architecture.
#
# LOCAL-ONLY: needs the birch .zmx and the design-study runner.  Structured as a
# direct parallel of ``_d_willow_common`` so the two designs can be run through the
# same staged pipeline and compared like for like.
#
# ---------------------------------------------------------------------------
# EVERY CONSTANT BELOW WAS DERIVED FROM THE .zmx, NOT CARRIED OVER FROM willow.
# ---------------------------------------------------------------------------
# Design birch is design willow's architecture re-glassed to CDGM and re-optimised;
# the DOE construction is identical (a 'truncate here' dummy, then a crossed
# DGRATING pair separated by +-90 deg coordinate breaks).  It is NOT the same
# prescription, and four constants genuinely differ.  Provenance:
#
#   OBJ_GAP      47.803651596662547 mm.  SURF 3 DISZ.  (willow: 47.906284 mm.)
#
#   DOE_ELEM     6.  The element index carrying COMM 'Diffractive' -- the same
#                index as willow, verified by walking the loaded element list
#                rather than assumed.
#
#   FRAME_PITCH  478.8 um, NOT willow's 480 um.  This is the DESIGN'S OWN value,
#                and it is confirmed twice over by routes that do not share an
#                assumption:
#                  * its merit function targets exact multiples of 0.4788 mm
#                    (CENY 0.4788 / 0.9576 / 1.4364 / 1.9152, CENX to 0.9576);
#                  * its grating, DGRATING PARM1 = 0.008793067 lines/um (a
#                    113.72596 um period), with the measured post-DOE B of
#                    41.574769 mm, gives 478.90 um.
#                Those agree with each other to 0.02 % and with 480 um only to
#                0.25 %.  For contrast, on willow the same two routes agree with
#                480 um to 0.008 %, which is what makes birch's 478.8 look
#                deliberate rather than like noise.
#
#                THIS WAS QUERIED AND RE-CONFIRMED (2026-08-18).  The pitch was
#                briefly set to 480 um to match willow, on the grounds that the
#                MSoP receiver pitch is a hardware constant, then returned to
#                478.8 um once the two-route evidence above was on the table.
#                Recorded because the next reader will notice birch disagreeing
#                with willow and be tempted to "fix" it: the disagreement is in
#                the design file and is intentional here, not a typo.
#
#                If the hardware pitch really is 480 um, then it is design
#                birch's grating frequency (or its relay B) that has not
#                converged to it -- a Zemax question, not a modelling one, and
#                one that would move the frame centres by 4.8 um at the
#                (-2,-4) corner.
#
#   ORDERS       (8, 4), the TRANSPOSE of willow's (4, 8).  The merit function
#                walks CENY out to FOUR frame pitches (1.9152 mm) but CENX
#                only to TWO (0.9576 mm), so the fan is 4 wide in x and 8 tall
#                in y -- mx in [-2..+1], my in [-4..+3].  willow is the other way
#                round.  Note this reading rests on the MULTIPLES (1,2,3,4 in
#                y against 1,2 in x), not on the base pitch, so it is
#                unaffected by whether that pitch is taken as 478.8 or 480 um.
#                ``order_table`` ASSERTS the resulting shape rather than
#                trusting it.
#
#   TRAILING     7.905 um.  This is the one that is structurally different.
#                willow's post-DOE relay ends in a doublet and focuses 7.7058 mm
#                downstream in air.  birch adds a SEVENTH post-DOE group: a
#                0.5 mm N-BK7 plate (the metasurface substrate) sitting
#                6.98786 mm after the last powered group, and the fan comes to
#                focus 7.905 um past that plate's EXIT face.  So the MSoP is
#                on the back of the substrate, and the final leg is microns,
#                not millimetres.  Dropping the plate and using the 6-group
#                back focus (7.328306 mm) would model the fan focusing in air
#                and is wrong by the plate's 0.1675 mm focal shift.
#
#                HOW IT WAS MEASURED, and how NOT to: the obvious method --
#                solve for the distance at which order (0,-1) lands on the
#                478.8 um target -- is catastrophically ill-conditioned here,
#                because the relay is TELECENTRIC at the MSoP.  On willow the
#                exit chief ray is only ~3.6 urad off axis, so a 0.008 %
#                change in the assumed grating period moved the solved
#                distance by 21 mm and quietly returned 28.68 mm against the
#                known 7.7058 mm.  Image height does not pin the focal plane
#                on a telecentric design.  Beam CONVERGENCE does: the beam is
#                near-collimated at the DOE, so the relay images it at its
#                back focal plane, which for the post-DOE matrix taken to the
#                last surface is -A/C.  That method reproduces willow's known
#                7.7058 mm as 7.709957 mm and is what set the number above.
#
# CROSS-CHECKS that passed, and are worth re-running after any edit:
#   * post-DOE EFL 41.5748 mm against the merit function's own EFLX 20-30
#     target of 41.5462 mm (0.07 %), and against the filename's 'MS 41.54 mm'.
#   * derived period 113.74885 um against the zmx grating's 113.72596 um
#     (0.02 %).  On willow the same two agree to 0.008 %.
#   * the TX array: fields carry XFLN/YFLN = 0.1225 mm, i.e. 3.5 x 35 um, the
#     corner emitter of an 8x8 array on a 35 um pitch -- so NTX and TX_PITCH
#     are the design's own, not inherited.
#   * imaged emitter pitch: the CENX/CENY corner target of 0.08379 mm is
#     3.5 x 23.94 um, so birch images the array at essentially willow's 23.949 um.
#
# GLASS.  birch is an all-CDGM prescription: H-BAK7, H-FK61B, H-LAK53B, H-ZF3,
# H-ZF7LA, H-ZLAF55D (plus H-ZK9B, which lumenairy already bundles, and stock
# N-BK7 / N-SF1).  None of the six are in the registry.  They are registered
# below by the SAME route lumenairy already uses for H-ZK9B -- the
# refractiveindex.info 'specs'/'CDGM-optical' catalogue -- which reproduces
# lumenairy's own bundled H-ZK9B value at 1.31 um to all printed digits
# (1.604441).
#
# DO NOT take the glass data from the .zmx GLAS lines.  Those carry the
# SCHOTT equivalents' nd/Vd, not the CDGM glasses': the H-ZK9B line reads
# nd 1.60738 / Vd 56.65, which is N-SK2, and is tagged SCHOTT_P.  (Stock
# catalogue glasses in the same file carry an obvious 1.5 / 40 placeholder.)
# Using them would silently simulate the Schott design, which is willow.
#
# cp1252-safe ASCII only.
import ast
import copy
import dataclasses
import hashlib
import json
import os
import re
import sys
import warnings

import numpy as np

# NOTE the one that is NOT here.  _d_willow_common also suppresses
# '.*prescription aperture.*'.  That is the warning fired when a prescription
# aperture is LARGER than the simulation grid -- i.e. exactly the case where
# the field is truncated at the grid edge and energy the real lens would have
# transmitted is silently dropped.  Suppressing it is defensible on willow, whose
# grid has been audited; it is the wrong default for a design nobody has run
# before, because the failure it hides is indistinguishable from a real
# vignetting result.  Left ACTIVE here.
#
# AUDITED 2026-08-18 with it active, single source, all groups: zero aperture
# warnings on either design.  birch's grid semi is 26.199 mm against a largest
# aperture semi of 13.290 mm (1.97x), power beyond that aperture radius is
# 2.185e-09 of total, and power on the grid BORDER pixels is 2.151e-10.  The
# design's own stop (OBNA 0.16, i.e. 1.535x the source's lambda/(pi w0)
# half-angle) truncates 0.90 % of source power -- a design choice, in the
# file, not a modelling artifact.
warnings.filterwarnings('ignore', message='.*residual transverse.*')
warnings.filterwarnings('ignore', message='.*under-sampled.*')

_HERE = os.path.dirname(os.path.abspath(__file__))
# Review F1 (2026-12-05): the library is imported from the tree THIS file
# lives in (two folders up), never from a sibling checkout, and the import is
# REFUSED if another lumenairy got there first -- a run against the wrong
# library is otherwise silent.  The LOCAL-ONLY design data (the .zmx and the
# design-study runner, in the ``designs`` sub-folder) is found through ONE
# rule, tests/support/design_data.py: ``LUMENAIRY_PRIVATE_DESIGNS`` names the
# folder that holds ``designs``.  Nothing is searched for (no walk-up), so the
# same runners drive from the WSL CI proxy as well.
_TREE = os.path.dirname(os.path.dirname(_HERE))


def _same_path(a, b):
    return os.path.normcase(os.path.abspath(a)) == \
        os.path.normcase(os.path.abspath(b))


# lens_design_study_sim imports the SIBLING checkout unless LUMENAIRY_ROOT says
# otherwise, and asserts it got it; point it at this tree.
_lr = os.environ.get('LUMENAIRY_ROOT', '').strip()
if _lr and not _same_path(_lr, _TREE):
    raise ImportError(
        f"LUMENAIRY_ROOT={_lr!r} but this file belongs to the tree {_TREE!r}; "
        f"run the copy of this file that lives in the tree you want, or unset "
        f"LUMENAIRY_ROOT.")
os.environ['LUMENAIRY_ROOT'] = _TREE
sys.path[:] = [p for p in sys.path if not (p and _same_path(p, _TREE))]
sys.path.insert(0, _TREE)
from tests.support import design_data as _dd  # noqa: E402

if not _same_path(os.path.dirname(os.path.abspath(_dd.__file__)),
                  os.path.join(_TREE, 'tests', 'support')):
    raise ImportError(
        f"tests.support.design_data was imported from "
        f"{os.path.dirname(_dd.__file__)}, not from the tree this file belongs "
        f"to ({_TREE}).  Import this module first.")
_ROOT = _dd.design_data_root()
if _ROOT is None:
    raise RuntimeError(
        f"{_dd.DESIGN_DATA_ENV} is not set: set it to the folder that holds "
        f"the designs sub-folder (the .zmx and the design-study runner).")
_RSA = os.path.join(_ROOT, "designs")
if _RSA not in sys.path:
    sys.path.insert(1, _RSA)

import lumenairy as la  # noqa: E402

if not _same_path(os.path.dirname(os.path.abspath(la.__file__)),
                  os.path.join(_TREE, 'lumenairy')):
    raise ImportError(
        f"lumenairy was imported from {os.path.dirname(la.__file__)}, not from "
        f"the tree this file belongs to ({_TREE}): something imported another "
        f"lumenairy first.  Import this module first, or run the copy of it "
        f"that lives in that tree.")
from lumenairy import GLASS_REGISTRY, GLASS_VALIDITY, SELLMEIER_COEFFICIENTS  # noqa: E402
from lumenairy.propagators.carrier import carrier_referenced_envelope  # noqa: E402
from lumenairy.raytrace import Surface  # noqa: E402
from lumenairy.raytrace.seidel import system_abcd, system_abcd_prescription  # noqa: E402
from lumenairy.raytrace.trace import surfaces_from_prescription  # noqa: E402

RUNNER = os.path.join(_ROOT, "designs",
                      "run_poc_maple_alder_v518.py")
ZMX = os.path.join(_ROOT, "designs", "birch",
                   "birch.zmx")
LAM = 1.31e-6
W0 = 4e-6                      # us_gskew.dll SURF 2 PARM1 = 0.004 mm
OBJ_GAP = 47.803651596662547e-3
TRAILING = 7.905e-6            # see the TRAILING note above
FRAME_PITCH = 478.8e-6         # the design's own value; see note above

# ---------------------------------------------------------------------------
# WHERE THE CHAIN HANDS OFF -- and why it is NOT the substrate's exit face.
# ---------------------------------------------------------------------------
# The staged pipeline sums the 32 beams at the fine-retrace exit of the LAST
# group it is given.  Handing that role to the substrate does not work, and
# the reason is structural rather than a tuning problem: the fan focuses
# 7.905 um past the substrate's back face, so that exit plane sits essentially
# AT focus.  Measured on a single source through all seven groups:
#
#     groups 1..5   dx 33.894 um   R  -16.263 mm   rms radius 1876.21 um
#     groups 1..6   dx  1.578 um   R   -0.341 mm   rms radius   44.57 um
#     groups 1..7   dx  0.135 um   R   -0.001 mm   rms radius    2.80 um
#
# A 2.80 um beam is not a summable aperture: the fine retrace's Chebyshev OPL
# fit collapses to ZERO valid points and raises
# ``cannot reshape array of size 0``.  No n_fine_cap / window_factor helps --
# there is no aperture left to fit.  By contrast willow hands off 7.7058 mm
# before focus with a millimetre-scale beam, which is what its grid sizing
# assumes.
#
# THE FIX, and why it is exact for this design.  The substrate is a PLANE-
# PARALLEL plate, so for focus location it is rigorously equivalent to an air
# gap of t/n.  Run the chain on the six POWERED groups and let the final leg
# carry the plate as that equivalent:
#
#     6.98786 mm air + 0.5 mm / 1.503583 + 0.007905 mm = 7.328305 mm
#     back_focal_distance(post[:6])                     = 7.328306 mm
#
# -- agreement to 1 nm, which is an independent confirmation of BOTH the
# substrate reading and the back-focus computation, since the two are
# arrived at by completely different routes.
#
# WHAT THIS APPROXIMATION COSTS, stated rather than waved at: replacing the
# plate by its air equivalent drops the plate's own spherical aberration.
# For t = 0.5 mm, n = 1.503583 at the exit NA of ~0.18 that is
# W040 = t (n^2 - 1) / (8 n^3) * NA^4 = 24.3 nm = 0.019 waves at 1.31 um --
# about lambda/54, well under the design's own residual.  It also means the
# modelled image plane is the plate's PARAXIAL focus rather than a plane
# pinned to the glass, which is the same convention willow uses.
#
# If a future run needs the plate rigorously (e.g. to score substrate
# tolerance), the way to do it is to keep all seven groups and hand off
# EARLIER via post_surfaces(..., back_off=...), not to push the summing plane
# to the substrate's exit.
#
# CONSEQUENCE FOR GRID SIZING, since it is easy to get backwards: because the
# hand-off is at the last POWERED group and not at the substrate, the beams
# there are still millimetre-scale -- measured support 2.1287 mm at 0.99999 of
# the power, against willow's 2.74 mm.  So willow's aggregate sizing transfers, and
# the intuition that 'the aggregate plane is at focus so the supports are
# microns' applies only to the seven-group model this design cannot use.
N_RELAY_GROUPS = 6             # powered groups; group 6 is the substrate
TRAILING_RELAY = 7.328306e-3   # last powered group exit -> MSoP, plate folded
DOE_ELEM = 6
ORDERS = (8, 4)                # (n_y, n_x) -- the transpose of willow's (4, 8)
Z1 = 2e-3
NTX = 8                        # XFLN/YFLN 0.1225 mm = 3.5 x 35 um
TX_PITCH = 35e-6

# The CDGM glasses design birch needs that lumenairy does not bundle.
_CDGM_NEEDED = ('H-BAK7', 'H-FK61B', 'H-LAK53B', 'H-ZF3', 'H-ZF7LA',
                'H-ZLAF55D')


def _register_glasses():
    """Register the runner's Schott table AND design birch's CDGM glasses."""
    src = open(RUNNER, 'r', encoding='utf-8', errors='ignore').read()
    m = re.search(r'_NEW_GLASSES\s*=\s*\{', src)
    i0 = m.end() - 1
    d = 0
    for i in range(i0, len(src)):
        if src[i] == '{':
            d += 1
        elif src[i] == '}':
            d -= 1
            if d == 0:
                break
    for g, (c, r, _nd) in ast.literal_eval(src[i0:i + 1]).items():
        if g not in SELLMEIER_COEFFICIENTS:
            SELLMEIER_COEFFICIENTS[g] = c
            GLASS_REGISTRY[g] = '__sellmeier__'
            GLASS_VALIDITY[g] = r
    # CDGM, via refractiveindex.info -- the route lumenairy itself uses for
    # its bundled CDGM entries.  setdefault so a bundled entry always wins.
    for g in _CDGM_NEEDED:
        GLASS_REGISTRY.setdefault(g, ('specs', 'CDGM-optical', g))
        GLASS_VALIDITY.setdefault(g, (0.4e-6, 2.0e-6))


_register_glasses()

import lens_design_study_sim as sim  # noqa: E402


def check_glasses():
    """Evaluate every design-birch glass at 1.31 um.  Raises if one is missing.

    Worth calling before a long run: a missing CDGM entry otherwise surfaces
    as a ValueError deep inside the first trace, minutes in.
    """
    from lumenairy.glass import get_glass_index
    out = {}
    for g in _CDGM_NEEDED + ('H-ZK9B', 'N-BK7', 'N-SF1'):
        out[g] = float(get_glass_index(g, LAM))
    return out


def geometry():
    """Return ``(groups_pre, groups_post, gap_to_doe, doe_period)``.

    Same construction as ``_d_willow_common.geometry`` -- only the constants
    differ.  ``groups_post`` has SEVEN entries here; the last is the 0.5 mm
    N-BK7 metasurface substrate.
    """
    rx = la.load_zemax_zmx(ZMX)
    events = sim.group_elements_into_lenses(rx)
    rx_doe = copy.deepcopy(rx)
    for k in ('elements', 'all_thicknesses', 'surfaces', 'thicknesses'):
        rx_doe[k] = rx[k][DOE_ELEM:]
    b = float(system_abcd_prescription(rx_doe, LAM)[0][0, 1])
    period = LAM * abs(b) / FRAME_PITCH
    gapsum = 0.0
    first = True
    pre, post = [], []
    gap_to_doe = None
    for ev in events:
        if ev['type'] == 'doe' and gap_to_doe is None:
            gap_to_doe = ev['z_before'] + gapsum
            gapsum = 0.0
            continue
        if ev['type'] != 'lens':
            gapsum += ev['z_before']
            continue
        g = (OBJ_GAP - Z1) if first else (ev['z_before'] + gapsum)
        gapsum = 0.0
        (pre if gap_to_doe is None else post).append(
            {'prescription': ev['prescription'], 'gap_before': g})
        first = False
    return pre, post, gap_to_doe, period


def relay_split(groups_post=None, verify=True):
    """Return ``(chain_groups, trailing)`` for the staged pipeline.

    The six POWERED post-DOE groups plus the distance from the last one's
    exit to the MSoP, with the 0.5 mm substrate folded in as its air
    equivalent.  Read the block above ``N_RELAY_GROUPS`` for why the substrate
    is not the summing plane.

    ``verify`` re-derives the trailing distance two independent ways -- the
    paraxial back focus of the truncated relay, and the explicit
    air + t/n + residual sum -- and refuses if they disagree, so a
    prescription edit cannot silently move the image plane.
    """
    if groups_post is None:
        _pre, groups_post, _gap, _per = geometry()
    chain_groups = list(groups_post[:N_RELAY_GROUPS])
    if not verify:
        return chain_groups, TRAILING_RELAY
    bfd = back_focal_distance(chain_groups)
    from lumenairy.glass import get_glass_index
    sub = surfaces_from_prescription(
        groups_post[N_RELAY_GROUPS]['prescription'])
    t_sub = float(sub[0].thickness)
    n_sub = float(get_glass_index(sub[0].glass_after, LAM))
    explicit = (float(groups_post[N_RELAY_GROUPS]['gap_before'])
                + t_sub / n_sub + TRAILING)
    if abs(bfd - explicit) > 1e-8 or abs(bfd - TRAILING_RELAY) > 1e-8:
        raise RuntimeError(
            f"relay_split: the two routes to the MSoP distance disagree.  "
            f"paraxial back focus {bfd!r}, explicit "
            f"air({groups_post[N_RELAY_GROUPS]['gap_before']!r}) + "
            f"{t_sub!r}/{n_sub!r} + {TRAILING!r} = {explicit!r}, constant "
            f"{TRAILING_RELAY!r}.  They agree to 1 nm on the prescription "
            f"this was built against, so a disagreement means the geometry "
            f"moved -- re-derive rather than widen this tolerance.")
    return chain_groups, float(bfd)


def back_focal_distance(groups_post):
    """Paraxial back focus of the post-DOE relay, from its last surface.

    This is how TRAILING was measured; kept so the number can be re-derived
    after any prescription edit instead of drifting as a literal.  See the
    TRAILING note at the top for why the chief-ray route does NOT work here.
    """
    surfs = post_surfaces(groups_post, trailing=0.0)
    A, _B, C_, _D = system_abcd(surfs[:-1], LAM)[0].ravel()
    return float(-A / C_)


def order_table(period, n_per=128):
    """Dammann order indices ``(mx, my)`` and complex amplitudes.

    ASSERTS the fan is 4 wide in x and 8 tall in y.  ``ORDERS`` is passed to
    ``makedammann2d`` as an array SHAPE, so a transposed constant produces a
    transposed fan silently -- and on this design that is exactly the mistake
    to make, since willow is the other orientation.
    """
    # The PERIOD is in the cache name.  It is an argument to makedammann2d,
    # and FRAME_PITCH sets it -- so without this a pitch change (478.8 <-> 480
    # was live on 2026-08-18) silently reuses a cell designed for the other
    # one.  _d_willow_common keys on shape and cell_pixels only; that is safe
    # there only because its pitch has never moved.
    cache = os.path.join(_HERE, f'_dammann_birch_{ORDERS[0]}x{ORDERS[1]}_'
                                f'{n_per}_p{period*1e9:.0f}pm.npy')
    if os.path.exists(cache):
        nf = np.load(cache)
    else:
        nf, _f, _c = la.makedammann2d(
            periodx=period, periody=period, waveln=LAM,
            diforders=np.ones(ORDERS), phaselevels=8, phasesteps=4, itr=3000,
            seed=42, plot=False, cell_pixels=n_per)
        np.save(cache, nf)
    A = np.fft.fftshift(np.fft.fft2(nf)) / nf.size
    ny, nx = ORDERS
    cx = cy = n_per // 2
    P = np.abs(A) ** 2
    flat = np.argsort(P.ravel())[::-1][:nx * ny]
    oy, ox = np.unravel_index(flat, P.shape)
    mx, my = ox - cx, oy - cy
    o = np.lexsort((mx, my))
    mx, my = mx[o], my[o]
    got = (int(my.max() - my.min() + 1), int(mx.max() - mx.min() + 1))
    if got != ORDERS:
        raise RuntimeError(
            f"order_table: design birch's fan must be {ORDERS[1]} wide in x and "
            f"{ORDERS[0]} tall in y (mx in [-2..+1], my in [-4..+3]), but the "
            f"Dammann table came out {got[1]} x {got[0]} -- mx in "
            f"[{mx.min()}..{mx.max()}], my in [{my.min()}..{my.max()}].  "
            f"ORDERS is an array SHAPE (n_y, n_x); willow's is the transpose of "
            f"this one, so a copied constant fails exactly here.")
    return mx, my, A[my + cy, mx + cx]


# ===========================================================================
# chain-A cache key -- see _d_willow_common for the full rationale.  Reproduced
# in full because the failure it prevents (a library default flip silently
# serving a field computed under the old physics) is design-independent, and
# because birch must NOT share willow's cache namespace.
# ===========================================================================
_CHAIN_A_SCHEMA = 2   # 2: emitters launched by launch_gaussian_beam (the v1 envelope sat at TWICE the emitter offset)


def _numba_available():
    from lumenairy.elements import _lens_traced
    return bool(_lens_traced._NUMBA_AVAILABLE)


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for blk in iter(lambda: fh.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def _lumenairy_source_sha():
    root = os.path.dirname(os.path.abspath(la.__file__))
    h = hashlib.sha256()
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d != '__pycache__')
        for name in sorted(filenames):
            if not name.endswith('.py'):
                continue
            p = os.path.join(dirpath, name)
            h.update(os.path.relpath(p, root).replace('\\', '/').encode())
            with open(p, 'rb') as fh:
                h.update(fh.read())
    return h.hexdigest()


def _signature_defaults(fn):
    import inspect
    return {k: repr(v.default)
            for k, v in inspect.signature(fn).parameters.items()
            if v.default is not inspect.Parameter.empty}


def _chain_a_key(n, dx0, rs, nw, final_leg, ntx, tx_pitch):
    def _sha_or_sentinel(path):
        try:
            return _sha256_file(path)
        except OSError:
            return '<unreadable:%s>' % os.path.basename(path)

    key = {
        'schema': _CHAIN_A_SCHEMA,
        'design': 'd_birch',
        'lumenairy_version': str(la.__version__),
        'lumenairy_source_sha256': _lumenairy_source_sha(),
        'zmx_sha256': _sha_or_sentinel(ZMX),
        'runner_sha256': _sha_or_sentinel(RUNNER),
        'd_birch_common_sha256': _sha_or_sentinel(os.path.abspath(__file__)),
        'n': int(n),
        'dx0': repr(float(dx0)),
        'ray_subsample': int(rs),
        'n_workers': repr(nw),
        'final_leg': repr(final_leg),
        'chain_defaults': _signature_defaults(la.propagate_traced_carrier_chain),
        'traced_defaults': _signature_defaults(la.apply_real_lens_traced),
        'LAM': repr(LAM), 'W0': repr(W0), 'OBJ_GAP': repr(OBJ_GAP),
        'Z1': repr(Z1), 'FRAME_PITCH': repr(FRAME_PITCH),
        'TRAILING': repr(TRAILING),
        'DOE_ELEM': int(DOE_ELEM), 'ORDERS': list(ORDERS),
        # the array launch is part of the cached field on this design
        'ntx': int(ntx), 'tx_pitch': repr(float(tx_pitch)),
        # the CDGM registration route is an input to every index the trace uses
        'cdgm_route': {g: repr(GLASS_REGISTRY.get(g)) for g in _CDGM_NEEDED},
        'numba_available': _numba_available(),
    }
    blob = json.dumps(key, sort_keys=True, separators=(',', ':'))
    return key, hashlib.sha256(blob.encode('ascii')).hexdigest()


#: Largest separation, as a fraction of the DOE-plane pitch, allowed between
#: two emitters' tracking-frame centres before chain A sums their fields on
#: one grid (review F9).  Measured on this design: the corner chief rays reach
#: the DOE at (0.00, 0.00) um (object-space telecentric), against a pitch of
#: 51 um at n = 1024.
FRAME_COINCIDE_FRAC = 0.05


def _doe_frame_centre(res, xi, yj):
    """Lab centre of a chain result's grid (its chief ray at the target).  An
    untilted, undecentred carrier (the on-axis emitter) records no chief ray:
    the chain then stays on the axis-centred grid, centred on (xi, yj)."""
    tg = [st for st in res.stages if st.get('target')]
    xs = [st for st in res.stages if 'x_c_out' in st]
    ls = tg[-1] if tg else (xs[-1] if xs else None)
    if ls is None:
        return float(xi), float(yj)
    return (float(ls.get('x_c', ls.get('x_c_out', 0.0))),
            float(ls.get('y_c', ls.get('y_c_out', 0.0))))


def _check_frames_coincide(idx, centre, centre0, dx_doe):
    d = float(np.hypot(centre[0] - centre0[0], centre[1] - centre0[1]))
    if d > FRAME_COINCIDE_FRAC * dx_doe:
        raise RuntimeError(
            f"chain_a: emitter {idx}'s DOE-plane frame is centred at "
            f"({centre[0] * 1e6:+.3f}, {centre[1] * 1e6:+.3f}) um, emitter 0's "
            f"at ({centre0[0] * 1e6:+.3f}, {centre0[1] * 1e6:+.3f}) um: "
            f"{d * 1e6:.3f} um apart against {FRAME_COINCIDE_FRAC} x the "
            f"{dx_doe * 1e6:.2f} um pitch.  Their fields are on different "
            f"grids, so summing the arrays would misregister them.")


def chain_a(n=1024, dx0=None, rs=1, nw=1, cache=True, final_leg='exact',
            ntx=None, tx_pitch=None, progress=True):
    """Source envelope -> DOE plane, for the FULL ``ntx x ntx`` TX array.

    Returns ``(env, R, dx, P_in)``.

    ONE CONGRUENCE PER EMITTER.  The emitters are far apart in ANGLE at the
    Z1 = 2 mm launch plane -- on willow they measure 0.0634 rad apart against the
    0.02 rad multi-congruence guard -- so they cannot share a single chain.
    Each rides its own ``TiltedCarrier`` centred on itself.  By the DOE plane
    the relay has magnified their separation ~30x while collimating them, so
    their angular spread collapses far under the guard and the coherent sum at
    that plane is a single congruence the order-chains can each carry.  The
    common-sphere assumption is CHECKED per emitter below, not assumed.

    Set ``ntx=1`` for the single on-axis source (the like-for-like baseline
    against the shipped willow decomposer).
    """
    ntx = int(NTX if ntx is None else ntx)
    tx_pitch = float(TX_PITCH if tx_pitch is None else tx_pitch)
    dx0 = float(dx0 if dx0 is not None else 1.0e-6 * 2048 / n)
    key, digest = _chain_a_key(n, dx0, rs, nw, final_leg, ntx, tx_pitch)
    key_blob = json.dumps(key, sort_keys=True, separators=(',', ':'))
    fn = os.path.join(_HERE, f'_chainA_birch_v{_CHAIN_A_SCHEMA}_n{n}_rs{rs}_'
                             f'tx{ntx}_{digest[:12]}.npz')
    if cache and os.path.exists(fn):
        d = np.load(fn)
        stored = str(d['key_json']) if 'key_json' in d.files else None
        if stored != key_blob:
            raise RuntimeError(
                f"chain_a: {os.path.basename(fn)} does not carry the cache "
                f"key its name claims.  This file was not written by this "
                f"configuration -- delete it rather than trust it.")
        return d['env'], float(d['R']), float(d['dx']), float(d['P_in'])

    pre, _post, gap_to_doe, _per = geometry()
    off = (np.arange(ntx) - (ntx - 1) / 2.0) * tx_pitch
    acc = None
    R_doe = dx_doe = None
    centre0 = None
    P_in = 0.0
    tot = ntx * ntx
    for idx, (yj, xi) in enumerate([(b, a) for b in off for a in off]):
        # Refactor D8: the emitter is described in LAB coordinates and the
        # LaunchedBeam goes to the chain whole -- envelope, pitch and carrier
        # cannot be separated.  (Until 2026-12-05 this built the envelope at
        # its ABSOLUTE position while the carrier also carried (xi, yj), so
        # every off-centre emitter was launched at TWICE its offset; the
        # chain's beam-position guard now refuses that build.)
        beam = la.launch_gaussian_beam(
            waist_radius=W0, wavelength=LAM,
            lab_position=(float(xi), float(yj)), direction_cosines=(0.0, 0.0),
            axial_distance=Z1, grid_n=n, dx=dx0)
        P_in += float(np.sum(np.abs(np.asarray(beam.envelope)) ** 2)) \
            * dx0 * dx0
        res = la.propagate_traced_carrier_chain(
            beam, pre, LAM, ray_subsample=rs, n_workers=nw,
            final_distance=gap_to_doe, final_leg=final_leg)
        e = carrier_referenced_envelope(res.field, res.R, LAM, res.dx)
        centre = _doe_frame_centre(res, xi, yj)
        if acc is None:
            acc = np.zeros_like(e)
            R_doe, dx_doe = float(res.R), float(res.dx)
            centre0 = centre
        elif abs(float(res.R) - R_doe) > 1e-6 * abs(R_doe):
            raise RuntimeError(
                f"emitter {idx} returned R={res.R} against {R_doe}; the "
                f"emitters do not share a common DOE-plane sphere, so a plain "
                f"coherent sum there is not admissible.")
        # Review F9: each emitter's field is in ITS OWN tracking frame
        # (array centre = its chief ray at the DOE plane).  A plain sum is
        # admissible only when those frames coincide; checked BEFORE adding.
        _check_frames_coincide(idx, centre, centre0, dx_doe)
        acc += e
        if progress and ((idx + 1) % 8 == 0 or idx + 1 == tot):
            print(f"[d_birch chain A] {idx + 1}/{tot} emitters", flush=True)
    if cache:
        np.savez_compressed(fn, env=acc, R=float(R_doe), dx=float(dx_doe),
                            P_in=P_in, key_json=np.array(key_blob))
    return acc, float(R_doe), float(dx_doe), float(P_in)


def post_surfaces(groups_post, trailing=TRAILING, stop_after=None,
                  back_off=0.0):
    """Sequential surface list for the post-DOE relay (7 groups on birch)."""
    surfs = [Surface(radius=np.inf, conic=0.0, semi_diameter=np.inf,
                     glass_before='air', glass_after='air', is_mirror=False,
                     thickness=float(groups_post[0]['gap_before']),
                     label='doe_plane')]
    last = len(groups_post) - 1 if stop_after is None else int(stop_after)
    for j, g in enumerate(groups_post[:last + 1]):
        sf = surfaces_from_prescription(g['prescription'])
        if j < last:
            nxt = float(groups_post[j + 1]['gap_before'])
        else:
            nxt = (float(trailing) if stop_after is None
                   else float(groups_post[j + 1]['gap_before']))
            nxt -= float(back_off)
        sf[-1] = dataclasses.replace(sf[-1], thickness=nxt)
        surfs.extend(sf)
    surfs.append(Surface(radius=np.inf, conic=0.0, semi_diameter=np.inf,
                         glass_before='air', glass_after='air',
                         is_mirror=False, thickness=0.0, label='img'))
    return surfs
