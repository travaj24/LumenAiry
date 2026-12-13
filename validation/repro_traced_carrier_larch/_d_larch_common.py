# Shared design-larch setup -- PROTO r06 ("larch_doe").
#
# LOCAL-ONLY: needs the larch .zmx and the design-study runner (for its Schott
# glass table and lens-grouping helper).  Structured as a direct parallel of
# ``_d_birch_common`` so birch and larch run through the same staged pipeline, but
# EVERY CONSTANT BELOW WAS RE-DERIVED FROM THE larch .zmx OR THE DOE SPEC.
# Nothing is copied from willow/birch except where the derivation landed on the
# same number, and that is said where it happens.
#
# ---------------------------------------------------------------------------
# PROVENANCE (all read 2026-12-04; .zmx is UTF-16, 42 surfaces)
# ---------------------------------------------------------------------------
#   LAM          1.31 um.  WAVM 1 (primary; 1.305/1.315 weighted 0.5 are the
#                band edges and are NOT simulated here).  D_LARCH_LAM_NM env
#                overrides for the off-design 1290/1330 nm checks.
#
#   W0           4 um.  SURF 2 us_gskew.dll PARM1 = 0.004 mm (waist radius,
#                8 um MFD).  NOTE: Zemax 2023 R1 on box A does NOT load
#                us_gskew.dll -- both user surfaces (2 and 40) come up as
#                'Standard' flat zero-thickness surfaces.  That is harmless
#                for every geometric ray quantity compared here (they have
#                no power and no thickness), but it means Zemax POP with the
#                design's own source definition was NOT available.
#
#   OBJ_GAP      47.803651596662547 mm.  SURF 3 DISZ.  (The loader drops the
#                leading dummy gaps; the same digits as birch's OBJ_GAP -- the
#                collimator side is unchanged between birch and larch.)
#
#   NTX, TX_PITCH  8, 35 um.  XFLN/YFLN corner field 0.1225 mm = 3.5 x 35 um.
#
#   DOE_PERIOD   113.72596 um.  SURF 10 DGRATING PARM1 0.008793067 lines/um.
#                Spec: 0.66 deg separation -> LAM / sin(0.66 deg) = 113.72596
#                um at 1310 nm.  The two agree to 4.7e-8 relative (asserted
#                below).  At 1290 / 1330 nm the spec calls for a DIFFERENT DOE
#                with the same 0.66 deg separation, so period = LAM/sin(0.66).
#
#   DOE_ELEM     6.  Element index of SURF 10 (COMM 'Diffractive').  NEW IN
#                larch: the DOE sits on the EXIT FACE of a 3 mm F_SILICA
#                substrate (SURF 9 'truncate here' STOP, F_SILICA, t = 3 mm;
#                SURF 10 DGRATING with glass_before F_SILICA).  The runner's
#                ``group_elements_into_lenses`` therefore sees SURF 9-10 as
#                an ordinary plane-parallel 'lens' and emits NO 'doe' event
#                at all (birch's code keyed on that event and would put every
#                group into 'pre').  ``geometry()`` below splits on the DOE's
#                SURFACE NUMBER instead and ASSERTS the plate is the group
#                that ends on it.  Chain A therefore carries the substrate as
#                a real glass plate and ends at its exit face
#                (final_distance 0) -- the DOE plane.  The second grating
#                (SURF 12, air/air, 0 mm from SURF 10, between +-90 deg
#                coordinate breaks) is asserted to be co-located.
#
#   FAN          5 wide in x, 9 tall in y: mx in [-2..+2], my in [-4..+4],
#                45 orders INCLUDING (0,0).  SETTLED, not assumed:
#                  * Zemax DGRATING lines are parallel to local x, so it
#                    disperses in local y; SURF 10 is un-rotated -> its
#                    order -4 deflects in y; SURF 12 sits inside a +90 deg
#                    z-roll -> its order -2 deflects in x.
#                  * Zemax ray trace (ZOS-API, box A, 2026-12-04), config 2
#                    (SURF 10 order -4, SURF 12 order -2), on-axis chief ray
#                    at the image: x = -0.957635, y = -1.915270 mm, i.e. -2
#                    pitches in x and -4 in y.
#                  * lumenairy exact trace of tilt (L, M) = (-2, -4) LAM/period
#                    from the DOE centre through the post-DOE relay lands at
#                    (-0.957635, -1.915270) mm -- the same to 1 nm.
#                So the long (9) axis is y and config 2 is order
#                (mx, my) = (-2, -4).  ``order_table`` asserts the shape.
#
#   FRAME PITCH  478.70 um (paraxial lam*B/period with B = 41.55806 mm, the
#                DOE->MSoP ABCD of the full 7-group post-DOE stack).  Exact
#                chief rays: (1,0) at 478.708 um, (0,4) at 4 x 478.790,
#                corner (2,4) at (957.635, 1915.270) um.  So larch is a
#                478.7 um design, like birch (478.8) and NOT willow (480.0).
#                FRAME_PITCH is NOT an input here (birch derived the PERIOD
#                from it); it is derived from the period and used only for
#                labels and the ideal lattice the landing check compares to.
#
#   POST-DOE STACK (7 groups after the DOE):
#     g0 N-SF1 25.4 mm block (SURF 15-16), 11.5 mm after the DOE
#     g1 H-FK61B / H-LAK53B doublet (SURF 18-20)  -- 'the lens after the DOE'
#     g2 H-BAK7 singlet (22-23), g3 H-ZF3 singlet (24-25)
#     g4 H-BAK7 / H-ZLAF55D doublet (26-28)        -- last POWERED group
#     g5 N-BK7 3.2 mm WINDOW (29-30), 1.5 mm after g4
#     g6 N-BK7 0.5 mm SUBSTRATE (32-33), 3.8958 mm after g5; the image
#        (SURF 41) sits on its exit face: SURF 33-39 thicknesses sum to 0
#        (-0.05 +0.1 -0.05 -0.03 +0.06 -0.03 +0) and SURF 40 (us_gskew,
#        -2.736 um PARM1 = receiver waist, no thickness) is at 0.
#
# ---------------------------------------------------------------------------
# WHERE THE CHAIN HANDS OFF, and the final leg
# ---------------------------------------------------------------------------
# The staged pipeline sums the beams at the fine-retrace exit of the LAST
# group it is given; a plate whose exit face is microns from focus cannot be
# that group (no aperture for the OPL fit -- measured on birch).  Two plates
# follow the last powered lens here, so the question is which to fold into
# the free-space leg as t/n.  Folding a plate is exact for the paraxial
# focus but drops the plate's own spherical aberration,
#     W040 = t (n^2 - 1) / (8 n^3) NA^4     (peak, at the pupil edge).
# With n(N-BK7, 1.31 um) = 1.503583 and image-space NA from Zemax/lumenairy
# (stop-limited marginal 0.234 = OBNA 0.16 / |m| 0.684; the source's own
# 1/e^2 cone 0.152):
#                     peak @0.234     peak @0.152    (waves at 1.31 um)
#     window 3.2 mm     0.338           0.061
#     substrate 0.5 mm  0.053           0.0095
# ``plate_sa_report`` computes these AND the Gaussian-pupil-weighted RMS after
# best defocus, which is the number that matters for a Gaussian beam.  The
# window's 0.34-wave peak is far above lambda/10 and Zemax balanced it in the
# lens design -- so the WINDOW STAYS IN THE CHAIN.  The substrate is folded
# (its peak at the stop edge is lambda/19 and the Gaussian-weighted RMS is
# ~0.003 waves; see the report), exactly as birch did.
#
# Chain hand-off = exit face of the window (g5).  Leg distance:
#     route 1 (explicit, the DESIGN plane): air 3.8958368 mm + 0.5 / n
#              + 0 (zmx residual after the substrate) = 4.2283758 mm
#     route 2 (paraxial back focus of g0..g5, -A/C) = 4.2326844 mm
# These do NOT coincide, and should not: the Zemax image surface sits
# 4.3086 um BEFORE the paraxial focus (best-RMS focus under the window /
# relay spherical aberration).  The independent consistency check is that
# the same 4.3086 um comes out of the FULL 7-group model with the substrate
# as a real plate (paraxial focus 4.3086 um past the substrate exit face):
#     bfd(g0..g5) - explicit == bfd(g0..g6)     to 1 nm,
# which verifies both the t/n fold and the back-focus computation by routes
# that share nothing but the prescription.  ``relay_split`` refuses unless
# that holds AND the explicit sum equals TRAILING_RELAY to 1 nm.  The leg
# used is the explicit (design-plane) value; the haze-optimal plane is found
# afterwards by the MSoP refocus scan, as on birch.
#
# GLASS.  Registered as in birch: the runner's _NEW_GLASSES Sellmeier table
# (N-SF1) and the six CDGM glasses through refractiveindex.info
# ('specs', 'CDGM-optical', name).  DO NOT take indices from the .zmx GLAS
# lines (Schott-equivalent nd/Vd tagged SCHOTT_P, or 1.5/40 placeholders).
# ``check_glasses`` evaluates all ten at LAM and raises if one is missing.
#
# cp1252-safe ASCII only.
import ast
import dataclasses
import hashlib
import json
import os
import re
import sys
import warnings

import numpy as np

# '.*prescription aperture.*' is deliberately NOT suppressed (see birch).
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
from lumenairy.raytrace.seidel import system_abcd  # noqa: E402
from lumenairy.raytrace.trace import surfaces_from_prescription  # noqa: E402

# Where the chain-A field and the Dammann cell are cached.  Default is this
# folder (as on birch); on a compute box point it at a NON-mirrored local
# directory (D_LARCH_CACHE_DIR=<scratch>/d_larch_pipe/cache) so a Resilio sync race
# cannot zero a freshly written cache file under a running job.
CACHE_DIR = os.environ.get('D_LARCH_CACHE_DIR', _HERE)

RUNNER = os.path.join(_ROOT, "designs", "run_poc_maple_alder_v518.py")
ZMX = os.path.join(_ROOT, "designs", "larch",
                   "larch_doe.zmx")

LAM_DESIGN = 1.31e-6
LAM = float(os.environ.get('D_LARCH_LAM_NM', '1310')) * 1e-9
W0 = 4e-6                       # SURF 2 PARM1 = 0.004 mm
OBJ_GAP = 47.803651596662547e-3  # SURF 3 DISZ
# Chain-A launch plane after the waist.  2 mm is the willow/birch value and the
# study83 8x8 run's; it is NOT adequate for off-axis emitters on this design:
# the corner emitter (122.5 um off axis) then loses 4.1 % in the first traced
# group (Z1 0.5 mm: 99.99 %; 5 mm: 0.43 %; 10 mm: 0.21 %, against 0.14 % on
# axis and 0.2 % geometric), i.e. a launch artifact of the decentred carrier
# sphere (R ~ Z1).  D_LARCH_Z1_MM overrides; the per-emitter superposition uses
# 10 mm with a 2048 x 4 um launch grid.  (probe_chainA_corner.py)
Z1 = float(os.environ.get('D_LARCH_Z1_MM', '2')) * 1e-3
NTX = 8                         # XFLN/YFLN 0.1225 mm = 3.5 x 35 um
TX_PITCH = 35e-6

ZMX_LINES_PER_UM = 0.0087930669999999999      # SURF 10 PARM1
SEP_DEG = 0.66                                  # spec separation angle
PERIOD_ZMX = 1e-6 / ZMX_LINES_PER_UM            # 113.725962 um
PERIOD_SPEC_1310 = LAM_DESIGN / np.sin(np.deg2rad(SEP_DEG))
if abs(PERIOD_ZMX / PERIOD_SPEC_1310 - 1.0) > 1e-6:
    raise RuntimeError("d_larch: zmx grating period and the 0.66 deg spec "
                       "disagree; re-derive before running.")
# At the design wavelength use the prescription's own grating; elsewhere the
# spec's per-wavelength DOE (same 0.66 deg separation).
DOE_PERIOD = (PERIOD_ZMX if abs(LAM - LAM_DESIGN) < 1e-15
              else LAM / np.sin(np.deg2rad(SEP_DEG)))

DOE_SURF = 10                   # zmx surface number of the DGRATING
DOE_ELEM = 6                    # its index in rx['elements'] (asserted)
DOE_SURF2 = 12                  # crossed grating, asserted co-located
ORDERS = (9, 5)                 # (n_y, n_x): 9 tall in y, 5 wide in x
ORDER_RANGE = {'mx': (-2, 2), 'my': (-4, 4)}
CORNER_CONFIG2 = (-2, -4)       # zmx config 2 = (mx, my)

N_POST_GROUPS = 7               # g0..g6, see header
N_RELAY_GROUPS = 6              # chain carries g0..g5 (window kept)
ZMX_RESIDUAL_AFTER_SUBSTRATE = 0.0   # SURF 33..40 thickness sum (asserted)
TRAILING_RELAY = 4.228375822268826e-3   # explicit design-plane leg (route 1)
PARAXIAL_FOCUS_PAST_DESIGN = 4.30858e-6  # measured, see header (+-1 nm)

_CDGM_NEEDED = ('H-BAK7', 'H-FK61B', 'H-LAK53B', 'H-ZF3', 'H-ZF7LA',
                'H-ZLAF55D')
GLASSES = _CDGM_NEEDED + ('H-ZK9B', 'N-BK7', 'N-SF1', 'F_SILICA')


def _register_glasses():
    """Register the runner's Schott table AND the CDGM glasses (as birch)."""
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
    for g in _CDGM_NEEDED:
        GLASS_REGISTRY.setdefault(g, ('specs', 'CDGM-optical', g))
        GLASS_VALIDITY.setdefault(g, (0.4e-6, 2.0e-6))


_register_glasses()

import lens_design_study_sim as sim  # noqa: E402


def force_scipy_fft():
    """Route every lumenairy FFT through scipy.fft instead of pyFFTW.

    WHY (2026-12-04): on box B an Application Control policy blocks the
    pyFFTW DLL ("An Application Control policy has blocked this file").
    ``fft_infra.PYFFTW_AVAILABLE`` is decided by ``find_spec`` (the package
    is FOUND), so the library still tries the pyFFTW path and the deferred
    ``import pyfftw`` raises, uncaught, inside the first FFT.  Every FFT
    dispatcher in the library (fft_infra._fft2/_ifft2/plan paths and
    backend.fft's diagnostic) gates on BOTH module globals below, read at
    call time, so clearing them here is sufficient; threads share them.
    Spawned worker PROCESSES would re-import and NOT inherit this -- the
    runs here use n_workers=1 (no process pool).  Not a library edit: two
    module attributes set at run time by the caller.

    The August willow/birch runs used pyFFTW, so results under scipy.fft differ
    from them at round-off level by construction.  The backend is recorded
    in the chain-A key and the decompose fingerprint so caches of the two
    backends can never be mixed.  Returns the backend name now in force.
    """
    from lumenairy.propagators import fft_infra as _fi
    _fi.USE_PYFFTW = False
    _fi.PYFFTW_AVAILABLE = False
    return fft_backend_name()


def fft_backend_name():
    """What a 2-D complex FFT of a large array would dispatch to now."""
    from lumenairy.backend.fft import fft_backend_for  # noqa: F401
    return fft_backend_for(np.zeros((1024, 1024), np.complex128))


def check_glasses(lam=None):
    """Evaluate every design-larch glass at ``lam`` (default LAM).  Raises if
    one is missing -- call before any long run."""
    from lumenairy.glass import get_glass_index
    lam = LAM if lam is None else float(lam)
    return {g: float(get_glass_index(g, lam)) for g in GLASSES}


def design_fingerprint():
    """Numbers that define a beam in this design.  Passed into the pipeline
    decompose params so the chain LINEAGE digest moves when the geometry
    does (the pipeline keys chains on the library + pipeline hashes and the
    decompose params, NOT on this file -- see run_8x8_larch.py)."""
    return {'design': 'd_larch', 'zmx_sha256': _sha256_file(ZMX),
            'LAM': repr(LAM), 'W0': repr(W0), 'OBJ_GAP': repr(OBJ_GAP),
            'Z1': repr(Z1), 'DOE_PERIOD': repr(float(DOE_PERIOD)),
            'N_RELAY_GROUPS': N_RELAY_GROUPS,
            'TRAILING_RELAY': repr(TRAILING_RELAY),
            'fft_backend': fft_backend_name(),
            'cdgm_route': {g: repr(GLASS_REGISTRY.get(g))
                           for g in _CDGM_NEEDED}}


def load_rx():
    return la.load_zemax_zmx(ZMX)


def geometry():
    """Return ``(groups_pre, groups_post, gap_to_doe, doe_period)``.

    ``groups_pre``: collimator singlet, collimator doublet, F_SILICA DOE
    substrate (the plate whose exit face carries the DOE).  ``gap_to_doe`` is
    therefore 0 -- chain A ends on the plate's exit face.
    ``groups_post``: the seven post-DOE groups g0..g6 (header).
    """
    rx = load_rx()
    el = rx['elements']
    e = el[DOE_ELEM]
    if (int(e.get('surf_num', -1)) != DOE_SURF or 'diffractive' not in e
            or str(e.get('comment', '')).strip() != 'Diffractive'
            or str(e.get('glass_before')) != 'F_SILICA'):
        raise RuntimeError(f"d_larch.geometry: element {DOE_ELEM} is not the "
                           f"'Diffractive' DGRATING on the F_SILICA exit face "
                           f"(SURF {DOE_SURF}); the .zmx changed.")
    e2 = el[DOE_ELEM + 1]
    if int(e2.get('surf_num', -1)) != DOE_SURF2 or 'diffractive' not in e2:
        raise RuntimeError("d_larch.geometry: second DGRATING not where expected")
    if abs(float(rx['all_thicknesses'][DOE_ELEM])) > 0:
        raise RuntimeError("d_larch.geometry: the crossed gratings are not "
                           "co-located (SURF 10 thickness != 0)")
    events = sim.group_elements_into_lenses(rx)
    lenses = [ev for ev in events if ev['type'] == 'lens']
    if any(ev['type'] == 'doe' for ev in events):
        raise RuntimeError("d_larch.geometry: the grouping now emits a 'doe' "
                           "event; this code was written for the plate-"
                           "carried DOE and must be re-checked.")
    pre, post = [], []
    gap_to_doe = None
    first = True
    for ev in lenses:
        if ev['surf_end'] <= DOE_SURF:
            g = (OBJ_GAP - Z1) if first else float(ev['z_before'])
            pre.append({'prescription': ev['prescription'], 'gap_before': g,
                        'name': ev['name']})
            first = False
            if ev['surf_end'] == DOE_SURF:
                sf = ev['prescription']['surfaces']
                if not (len(sf) == 2 and np.isinf(sf[0]['radius'])
                        and np.isinf(sf[1]['radius'])
                        and sf[0]['glass_after'] == 'F_SILICA'):
                    raise RuntimeError("d_larch.geometry: the group ending on "
                                       "the DOE is not the flat F_SILICA "
                                       "substrate")
                gap_to_doe = 0.0
        else:
            post.append({'prescription': ev['prescription'],
                         'gap_before': float(ev['z_before']),
                         'name': ev['name']})
    if gap_to_doe is None or len(pre) != 3 or len(post) != N_POST_GROUPS:
        raise RuntimeError(f"d_larch.geometry: expected 3 pre-DOE groups ending "
                           f"on the DOE substrate and {N_POST_GROUPS} post-DOE "
                           f"groups; got {[p['name'] for p in pre]} / "
                           f"{[p['name'] for p in post]}")
    tail = [float(t) for t in rx['all_thicknesses']]
    # The loader's all_thicknesses ends at the substrate; the trailing jogs
    # (SURF 33..39) are read from the zmx text so the residual is checked,
    # not assumed.
    if abs(_zmx_residual_after_substrate()) > 1e-12:
        raise RuntimeError("d_larch.geometry: thicknesses after the substrate no "
                           "longer sum to zero")
    del tail
    return pre, post, gap_to_doe, float(DOE_PERIOD)


def _zmx_residual_after_substrate():
    """Sum of DISZ for SURF 33..40 (substrate exit -> image surface), in m."""
    txt = open(ZMX, 'rb').read().decode('utf-16', errors='ignore')
    blocks = re.split(r'\nSURF (\d+)', txt)
    tot = 0.0
    for k in range(1, len(blocks) - 1, 2):
        sn = int(blocks[k])
        if 33 <= sn <= 40:
            m = re.search(r'DISZ\s+([-+0-9.eE]+)', blocks[k + 1])
            tot += float(m.group(1))
    return tot * 1e-3


def post_surfaces(groups_post, trailing, stop_after=None, back_off=0.0):
    """Sequential surface list DOE plane -> image for ``groups_post``.

    ``trailing`` is the distance from the last listed group's exit face to
    the image.  ``stop_after`` / ``back_off`` as in birch.
    """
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


def back_focal_distance(groups_post, lam=None):
    """Paraxial back focus (-A/C) of ``groups_post`` from its last surface."""
    lam = LAM if lam is None else lam
    surfs = post_surfaces(groups_post, trailing=0.0)
    A, _B, C_, _D = system_abcd(surfs[:-1], lam)[0].ravel()
    return float(-A / C_)


def post_abcd(groups_post=None, lam=None):
    """ABCD (SI) from the DOE plane to the DESIGN image plane, with every
    post-DOE group as real glass (substrate included, residual 0)."""
    lam = LAM if lam is None else lam
    if groups_post is None:
        groups_post = geometry()[1]
    s = post_surfaces(groups_post, trailing=ZMX_RESIDUAL_AFTER_SUBSTRATE)
    return system_abcd(s, lam)[0]


def frame_pitch(period=None, lam=None):
    """Paraxial frame pitch at the MSoP: lam * B / period."""
    lam = LAM if lam is None else lam
    period = DOE_PERIOD if period is None else period
    return float(lam * post_abcd(lam=lam)[0, 1] / period)


def relay_split(groups_post=None, verify=True, lam=None):
    """Return ``(chain_groups, trailing)``: g0..g5 and the design-plane leg.

    ``verify`` checks, by routes that share only the prescription:
      explicit = gap(g5->g6) + t6/n6 + residual            (design plane)
      bfd(g0..g5) - explicit == bfd(g0..g6)  to 1 nm       (fold is exact)
      explicit == TRAILING_RELAY            to 1 nm       (no drift)
    and refuses otherwise.  Off-design wavelengths re-derive the explicit
    value (the plate's n moves) and skip the TRAILING_RELAY pin.
    """
    from lumenairy.glass import get_glass_index
    lam = LAM if lam is None else lam
    if groups_post is None:
        groups_post = geometry()[1]
    chain_groups = list(groups_post[:N_RELAY_GROUPS])
    sub = surfaces_from_prescription(groups_post[N_RELAY_GROUPS]['prescription'])
    t_sub = float(sub[0].thickness)
    n_sub = float(get_glass_index(sub[0].glass_after, lam))
    explicit = (float(groups_post[N_RELAY_GROUPS]['gap_before'])
                + t_sub / n_sub + ZMX_RESIDUAL_AFTER_SUBSTRATE)
    if not verify:
        return chain_groups, float(explicit)
    bfd6 = back_focal_distance(chain_groups, lam)
    bfd7 = back_focal_distance(groups_post, lam)
    bad = abs((bfd6 - explicit) - bfd7) > 1e-9
    if abs(lam - LAM_DESIGN) < 1e-15:
        bad = bad or abs(explicit - TRAILING_RELAY) > 1e-9
        bad = bad or abs(bfd7 - PARAXIAL_FOCUS_PAST_DESIGN) > 1e-9
    if bad:
        raise RuntimeError(
            f"relay_split: the routes to the MSoP distance disagree.  "
            f"explicit air+t/n+residual {explicit!r}, paraxial bfd(g0..g5) "
            f"{bfd6!r}, difference {bfd6 - explicit!r}; full-stack paraxial "
            f"focus past the substrate {bfd7!r}; pinned leg {TRAILING_RELAY!r}"
            f" and offset {PARAXIAL_FOCUS_PAST_DESIGN!r}.  They agree to 1 nm "
            f"on the prescription this was built against; a disagreement "
            f"means the geometry moved -- re-derive, do not widen this.")
    return chain_groups, float(explicit)


# ---------------------------------------------------------------------------
# Plate spherical aberration (the fold-or-keep decision, recomputable)
# ---------------------------------------------------------------------------
def plate_sa_report(lam=None, na_edge=None, na_beam=None):
    """Peak W040 and Gaussian-pupil RMS (best defocus, piston removed) for
    the window and the substrate, in waves.

    ``na_edge`` default: OBNA 0.16 / |m|, m from the full-system ABCD at the
    image; ``na_beam`` default: (lam / (pi W0)) / |m| (1/e^2 intensity cone).
    The Gaussian weight in the normalised pupil is I(rho) = exp(-2 rho^2 /
    rho_w^2), rho_w = na_beam / na_edge, truncated at rho = 1 (the stop).
    """
    from lumenairy.glass import get_glass_index
    lam = LAM if lam is None else lam
    mag = abs(image_magnification(lam))
    na_edge = 0.16 / mag if na_edge is None else na_edge
    na_beam = (lam / (np.pi * W0)) / mag if na_beam is None else na_beam
    n = float(get_glass_index('N-BK7', lam))
    rho = np.linspace(0, 1, 4001)
    w = np.exp(-2 * rho ** 2 / (na_beam / na_edge) ** 2) * rho
    out = {'n_NBK7': n, 'na_edge': na_edge, 'na_beam': na_beam, 'mag': mag}
    for name, t in (('window_3p2mm', 3.2e-3), ('substrate_0p5mm', 0.5e-3)):
        w040 = t * (n * n - 1) / (8 * n ** 3) * na_edge ** 4 / lam
        # best defocus / piston removal under the Gaussian weight
        basis = np.vstack([np.ones_like(rho), rho ** 2]).T
        f = w040 * rho ** 4
        W = np.sqrt(w)
        coef, *_ = np.linalg.lstsq(basis * W[:, None], f * W, rcond=None)
        r = f - basis @ coef
        rms = float(np.sqrt(np.sum(w * r * r) / np.sum(w)))
        out[name] = {'W040_peak_waves_at_na_edge': float(w040),
                     'W040_peak_waves_at_na_beam':
                         float(w040 * (na_beam / na_edge) ** 4),
                     'gauss_rms_waves_best_defocus': rms}
    return out


def image_magnification(lam=None):
    """Lateral magnification object -> design image (full system ABCD A)."""
    lam = LAM if lam is None else lam
    surfs = full_system_surfaces(lam=lam)
    return float(system_abcd(surfs, lam)[0][0, 0])


def full_system_surfaces(lam=None, trailing=ZMX_RESIDUAL_AFTER_SUBSTRATE):
    """Object (emitter plane) -> design image, every group as real glass.

    Returns the surface list; the DOE is the exit face of the F_SILICA
    substrate, at index ``full_system_doe_index`` (for ``trace``'s
    ``surface_diffraction``).
    """
    pre, post, _gap, _per = geometry()
    surfs = [Surface(radius=np.inf, conic=0.0, semi_diameter=np.inf,
                     glass_before='air', glass_after='air', is_mirror=False,
                     thickness=float(OBJ_GAP), label='object')]
    for j, g in enumerate(pre):
        sf = surfaces_from_prescription(g['prescription'])
        nxt = (float(pre[j + 1]['gap_before']) if j + 1 < len(pre)
               else float(post[0]['gap_before']))
        sf[-1] = dataclasses.replace(sf[-1], thickness=nxt)
        surfs.extend(sf)
    for j, g in enumerate(post):
        sf = surfaces_from_prescription(g['prescription'])
        nxt = (float(post[j + 1]['gap_before']) if j + 1 < len(post)
               else float(trailing))
        sf[-1] = dataclasses.replace(sf[-1], thickness=nxt)
        surfs.extend(sf)
    surfs.append(Surface(radius=np.inf, conic=0.0, semi_diameter=np.inf,
                         glass_before='air', glass_after='air',
                         is_mirror=False, thickness=0.0, label='img'))
    return surfs


def full_system_doe_index():
    """Index of the DOE surface (F_SILICA exit face) in full_system_surfaces;
    also the index of the stop (substrate entrance face) minus one."""
    pre = geometry()[0]
    n = 1 + sum(len(g['prescription']['surfaces']) for g in pre)
    return n - 1


# ---------------------------------------------------------------------------
# Dammann order table
# ---------------------------------------------------------------------------
def _dammann_target():
    """Target array for ``makedammann2d`` giving a SYMMETRIC 9 x 5 block.

    makedammann2d embeds the target at (N - n)//2 in an even N-pixel cell
    whose zero order (fftshift convention) is index N//2.  For an ODD n that
    places the block at -(n+1)/2 .. (n-3)/2 -- one order off centre (a
    9-row target would cover my = -5..+3 and miss +4).  Padding the target
    to the next EVEN size with a leading zero row / column puts the ones at
    -4..+4 and -2..+2 exactly.  Public API, no library edit; the result is
    checked by ``order_table``'s range assertion, not trusted.
    """
    ny, nx = ORDERS
    t = np.zeros((ny + 1, nx + 1))
    t[1:, 1:] = 1.0
    return t


def dammann_cell(period=None, n_per=128, phaselevels=8, seed=42, itr=3000,
                 cache=True):
    """The quantised Dammann near field (n_per x n_per complex)."""
    period = DOE_PERIOD if period is None else period
    name = (f'_dammann_larch_{ORDERS[0]}x{ORDERS[1]}sym_{n_per}_L{phaselevels}'
            f'_s{seed}_i{itr}_p{period*1e9:.0f}pm.npy')
    fn = os.path.join(CACHE_DIR, name)
    if cache and os.path.exists(fn):
        return np.load(fn)
    nf, _f, _c = la.makedammann2d(
        periodx=period, periody=period, waveln=LAM,
        diforders=_dammann_target(), phaselevels=phaselevels, phasesteps=4,
        itr=itr, seed=seed, plot=False, cell_pixels=n_per)
    if cache:
        os.makedirs(CACHE_DIR, exist_ok=True)
        np.save(fn, nf)
    return nf


def order_amplitudes(nf):
    """Complex order amplitudes A[my+c, mx+c] of a cell (same convention as
    birch's order_table: plain fft2 / size, fftshifted, axis 0 = y)."""
    return np.fft.fftshift(np.fft.fft2(nf)) / nf.size


def order_table(period=None, n_per=128, phaselevels=8, seed=42):
    """Dammann order indices ``(mx, my)`` and complex amplitudes, 45 orders.

    ASSERTS the 45 strongest orders are exactly mx in [-2..+2] x my in
    [-4..+4] (zero order included).  Axis 0 of the cell is y here, as in
    birch; ``ORDERS`` is (n_y, n_x).
    """
    nf = dammann_cell(period, n_per=n_per, phaselevels=phaselevels, seed=seed)
    A = order_amplitudes(nf)
    ny, nx = ORDERS
    c = n_per // 2
    P = np.abs(A) ** 2
    flat = np.argsort(P.ravel())[::-1][:nx * ny]
    oy, ox = np.unravel_index(flat, P.shape)
    mx, my = ox - c, oy - c
    o = np.lexsort((mx, my))
    mx, my = mx[o], my[o]
    if not (mx.min() == ORDER_RANGE['mx'][0] and mx.max() == ORDER_RANGE['mx'][1]
            and my.min() == ORDER_RANGE['my'][0]
            and my.max() == ORDER_RANGE['my'][1] and len(set(zip(mx, my))) == 45):
        raise RuntimeError(
            f"order_table: design larch's fan must be mx in [-2..+2] (5 wide, x) "
            f"x my in [-4..+4] (9 tall, y), zero order included; the Dammann "
            f"table came out mx in [{mx.min()}..{mx.max()}], my in "
            f"[{my.min()}..{my.max()}].")
    return mx, my, A[my + c, mx + c]


def dammann_report(nf):
    """Scalar-theory figures of merit against the spec, from a cell."""
    A = order_amplitudes(nf)
    P = np.abs(A) ** 2
    n = nf.shape[0]
    c = n // 2
    tgt = np.zeros_like(P, dtype=bool)
    for my in range(-4, 5):
        for mx in range(-2, 3):
            tgt[my + c, mx + c] = True
    pt = P[tgt]
    eff = float(pt.sum())
    other = P[~tgt]
    imax = int(np.argmax(np.where(tgt, -1, P)))
    oy, ox = np.unravel_index(imax, P.shape)
    # orders inside the fan's bounding box that are not targets: none for a
    # filled integer lattice -- reported so the reader sees it is empty
    inside_nontarget = []
    # strongest order adjacent to the fan (one step outside it)
    ring = [(mx, my) for my in range(-5, 6) for mx in range(-3, 4)
            if not (-2 <= mx <= 2 and -4 <= my <= 4)]
    ring_p = max(P[my + c, mx + c] for mx, my in ring)
    return {
        'total_power': float(P.sum()),
        'efficiency_45': eff,
        'per_order_mean': float(pt.mean()),
        'per_order_min': float(pt.min()), 'per_order_max': float(pt.max()),
        'zero_order': float(P[c, c]),
        'nonuniformity_maxmin_over_maxplusmin':
            float((pt.max() - pt.min()) / (pt.max() + pt.min())),
        'nonuniformity_maxmin_over_mean': float((pt.max() - pt.min()) / pt.mean()),
        'nonuniformity_rms_over_mean': float(pt.std() / pt.mean()),
        'strongest_unwanted': float(other.max()),
        'strongest_unwanted_order': (int(ox - c), int(oy - c)),
        'strongest_adjacent_to_fan': float(ring_p),
        'nontarget_orders_inside_fan_box': inside_nontarget,
        'n_levels_used': int(len(np.unique(np.round(np.angle(nf), 6)))),
    }


# ===========================================================================
# chain-A cache key (as birch, own namespace, own inputs)
# ===========================================================================
_CHAIN_A_SCHEMA = 2   # 2: envelope launched in the chief-ray-tracking frame (2026-12-05 fix)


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
        'design': 'd_larch',
        'lumenairy_version': str(la.__version__),
        'lumenairy_source_sha256': _lumenairy_source_sha(),
        'zmx_sha256': _sha_or_sentinel(ZMX),
        'runner_sha256': _sha_or_sentinel(RUNNER),
        'n': int(n), 'dx0': repr(float(dx0)), 'ray_subsample': int(rs),
        'n_workers': repr(nw), 'final_leg': repr(final_leg),
        'chain_defaults': _signature_defaults(la.propagate_traced_carrier_chain),
        'traced_defaults': _signature_defaults(la.apply_real_lens_traced),
        'LAM': repr(LAM), 'W0': repr(W0), 'OBJ_GAP': repr(OBJ_GAP),
        'Z1': repr(Z1), 'DOE_ELEM': int(DOE_ELEM), 'DOE_SURF': int(DOE_SURF),
        'pre_groups': 'singlet,doublet,F_SILICA plate; final_distance 0',
        'ntx': int(ntx), 'tx_pitch': repr(float(tx_pitch)),
        'cdgm_route': {g: repr(GLASS_REGISTRY.get(g)) for g in _CDGM_NEEDED},
        'numba_available': _numba_available(),
        'fft_backend': fft_backend_name(),
    }
    blob = json.dumps(key, sort_keys=True, separators=(',', ':'))
    return key, hashlib.sha256(blob.encode('ascii')).hexdigest()


# Centre (x_c, y_c) of the chief-ray-tracking frame that the LAST chain_a call
# returned its field in (the chain's last stage chief prediction at the DOE
# plane): the field's pixel (n/2, n/2) sits there.  Set by chain_a; read by
# callers that need absolute coordinates (superpose_larch.py).
LAST_CHAIN_A_CENTRE = (0.0, 0.0)


#: Largest separation, as a fraction of the DOE-plane pitch, allowed between
#: two emitters' tracking-frame centres before chain A sums their fields on
#: one grid (review F9).  Measured: < 0.2 um against a 51-102 um pitch.
FRAME_COINCIDE_FRAC = 0.05


def chain_a(n=1024, dx0=None, rs=1, nw=1, cache=True, final_leg='exact',
            ntx=None, tx_pitch=None, progress=True, emitters=None):
    """Source envelope -> DOE plane (F_SILICA exit face), full TX array.

    Returns ``(env, R, dx, P_in)``.  One congruence per emitter (they are
    ~0.06 rad apart at Z1, beyond the 0.02 rad multi-congruence guard),
    coherent sum at the DOE plane, common sphere CHECKED per emitter.
    ``emitters`` (list of (ix, iy) indices) restricts the sum -- diagnostic
    only, never cached.
    """
    ntx = int(NTX if ntx is None else ntx)
    tx_pitch = float(TX_PITCH if tx_pitch is None else tx_pitch)
    dx0 = float(dx0 if dx0 is not None else 1.0e-6 * 2048 / n)
    if emitters is not None:
        cache = False
    key, digest = _chain_a_key(n, dx0, rs, nw, final_leg, ntx, tx_pitch)
    key_blob = json.dumps(key, sort_keys=True, separators=(',', ':'))
    fn = os.path.join(CACHE_DIR, f'_chainA_larch_v{_CHAIN_A_SCHEMA}_n{n}_rs{rs}_'
                                 f'tx{ntx}_{digest[:12]}.npz')
    if cache and os.path.exists(fn):
        d = np.load(fn)
        stored = str(d['key_json']) if 'key_json' in d.files else None
        if stored != key_blob:
            raise RuntimeError(
                f"chain_a: {os.path.basename(fn)} does not carry the cache "
                f"key its name claims -- delete it rather than trust it.")
        return d['env'], float(d['R']), float(d['dx']), float(d['P_in'])

    pre, _post, gap_to_doe, _per = geometry()
    off = (np.arange(ntx) - (ntx - 1) / 2.0) * tx_pitch
    sites = [(iy, ix) for iy in range(ntx) for ix in range(ntx)]
    if emitters is not None:
        sites = [(iy, ix) for (ix, iy) in emitters]
    acc = None
    R_doe = dx_doe = None
    P_in = 0.0
    tot = len(sites)
    global LAST_CHAIN_A_CENTRE
    centres = []
    for idx, (iy, ix) in enumerate(sites):
        xi, yj = off[ix], off[iy]
        # Refactor D8: the emitter is described in LAB coordinates and the
        # LaunchedBeam goes to the chain whole, so envelope, pitch and carrier
        # cannot be separated.  (FIX 2026-12-05: the hand build before it put
        # the envelope at its absolute position (X - xi) on an axis-centred
        # grid while the carrier also carried (xi, yj): the beam was launched
        # at TWICE the emitter offset and arrived at the DOE plane at (beam
        # growth) x offset (5.95x at Z1 = 10 mm, 28.5x at 2 mm).  That
        # affected study83b and study83c (report 11.14-11.16) and the old Z1
        # sensitivity.  The hand-fix formula and this launch agree to 1e-16.)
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
        _tg = [st for st in res.stages if st.get('target')]
        _xs = [st for st in res.stages if 'x_c_out' in st]
        _ls = _tg[-1] if _tg else (_xs[-1] if _xs else None)
        if _ls is None:
            # an untilted, undecentred carrier (the on-axis emitter): the
            # chain stays on the axis-centred grid and records no chief ray
            centres.append((float(xi), float(yj)))
        else:
            centres.append((float(_ls.get('x_c', _ls.get('x_c_out', 0.0))),
                            float(_ls.get('y_c', _ls.get('y_c_out', 0.0)))))
        if acc is None:
            acc = np.zeros_like(e)
            R_doe, dx_doe = float(res.R), float(res.dx)
        elif abs(float(res.R) - R_doe) > 1e-6 * abs(R_doe):
            raise RuntimeError(
                f"emitter {idx} returned R={res.R} against {R_doe}; the "
                f"emitters do not share a common DOE-plane sphere.")
        # Review F9: the fields are summed on ONE grid, so their tracking
        # frames must coincide; checked BEFORE adding (measured < 0.2 um).
        _d = float(np.hypot(centres[-1][0] - centres[0][0],
                            centres[-1][1] - centres[0][1]))
        if _d > FRAME_COINCIDE_FRAC * dx_doe:
            raise RuntimeError(
                f"chain_a: emitter {idx}'s DOE-plane frame is "
                f"{_d * 1e6:.3f} um from emitter 0's, against "
                f"{FRAME_COINCIDE_FRAC} x the {dx_doe * 1e6:.2f} um pitch; "
                f"summing the arrays would misregister them.")
        acc += e
        if progress and ((idx + 1) % 8 == 0 or idx + 1 == tot):
            print(f"[d_larch chain A] {idx + 1}/{tot} emitters", flush=True)
    # every emitter's field is in its own tracking frame; at the DOE plane those
    # frames coincide to < 0.2 um (object space telecentric), so the sum is on
    # one grid centred at their mean
    LAST_CHAIN_A_CENTRE = (float(np.mean([c[0] for c in centres])),
                           float(np.mean([c[1] for c in centres])))
    if cache:
        os.makedirs(CACHE_DIR, exist_ok=True)
        tmp = fn + '.tmp.npz'
        np.savez_compressed(tmp, env=acc, R=float(R_doe), dx=float(dx_doe),
                            P_in=P_in, key_json=np.array(key_blob))
        os.replace(tmp, fn)
    return acc, float(R_doe), float(dx_doe), float(P_in)
