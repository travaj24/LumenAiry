"""One on-axis beam through two spherical singlets: what the chain does today.

Refactor stage 1, package 1b, review condition 1d (REVIEW_S1_GUARDS.md,
section E1 and its two follow-ups).

The reviewer's six geometries (reports/review_s1_guards/e5b_lobe_fp.py): one
collimated on-axis Gaussian through two identical N-BK7 singlets (radius
+-R, 3 mm thick, 8 mm aperture), N 1024, dx 10 um, ray_subsample 4,
final_distance 0, every other setting the chain default.  Each gap holds the
first singlet's focus (11.39 mm behind it for R 12 mm, 24.31 mm for R 25 mm)
and the beam carries spherical aberration.  The follow-ups located the
error in the chain's transport across that focus (open defect GAP-FOCUS):
the field the chain hands the second singlet is already wrong, and fed the
exact field the second element is close to right.

PRESENT BEHAVIOUR (s1-gap-guard), per geometry, with the review's measured
relay-exit error of the chain run with the launch off ('warn'), field
relative L2 against an exact ray reference validated by a Hankel wave
propagation (f4_go_relay_*.json):

    R (mm)  gap (mm)  w (mm)   chain default            exit error ('warn')
    12      26        1.75     refused at the gap       0.562
    12      26        2.00     refused at the gap       0.752
    12      26        2.25     refused at the gap       0.856
    12      40        2.00     refused at the gap       not measured
    25      52        3.00     refused at the gap       0.645
    25      52        2.00     refused at the gap       0.210

Every one is refused BEFORE the gap is transported, by the chain's
focus-in-gap guard (``on_gap_focus``: the gap crosses the carrier's focus and
the envelope entering it carries more than 0.03 waves rms about its best
sphere), naming GAP-FOCUS.  The sixth geometry used to run, 21 % off, and was
a strict expected failure; it is now an expected refusal.  With the gap
guards set to 'warn' the first five still meet the refactor-1b refusal, the
element's one-congruence check at the second singlet, whose message must
name GAP-FOCUS among its readings (condition 1c).
"""
from __future__ import annotations

import contextlib
import warnings

import numpy as np
import pytest
from scipy.interpolate import CubicSpline

import lumenairy as la
from lumenairy._math.field_resample import policy_scope

pytestmark = pytest.mark.slow

LAM = 1.31e-6
K = 2 * np.pi / LAM
N, DX = 1024, 10e-6
THICK, SEMI_AP = 3e-3, 4e-3

# (R, gap, w, present behaviour, reviewer's exit error or None)
GEOMETRIES = [
    (12e-3, 26e-3, 1.75e-3, 'refused', 0.562),
    (12e-3, 26e-3, 2.00e-3, 'refused', 0.752),
    (12e-3, 26e-3, 2.25e-3, 'refused', 0.856),
    (12e-3, 40e-3, 2.00e-3, 'refused', None),
    (25e-3, 52e-3, 3.00e-3, 'refused', 0.645),
]


def _singlet(R, name):
    def s(r, gb, ga):
        return {'radius': r, 'glass_before': gb, 'glass_after': ga,
                'conic': 0.0, 'radius_y': None, 'conic_y': None,
                'aspheric_coeffs': None, 'aspheric_coeffs_y': None}
    return {'name': name, 'aperture_diameter': 2 * SEMI_AP,
            'surfaces': [s(R, 'air', 'N-BK7'), s(-R, 'N-BK7', 'air')],
            'thicknesses': [THICK]}


_GAP_GUARDS_WARN = dict(on_gap_focus='warn', on_gap_q_eff='warn',
                        on_gap_spread='warn')

# The complex resampler at the first singlet's read: site and cause.  Only the
# 3 mm beam reaches the grid edge (0.055 of peak there).
OUTSIDE = (r'^apply_real_lens_traced: the complex residual is under-resolved'
           r'(?s:.*)Most of it is OUTSIDE THE SAMPLED FIELD')


def _edge_warns(w):
    return (pytest.warns(RuntimeWarning, match=OUTSIDE) if w >= 3e-3
            else contextlib.nullcontext())


def _run(R, gap, w, **kw):
    x = (np.arange(N) - N / 2) * DX
    X, Y = np.meshgrid(x, x)
    E = np.exp(-(X ** 2 + Y ** 2) / w ** 2).astype(complex)
    groups = [{'prescription': _singlet(R, 'g1'), 'gap_before': 0.0},
              {'prescription': _singlet(R, 'g2'), 'gap_before': gap}]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        warnings.filterwarnings('always', message='.*the complex residual is under-resolved')
        return la.propagate_traced_carrier_chain(
            E, groups, LAM, DX, r_in=np.inf, ray_subsample=4, n_workers=1,
            final_distance=0.0, **kw)


@pytest.mark.parametrize(
    'R, gap, w, behaviour, exit_err', GEOMETRIES,
    ids=[f'R{g[0]*1e3:.0f}_gap{g[1]*1e3:.0f}_w{g[2]*1e3:.2f}'
         for g in GEOMETRIES])
def test_refused_geometries_are_refused_at_the_gap_naming_gap_focus(
        R, gap, w, behaviour, exit_err):
    assert behaviour == 'refused'
    # the subject is the gap guard; the resampler's edge charge on the 3 mm beam only warns
    with pytest.raises(RuntimeError) as ei, policy_scope('warn'), _edge_warns(w):
        _run(R, gap, w)
    msg = str(ei.value)
    assert 'groups[1]' in msg and 'CROSSES the focus' in msg, msg[:300]
    assert 'on_gap_focus' in msg and 'GAP-FOCUS' in msg, msg[:300]


@pytest.mark.parametrize(
    'R, gap, w, behaviour, exit_err', GEOMETRIES,
    ids=[f'R{g[0]*1e3:.0f}_gap{g[1]*1e3:.0f}_w{g[2]*1e3:.2f}'
         for g in GEOMETRIES])
def test_past_the_gap_guards_the_second_singlet_still_refuses(
        R, gap, w, behaviour, exit_err):
    """The refactor-1b refusal stays behind the gap guard: with the gap
    guards set to 'warn', the element's one-congruence check at the second
    singlet refuses, naming GAP-FOCUS among its readings."""
    assert behaviour == 'refused'
    # the subject is the one-congruence check; the resampler's edge charge only warns
    with pytest.raises(ValueError) as ei, policy_scope('warn'), _edge_warns(w):
        _run(R, gap, w, **_GAP_GUARDS_WARN)
    msg = str(ei.value)
    # the element's one-congruence check at the second group, not the
    # chain's own detectors
    assert 'groups[1]' in msg and 'one-congruence check' in msg, msg[:300]
    # condition 1c: the measurement first, then a second beam, then a field
    # damaged upstream naming GAP-FOCUS, then the keyword
    i_meas = msg.index('MEASURED')
    i_two = msg.index('SECOND BEAM')
    i_up = msg.index('DAMAGED UPSTREAM')
    i_gf = msg.index('GAP-FOCUS')
    i_kw = msg.index("on_multi_congruence='warn'")
    assert i_meas < i_two < i_up < i_gf < i_kw, msg


# ---------------------------------------------------------------------------
# the geometry that runs: an exact ray reference at the relay exit
# ---------------------------------------------------------------------------
def _refract_trace(x, L, M, R, n_glass):
    """Exact meridional trace through the singlet (+-R spheres, THICK,
    clear semi-aperture SEMI_AP at both surfaces) to its rear-vertex
    plane.  Returns height, direction cosines, OPL and the alive mask.  The
    reviewer's tracer (f4_go_relay.py), which reproduces the chain's
    singlet-1 exit amplitude to intensity relative L2 1e-7."""
    surfaces = ((R, R, 1.0, n_glass, 0.0),
                (THICK - R, -R, n_glass, 1.0, THICK))
    z = np.zeros_like(x)
    opl = np.zeros_like(x)
    alive = np.ones(x.shape, bool)
    for (zc, Rs, n1, n2, zv) in surfaces:
        b = x * L + (z - zc) * M
        c = x * x + (z - zc) ** 2 - Rs * Rs
        disc = b * b - c
        alive &= disc > 0
        sq = np.sqrt(np.maximum(disc, 0))
        t1, t2 = -b - sq, -b + sq
        t = np.where(np.abs(z + t1 * M - zv) < np.abs(z + t2 * M - zv),
                     t1, t2)
        x, z = x + t * L, z + t * M
        opl += n1 * t
        alive &= np.abs(x) <= SEMI_AP
        nx, nz = x / Rs, (z - zc) / Rs
        s = np.sign(L * nx + M * nz)
        nx, nz = -s * nx, -s * nz
        mu = n1 / n2
        ci = -(L * nx + M * nz)
        st2 = mu * mu * (1 - ci * ci)
        alive &= st2 < 1
        ct = np.sqrt(np.maximum(1 - st2, 0))
        L, M = mu * L + (mu * ci - ct) * nx, mu * M + (mu * ci - ct) * nz
    t = (THICK - z) / M
    return x + t * L, L, M, opl + t, alive


def _ray_reference_relay_exit(R, gap, w, rq, n_rays=40000):
    """The relay-exit field at radii ``rq`` from an exact ray trace through
    both singlets and the gap: amplitude from the ray-tube area with
    plane-sampled power conservation (|E_out|^2 r dr = |E_in|^2 h dh),
    phase k0 OPL.  No fit, no grid.  The reviewer validated ray optics
    over this gap against an exact Hankel wave propagation: field relative
    L2 4.3e-3 at the second singlet's front for R 25 mm / w 2.0 mm."""
    ng = float(la.get_glass_index('N-BK7', LAM))
    h = np.linspace(1e-7, SEMI_AP, n_rays)
    a_in = np.exp(-(h / w) ** 2)
    x1, L1, M1, o1, al1 = _refract_trace(h, np.zeros_like(h),
                                         np.ones_like(h), R, ng)
    xg = x1 + L1 / M1 * gap
    og = o1 + gap / M1
    x2, _L2, _M2, o2, al2 = _refract_trace(xg, L1, M1, R, ng)
    m = al1 & al2
    hh, a, xo, opl = h[m], a_in[m], np.abs(x2[m]), (og + o2)[m]
    o = np.argsort(xo)
    hh, a, xo, opl = hh[o], a[o], xo[o], opl[o]
    assert np.all(np.diff(xo) > 0), 'fold in the ray map'
    with np.errstate(divide='ignore', invalid='ignore'):
        amp = a * np.sqrt(np.abs(hh / xo / np.gradient(xo, hh)))
    E = np.zeros(rq.shape, complex)
    ins = (rq >= xo[0]) & (rq <= xo[-1])
    E[ins] = (CubicSpline(xo, amp)(rq[ins])
              * np.exp(1j * K * CubicSpline(xo, opl)(rq[ins])))
    return E


def _field_rel_l2_radial(Ec, Er, r):
    """||Ec - c Er|| / ||Ec|| with the complex scale c fitted out, on a
    radial row weighted by r dr (the beam is rotationally symmetric)."""
    wgt = r * np.gradient(r)
    c = np.sum(np.conj(Er) * Ec * wgt) / np.sum(np.abs(Er) ** 2 * wgt)
    return float(np.sqrt(np.sum(np.abs(Ec - c * Er) ** 2 * wgt)
                         / np.sum(np.abs(Ec) ** 2 * wgt)))


def test_the_geometry_that_ran_is_now_refused():
    """R 25 mm / gap 52 mm / w 2.0 mm used to run at the default, 0.21 off
    (field relative L2) against an exact ray reference -- the refactor-1b
    strict expected failure.  The focus-in-gap guard now refuses it before
    the gap is transported: the envelope entering the gap carries more than
    0.03 waves rms about its best sphere (the review's exact trace: 0.093)."""
    R, gap, w = 25e-3, 52e-3, 2.0e-3
    with pytest.raises(RuntimeError) as ei:
        _run(R, gap, w)
    msg = str(ei.value)
    assert 'CROSSES the focus' in msg and 'GAP-FOCUS' in msg, msg[:300]
    # the refusal record is complete (written before the raise) ...
    g = ei.value.numerics_fingerprint['resolved']['gap_legs'][0]
    assert g['crosses_focus'] is True and g['verdict_focus'] == 'refuse', g
    assert g['w_rms_waves'] > g['w_rms_tol'] == 0.03, g
    assert g['refused_by'] == 'on_gap_focus', g
    # ... and equals the record of the same gap with the knobs at 'warn'
    gw = la.numerics_fingerprint(_run(R, gap, w, **_GAP_GUARDS_WARN))[
        'resolved']['gap_legs'][0]
    drop = {'refused_by', 'dispositions'}
    assert ({k: v for k, v in g.items() if k not in drop}
            == {k: v for k, v in gw.items() if k not in drop})


def test_the_geometry_that_ran_is_wrong_when_forced():
    """Why the refusal is right: forced past the gap guards, the relay exit is
    still 0.21 off the exact ray reference (measured 0.20956)."""
    R, gap, w = 25e-3, 52e-3, 2.0e-3
    res = _run(R, gap, w, **_GAP_GUARDS_WARN)
    f = np.asarray(res.field)
    # untilted relay at final_distance 0: the result is the FULL field on
    # the centred grid; compare the centre row pointwise at its own samples
    row = f[N // 2, N // 2:]
    rc = np.arange(row.size) * float(res.dx)
    s = (rc > 0) & (rc < SEMI_AP + 0.4e-3)
    err = _field_rel_l2_radial(row[s], _ray_reference_relay_exit(
        R, gap, w, rc[s]), rc[s])
    # 3e-2: the reference is good to ~1e-2 here (4.3e-3 at the front; the
    # element on the exact front field 1.0e-2), and 3e-2 is the chain's own
    # field-error bar (final-leg focus guard).  Measured: 0.20956 -- the
    # review's f4 value.  The forced result is beyond that bar, which is
    # what makes the default refusal right; a transport fix that brings it
    # under the bar fails this test and calls for the guard to be revisited.
    assert err > 3e-2, err


# ---------------------------------------------------------------------------
# legs that end exactly ON the carrier focus (s1-gap-guard, R1)
# ---------------------------------------------------------------------------
_R_ON = 25e-3
_W_ON = 2.0e-3


def _chain(groups, **kw):
    x = (np.arange(N) - N / 2) * DX
    X, Y = np.meshgrid(x, x)
    E = np.exp(-(X ** 2 + Y ** 2) / _W_ON ** 2).astype(complex)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return la.propagate_traced_carrier_chain(
            E, groups, LAM, DX, r_in=np.inf, ray_subsample=4, n_workers=1,
            **kw)


def _carrier_R(prescription, **kw):
    """The carrier radius the chain hands on after one group: res.R of a
    final_distance=0 run of that group alone (-24.3131 mm for the +-25 mm
    singlet, +25.3111 mm for the -+25 mm one)."""
    return float(_chain([{'prescription': prescription, 'gap_before': 0.0}],
                        final_distance=0.0, **kw).R)


def _relay_on_focus():
    R = _carrier_R(_singlet(_R_ON, 'g1'))
    assert R < 0.0
    return -R, [{'prescription': _singlet(_R_ON, 'g1'), 'gap_before': 0.0},
                {'prescription': _singlet(_R_ON, 'g2'), 'gap_before': -R}]


def test_a_relay_gap_ending_on_the_focus_is_refused_by_default():
    """R 25 mm / w 2.0 mm with the second singlet placed exactly on the first
    one's carrier focus (gap = -R from a final_distance=0 run of group 0):
    the gap's z_eff is infinite and its leg is a one-step Fraunhofer
    transform, outside every gap law.  Refused by default before it is
    transported, by on_gap_focus with its own reason (not by the spread
    bound F(inf) = 0); the record says which guard and why.  (Before this,
    such a gap was scoped out of the gap guards and the element's
    one-congruence check at the second singlet refused the field it was
    handed.)"""
    gap, groups = _relay_on_focus()
    with pytest.raises(RuntimeError) as ei:
        _chain(groups, final_distance=0.0)
    msg = ' '.join(str(ei.value).split())
    assert 'groups[1]' in msg and 'ends EXACTLY on the focus' in msg, msg[:300]
    assert "(on_gap_focus, reason 'ends on the focus')" in msg, msg[:400]
    assert 'Remedy: move the next group' in msg, msg
    g = ei.value.numerics_fingerprint['resolved']['gap_legs'][0]
    assert g['z'] == gap and g['R_in'] + g['z'] == 0.0, g
    assert g['ends_on_focus'] is True and g['crosses_focus'] is False, g
    assert g['refused_by'] == 'on_gap_focus', g
    assert g['focus_refusal_reasons'] == ['ends_on_focus'], g
    assert g['verdict_spread'] == g['verdict_q_eff'] == 'not applied', g
    assert g['leg_route'] == 'chirp-z', g


def test_a_relay_gap_ending_on_the_focus_is_wrong_when_forced():
    """Why that refusal is right.  With on_gap_focus='warn' alone the
    chain's multi-congruence check at the second singlet's front vertex
    refuses the field the gap hands it (residual angular spread 0.083 rad
    against 0.02); with that check at 'warn' too the relay runs, and its
    exit is 0.998 off the exact ray reference in field (measured 0.99795; the
    chain's one-step leg lands the beam on a 1.93 um output pitch)."""
    gap, groups = _relay_on_focus()
    with pytest.raises(RuntimeError, match='single-congruence envelope'):
        _chain(groups, final_distance=0.0, on_gap_focus='warn')
    res = _chain(groups, final_distance=0.0, on_multi_congruence='warn',
                 **_GAP_GUARDS_WARN)
    f = np.asarray(res.field)
    row = f[N // 2, N // 2:]
    rc = np.arange(row.size) * float(res.dx)
    s = (rc > 0) & (rc < SEMI_AP + 0.4e-3)
    err = _field_rel_l2_radial(row[s], _ray_reference_relay_exit(
        _R_ON, gap, _W_ON, rc[s]), rc[s])
    # the bar as in test_the_geometry_that_ran_is_wrong_when_forced
    assert err > 3e-2, err


def test_a_final_leg_one_ulp_off_the_focus_is_refused_by_default():
    """Exact equality R + z == 0 defines a leg ON the focus; one ulp either
    side is judged by the final-leg focus guard as near / past the focus
    (fraction 1.000 of the way, 0.0 Rayleigh ranges from it), and the leg on
    it by its own reason.  All three are refused at the defaults."""
    g0 = [{'prescription': _singlet(_R_ON, 'g1'), 'gap_before': 0.0}]
    d = -_carrier_R(_singlet(_R_ON, 'g1'))
    for fd, want in ((d, 'ends EXACTLY on the focus'),
                     (float(np.nextafter(d, 0.0)), 'ends near the focus'),
                     (float(np.nextafter(d, 1.0)), 'ends PAST the focus')):
        with pytest.raises(RuntimeError, match='on_final_leg_focus') as ei:
            _chain(g0, final_distance=fd)
        assert want in str(ei.value), (fd, str(ei.value)[:300])


def test_a_diverging_carriers_leg_onto_its_virtual_focus_is_refused():
    """A diverging carrier (R > 0, the -+25 mm singlet) with a negative final
    leg back onto its virtual focus (final_distance = -R): the same A = 0
    landing, refused by default with its own reason and wording (it used to
    run silently: the final-leg focus guard skipped R > 0)."""
    gd = _singlet(-_R_ON, 'gd')
    R = _carrier_R(gd)
    assert R > 0.0
    with pytest.raises(RuntimeError, match='on_final_leg_focus') as ei:
        _chain([{'prescription': gd, 'gap_before': 0.0}], final_distance=-R)
    msg = ' '.join(str(ei.value).split())
    assert 'VIRTUAL focus of its diverging carrier' in msg, msg[:300]
    assert "'ends_on_focus'" in msg, msg


def test_a_sziklas_leg_onto_the_focus_is_refused_naming_the_landing():
    """transport='sziklas': the transfer-function step has no transfer
    function onto the focus (A = 0).  The final leg and the inter-group gap
    are refused naming the focus landing and the remedy, at the defaults and
    under 'warn' alike -- never the step's bare "R_carrier == 0" ValueError,
    and never labelled as a leg some bridge carries."""
    R = _carrier_R(_singlet(_R_ON, 'g1'), transport='sziklas')
    g0 = [{'prescription': _singlet(_R_ON, 'g1'), 'gap_before': 0.0}]
    relay = g0 + [{'prescription': _singlet(_R_ON, 'g2'), 'gap_before': -R}]
    for groups, fd, knob in ((g0, -R, 'on_final_leg_focus'),
                             (relay, 0.0, 'on_gap_focus')):
        for setting in ('error', 'warn'):
            with pytest.raises(RuntimeError) as ei:
                _chain(groups, final_distance=fd, transport='sziklas',
                       **{knob: setting})
            msg = ' '.join(str(ei.value).split())
            assert 'EXACTLY on the focus' in msg, (knob, setting, msg[:300])
            assert 'no transfer function' in msg, (knob, setting, msg[:300])
            assert "transport='collins'" in msg or 'focus_readout' in msg, msg
            assert 'bridge' not in msg, msg
