"""The CHANGELOG citation checker must not pass a citation it never checked.

What was wrong
--------------
``scripts/reanchor_citations.py`` attributed a bare sibling citation
(``(`carrier.py:1700`, `:1736`)``) only to a file named on the SAME line.
When a citation list wrapped::

    Files: `lumenairy/propagators/system.py:57`, `:867-902`, `:412-436`,
    `:160-173`, `:452-459`, `:1638-1646`, `:1771-1783`.

everything after the wrap belonged to nothing and was silently skipped, and
a sentence that occurs more than once in a block (three copies of several
carrier paragraphs in 5.47.0) was skipped too.  Measured on the published
CHANGELOG with the published tool against its gate base ``768f04f8``:
``0 re-anchored``, no notes -- a green that meant nothing.  Carrying the file
through the paragraph exposed 49 citations (55 line numbers) of the 5.47.0
block that named the wrong code; reading the whole block found 103 (112
line numbers), most of them wrong since before that base (for
example ``_band_in_halo(r0, r1, h0)`` cited as ``:3490``, a ``return E``),
so anchoring them by base content would have kept them wrong.  They are now
corrected and recorded in ``CORRECTED_AT_BASE`` (content + enclosing
definition, located in the current file), and the block's base moved to
``9d8c9b4d``.
"""
import importlib.util
import subprocess
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
_TOOL = _REPO / 'scripts' / 'reanchor_citations.py'
_BASE = '9d8c9b4d'


def _tool(name):
    spec = importlib.util.spec_from_file_location(name, _TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _git_show(rev, path):
    r = subprocess.run(['git', 'show', f'{rev}:{path}'], cwd=_REPO,
                       stdin=subprocess.DEVNULL, capture_output=True,
                       text=True, encoding='utf-8', timeout=60)
    if r.returncode != 0 or not r.stdout:
        pytest.fail(f'git show {rev}:{path} failed (rc={r.returncode}); the '
                    f'citation gate needs the published commit and does not '
                    f'skip without it: {(r.stderr or "").strip()[:160]}')
    return r.stdout


def test_a_wrapped_bare_list_belongs_to_the_paragraph_file():
    ra = _tool('_ra_para_a')
    text = ['Files: `lumenairy/propagators/system.py:57`, `:867-902`,',
            '`:160-173`, `:452-459`.']
    (t0, o0, n0), (t1, o1, n1) = ra.attribute_owners(text)
    assert t1 == ['`:160-173`', '`:452-459`']
    assert o1 == [o0[0], o0[0]] and o0[0] is not None, (
        f'the wrapped bare ranges were attributed to {o1!r}, not to the file '
        f'the paragraph names ({o0[0]!r})')
    assert n0 == [] and n1 == []


@pytest.mark.parametrize('opener', ['', '### Heading', '* a list item',
                                    '- another item', '2. numbered item'])
def test_a_new_paragraph_ends_the_attribution(opener):
    """A blank line, a heading or a list item ends the paragraph: a bare
    citation after it (here on the next line) has no file and is reported
    as ownerless."""
    ra = _tool('_ra_para_b')
    text = ['see `lumenairy/propagators/system.py:57` here', opener,
            'and `:160` there']
    toks, owners, ownerless = ra.attribute_owners(text)[2]
    assert toks == ['`:160`']
    assert owners == [None] and ownerless == ['`:160`'], (
        f'after {opener!r} the bare citation was attributed to {owners!r}')


def test_a_bare_citation_after_an_unchecked_file_is_out_of_remit_not_ownerless():
    """A bare sibling after a test file's citation belongs to that file,
    which this tool does not check -- the same as the file citation itself."""
    ra = _tool('_ra_para_c')
    (toks, owners, ownerless), = ra.attribute_owners(
        ['`tests/unit/test_x.py:10`, `:20`'])
    assert owners == [None, None] and ownerless == []


def test_the_published_5_47_0_citations_are_caught():
    """The published (9d8c9b4d) text against its own base: every corrected
    citation outside the repeated passage is reported, the wrapped K6 ranges
    among them, and each of the ten repeated sentences (three copies in the
    published text, one kept here) is a note -- none passes silently.  The
    published tool reported 0 re-anchored and no notes on this block
    (against its base 768f04f8, where these citations were already wrong)."""
    ra = _tool('_ra_para_d')
    published = _git_show(_BASE, 'CHANGELOG.md')
    _txt, changed, notes = ra.reanchor(base=_BASE, block='[5.47.0]',
                                       current_text=published)
    joined = '\n'.join(changed)
    for want in ('`:160-173` -> `:164-177`', '`:1771-1783` -> `:2156-2168`',
                 '`:3490` -> `:3493`', '_lens_real.py:5572 -> _lens_real.py:5547',
                 '`:1124` -> `:1437`', 'hfpi.py:1957-1954 -> hfpi.py:1957-1971'):
        assert want in joined, f'{want!r} not reported; got:\n{joined}'
    # 49 round-1 citations, 20 audited ones outside the repeated passage, the
    # en-dash range and the mft.py warning call (third pass); the repeated
    # passage's ten sentences are the notes.  Plus three citations of the
    # block into mft.py whose lines moved after the published commit (the
    # band-limited chirp-Z resampler above them took a pitch per axis; they
    # now sit 26 lines further down): `mft.py:690`, `mft.py:749-774` and
    # `mft.py:755-764`, which the
    # published text still carries at their published numbers.  Plus four
    # citations of the block whose lines later changes moved: guards and
    # records added above them in the element models and the
    # envelope_diffraction keyword pair (`_lens_traced.py:10364`,
    # `elements/lens_config.py:1339`), and the semi-diameter resolver
    # becoming one shared function in trace.py (`jax_trace.py:961`,
    # `raytrace/trace.py:1288`).  Plus three whose lines the Maslov
    # element's imports and its output-sampling configuration field moved
    # (`lenses_maslov.py:143-211`, `lens_config.py:450`,
    # `lens_config.py:556`).
    assert len(changed) == 81, f'{len(changed)} reported:\n{joined}'
    assert len(notes) == 10 and all(
        'time(s) at the base and' in n for n in notes), notes


def test_the_working_copy_5_47_0_block_is_clean_with_corrections():
    ra = _tool('_ra_para_e')
    _txt, changed, notes = ra.reanchor(base=_BASE, block='[5.47.0]')
    assert not changed and not notes, changed + notes


def _synthetic(monkeypatch, ra, base_src, cur_src):
    """A one-module synthetic world: ``pkg/zz.py`` at the base and now."""
    monkeypatch.setitem(ra.OWNED, 'zz.py', ('pkg/zz.py', []))
    # the synthetic module exists in the synthetic world: tell the resolver
    monkeypatch.setitem(ra._STATUS, 'zz.py', ('owned', 'pkg/zz.py'))
    monkeypatch.setattr(ra, 'lines',
                        lambda path, rev=None: base_src if rev else cur_src)


_ZZ_BASE = ['def a():', '    return 1', 'def b():', '    return 2']
_ZZ_NOW = ['# a comment inserted on top'] + _ZZ_BASE


def test_a_repeated_sentence_is_checked_not_skipped(monkeypatch):
    """Three copies of one sentence (equal skeletons, different numbers):
    the copies are paired in order, so a doctored SECOND copy is reported
    exactly.  The tool used to skip every repeated sentence."""
    ra = _tool('_ra_para_f')
    _synthetic(monkeypatch, ra, _ZZ_BASE, _ZZ_NOW)
    base = ('## [9.9.9]\n\nsee (`zz.py:1` here).\nsee (`zz.py:3` here).\n'
            'see (`zz.py:1` here).\n')
    now = ('## [9.9.9]\n\nsee (`zz.py:2` here).\nsee (`zz.py:2` here).\n'
           'see (`zz.py:2` here).\n')
    _txt, changed, notes = ra.reanchor(base='SYNTH', block='[9.9.9]',
                                       current_text=now, base_text=base)
    assert not notes, notes
    assert changed == ['zz.py:2 -> zz.py:4  [unique, was zz.py:3 at SYNTH; '
                       f'{ra.UNREAD_LABEL}]'], changed


def test_a_repeated_sentence_whose_copies_changed_in_number_is_a_note(
        monkeypatch):
    ra = _tool('_ra_para_f2')
    _synthetic(monkeypatch, ra, _ZZ_BASE, _ZZ_NOW)
    base = ('## [9.9.9]\n\nsee (`zz.py:1` here).\nsee (`zz.py:3` here).\n'
            'see (`zz.py:1` here).\n')
    now = '## [9.9.9]\n\nsee (`zz.py:2` here).\nsee (`zz.py:4` here).\n'
    _txt, changed, notes = ra.reanchor(base='SYNTH', block='[9.9.9]',
                                       current_text=now, base_text=base)
    assert changed == [] and len(notes) == 1, (changed, notes)
    assert '3 time(s) at the base and 2 now' in notes[0]


def test_a_corrected_citation_whose_content_is_gone_needs_a_human(monkeypatch):
    ra = _tool('_ra_para_g')
    key = ('pkg/mod.py', 10)
    monkeypatch.setitem(ra.CORRECTED_AT_BASE, key,
                        (18, 'return 1', 'def target', 'the target'))
    src = ['def other():', '    return 2'] * 8 + ['def target():', '    return 1']
    monkeypatch.setattr(ra, 'lines', lambda path, rev=None: src)
    assert ra._corrected_at_base('pkg/mod.py', 10, _BASE) == (
        18, 'corrected at base (the target)')
    # the content gone -> a note, never the base content
    gone = src[:-1] + ['    return 3']
    monkeypatch.setattr(ra, 'lines', lambda path, rev=None: gone)
    new, why = ra._corrected_at_base('pkg/mod.py', 10, _BASE)
    assert new is None and 'found 0 times' in why
    rep, how = ra._new_number('`:10`', 'pkg/mod.py', [], _BASE)
    assert rep is None and 'found 0 times' in how
    # the same content under ANOTHER definition is not accepted
    elsewhere = ['def wrong():', '    return 1', 'def target():', '    pass']
    monkeypatch.setattr(ra, 'lines', lambda path, rev=None: elsewhere)
    new, why = ra._corrected_at_base('pkg/mod.py', 10, _BASE)
    assert new is None and 'found 0 times' in why
    # twice under the recorded definition is ambiguous, not a pick
    twice = ['def target():', '    return 1', '    return 1']
    monkeypatch.setattr(ra, 'lines', lambda path, rev=None: twice)
    new, why = ra._corrected_at_base('pkg/mod.py', 10, _BASE)
    assert new is None and 'found 2 times' in why
    # and the map is not consulted for another base
    assert ra._corrected_at_base('pkg/mod.py', 10, '768f04f8') is None


def test_every_corrected_entry_is_found_once():
    """Each recorded correction locates exactly once in the working tree, at
    the number it records (a move of the code shows here first), under a
    recorded definition (or at module level above the first one)."""
    ra = _tool('_ra_para_h')
    assert len(ra.CORRECTED_AT_BASE) == 124
    for key, entry in ra.CORRECTED_AT_BASE.items():
        path, num = key[:2]
        assert len(entry) == 4 and (
            entry[2] == '' or entry[2].startswith(('def ', 'class '))), entry
        line = key[2] if len(key) == 3 else ''
        new, how = ra._corrected_at_base(path, num, _BASE, line)
        assert new == entry[0], f'{key}: located {new} ({how}), recorded {entry[0]}'


def test_no_citation_has_moved_since_the_base_anywhere_in_the_file():
    """Over the WHOLE file, against the published commit: no citation to
    re-anchor and no note.  This proves that nothing has MOVED since
    9d8c9b4d -- and that a file this branch edits cannot shift the lines the
    CHANGELOG cites without the change showing here.  It does NOT prove the
    citations are right: only the 5.47.0 block (and the recorded
    corrections) were read against the code; a sample of the older ones
    found about half pointing at unrelated lines, and reading them is open
    work.  What is not checked at all is classified explicitly and pinned here: citations
    of the pre-split optimize/core.py and elements/lenses.py, narrative lines
    (refresh / drift records, changelog line numbers, a dead reference) and
    the 19 removed repeated copies."""
    ra = _tool('_ra_para_w')
    _txt, changed, notes = ra.reanchor(base=_BASE)
    assert not changed and not notes, changed + notes
    kinds = {}
    for k, _t in ra.CLASSIFIED:
        kinds[k] = kinds.get(k, 0) + 1
    assert kinds == {'historical': 29, 'narrative': 16, 'removed': 19}, kinds


def test_narrative_lines_keep_their_published_numbers():
    """A line that records a past refresh (``X -> Y``) is history: the
    working copy carries each NARRATIVE line exactly as published (a content
    re-anchor had turned ``merit_terms.py:536 -> :638`` into ``:569 ->
    :671``)."""
    ra = _tool('_ra_para_n')
    now = [ln.strip() for ln in
           (_REPO / 'CHANGELOG.md').read_text(encoding='utf-8').splitlines()]
    for key in ra.NARRATIVE:
        assert now.count(key) == 1, key


def test_a_narrative_line_is_never_renumbered(monkeypatch):
    """Synthetic: the code moved, the narrative record does not follow it
    (an ordinary citation of the same line does)."""
    ra = _tool('_ra_para_n2')
    _synthetic(monkeypatch, ra, _ZZ_BASE, _ZZ_NOW)
    record = 'refreshed `zz.py:1` -> `zz.py:3` in 9.9.8.'
    monkeypatch.setattr(ra, 'CORRECTED_BASE', 'SYNTH')
    monkeypatch.setattr(ra, 'CORRECTED_AT_BASE', {})
    monkeypatch.setattr(ra, 'REWRITTEN', {})
    monkeypatch.setattr(ra, 'NARRATIVE', {record: 'a refresh record'})
    base = f'## [9.9.9]\n\n{record}\n\nsee (`zz.py:1` here).\n'
    _txt, changed, notes = ra.reanchor(base='SYNTH', block='[9.9.9]',
                                       current_text=base, base_text=base)
    assert notes == [] and len(changed) == 1, (changed, notes)
    assert changed[0].startswith('zz.py:1 -> zz.py:2'), changed
    assert ('narrative', record) in ra.CLASSIFIED


def test_a_reanchoring_in_a_read_block_is_not_labelled_unread(monkeypatch):
    ra = _tool('_ra_para_u')
    _synthetic(monkeypatch, ra, _ZZ_BASE, _ZZ_NOW)
    monkeypatch.setattr(ra, 'READ_BLOCKS', ('[9.9.9]',))
    base = '## [9.9.9]\n\nsee (`zz.py:1` here).\n'
    _txt, changed, _n = ra.reanchor(base='SYNTH', block='[9.9.9]',
                                    current_text=base, base_text=base)
    assert changed == ['zz.py:1 -> zz.py:2  [unique]'], changed


@pytest.mark.parametrize('order', ['forward', 'reverse'])
def test_owner_resolution_is_on_path_components_and_order_free(order):
    """``jax_trace.py`` is not ``raytrace/trace.py``, ``vectorial_hfpi.py``
    is not ``hfpi.py``, and ``operators.py`` (no such file) is not
    ``rs.py`` -- whatever order the tails are met in.  A raw string suffix
    match, plus basenames registered as they were met, got all three wrong."""
    ra = _tool('_ra_para_o_' + order)
    tails = ['raytrace/trace.py', 'hfpi.py', 'rs.py', 'jax_trace.py',
             'vectorial_hfpi.py', 'operators.py']
    if order == 'reverse':
        tails = tails[::-1]
    got = {t: (ra.owner_of(t) and ra.OWNED[ra.owner_of(t)][0]) for t in tails}
    assert got['jax_trace.py'] == 'lumenairy/raytrace/jax_trace.py'
    assert got['vectorial_hfpi.py'] == 'lumenairy/propagators/vectorial_hfpi.py'
    assert got['raytrace/trace.py'] == 'lumenairy/raytrace/trace.py'
    assert got['hfpi.py'] == 'lumenairy/propagators/hfpi.py'
    assert got['rs.py'] == 'lumenairy/propagators/rs.py'
    assert got['operators.py'] is None
    assert ra.tail_status('operators.py')[0] == 'missing'
    assert ra.tail_status('_core.py')[0] == 'ambiguous'
    assert ra.tail_status('tests/unit/test_opd_amplitude_floor.py')[0] == 'outside'


def test_a_missing_or_ambiguous_file_is_a_note(monkeypatch):
    ra = _tool('_ra_para_m')
    base = ('## [9.9.9]\n\nsee `operators.py:5` and `_core.py:7`, and '
            '`tests/unit/test_opd_amplitude_floor.py:3`.\n')
    _txt, changed, notes = ra.reanchor(base='SYNTH', block='[9.9.9]',
                                       current_text=base, base_text=base)
    assert changed == []
    assert len(notes) == 2, notes
    assert 'operators.py:5' in notes[0] and 'not in the repository' in notes[0]
    assert '_core.py:7' in notes[1] and 'more than one' in notes[1]


def test_the_registries_name_real_lines():
    """Every REWRITTEN / NARRATIVE key is a line of the published text
    (exactly once), and every rewritten line exists once in the working copy:
    no entry can outlive the line it answers."""
    ra = _tool('_ra_para_r')
    base = [ln.strip() for ln in _git_show(_BASE, 'CHANGELOG.md').splitlines()]
    now = [ln.strip() for ln in
           (_REPO / 'CHANGELOG.md').read_text(encoding='utf-8').splitlines()]
    for key, (cur, why, pins) in ra.REWRITTEN.items():
        assert base.count(key) == 1, key
        assert why
        if cur is not None:
            assert now.count(cur) == 1, cur
    for key, why in ra.NARRATIVE.items():
        assert base.count(key) == 1 and why, key


def test_a_wrong_number_on_a_rewritten_line_is_reported():
    """A rewritten line's citations are pinned by content: put a wrong number
    on one and the tool reports it (the thin-grating call is at 196)."""
    ra = _tool('_ra_para_p')
    now = (_REPO / 'CHANGELOG.md').read_text(encoding='utf-8')
    tok = '`lumenairy/elements/thin_grating.py:196`'
    assert now.count(tok) == 1
    _txt, changed, notes = ra.reanchor(
        base=_BASE, block='[5.46.0]',
        current_text=now.replace(tok, tok.replace('196', '197')))
    assert notes == [] and changed == [
        'lumenairy/elements/thin_grating.py:197 -> '
        'lumenairy/elements/thin_grating.py:196  [rewritten line, pinned]'], \
        changed


@pytest.mark.parametrize('base_name', ['carrier.py', 'jax_trace.py'])
@pytest.mark.parametrize('bare_first', [False, True])
def test_a_wrong_directory_is_not_rescued_by_a_bare_basename(base_name,
                                                             bare_first):
    """A tail whose stated directory is wrong names no module: it resolves to
    nothing whether or not the bare basename was met (and registered)
    before it.  4e00a2e7 resolved it to the real module once the bare
    basename was registered (or, for carrier.py, always, through the
    hand-kept map)."""
    ra = _tool(f'_ra_para_w_{base_name}_{bare_first}')
    wrong = 'nosuchpackage/' + base_name
    if bare_first:
        assert ra.owner_of(base_name) is not None
    assert ra.owner_of(wrong) is None
    assert ra.tail_status(wrong)[0] == 'missing'
