"""Where numba's on-disk compile cache lives for lumenairy's kernels.

WHAT.  ``import lumenairy`` points numba's compile cache (the ``.nbi`` index
and ``.nbc`` payload files written for every ``@njit(cache=True)`` kernel) at a
per-user, MACHINE-LOCAL directory instead of numba's default, the
``__pycache__`` folder next to each source file:

* Windows: ``%LOCALAPPDATA%\\lumenairy\\numba\\<hash>``
* macOS: ``~/Library/Caches/lumenairy/numba/<hash>``
* elsewhere: ``$XDG_CACHE_HOME`` (default ``~/.cache``)
  ``/lumenairy/numba/<hash>``

``<hash>`` is 16 hex digits of a sha256 of the package's absolute path, so two
checkouts (two worktrees, or a checkout and an installed copy) never share a
cache.  The name is kept short on purpose (numba's own file names are long).

It does this by setting the environment variable ``NUMBA_CACHE_DIR``, which
numba reads when it is imported, and -- when numba was imported BEFORE
lumenairy -- by setting ``numba.config.CACHE_DIR`` alone, without making
numba re-read its configuration (which would reset every setting the program
made directly on ``numba.config``; see :func:`_set_numba_dir`).  numba picks
a kernel's cache location when the kernel is decorated; lumenairy decorates
its kernels lazily, after this runs, so both import orders give the same
location.

REACH.  The setting is process-wide.  After ``import lumenairy``, every
kernel decorated LATER by any package (user code included) caches in this
folder, and so does every child process -- including children that never
import lumenairy, since they inherit ``NUMBA_CACHE_DIR``.  Kernels decorated
BEFORE the import keep the location numba gave them (numba fixes it at
decoration).  A child that inherited a folder a parent lumenairy chose (marked
by ``LUMENAIRY_NUMBA_CACHE_DIR_DEFAULTED``) decides afresh: the opt-out
applies there, and a child running a different tree gets its own folder.

OLD FILES.  Kernels numba wrote into a tree's ``__pycache__`` before this
module existed are left there (nothing is deleted).  They are not read while
a machine-local folder is in effect, and are read again under the opt-out.

WHAT IS NEVER OVERRIDDEN.  A non-empty ``NUMBA_CACHE_DIR`` set by the caller;
a ``CACHE_DIR`` already set in numba's configuration (``numba.config``) when
numba was imported first; a ``cache_dir`` entry in a ``.numba_config.yaml``
in the working directory.

OPT-OUT.  ``LUMENAIRY_NUMBA_CACHE=package`` keeps numba's own default (the
``__pycache__`` next to each source file).  ``LUMENAIRY_NUMBA_CACHE=local``
(or unset) is the default described above.

AN UNUSABLE FOLDER.  numba itself falls back SILENTLY to the source tree's
``__pycache__`` when the directory it was given cannot be created or written
-- the hazard this module exists to remove.  So the folder is created and
test-written at import:

* the per-user root unusable (a scheduled task without a loaded profile can
  have a missing or unwritable ``LOCALAPPDATA``): a warning, and a per-user
  folder under the system temp directory (``tempfile.gettempdir()``) instead;
* no usable folder outside the source tree (the temp directory included;
  ``tempfile`` falls back to the working directory): a warning, and
  lumenairy's kernels compile WITHOUT an on-disk cache (every
  ``cache=`` of theirs asks :func:`kernel_cache`);
* a caller's ``NUMBA_CACHE_DIR`` (or ``numba.config.CACHE_DIR``) that is not
  usable is left as the caller set it, with a warning, and lumenairy's
  kernels do not cache to disk.

The record says which folder is in effect and why (``'reason'``).

WHY.  numba's default writes the compiled kernels into the source tree.  A
tree that a file-sync tool mirrors between machines (Resilio, Dropbox, a
network share) then shares the compiled kernels too, and numba trusts them:

1. in numba 0.65 and earlier (0.66 and 0.67 were not examined) the index is
   stamped with the source file's modification
   time; a sync tool that truncates sub-second times makes each machine read
   the other's index as stale, and it then rewrites the shared payload file
   -- same file name -- with a kernel built for ITS CPU.  numba 0.68 stamps
   the index with a hash of the source contents instead, which a sync tool
   does not change, so this trigger is gone there; the shared files can still
   be rewritten by the other machine (after an edit of the source, or when the
   sync tool keeps one of two indexes written at the same time), so item 2
   still applies;
2. numba selects the payload through the index (the index key holds the CPU
   name and feature set, so a foreign key is a miss), but it does not check the
   payload against the key: a payload replaced under a matching index entry is
   loaded and run as is.

Measured on two machines sharing a mirrored tree (AMD znver3 and Intel
sapphirerapids): loading the other CPU's kernels killed the process with an
illegal instruction (exit code 132 on Windows, ``0xC000001D``), and some runs
returned different intermediate values without a crash.  A machine-local cache
cannot be rewritten by another machine.

The resolved location and how it was chosen are in every numerics record
(``numerics_fingerprint(result)['environment']['numba_cache']``); they cannot
change a result, so they are not part of :func:`numerics_cache_key`.

Author: Andrew Traverso
"""

from __future__ import annotations

import hashlib
import os
import re
import sys
import tempfile
import warnings
from typing import Dict, Mapping, MutableMapping, NamedTuple, Optional, Tuple

# No ``__all__``: a private module (as ``_numpy_floor``); ``import lumenairy``
# calls :func:`configure`, the record reads :func:`cache_state`.

#: The opt-out switch: ``'package'`` keeps numba's default location,
#: ``'local'`` (or unset) uses the machine-local directory.
OPT_OUT_ENV = 'LUMENAIRY_NUMBA_CACHE'

#: numba's own variable (``numba.core.config.CACHE_DIR``).
NUMBA_ENV = 'NUMBA_CACHE_DIR'

#: Set next to ``NUMBA_CACHE_DIR`` whenever lumenairy (or the test suite's
#: conftest) chose the directory, so a child process that inherits the
#: variable records it as a default rather than as the caller's choice.
DEFAULTED_ENV = 'LUMENAIRY_NUMBA_CACHE_DIR_DEFAULTED'

_MODES = ('local', 'package')

class _Resolved(NamedTuple):
    """What :func:`configure` decided.  ``source`` is one of
    ``'lumenairy-default'`` -- chosen here (or by the test conftest, or by a
    parent process that did either); ``'environment'`` -- the caller's
    ``NUMBA_CACHE_DIR``; ``'numba-config'`` -- ``numba.config.CACHE_DIR`` set
    before lumenairy was imported; ``'numba-config-file'`` -- a ``cache_dir``
    entry in ``.numba_config.yaml``; ``'package'`` -- the opt-out (numba's
    ``__pycache__`` default); ``'disabled'`` -- no usable machine-local
    folder, lumenairy's kernels compile without an on-disk cache.
    ``reason``: why, when it is not the plain default (else ``''``).
    ``on_disk``: whether lumenairy's kernels cache to disk."""
    dir: Optional[str]
    source: str
    reason: str
    on_disk: bool


#: The last :func:`configure` decision for this process (``None`` before).
_RESOLVED: Optional[_Resolved] = None


def _user_cache_root(environ: Mapping[str, str]) -> str:
    """The platform's per-user, machine-local cache root."""
    home = os.path.expanduser('~')
    if sys.platform.startswith('win'):
        return environ.get('LOCALAPPDATA') or os.path.join(
            home, 'AppData', 'Local')
    if sys.platform == 'darwin':
        return os.path.join(home, 'Library', 'Caches')
    return environ.get('XDG_CACHE_HOME') or os.path.join(home, '.cache')


def default_cache_dir(package_dir: Optional[str] = None,
                      environ: Optional[Mapping[str, str]] = None) -> str:
    """The machine-local cache directory for the lumenairy package at
    ``package_dir`` (default: this package): ``<root>/lumenairy/numba/<16 hex
    of a sha256 of the package path>``.  The tree's NAME is not in it: the
    hash already separates trees, and numba's own file names are long (a
    25-character tree name pushed the worst-case temp path past the Windows
    259-character limit).  Deterministic; creates nothing."""
    if environ is None:
        environ = os.environ
    if package_dir is None:
        package_dir = os.path.dirname(os.path.abspath(__file__))
    pkg = os.path.normcase(os.path.realpath(os.path.abspath(package_dir)))
    digest = hashlib.sha256(pkg.encode('utf-8', 'surrogatepass')).hexdigest()
    return os.path.join(_user_cache_root(environ), 'lumenairy', 'numba',
                        digest[:16])


def _yaml_sets_cache_dir() -> bool:
    """Does a ``.numba_config.yaml`` in the working directory (the file numba
    itself reads) set ``cache_dir``?  A text scan, so numba and yaml need
    not be imported."""
    try:
        with open('.numba_config.yaml', 'r', encoding='utf-8',
                  errors='replace') as fh:
            for line in fh:
                if line.split('#', 1)[0].strip().lower().startswith(
                        'cache_dir'):
                    return True
    except OSError:
        pass
    return False


def _tempdir_root() -> str:
    """The system temp directory (per user on Windows and macOS)."""
    return tempfile.gettempdir()


def _user_tag(environ: Mapping[str, str]) -> str:
    """A filesystem-safe user name, so a shared ``/tmp`` keeps users apart."""
    name = environ.get('USERNAME') or environ.get('USER') or ''
    if not name and hasattr(os, 'getuid'):
        name = str(os.getuid())
    return re.sub(r'[^A-Za-z0-9_.-]', '_', name) or 'user'


def _temp_fallback_dir(package_dir: Optional[str],
                       environ: Mapping[str, str]) -> str:
    """The per-user fallback under the temp directory, same final name as
    :func:`default_cache_dir`."""
    name = os.path.basename(default_cache_dir(package_dir, environ))
    return os.path.join(_tempdir_root(), f'lumenairy_numba_{_user_tag(environ)}',
                        name)


def _unusable(d: str) -> str:
    """``''`` if ``d`` can be created and written (what numba checks before
    it uses a folder, ``_CacheLocator.ensure_cache_path``), else why not."""
    try:
        os.makedirs(d, exist_ok=True)
        tempfile.TemporaryFile(dir=d).close()
    except OSError as exc:
        return f'{type(exc).__name__}: {exc}'
    return ''


def _inside(path: str, tree: str) -> bool:
    def norm(p):
        return os.path.normcase(os.path.realpath(os.path.abspath(p)))
    p, t = norm(path), norm(tree)
    return p == t or p.startswith(t.rstrip(os.sep) + os.sep)


def kernel_cache() -> bool:
    """The ``cache=`` value for every lumenairy ``@njit`` kernel: ``False``
    when no usable machine-local folder exists (numba would otherwise fall
    back to the source tree), else ``True``."""
    return _RESOLVED is None or _RESOLVED.on_disk


def _warn(msg: str) -> None:
    warnings.warn(msg, RuntimeWarning, stacklevel=4)


def _set_numba_dir(conf, value: str) -> str:
    """Point an ALREADY-IMPORTED numba's cache at ``value`` (``''`` = numba's
    default) and change nothing else.

    numba re-reads every ``NUMBA_*`` variable -- resetting whatever a program
    assigned directly on ``numba.config`` (``OPT``, ``THREADING_LAYER``,
    ``BOUNDSCHECK``, ...) -- whenever the ``NUMBA_*`` environment differs from
    the copy it kept at its last read (``config._env_reloader.old_environ``),
    and its compiler checks that before every compilation.  So the directory
    is set on ``config.CACHE_DIR`` and the same value is entered in that copy:
    the variable lumenairy put in the environment (for child processes) is
    then not a change, and nothing is re-read.

    Returns ``'direct'``.  If the private copy is missing (a numba that
    reorganised it), falls back to a reload whose every other effect is
    undone -- each upper-case setting restored to the value the program left
    -- and returns ``'reload-restored'``."""
    conf.CACHE_DIR = value
    reloader = getattr(conf, '_env_reloader', None)
    old = getattr(reloader, 'old_environ', None)
    if isinstance(old, dict):
        if value:
            old[NUMBA_ENV] = value
        else:
            old.pop(NUMBA_ENV, None)
        return 'direct'
    snapshot = {k: v for k, v in vars(conf).items() if k.isupper()}
    reload = getattr(conf, 'reload_config', None)
    if callable(reload):
        try:
            reload()
        # numba's process_environ parses NUMBA_* values (its own parse errors
        # are caught inside it and warned); what can escape is a bad value
        # type or a missing attribute of a changed private module.
        except (ValueError, TypeError, AttributeError, KeyError) as exc:
            warnings.warn(f'lumenairy could not refresh numba\'s configuration'
                          f' ({type(exc).__name__}: {exc}); its settings are '
                          f'restored and only the cache directory is set.',
                          RuntimeWarning, stacklevel=3)
    for k, v in snapshot.items():
        if getattr(conf, k, v) is not v:
            setattr(conf, k, v)
    conf.CACHE_DIR = value
    return 'reload-restored'


def configure(environ: Optional[MutableMapping[str, str]] = None,
              package_dir: Optional[str] = None
              ) -> Tuple[Optional[str], str]:
    """Resolve numba's cache directory and apply the machine-local default
    when nothing else chose one.  Returns ``(dir, source)`` (``dir`` is
    ``None`` when numba's own default applies); see :data:`_RESOLVED` for
    the sources.  Idempotent; called once by ``import lumenairy``."""
    global _RESOLVED
    if environ is None:
        environ = os.environ
    if package_dir is None:
        package_dir = os.path.dirname(os.path.abspath(__file__))
    conf = sys.modules.get('numba.core.config')
    current = environ.get(NUMBA_ENV) or ''
    no_disk = (' lumenairy\'s numba kernels compile without an on-disk cache'
               ' (numba would fall back to the source tree\'s __pycache__).')
    inherited = ''
    if current and environ.get(DEFAULTED_ENV) == current:
        # Defaulted by a parent lumenairy (or the test conftest), not chosen
        # by the caller: decide afresh for THIS process -- the opt-out
        # applies, and a different tree gets its own folder.
        inherited, current = current, ''
        environ.pop(NUMBA_ENV, None)
        environ.pop(DEFAULTED_ENV, None)
    numba_dir = str(getattr(conf, 'CACHE_DIR', '') or '') if conf else ''
    if numba_dir == inherited:          # numba read the inherited variable
        numba_dir = ''
    if current:
        source = 'environment'
        # Set after numba was imported: numba's compiler would re-read it
        # at the next compilation, but a kernel decorated before that would
        # already have picked its location.
        if conf is not None and getattr(conf, 'CACHE_DIR', None) != current:
            _set_numba_dir(conf, current)
        why = _unusable(current)
        if why:
            _warn(f'{NUMBA_ENV}={current!r} is not usable ({why}); kept as '
                  f'set, and{no_disk}')
            resolved = _Resolved(current, source,
                                 f'not usable: {why}', False)
        else:
            resolved = _Resolved(current, source, '', True)
    elif numba_dir:
        d = numba_dir
        why = _unusable(d)
        if why:
            _warn(f'numba.config.CACHE_DIR={d!r} is not usable ({why}); kept '
                  f'as set, and{no_disk}')
        resolved = _Resolved(d, 'numba-config',
                             f'not usable: {why}' if why else '', not why)
    elif _yaml_sets_cache_dir():
        resolved = _Resolved(None, 'numba-config-file', '', True)
    else:
        mode = (environ.get(OPT_OUT_ENV) or 'local').strip().lower()
        if mode not in _MODES:
            warnings.warn(
                f'{OPT_OUT_ENV}={environ.get(OPT_OUT_ENV)!r} is not one of '
                f'{_MODES}; using the machine-local numba cache (the default).',
                RuntimeWarning, stacklevel=2)
            mode = 'local'
        if mode == 'package':
            resolved = _Resolved(None, 'package', '', True)
        else:
            resolved = _default(environ, package_dir, no_disk)
        if resolved.dir:
            environ[NUMBA_ENV] = resolved.dir
            environ[DEFAULTED_ENV] = resolved.dir
        if conf is not None and (resolved.dir or inherited):
            # set the folder, or take back an inherited one (opt-out, none
            # usable) so numba is where the environment now says
            _set_numba_dir(conf, resolved.dir or '')
    if environ is os.environ:
        _RESOLVED = resolved
    return resolved.dir, resolved.source


def _default(environ, package_dir: str, no_disk: str) -> _Resolved:
    """The machine-local default, created and test-written; else the per-user
    temp fallback; else no on-disk cache.  Never inside the source tree."""
    tree = os.path.dirname(os.path.abspath(package_dir))
    primary = default_cache_dir(package_dir, environ)
    if _inside(primary, tree):
        why = f'{primary} is inside the source tree'
    else:
        why = _unusable(primary)
    if not why:
        return _Resolved(primary, 'lumenairy-default', '', True)
    fallback = _temp_fallback_dir(package_dir, environ)
    if _inside(fallback, tree):
        why2 = f'the temp fallback {fallback} is inside the source tree'
    else:
        why2 = _unusable(fallback)
    if not why2:
        _warn(f'the machine-local numba cache folder {primary} is not usable '
              f'({why}); using the per-user temp folder {fallback}.')
        return _Resolved(fallback, 'lumenairy-default',
                         f'{primary} not usable ({why}); per-user temp '
                         f'folder used', True)
    _warn(f'no usable machine-local numba cache folder ({primary}: {why}; '
          f'{fallback}: {why2});{no_disk}')
    return _Resolved(None, 'disabled',
                     f'{primary} not usable ({why}); {why2}', False)


def cache_state() -> Dict[str, object]:
    """``{'dir', 'source', 'defaulted', 'on_disk', 'reason'}`` as resolved at
    ``import lumenairy`` (the ``'numba_cache'`` section of a numerics
    record): the folder in effect, how it was chosen, whether lumenairy's
    kernels cache to disk, and why when that is not the plain default."""
    if _RESOLVED is None:
        return {'dir': None, 'source': 'unresolved', 'defaulted': False,
                'on_disk': True, 'reason': 'lumenairy not imported'}
    r = _RESOLVED
    return {'dir': r.dir, 'source': r.source,
            'defaulted': r.source == 'lumenairy-default',
            'on_disk': r.on_disk, 'reason': r.reason}
