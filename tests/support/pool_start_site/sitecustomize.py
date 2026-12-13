"""Worker-start fault injection for tests/unit/test_pool_start_guard.py.

TEST HARNESS ONLY.  This directory is put on PYTHONPATH by that test for the
scenario subprocesses it launches, so python imports this file at the start
of EVERY interpreter there -- the scenario process and the pool workers it
spawns.  The scenario sets one of the variables below only AFTER its own
start, so only the workers it spawns afterwards are affected (they inherit
the environment):

  LUMENAIRY_TEST_POOL_DIE_AT_START=1
        exit (code 3) at interpreter start, before numpy or lumenairy is
        imported and before the spawn payload is read -- what a worker that
        cannot start (e.g. 0xC0000142) looks like to its parent.
  LUMENAIRY_TEST_POOL_DIE_ONCE=<lock file>
        only the FIRST worker to start dies (it creates the lock file
        exclusively; later workers find it and live).
  LUMENAIRY_TEST_POOL_DIE_NTH=<n>|<lock prefix>
        only the n-th worker to start dies (exit 3); the others live.
  LUMENAIRY_TEST_POOL_HANG_AT_START=1
        sleep (up to 600 s) at interpreter start without reading the spawn
        payload -- a worker that is alive but never reports ready.

Not part of the library; the library honours none of these variables.
"""
import os

if os.environ.get('LUMENAIRY_TEST_POOL_DIE_AT_START') == '1':
    os._exit(3)
if os.environ.get('LUMENAIRY_TEST_POOL_HANG_AT_START') == '1':
    import time
    time.sleep(600)
    os._exit(4)
_once = os.environ.get('LUMENAIRY_TEST_POOL_DIE_ONCE')
if _once:
    try:
        os.close(os.open(_once, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        pass
    else:
        os._exit(3)
_nth = os.environ.get('LUMENAIRY_TEST_POOL_DIE_NTH')
if _nth:
    # '<n>|<lock prefix>': the workers number themselves in start order by
    # creating <prefix>.1, <prefix>.2, ... exclusively; worker n dies.
    _n, _prefix = _nth.split('|', 1)
    _i = 1
    while True:
        try:
            os.close(os.open(f'{_prefix}.{_i}',
                             os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            break
        except FileExistsError:
            _i += 1
    if _i == int(_n):
        os._exit(3)
