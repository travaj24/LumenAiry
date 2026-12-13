# validation/perf_traced/ram_guard.py -- run a command, kill its process tree
# if the box's available RAM falls below a floor.
#
# For the small-RAM mesh boxes (box-c reboots on OOM; box-d is shared).
# USAGE: python ram_guard.py --floor-gb 2.0 --log guard.log -- <command ...>
# Exit status: the child's, or 97 if the guard killed it.  Writes one line per
# minute (available GB, child RSS GB) and every kill decision to --log.
# cp1252-safe ASCII only.
import argparse
import subprocess
import sys
import time

import psutil


def main():
    if '--' not in sys.argv:
        raise SystemExit("usage: ram_guard.py [--floor-gb X] [--log F] -- cmd")
    i = sys.argv.index('--')
    ap = argparse.ArgumentParser()
    ap.add_argument('--floor-gb', type=float, default=2.0)
    ap.add_argument('--log', default=None)
    ap.add_argument('--poll', type=float, default=1.0)
    a = ap.parse_args(sys.argv[1:i])
    cmd = sys.argv[i + 1:]
    log = open(a.log, 'a') if a.log else sys.stdout

    def say(s):
        log.write(time.strftime('%Y-%m-%d %H:%M:%S ') + s + '\n')
        log.flush()
    say(f"start floor {a.floor_gb:.2f} GB: {' '.join(cmd)}")
    # Explicit handles: a guard started DETACHED (no console) does not pass
    # its standard handles to a child it starts without them.
    sys.stdout.flush()
    child = subprocess.Popen(cmd, stdout=sys.stdout, stderr=sys.stderr)
    p = psutil.Process(child.pid)
    last = 0.0
    killed = False
    while child.poll() is None:
        try:
            avail = psutil.virtual_memory().available / 1e9
            procs = [p] + p.children(recursive=True)
            rss = sum(q.memory_info().rss for q in procs
                      if q.is_running()) / 1e9
        except psutil.Error:
            avail, rss, procs = 99.0, 0.0, []
        if time.time() - last > 60:
            say(f"avail {avail:.2f} GB  child tree rss {rss:.2f} GB")
            last = time.time()
        if avail < a.floor_gb:
            say(f"KILL: available {avail:.2f} GB < floor {a.floor_gb:.2f} GB "
                f"(child tree rss {rss:.2f} GB, pids "
                f"{[q.pid for q in procs]})")
            for q in reversed(procs):
                try:
                    q.kill()
                except psutil.Error:
                    pass
            killed = True
            break
        time.sleep(a.poll)
    rc = child.wait()
    say(f"exit {rc}{' (killed by guard)' if killed else ''}")
    sys.exit(97 if killed else rc)


if __name__ == '__main__':
    main()
