# validation/perf_traced/mem_probe.py -- where does a run's memory peak?
#
# Runs bench_pipeline.py in-process with a sampler thread that reads the
# process working set every 0.1 s and, whenever it sets a new high-water mark
# (by > 0.25 GB), records the MAIN thread's Python stack.  The last few records
# name the code that was executing when the peak was reached; the full
# timeline (time, GB) goes to mem_timeline.json in the bench work directory.
#
# USAGE: python mem_probe.py <bench_pipeline.py arguments...>
# cp1252-safe ASCII only.
import json
import os
import runpy
import sys
import threading
import time
import traceback

import psutil

HERE = os.path.dirname(os.path.abspath(__file__))
_main_id = threading.get_ident()
_rec = {'timeline': [], 'peaks': []}
_stop = threading.Event()


def _sampler():
    p = psutil.Process()
    hi = 0.0
    t0 = time.perf_counter()
    while not _stop.is_set():
        try:
            gb = p.memory_info().rss / 1e9
        except Exception:
            break
        t = time.perf_counter() - t0
        _rec['timeline'].append((round(t, 2), round(gb, 3)))
        if gb > hi + 0.25:
            hi = gb
            fr = sys._current_frames().get(_main_id)
            st = traceback.extract_stack(fr)[-12:] if fr is not None else []
            _rec['peaks'].append({'t': round(t, 2), 'gb': round(gb, 3),
                                  'stack': [f"{os.path.basename(s.filename)}:"
                                            f"{s.lineno} {s.name}"
                                            for s in st]})
        time.sleep(0.1)


def main():
    argv = sys.argv[1:]
    wd = argv[argv.index('--workdir') + 1]
    th = threading.Thread(target=_sampler, daemon=True)
    th.start()
    sys.argv = [os.path.join(HERE, 'bench_pipeline.py')] + argv
    try:
        runpy.run_path(sys.argv[0], run_name='__main__')
    finally:
        _stop.set()
        th.join(timeout=2)
        os.makedirs(wd, exist_ok=True)
        with open(os.path.join(wd, 'mem_timeline.json'), 'w') as fh:
            json.dump(_rec, fh)
        top = sorted(_rec['peaks'], key=lambda r: -r['gb'])[:6]
        for r in top:
            print(f"[mem] {r['gb']:.2f} GB at t={r['t']:.1f}s")
            for s in r['stack'][-7:]:
                print(f"        {s}")


if __name__ == '__main__':
    main()
