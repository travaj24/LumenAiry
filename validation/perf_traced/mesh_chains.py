# validation/perf_traced/mesh_chains.py -- run the CHAIN stage of a staged
# traced-pipeline run across several boxes, gather the checkpoints into ONE
# coordinator work directory, and finish the run there.
#
# OPT-IN.  The user's standing rule is that a final validation run stays on one
# coordinator box; splicing checkpoints computed elsewhere is offered, never
# defaulted.  What this tool guarantees, and how:
#
#   * SAME CODE.  Every host must report the same lumenairy source hash and the
#     same pipeline source hash as the coordinator (env_probe.py), else the
#     launch is REFUSED.  Each host imports the SAME mirrored tree path.
#   * SAME NUMERICAL ENVIRONMENT.  python / numpy / scipy / numba versions,
#     numba availability and pyFFTW loadability must match too (refused
#     otherwise; --allow-env-mismatch overrides and is recorded).  CPU / BLAS
#     kernel differences are REPORTED, not refused: they can move the last bits
#     and the report says whether the gathered result is single-host.
#   * SAME INPUTS.  The coordinator decomposes ONCE; every worker is seeded with
#     the coordinator's decompose/beams.json, so the beam payloads -- and hence
#     every chain key -- are the coordinator's own.  The launch-field context a
#     worker rebuilds is checked against the coordinator's digest by the
#     pipeline itself (driver.check_context_digest) and refused if it differs.
#   * ACCEPTED, NOT ASSUMED.  Gathered checkpoints go through the normal resume
#     gate on the coordinator (key match + stored-power-vs-disk check); a
#     checkpoint that fails is recomputed there, never silently used.
#   * RESUME-SAFE.  Re-running `launch` skips chains already gathered or
#     already present in a worker's directory; `gather` is idempotent.
#
# CONFIG (JSON):
#   {"run": "mesh1",
#    "tree": "D:/.../Lumenairy_wt/perf_run",          same path on every host
#    "bench": "D:/.../validation/perf_traced/bench_pipeline.py",
#    "bench_args": ["--ntx", "2", "--orders", "-2,-4;0,0;1,3", ...],
#    "coordinator": {"workdir": "D:/perf_runs/mesh1_coord", "python": "python"},
#    "hosts": [{"name": "A", "ssh": null, "python": "python",
#               "workdir": "D:/perf_runs/mesh1_A", "slots": 1, "weight": 1.0},
#              {"name": "box-d", "ssh": "<user>@<box-ip>",
#               "python": "D:/perf_venv/Scripts/python.exe",
#               "workdir": "D:/perf_runs/mesh1_box-d", "slots": 1,
#               "weight": 0.8, "floor_gb": 2.5}],
#    "assign": "auto"  or  {"A": ["m2_m4"], "box-d": ["p0_p0"]}}
#
# COMMANDS:  probe | launch | status | gather | finish
#   python mesh_chains.py mesh.json probe
#   python mesh_chains.py mesh.json launch      (decompose on coordinator,
#                                                assign, start every host)
#   python mesh_chains.py mesh.json status
#   python mesh_chains.py mesh.json gather      (pull finished chains)
#   python mesh_chains.py mesh.json finish      (coordinator: full run, which
#                                                resumes the gathered chains)
#
# Memory: give each host `slots` = how many chains it can hold at once at the
# spec's n_fine_cap (measured per-chain peaks are in the performance report).
# cp1252-safe ASCII only.
from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BASH = '"C:\\Program Files\\Git\\bin\\bash.exe" -l -s'
D_WILLOW_DEFAULT = r'<workspace>'
MUST_MATCH = ('lib_sha', 'pipeline_sha', 'python', 'numpy', 'scipy', 'numba',
              'numba_available', 'pyfftw_loadable', 'lumenairy_version')


def _unix(p):
    p = p.replace('\\', '/')
    if len(p) > 1 and p[1] == ':':
        p = '/' + p[0].lower() + p[2:]
    return p


def _ssh(host, script, timeout=600, binary=False):
    r = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o',
                        'ServerAliveInterval=30', host, BASH],
                       input=script.encode('ascii'), capture_output=True,
                       timeout=timeout)
    if binary:
        return r.returncode, r.stdout, r.stderr.decode('ascii', 'replace')
    return (r.returncode, r.stdout.decode('ascii', 'replace'),
            r.stderr.decode('ascii', 'replace'))


def _probe_one(cfg, h):
    py, tree = h['python'], cfg['tree']
    probe = os.path.join(HERE, 'env_probe.py')
    if not h.get('ssh'):
        out = subprocess.run([py, probe, '--tree', tree], capture_output=True,
                             text=True, timeout=600).stdout
    else:
        _rc, out, err = _ssh(h['ssh'], f'"{_unix(py)}" "{_unix(probe)}" '
                                       f'--tree "{tree}"\n')
    for line in out.splitlines():
        if line.startswith('ENVPROBE '):
            return json.loads(line[len('ENVPROBE '):])
    raise RuntimeError(f"probe on {h['name']} returned nothing: {out[-400:]}")


def cmd_probe(cfg, quiet=False):
    coord = {'name': 'coordinator', 'ssh': None,
             'python': cfg['coordinator'].get('python', 'python')}
    ref = _probe_one(cfg, coord)
    rows, bad = {}, []
    for h in cfg['hosts']:
        try:
            e = _probe_one(cfg, h)
        except Exception as exc:
            bad.append((h['name'], f'probe failed: {exc}'))
            continue
        rows[h['name']] = e
        diff = [k for k in MUST_MATCH if e.get(k) != ref.get(k)]
        if diff:
            bad.append((h['name'], ', '.join(
                f"{k}: {e.get(k)!r} vs coordinator {ref.get(k)!r}"
                for k in diff)))
        if not quiet:
            print(f"[probe] {h['name']:>10s}  lib {str(e.get('lib_sha'))[:12]}  "
                  f"pipe {str(e.get('pipeline_sha'))[:12]}  numpy "
                  f"{e.get('numpy')}  numba {e.get('numba')}  free "
                  f"{e.get('free_gb', 0):.1f} GB  cpu {e.get('cpu')}  blas "
                  f"{e.get('blas')}")
    if not quiet:
        print(f"[probe] coordinator lib {ref.get('lib_sha', '')[:12]} pipe "
              f"{ref.get('pipeline_sha', '')[:12]} cpu {ref.get('cpu')}")
        cpus = {r.get('cpu') for r in rows.values()} | {ref.get('cpu')}
        if len(cpus) > 1:
            print(f"[probe] NOTE: {len(cpus)} distinct CPU types -- results "
                  f"can differ in the last bits between hosts; the gathered "
                  f"run will be reported as MULTI-HOST.")
    return ref, rows, bad


def _beams(cfg):
    p = os.path.join(cfg['coordinator']['workdir'], 'decompose', 'beams.json')
    with open(p, encoding='cp1252') as fh:
        doc = json.load(fh)
    return [b['key'] for b in doc['payload']['beams']], p


def _assign(cfg, keys):
    if isinstance(cfg.get('assign'), dict):
        got = sorted(k for v in cfg['assign'].values() for k in v)
        if got != sorted(keys):
            raise SystemExit(f"assign covers {got}, beams are {sorted(keys)}")
        return {h: list(v) for h, v in cfg['assign'].items()}
    # LPT on throughput = weight x slots; beams are taken in table order
    # (corner orders first in a fan table is not guaranteed, so weights are
    # uniform -- the measured spread between orders is <= 2x).
    load = {h['name']: 0.0 for h in cfg['hosts']}
    cap = {h['name']: float(h.get('weight', 1.0)) * int(h.get('slots', 1))
           for h in cfg['hosts']}
    out = {h['name']: [] for h in cfg['hosts']}
    for k in keys:
        best = min(load, key=lambda n: (load[n] + 1.0) / cap[n])
        out[best].append(k)
        load[best] += 1.0
    return out


def _bench_cmd(cfg, h, keys):
    args = [h['python'], cfg['bench'], '--tree', cfg['tree'],
            '--workdir', h['workdir']] + list(cfg['bench_args']) + [
        '--through', 'chains', '--chain-subset', ','.join(keys),
        '--chain-workers', str(int(h.get('slots', 1)))]
    return args


def _cmd_quote(a):
    return '"' + a.replace('"', '') + '"'


def _wait_synced(cfg, max_wait_s=1800):
    """Block until every file matching cfg['sync_globs'] (relative to the
    tree -- e.g. the launch-field cache the coordinator's decompose just
    wrote) has reached every remote host with the same byte count.  The
    mirror can zero a fresh file in a sync race, so a size match is what is
    asked for, not presence."""
    import glob
    pats = cfg.get('sync_globs') or []
    if not pats:
        return
    local = {}
    for pat in pats:
        for p in glob.glob(os.path.join(cfg['tree'], pat)):
            local[os.path.relpath(p, cfg['tree']).replace('\\', '/')] = \
                os.path.getsize(p)
    if not local:
        return
    t0 = time.time()
    for h in cfg['hosts']:
        if not h.get('ssh'):
            continue
        while True:
            lines = ''.join(f"wc -c < '{_unix(cfg['tree'])}/{r}' 2>/dev/null "
                            f"|| echo -1\n" for r in local)
            _rc, out, _e = _ssh(h['ssh'], lines, timeout=120)
            got = [int(x) for x in out.split() if x.lstrip('-').isdigit()]
            if got == list(local.values()):
                print(f"[launch] {h['name']}: {len(local)} synced file(s) "
                      f"verified by size")
                break
            if time.time() - t0 > max_wait_s:
                raise SystemExit(f"{h['name']}: mirror did not deliver "
                                 f"{list(local)} within {max_wait_s} s "
                                 f"(remote sizes {got}, local "
                                 f"{list(local.values())})")
            time.sleep(20)


def cmd_launch(cfg):
    ref, rows, bad = cmd_probe(cfg)
    if bad and not cfg.get('allow_env_mismatch'):
        for n, why in bad:
            print(f"[launch] REFUSED {n}: {why}")
        raise SystemExit("launch refused: hosts differ from the coordinator "
                         "(set allow_env_mismatch to override; recorded)")
    cw = cfg['coordinator']['workdir']
    os.makedirs(cw, exist_ok=True)
    env = dict(os.environ, MPLBACKEND='Agg', PYTHONUNBUFFERED='1')
    print("[launch] coordinator decompose ...", flush=True)
    r = subprocess.run([cfg['coordinator'].get('python', 'python'), cfg['bench'],
                        '--tree', cfg['tree'], '--workdir', cw]
                       + list(cfg['bench_args']) + ['--through', 'decompose'],
                       env=env, capture_output=True, text=True)
    with open(os.path.join(cw, 'mesh_decompose.log'), 'w') as fh:
        fh.write(r.stdout + r.stderr)
    if r.returncode != 0:
        raise SystemExit(f"coordinator decompose failed; see "
                         f"{os.path.join(cw, 'mesh_decompose.log')}")
    keys, beams_json = _beams(cfg)
    _wait_synced(cfg)
    have = {k for k in keys
            if os.path.exists(os.path.join(cw, 'chains', f'{k}.json'))}
    todo = [k for k in keys if k not in have]
    plan = _assign(cfg, todo)
    rec = {'when': time.strftime('%Y-%m-%d %H:%M:%S'), 'plan': plan,
           'already_gathered': sorted(have), 'coordinator_env': ref,
           'host_env': rows, 'env_mismatch_overridden': bool(bad)}
    with open(os.path.join(cw, 'mesh_plan.json'), 'w') as fh:
        json.dump(rec, fh, indent=1)
    for h in cfg['hosts']:
        ks = plan.get(h['name']) or []
        if not ks:
            continue
        w = h['workdir']
        args = _bench_cmd(cfg, h, ks)
        floor = float(h.get('floor_gb', 2.0))
        guard = [h['python'], os.path.join(HERE, 'ram_guard.py'),
                 '--floor-gb', str(floor), '--log',
                 w.rstrip('/\\') + '/guard.log', '--']
        print(f"[launch] {h['name']}: {len(ks)} chain(s) {ks}", flush=True)
        if not h.get('ssh'):
            os.makedirs(os.path.join(w, 'decompose'), exist_ok=True)
            shutil.copy2(beams_json, os.path.join(w, 'decompose', 'beams.json'))
            log = open(os.path.join(w, 'worker.log'), 'a')
            flags = 0
            if os.name == 'nt':
                flags = (subprocess.CREATE_NEW_PROCESS_GROUP
                         | subprocess.DETACHED_PROCESS)
            subprocess.Popen(guard + args, stdout=log, stderr=subprocess.STDOUT,
                             env=env, creationflags=flags)
            continue
        with open(beams_json, 'rb') as fh:
            bj = fh.read().decode('cp1252')
        uw = _unix(w)
        task = f"perfmesh_{cfg['run']}_{h['name']}"
        cmdline = ' '.join(_cmd_quote(x) for x in guard + args)
        d_willow = os.environ.get('D_WILLOW_ROOT', D_WILLOW_DEFAULT)
        wwin = w.replace('/', '\\')
        script = (
            f"mkdir -p '{uw}/decompose'\n"
            f"cat > '{uw}/decompose/beams.json' <<'PERF_EOF_BEAMS'\n{bj}\n"
            f"PERF_EOF_BEAMS\n"
            f"cat > '{uw}/run.cmd' <<'PERF_EOF_CMD'\n"
            f"@echo off\r\nset MPLBACKEND=Agg\r\nset PYTHONUNBUFFERED=1\r\n"
            f"set D_WILLOW_ROOT={d_willow}\r\n"
            f"cd /d {wwin}\r\n"
            f"{cmdline} >> \"{wwin}\\worker.log\" 2>&1\r\n"
            f"echo %ERRORLEVEL% > \"{wwin}\\worker.exit\"\r\n"
            f"PERF_EOF_CMD\n"
            f"rm -f '{uw}/worker.exit'\n"
            f"schtasks //Create //F //TN {task} //TR '{wwin}\\run.cmd' "
            f"//SC ONCE //SD 01/01/2099 //ST 23:59 > /dev/null\n"
            f"schtasks //Run //TN {task}\n"
            f"wc -c '{uw}/run.cmd' '{uw}/decompose/beams.json'\n")
        rc, out, err = _ssh(h['ssh'], script)
        print(f"[launch]   {h['name']} rc={rc} {out.strip()[-300:]} "
              f"{err.strip()[-200:]}", flush=True)


def cmd_status(cfg):
    with open(os.path.join(cfg['coordinator']['workdir'], 'mesh_plan.json')) as fh:
        plan = json.load(fh)['plan']
    for h in cfg['hosts']:
        ks = plan.get(h['name']) or []
        if not ks:
            continue
        w = h['workdir']
        if not h.get('ssh'):
            done = [k for k in ks if os.path.exists(os.path.join(w, 'chains',
                                                                 f'{k}.json'))]
            tail = ''
            lp = os.path.join(w, 'worker.log')
            if os.path.exists(lp):
                with open(lp, 'rb') as fh:
                    tail = fh.read()[-300:].decode('ascii', 'replace')
            print(f"[status] {h['name']}: {len(done)}/{len(ks)} done "
                  f"{done}\n    ...{tail.strip()[-200:]}")
            continue
        uw = _unix(w)
        script = (f"cd '{uw}' 2>/dev/null || exit 0\n"
                  f"for k in {' '.join(ks)}; do [ -f chains/$k.json ] && "
                  f"echo DONE $k; done\n"
                  f"[ -f worker.exit ] && echo EXIT $(cat worker.exit)\n"
                  f"tail -c 300 worker.log 2>/dev/null | tr -d '\\r'\n"
                  f"tail -2 guard.log 2>/dev/null\n")
        rc, out, err = _ssh(h['ssh'], script, timeout=120)
        print(f"[status] {h['name']}:\n    " + out.strip().replace('\n', '\n    '))


def cmd_gather(cfg):
    cw = cfg['coordinator']['workdir']
    with open(os.path.join(cw, 'mesh_plan.json')) as fh:
        plan = json.load(fh)['plan']
    dst = os.path.join(cw, 'chains')
    os.makedirs(dst, exist_ok=True)
    for h in cfg['hosts']:
        ks = plan.get(h['name']) or []
        if not ks:
            continue
        src = os.path.join(h['workdir'], 'chains')
        if not h.get('ssh'):
            for k in ks:
                if not os.path.exists(os.path.join(src, f'{k}.json')):
                    print(f"[gather] {h['name']}: {k} not finished")
                    continue
                for suf in ('.zarr', '.zarr.npz', '_ref.npy', '.json'):
                    s = os.path.join(src, k + suf)
                    d = os.path.join(dst, k + suf)
                    if os.path.isdir(s):
                        if os.path.exists(d):
                            shutil.rmtree(d)
                        shutil.copytree(s, d)
                    elif os.path.exists(s):
                        shutil.copy2(s, d)
                print(f"[gather] {h['name']}: {k}")
            continue
        uw = _unix(h['workdir'])
        script = (f"cd '{uw}/chains' || exit 3\n"
                  f"L=''; for k in {' '.join(ks)}; do [ -f $k.json ] && "
                  f"L=\"$L $(ls -d $k.zarr $k.zarr.npz 2>/dev/null) "
                  f"$(ls ${{k}}_ref.npy 2>/dev/null) $k.json\"; done\n"
                  f"[ -n \"$L\" ] && tar -cf - $L\n")
        rc, data, err = _ssh(h['ssh'], script, timeout=3600, binary=True)
        if not data:
            print(f"[gather] {h['name']}: nothing finished ({err.strip()[-200:]})")
            continue
        with tarfile.open(fileobj=io.BytesIO(data)) as tf:
            names = tf.getnames()
            # .json LAST: the coordinator's resume gate reads the json first,
            # so a json must never land before its field.
            members = sorted(tf.getmembers(), key=lambda m: m.name.endswith('.json'))
            for m in members:
                if m.name.startswith('/') or '..' in m.name:
                    raise SystemExit(f"refusing tar member {m.name}")
                tf.extract(m, dst)
        print(f"[gather] {h['name']}: {sorted({n.split('/')[0] for n in names})}")


def cmd_finish(cfg):
    cw = cfg['coordinator']['workdir']
    env = dict(os.environ, MPLBACKEND='Agg', PYTHONUNBUFFERED='1')
    r = subprocess.run([cfg['coordinator'].get('python', 'python'), cfg['bench'],
                        '--tree', cfg['tree'], '--workdir', cw]
                       + list(cfg['bench_args']), env=env)
    hosts = {}
    for f in sorted(os.listdir(os.path.join(cw, 'chains'))):
        if f.endswith('.json'):
            with open(os.path.join(cw, 'chains', f), encoding='cp1252') as fh:
                m = json.load(fh)['payload']
            hosts.setdefault((m.get('producer') or {}).get('host', '?'),
                             []).append(f[:-5])
    import platform
    me = platform.node()
    foreign = sorted(h for h in hosts if h != me)
    rep = {'coordinator_host': me, 'producers': hosts,
           'spliced': bool(foreign), 'foreign_hosts': foreign,
           'exit': r.returncode}
    with open(os.path.join(cw, 'mesh_result.json'), 'w') as fh:
        json.dump(rep, fh, indent=1)
    print(f"[finish] chains by producing host: {hosts}")
    print(f"[finish] SPLICED RESULT (chains computed off the coordinator "
          f"{me}): {rep['spliced']} {foreign}")
    return r.returncode


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    with open(sys.argv[1]) as fh:
        cfg = json.load(fh)
    cmd = sys.argv[2]
    {'probe': lambda c: cmd_probe(c), 'launch': cmd_launch,
     'status': cmd_status, 'gather': cmd_gather,
     'finish': cmd_finish}[cmd](cfg)


if __name__ == '__main__':
    main()
