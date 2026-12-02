"""
supp.py -- runs the supplementary experiments (plan in supp_plan.py). Results go to results_supp/, one log per run
in logs/supp_<tag>.log. Every run is recognised by its settings: finished runs (in any results*/ folder) are
skipped, so it is safe to stop and restart at any time, and two copies of supp.py never start the same run.

  python supp.py --probe                 # self-tests + 3-round timing runs (about 15-25 min); writes probe.json
  python supp.py --dry                   # what is still missing, per tier, with hour estimates (runs nothing)
  python supp.py --tier 1                # ResNet-18 runs (one at a time: they need the whole GPU)
  python supp.py --tier 2,3 --workers 2  # CNN runs, two at a time on the same GPU
  python supp.py --seeds 0 --tier 1      # only seed 0
  python supp.py --status                # progress, running runs, failures
"""
import os, sys, json, time, glob, math, argparse, subprocess
import grid_common as G
import supp_plan as S

SCRIPT = {'mobile': 'mobile_hfl.py', 'contact': 'contact_hfl.py'}
OUT, LOCKS = 'results_supp', 'locks'
# seconds per global round measured earlier on the grid's GPU; replaced by probe.json once --probe has run
DEFAULT_SPR = {'contact_cnn': 23.0, 'mobile_cnn_pp20': 4.8, 'mobile_cnn_pp10': 3.0}
PREP = (['--dataset', 'CIFAR100', '--model', 'Resnet18'], ['--rule_arg', '0.5'], ['--rule_arg', '1.0'])


# ------------------------------------------------------------------ helpers
def jobs_of(tiers, seeds):
    idx = G.load_index()
    todo, count = [], {}
    for tier, eng, tag, argv in S.plan():
        if seeds is not None and int(tag.rsplit('_s', 1)[1]) not in seeds:
            continue
        cfg = G.norm(eng, vars(G.parser(eng)(argv + ['--tag', tag])))
        done = G.find(idx, eng, cfg) is not None
        c = count.setdefault(tier, [0, 0])
        c[0] += 1
        c[1] += done
        if not done and tier in tiers:
            todo.append((tier, eng, tag, argv, cfg))
    return todo, count


def probe_info():
    return json.load(open('probe.json')) if os.path.exists('probe.json') else None


def est_min(eng, tag, info):
    spr = dict(DEFAULT_SPR)
    if info:
        spr.update(info['sec_per_round'])
    k = S.kind(eng, tag)
    if k not in spr:
        return None
    return (50 * spr[k] * S.rel_cost(tag) + 60) / 60.0


def pid_alive(pid, tag):
    try:
        return tag in open('/proc/%d/cmdline' % pid, 'rb').read().decode(errors='ignore')
    except OSError:
        return False


def lock(tag):
    os.makedirs(LOCKS, exist_ok=True)
    path = os.path.join(LOCKS, tag + '.lock')
    if os.path.exists(path):
        try:
            info = json.load(open(path))
            if pid_alive(int(info.get('child', -1)), tag) or pid_alive(int(info.get('pid', -1)), 'supp.py'):
                return False
        except Exception:
            pass
        os.remove(path)                                    # stale lock from a stopped runner
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, json.dumps(dict(pid=os.getpid(), start=time.time())).encode())
    os.close(fd)
    return True


def set_child(tag, child):
    path = os.path.join(LOCKS, tag + '.lock')
    info = json.load(open(path))
    info['child'] = child
    json.dump(info, open(path, 'w'))


def foreign_running():
    """runs started by another (possibly stopped) supp.py that are still going: [(tag, big)]"""
    out = []
    for path in glob.glob(os.path.join(LOCKS, '*.lock')):
        tag = os.path.basename(path)[:-5]
        try:
            info = json.load(open(path))
        except Exception:
            continue
        if int(info.get('pid', -1)) != os.getpid() and pid_alive(int(info.get('child', -1)), tag):
            out.append((tag, S.is_big(tag)))
    return out


def unlock(tag):
    try:
        os.remove(os.path.join(LOCKS, tag + '.lock'))
    except OSError:
        pass


def tail(path, n=15):
    try:
        return [l for l in open(path, errors='ignore').read().splitlines() if l.strip()][-n:]
    except OSError:
        return []


def last_line(path):
    try:
        lines = [l for l in open(path, errors='ignore').read().splitlines() if l.strip()]
        return lines[-1][:150] if lines else ''
    except OSError:
        return ''


def run_cmd(cmd, log):
    with open(log, 'w') as lg:
        return subprocess.run(cmd, stdout=lg, stderr=subprocess.STDOUT).returncode


def prepare():
    """data partitions and initial models, once, before any parallel run (a race would give two inits)"""
    os.makedirs('logs', exist_ok=True)
    for extra in PREP:
        rc = run_cmd([sys.executable, '-u', 'mobile_hfl.py', '--prepare_only', '--tag', 'prep'] + extra,
                     'logs/supp_prepare.log')
        if rc != 0:
            sys.exit('preparing %s FAILED -- see logs/supp_prepare.log' % ' '.join(extra))


# ------------------------------------------------------------------ probe
PROBES = [  # name, kind, engine, argv, minimum accuracy after 3 rounds
    ('probe_contact_r18', 'contact_r18', 'contact',
     ['--method', 'mtgc', '--topk', '0.1', '--ef', '--rounds', '30', '--dataset', 'CIFAR100', '--model', 'Resnet18'], 0.02),
    ('probe_mobile_r18_pp20', 'mobile_r18_pp20', 'mobile',
     ['--method', 'mtgc_x', '--drop', 'client', '--drop_rate', '0.8', '--com_amount', '3',
      '--dataset', 'CIFAR100', '--model', 'Resnet18'], 0.015),
    ('probe_contact_cnn', 'contact_cnn', 'contact', ['--method', 'mtgc_x', '--topk', '0.1', '--rounds', '30'], 0.15),
    ('probe_mobile_cnn_pp10', 'mobile_cnn_pp10', 'mobile',
     ['--method', 'mtgc', '--drop', 'client', '--drop_rate', '0.9', '--com_amount', '3'], 0.12),
    ('probe_mobile_cnn_pp20', 'mobile_cnn_pp20', 'mobile',
     ['--method', 'mtgc', '--drop', 'client', '--drop_rate', '0.8', '--com_amount', '3'], 0.12),
]
RETRY = {'contact': ['--z_cpu', 'yes', '--chunk', '5'], 'mobile': ['--chunk', '2']}


def probe():
    import torch
    os.makedirs('logs', exist_ok=True)
    print('[1/3] self-tests (lean paths = default paths; ResNet-18 batched gradients)', flush=True)
    for st in ('selftest_lean.py',):
        if run_cmd([sys.executable, '-u', st], 'logs/supp_selftest.log') != 0:
            print('\n'.join('      | ' + l for l in tail('logs/supp_selftest.log')))
            sys.exit('self-test %s FAILED -- send me the lines above (whole log: logs/supp_selftest.log); '
                     'nothing else was run' % st)
    print('      ' + last_line('logs/supp_selftest.log'), flush=True)
    print('[2/3] data partitions and initial models', flush=True)
    prepare()
    print('[3/3] timing runs (3 global rounds each)', flush=True)
    info = dict(sec_per_round={}, peak_gpu_gb={}, acc3={}, big_args={}, problems=[],
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
                gpu_total_gb=round(torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 1)
                if torch.cuda.is_available() else 0, torch=torch.__version__, when=time.strftime('%Y-%m-%d %H:%M'))
    for name, k, eng, argv, amin in PROBES:
        extra = []
        for attempt in (0, 1):
            log = 'logs/supp_%s.log' % name
            cmd = [sys.executable, '-u', SCRIPT[eng]] + argv + extra + ['--out_dir', 'probe_supp', '--tag', name,
                                                                         '--overwrite']
            t = time.time()
            rc = run_cmd(cmd, log)
            out = os.path.join('probe_supp', name + '.json')
            oom = 'out of memory' in open(log, errors='ignore').read().lower()
            if rc == 0 and os.path.exists(out) and os.path.getmtime(out) >= t:
                break
            if attempt == 0 and oom and k.endswith(('_r18', '_r18_pp20')):
                extra = RETRY[eng]
                print('      %-24s out of GPU memory -> retrying with %s' % (name, ' '.join(extra)), flush=True)
                continue
            info['problems'].append('%s failed (%s) -- see %s' % (name, 'out of GPU memory' if oom else 'error', log))
            print('      %-24s FAILED -- see %s' % (name, log), flush=True)
            print('\n'.join('      | ' + l for l in tail(log, 8)), flush=True)
            out = None
            break
        if not out:
            continue
        j = json.load(open(out))
        tl = j['time']
        spr = (tl[-1] - tl[0]) / max(1, len(tl) - 1)
        info['sec_per_round'][k] = round(spr, 2)
        info['peak_gpu_gb'][k] = j.get('peak_gpu_gb')
        info['acc3'][k] = round(j['acc'][-1], 4)
        if extra:
            info['big_args'][eng] = extra
        if not (j['acc'][-1] >= amin and all(math.isfinite(x) for x in j['loss'])):
            info['problems'].append('%s: accuracy %.3f after 3 rounds (expected >= %.3f) or loss not finite'
                                    % (name, j['acc'][-1], amin))
        print('      %-24s %6.1f s per global round | peak GPU %s GB | acc after 3 rounds %.3f%s'
              % (name, spr, j.get('peak_gpu_gb'), j['acc'][-1], ('  [uses %s]' % ' '.join(extra)) if extra else ''),
              flush=True)
    json.dump(info, open('probe.json', 'w'), indent=1)
    print('GPU: %s (%.1f GB), torch %s' % (info['gpu'], info['gpu_total_gb'], info['torch']))
    if info['problems']:
        print('PROBE FOUND PROBLEMS -- send me probe.json and the logs named above:')
        for p in info['problems']:
            print('  - ' + p)
    else:
        print('PROBE OK -- estimates: python supp.py --dry')


# ------------------------------------------------------------------ runner
def run(tiers, seeds, workers):
    info = probe_info()
    if info is None and 1 in tiers:
        sys.exit('run  python supp.py --probe  first (it measures the ResNet-18 run time and memory)')
    if info and info['problems'] and 1 in tiers:
        sys.exit('probe.json lists problems -- send me probe.json before running tier 1')
    big_args = (info or {}).get('big_args', {})
    todo, _ = jobs_of(tiers, seeds)
    if not todo:
        print('nothing to run for tiers %s' % sorted(tiers))
        return
    tot = sum(est_min(e, t, info) or 0 for _, e, t, _, _ in todo) / 60
    print('%d runs to do, about %.1f GPU hours (one at a time)' % (len(todo), tot), flush=True)
    os.makedirs('logs', exist_ok=True)
    prepare()
    os.makedirs(OUT, exist_ok=True)
    pending, running, failed, n_ok = list(todo), [], [], 0
    t_start = time.time()
    while pending or running:
        others = foreign_running()                       # e.g. a run left over from a stopped supp.py
        while pending and len(running) + len(others) < workers:
            tier, eng, tag, argv, cfg = pending[0]
            big = S.is_big(tag)
            busy = bool(running) or bool(others)
            if busy and (big or any(r['big'] for r in running) or any(b for _, b in others)):
                break                                    # ResNet-18 runs get the GPU alone
            pending.pop(0)
            if G.find(G.load_index(), eng, cfg):
                print('[%s] skip   %s (finished meanwhile)' % (time.strftime('%H:%M:%S'), tag), flush=True)
                continue
            if not lock(tag):
                print('[%s] skip   %s (another supp.py is running it)' % (time.strftime('%H:%M:%S'), tag), flush=True)
                continue
            extra = big_args.get(eng, []) if big else []
            cmd = [sys.executable, '-u', SCRIPT[eng]] + argv + extra + ['--out_dir', OUT, '--tag', tag]
            log = 'logs/supp_%s.log' % tag
            p = subprocess.Popen(cmd, stdout=open(log, 'w'), stderr=subprocess.STDOUT)
            set_child(tag, p.pid)
            left = sum(est_min(e, t, info) or 0 for _, e, t, _, _ in pending) / 60
            print('[%s] start  %-28s tier %d  (est. %s min; queue after it about %.1f h)'
                  % (time.strftime('%H:%M:%S'), tag, tier, '%.0f' % est_min(eng, tag, info) if est_min(eng, tag, info)
                     else '?', left), flush=True)
            running.append(dict(p=p, tag=tag, big=big, t0=time.time(), log=log))
        for r in list(running):
            if r['p'].poll() is None:
                continue
            ok = r['p'].returncode == 0 and os.path.exists(os.path.join(OUT, r['tag'] + '.json'))
            unlock(r['tag'])
            running.remove(r)
            mins = (time.time() - r['t0']) / 60
            if ok:
                n_ok += 1
                print('[%s] done   %-28s %.0f min | %s' % (time.strftime('%H:%M:%S'), r['tag'], mins,
                                                           last_line(r['log'])[:70]), flush=True)
            else:
                failed.append(r['tag'])
                with open('logs/supp_failed.txt', 'a') as fh:
                    fh.write('%s %s see %s\n' % (time.strftime('%Y-%m-%d %H:%M'), r['tag'], r['log']))
                print('[%s] FAILED %-28s see %s' % (time.strftime('%H:%M:%S'), r['tag'], r['log']), flush=True)
        time.sleep(3)
    print('=== %d finished, %d failed in %.1f h%s' % (n_ok, len(failed), (time.time() - t_start) / 3600,
                                                   (': ' + ', '.join(failed)) if failed else ''))
    print('tables: python supp_read.py')


def status():
    info = probe_info()
    todo, count = jobs_of({1, 2, 3}, None)
    print('probe: %s' % ('not run yet (python supp.py --probe)' if info is None else
                         '%s, %s%s' % (info['gpu'], info['when'], ' -- PROBLEMS: ' + '; '.join(info['problems'])
                                       if info['problems'] else ' -- ok')))
    for t in (1, 2, 3):
        planned, done = count.get(t, (0, 0))
        left = [x for x in todo if x[0] == t]
        h = sum(est_min(e, g, info) or 0 for _, e, g, _, _ in left) / 60
        print('tier %d  %-40s %3d/%3d finished, about %.1f h left%s'
              % (t, S.TIER_NAME[t], done, planned, h, '' if info or t != 1 else ' (ResNet time unknown until --probe)'))
    locks = sorted(glob.glob(os.path.join(LOCKS, '*.lock')))
    for path in locks:
        tag = os.path.basename(path)[:-5]
        st = {}
        try:
            st = json.load(open(path))
            mins = (time.time() - st['start']) / 60
        except Exception:
            mins = float('nan')
        alive = pid_alive(int(st.get('child', -1)), tag) if isinstance(st, dict) else False
        print('running: %-28s %5.0f min %s| %s' % (tag, mins, '' if alive else '(process gone?) ',
                                                   last_line('logs/supp_%s.log' % tag)[:90]))
    if os.path.exists('logs/supp_failed.txt'):
        print('failed so far:')
        print(open('logs/supp_failed.txt').read().rstrip())


def dry(tiers, seeds):
    info = probe_info()
    todo, count = jobs_of(tiers, seeds)
    for t in (1, 2, 3):
        planned, done = count.get(t, (0, 0))
        left = [x for x in todo if x[0] == t]
        ests = [est_min(e, g, info) for _, e, g, _, _ in left]
        known = sum(x for x in ests if x is not None) / 60
        unk = sum(x is None for x in ests)
        print('tier %d  %-40s planned %3d, done %3d, to run %3d: about %.1f h%s%s'
              % (t, S.TIER_NAME[t], planned, done, len(left), known,
                 ' + %d runs of unknown length (run --probe)' % unk if unk else '',
                 '' if t in tiers else '   [not selected]'))
    if info:
        print('times from probe.json (%s, %s)' % (info['gpu'], info['when']))
    else:
        print('CNN times are the grid\'s measured times; ResNet-18 times are unknown until --probe')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', default='1,2,3')
    ap.add_argument('--seeds', default=None, help='e.g. 0 or 0,1 (default: all planned seeds)')
    ap.add_argument('--workers', type=int, default=1, help='CNN runs at the same time (ResNet-18 runs always alone)')
    ap.add_argument('--probe', action='store_true')
    ap.add_argument('--dry', action='store_true')
    ap.add_argument('--status', action='store_true')
    a = ap.parse_args()
    tiers = {int(t) for t in a.tier.split(',')}
    seeds = None if a.seeds is None else {int(s) for s in a.seeds.split(',')}
    if a.probe:
        probe()
    elif a.status:
        status()
    elif a.dry:
        dry(tiers, seeds)
    else:
        run(tiers, seeds, max(1, a.workers))


if __name__ == '__main__':
    main()
