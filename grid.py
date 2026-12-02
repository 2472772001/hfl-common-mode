"""
grid.py -- runs every experiment the paper needs, skipping any run that already exists (in any results*/ folder,
recognised by its settings). One run at a time; new results go to results_grid/, logs to logs/grid_<tag>.log.

  python grid.py --dry            # show what is still missing, per tier, with an hour estimate (runs nothing)
  python grid.py                  # run tiers 1, 2, 3 in order (main tables -> generality -> robustness/ablations)
  python grid.py --tier 1         # only tier 1        (--tier 1,2 also works)
Safe to stop and restart at any time: finished runs are skipped.
"""
import os, sys, time, json, argparse, subprocess
import grid_common as G

MIN_PER_RUN = 19.0
SCRIPT = {'mobile': 'mobile_hfl.py', 'contact': 'contact_hfl.py'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', default='1,2,3')
    ap.add_argument('--dry', action='store_true')
    a = ap.parse_args()
    tiers = {int(t) for t in a.tier.split(',')}
    os.makedirs('logs', exist_ok=True)
    os.makedirs('results_grid', exist_ok=True)
    idx = G.load_index()
    todo, have = [], {1: 0, 2: 0, 3: 0}
    total = {1: 0, 2: 0, 3: 0}
    for tier, eng, tag, argv in G.plan():
        total[tier] += 1
        cfg = G.norm(eng, vars(G.parser(eng)(argv + ['--tag', tag])))
        if G.find(idx, eng, cfg):
            have[tier] += 1
        elif tier in tiers:
            todo.append((tier, eng, tag, argv, cfg))
    print('found %d finished runs in results*/' % len(idx))
    for t in (1, 2, 3):
        miss = total[t] - have[t]
        print('tier %d: %3d planned, %3d already done, %3d to run (about %.1f h)%s'
              % (t, total[t], have[t], miss, miss * MIN_PER_RUN / 60, '' if t in tiers else '   [not selected]'))
    print('selected: %d runs, about %.1f GPU hours' % (len(todo), len(todo) * MIN_PER_RUN / 60))
    if a.dry or not todo:
        return
    for st in ('selftest_k.py', 'selftest_k2.py'):
        r = subprocess.run([sys.executable, st], stdout=open('logs/grid_selftest.log', 'a'), stderr=subprocess.STDOUT)
        if r.returncode != 0:
            print('self-test %s FAILED -- see logs/grid_selftest.log; nothing was run' % st)
            sys.exit(1)
    print('self-tests passed')
    failed = []
    t_start = time.time()
    for i, (tier, eng, tag, argv, cfg) in enumerate(todo):
        if G.find(G.load_index(), eng, cfg):           # someone else produced it meanwhile
            print('[%d/%d] skip   %s' % (i + 1, len(todo), tag))
            continue
        left = (len(todo) - i) * MIN_PER_RUN / 60
        print('[%s] [%d/%d] tier %d  start  %s   (about %.1f h left)' % (time.strftime('%H:%M:%S'), i + 1, len(todo),
                                                                       tier, tag, left), flush=True)
        cmd = [sys.executable, '-u', SCRIPT[eng]] + argv + ['--out_dir', 'results_grid', '--tag', tag]
        with open('logs/grid_%s.log' % tag, 'w') as lg:
            r = subprocess.run(cmd, stdout=lg, stderr=subprocess.STDOUT)
        if r.returncode != 0 or not os.path.exists(os.path.join('results_grid', tag + '.json')):
            print('    FAILED: see logs/grid_%s.log' % tag, flush=True)
            failed.append(tag)
    print('=== done in %.1f h; %d failed%s' % ((time.time() - t_start) / 3600, len(failed),
                                            (': ' + ', '.join(failed)) if failed else ''))
    print('tables: python grid_read.py')


if __name__ == '__main__':
    main()
