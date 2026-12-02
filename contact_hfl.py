"""
contact_hfl.py -- hierarchical FL when the edge-cloud link is intermittent, asynchronous and/or compressed.
Put this file next to mobile_hfl.py in MTGC_Implementation/ (it reuses mobile_hfl.FastTrainer).

Time is counted in EDGE rounds. In every edge round all clients train K local steps from their edge model and
the edge averages them (client-edge link is ideal, full participation, fixed association). Each edge talks to
the cloud only at its own contact rounds:

  --contact sync      all edges every E edge rounds                (= the usual synchronous HFL)
  --contact stagger   every edge has period E, phases spread evenly (one edge after another)
  --contact hetero    edge j has period --periods[j % len], random phase
  --contact random    every edge contacts with probability 1/E in every edge round (irregular gaps)

At a contact, edge j uploads its change since its last download, d_j = Xe_j - x0_j, optionally Top-K
sparsified (--topk, with error feedback --ef). The cloud applies  x <- x + (1/C) * sum_j w_j * c_j  over the
edges in contact (w_j = (1+staleness)^-a with --stale_a, else 1), and those edges download the new x.
With --contact sync, no compression and no staleness weight this is exactly HFedAvg / MTGC.

Methods
  hfedavg     no correction
  mtgc        MTGC applied as is: Z (client-edge) reset when the edge downloads; at a contact
              Y_j += (Xe_j - x_new) / (K * lr * rounds_since_last_contact)        [uses the edge's own exact model]
  mtgc_recv   same, but Y_j is computed from what the cloud actually received:
              Y_j += (x0_j + c_j - x_new) / (K * lr * rounds_since_last_contact)
              (identical to mtgc when nothing is compressed)
  mtgc_rc     mtgc, plus one change at the cloud: after updating Y_j it subtracts the current mean of all edges'
              stored Y's before sending Y_j back (Y_j -= mean_k Y_k), so the corrections cannot drift together.
              Without compression the cloud knows every Y (it sees d_j exactly) -> implementable. With --topk < 1
              it is an ORACLE: the edges' exact Y's would have to be uploaded as well.
  mtgc_x      the known single-level fixes moved to the edge-cloud level ("explicit" form):
              the cloud and edge j share a table entry G_j (the cell's uncorrected gradient). At a contact the
              edge uploads ONE vector q_j = Comp(g_j - G_j), where g_j = -d_j/(K*lr*gap) - Y_j is its own
              window's estimate; both sides set G_j += q_j (SCAFFOLD single-uplink form; with Top-K this is
              the EF21 / SCALLION-style shift, so no separate error feedback). With --agg plain the cloud
              applies the edge's actual (possibly stale) change -(K*lr*gap/C) * (G_j + Y_j); it sends back
              Y_j = mean(G) - G_j. Identical to mtgc with synchronous, uncompressed contacts.

How the cloud folds in what arrives (--agg; only for hfedavg and mtgc_x). u_j = an edge's change per edge round,
tau = edge rounds since the cloud last moved:
  plain   x += (1/C) * sum_j w_j * gap_j * u_j            (the edge's actual change; default; as in probes B/B2)
  ca2fl   x += tau * ( mean_k H_k + mean_{j in contact} (u_j - H_j) ),  then H_j = u_j
          (cached-update calibration of CA2FL, ICLR 2024: every step uses all edges' latest cached updates)
  mifa    x += tau * mean_k H_k after H_j = u_j            (MIFA-style: latest stored update of every edge);
          for mtgc_x the cloud uses its gradient table instead: x -= tau * K * lr * mean_k G_k
All three coincide with synchronous contacts.

Logged every --eval_every edge rounds: test accuracy/loss of the cloud model, number of uploads so far, and
ybias = ||mean_j Y_j|| / mean_j ||Y_j||  (how far the edge-cloud corrections are from summing to zero).

Large models (--lean, automatic above 2M parameters): the edges are trained one after another instead of all
clients at once, so no (n_clients x n_par) copies of the start models, corrections and end models are made;
the client-edge corrections Z can also be kept in (pinned) CPU memory (--z_cpu, automatic when the GPU is too
small). Same algorithm and arithmetic; with --chunk dividing the clients per edge also the same random draws as
the default path (checked by selftest_lean.py).
"""
import os, sys, json, time, argparse
import numpy as np
import torch

import mobile_hfl as M

METHODS = ['hfedavg', 'mtgc', 'mtgc_recv', 'mtgc_x', 'mtgc_rc']
F32 = np.float32


def contact_schedule(pattern, C, E, R, periods, seed):
    """-> bool array (R+1, C); row r tells which edges contact the cloud right after edge round r (1-based)."""
    rng = np.random.default_rng(30011 + seed)
    S = np.zeros((R + 1, C), bool)
    r = np.arange(R + 1)
    if pattern == 'sync':
        S[:, :] = (r % E == 0)[:, None]
    elif pattern == 'stagger':
        for j in range(C):
            S[:, j] = (r + (j * E) // C) % E == 0
    elif pattern == 'hetero':
        for j in range(C):
            p = int(periods[j % len(periods)])
            S[:, j] = (r + int(rng.integers(p))) % p == 0
    elif pattern == 'random':
        S = rng.random((R + 1, C)) < 1.0 / E
    else:
        raise ValueError(pattern)
    S[0] = False
    return S


def topk_(v, rho):
    """keep the rho-fraction largest-magnitude coordinates of every row of v (2-D), zero the rest"""
    k = max(1, int(round(rho * v.shape[1])))
    idx = v.abs().topk(k, dim=1).indices
    out = torch.zeros_like(v)
    out.scatter_(1, idx, v.gather(1, idx))
    return out


def train_contact(trainer, init_vec, n_clnt, num_cells, method, lr, R, E, contact='sync', periods=(5, 10, 40),
                  topk=1.0, ef=False, stale_a=0.0, agg='plain', eval_every=None, seed=0, log=print,
                  lean=False, z_cpu=False):
    assert method in METHODS, method
    assert agg in ('plain', 'ca2fl', 'mifa'), agg
    assert agg == 'plain' or method in ('hfedavg', 'mtgc_x'), '--agg ca2fl/mifa is only for hfedavg and mtgc_x'
    T = torch
    dev = trainer.dev
    N, C, K = n_clnt, num_cells, trainer.K
    m = N // C
    assert m * C == N
    npar = trainer.n_par
    eval_every = eval_every or E
    S = contact_schedule(contact, C, E, R, periods, seed)
    cell = T.arange(N, device=dev) // m                     # client -> edge (fixed)
    all_idx = np.arange(N)
    zeros = lambda *sh: T.zeros(*sh, dtype=T.float32, device=dev)

    x = T.as_tensor(np.asarray(init_vec, dtype=F32), device=dev).clone()
    Xe = x.repeat(C, 1)                                     # edge models
    x0 = x.repeat(C, 1)                                     # cloud model each edge downloaded last
    is_mtgc = method != 'hfedavg'
    Z, Y = (zeros(N, npar), zeros(C, npar)) if is_mtgc else (None, None)
    z_cpu = bool(z_cpu and is_mtgc and lean)
    if z_cpu:                                               # client-edge corrections in (pinned) host memory
        Z = T.zeros(N, npar, dtype=T.float32, pin_memory=(dev.type == 'cuda'))

    def zero_z(jt):                                         # reset Z of the edges in jt (index tensor)
        Z.view(C, m, npar)[jt.to(Z.device)] = 0
    if method == 'mtgc_x':
        G, has = zeros(C, npar), np.zeros(C, bool)          # shared table of cell gradients (edge == cloud copy)
        ef = False                                          # the G-difference upload compensates by itself
    err = zeros(C, npar) if (ef and topk < 1) else None     # error-feedback memory at the edges
    H, hh = (zeros(C, npar), np.zeros(C, bool)) if agg != 'plain' else (None, None)   # cloud cache of edge rates
    last_cloud = 0                                          # edge round of the cloud's last move
    since = np.zeros(C, int)                                # edge rounds since the edge's last contact
    ver, ver0 = 0, np.zeros(C, int)                         # cloud version / version each edge holds
    uploads = 0
    hist = dict(acc=[], loss=[], round=[], uploads=[], ybias=[], time=[])
    t0 = time.time()

    def agg_step(x, js, jt, u, tau):
        if agg == 'ca2fl':
            hb = H[T.as_tensor(np.nonzero(hh)[0], device=dev)].mean(0) if hh.any() else T.zeros_like(x)
            v = hb + (u - H[jt]).mean(0)
            H[jt] = u
            hh[js] = True
            return x + tau * v
        H[jt] = u                                           # mifa
        hh[js] = True
        return x + tau * H[T.as_tensor(np.nonzero(hh)[0], device=dev)].mean(0)

    with T.no_grad():
        for r in range(1, R + 1):
            if lean:                                        # one edge at a time: no (N x n_par) temporaries
                Xn = T.empty_like(Xe)
                for j in range(C):
                    sl = slice(j * m, (j + 1) * m)
                    if is_mtgc:
                        zj = Z[sl].to(dev, non_blocking=True) if z_cpu else Z[sl]
                        cj = zj + Y[j]
                    else:
                        cj = None
                    ej = trainer.train_many(all_idx[sl], Xe[j].expand(m, npar), cj, lr)
                    Xn[j] = ej.mean(0)
                    if is_mtgc:
                        dz = (1 / K / lr) * (ej - Xn[j])
                        if z_cpu:
                            Z[sl].copy_(zj + dz)
                        else:
                            Z[sl] += dz
                        del zj, dz
                    del ej, cj
                Xe = Xn
            else:
                corr = (Z + Y[cell]) if is_mtgc else None
                end = trainer.train_many(all_idx, Xe[cell], corr, lr)
                Xe = end.view(C, m, npar).mean(1)
                if is_mtgc:
                    Z += (1 / K / lr) * (end - Xe[cell])
            since += 1

            js = np.nonzero(S[r])[0]
            if len(js):
                jt = T.as_tensor(js, device=dev)
                d = Xe[jt] - x0[jt]
                gap = T.as_tensor(since[js], dtype=T.float32, device=dev)[:, None]
                w = T.as_tensor((1.0 + (ver - ver0[js])) ** (-stale_a), dtype=T.float32, device=dev)[:, None]
                if method == 'mtgc_x':
                    ghat = -d / (K * lr * gap) - Y[jt]
                    q = ghat - G[jt]
                    if topk < 1:
                        q = topk_(q, topk)
                    G[jt] += q
                    has[js] = True
                    dhat = -(K * lr) * gap * (G[jt] + Y[jt])          # what the cloud can rebuild from q
                    Gbar = G[T.as_tensor(np.nonzero(has)[0], device=dev)].mean(0)
                    tau = r - last_cloud
                    last_cloud = r
                    if agg == 'plain':
                        x_new = x + (w * dhat).sum(0) / C
                    elif agg == 'ca2fl':
                        x_new = agg_step(x, js, jt, dhat / gap, tau)
                    else:
                        x_new = x - tau * (K * lr) * Gbar
                    Y[jt] = Gbar - G[jt]
                    zero_z(jt)
                    ver += 1
                    uploads += len(js)
                    Xe[jt] = x_new
                    x0[jt] = x_new
                    since[js] = 0
                    ver0[js] = ver
                    x = x_new
                    js = []
            if len(js):
                jt = T.as_tensor(js, device=dev)
                d = Xe[jt] - x0[jt]
                if topk < 1:
                    v = d + err[jt] if err is not None else d
                    c = topk_(v, topk)
                    if err is not None:
                        err[jt] = v - c
                else:
                    c = d
                w = T.as_tensor((1.0 + (ver - ver0[js])) ** (-stale_a), dtype=T.float32, device=dev)[:, None]
                if agg == 'plain':
                    x_new = x + (w * c).sum(0) / C
                else:
                    gap_ = T.as_tensor(since[js], dtype=T.float32, device=dev)[:, None]
                    x_new = agg_step(x, js, jt, c / gap_, r - last_cloud)
                last_cloud = r
                ver += 1
                uploads += len(js)
                if is_mtgc:
                    held = x0[jt] + c if method == 'mtgc_recv' else Xe[jt]
                    gap = T.as_tensor(since[js], dtype=T.float32, device=dev)[:, None]
                    Y[jt] += (held - x_new) / (K * lr * gap)
                    if method == 'mtgc_rc':
                        Y[jt] -= Y.mean(0)
                    zero_z(jt)
                Xe[jt] = x_new
                x0[jt] = x_new
                since[js] = 0
                ver0[js] = ver
                x = x_new

            if r % eval_every == 0 or r == R:
                loss, acc = trainer.evaluate(x)
                yb = 0.0
                if is_mtgc:
                    yb = float(Y.mean(0).norm() / (Y.norm(dim=1).mean() + 1e-12))
                hist['acc'].append(float(acc)); hist['loss'].append(float(loss)); hist['round'].append(r)
                hist['uploads'].append(uploads); hist['ybias'].append(round(yb, 5))
                hist['time'].append(round(time.time() - t0, 1))
                log('[%s|%s] edge round %4d/%d  acc %.4f  loss %.4f  uploads %4d  ybias %.3f  %6.0fs'
                    % (method, contact, r, R, acc, loss, uploads, yb, time.time() - t0))
                if not np.isfinite(loss):
                    log('loss is not finite -> stopping this run')
                    break
    hist['final_params'] = x.detach().cpu().numpy()
    return hist


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--method', default='mtgc', choices=METHODS)
    p.add_argument('--contact', default='sync', choices=['sync', 'stagger', 'hetero', 'random'])
    p.add_argument('--periods', default='5,10,40', help='contact periods used cyclically by --contact hetero')
    p.add_argument('--topk', type=float, default=1.0, help='fraction of coordinates an edge uploads (1 = everything)')
    p.add_argument('--ef', action='store_true', help='error feedback at the edge for the Top-K upload')
    p.add_argument('--stale_a', type=float, default=0.0, help='cloud weight (1+staleness)^-a ; 0 = no weighting')
    p.add_argument('--agg', default='plain', choices=['plain', 'ca2fl', 'mifa'],
                   help='how the cloud folds in arriving updates (hfedavg and mtgc_x only)')
    p.add_argument('--dataset', default='CIFAR10')
    p.add_argument('--model', default=None)
    p.add_argument('--num_cells', type=int, default=10)
    p.add_argument('--num_client_per', type=int, default=10)
    p.add_argument('--E', type=int, default=10, help='nominal contact period in edge rounds')
    p.add_argument('--rounds', type=int, default=500, help='total edge rounds')
    p.add_argument('--eval_every', type=int, default=None, help='defaults to --E')
    p.add_argument('--epoch', type=int, default=2)
    p.add_argument('--rule', default='noniid')
    p.add_argument('--rule_arg', type=float, default=0.1)
    p.add_argument('--lr', type=float, default=0.1)
    p.add_argument('--batch_size', type=int, default=50)
    p.add_argument('--weight_decay', type=float, default=1e-3)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--data_on_gpu', default='auto', choices=['auto', 'yes', 'no'])
    p.add_argument('--chunk', type=int, default=50)
    p.add_argument('--lean', default='auto', choices=['auto', 'yes', 'no'],
                   help='train one edge at a time (auto: models above 2M parameters)')
    p.add_argument('--z_cpu', default='auto', choices=['auto', 'yes', 'no'],
                   help='keep client-edge corrections in CPU memory (auto: only if the GPU is too small)')
    p.add_argument('--out_dir', default='results_contact')
    p.add_argument('--tag', required=True)
    p.add_argument('--overwrite', action='store_true')
    return p.parse_args(argv)


def plan_memory(a, trainer, n_client):
    """-> (lean, z_cpu). Lean path for large models; Z on the CPU when the GPU cannot hold it plus the working set.
    May also lower trainer.chunk. Rough byte counts per float32 vector of n_par entries, conservative."""
    npar, C = trainer.n_par, a.num_cells
    m = n_client // C
    lean = a.lean == 'yes' or (a.lean == 'auto' and npar > 2_000_000)
    if not lean:
        return False, False
    z_cpu = a.z_cpu == 'yes'
    is_mtgc = a.method != 'hfedavg'
    if trainer.dev.type == 'cuda':
        free = torch.cuda.mem_get_info()[0] - 0.8 * 2 ** 30          # activations, workspace, fragmentation
        vec = 4.0 * npar
        work = lambda ch: vec * (5 * C + 1 + 3 * m + 7 * min(ch, m))
        if a.z_cpu == 'auto' and is_mtgc:
            z_cpu = vec * n_client + work(trainer.chunk) > 0.9 * free
        while trainer.chunk > 1 and work(trainer.chunk) + (0 if (z_cpu or not is_mtgc) else vec * n_client) > 0.9 * free:
            trainer.chunk = max(1, trainer.chunk // 2)
        torch.backends.cudnn.benchmark = True                       # fixed shapes per edge: autotune convs once
        print('lean path: one edge at a time | Z on %s | chunk %d | free GPU memory before training %.1f GB'
              % ('CPU' if (z_cpu and is_mtgc) else 'GPU', trainer.chunk, (free + 0.8 * 2 ** 30) / 2 ** 30))
    else:
        print('lean path: one edge at a time (CPU run)')
    return True, z_cpu


def main(argv=None):
    a = get_args(argv)
    model_name = a.model or M.MODEL_OF[a.dataset]
    for d in ('Data', 'Output', a.out_dir):
        os.makedirs(d, exist_ok=True)
    out_path = os.path.join(a.out_dir, a.tag + '.json')
    if os.path.exists(out_path) and not a.overwrite:
        print('result exists, skipping:', out_path)
        return
    from utils_dataset import DatasetObject
    from utils_models import client_model
    n_client = a.num_cells * a.num_client_per
    data_obj = DatasetObject(dataset=a.dataset, n_client=n_client, num_cells=a.num_cells, rule=a.rule,
                             unbalanced_sgm=0, rule_arg=a.rule_arg)
    meta = os.path.join('Data', data_obj.name, 'mobile_meta.json')
    if os.path.exists(meta) and json.load(open(meta))['num_cells'] != a.num_cells:
        sys.exit('Data/%s was partitioned for another num_cells. Delete that folder (and Output/%s) first.'
                 % (data_obj.name, data_obj.name))
    from extra_models import make_model                     # repo models + cnn_gn / cnn_gn100
    model_func = lambda: make_model(model_name)
    init_model = model_func()
    init_path = 'Output/%s/%s_init_mdl.pt' % (data_obj.name, model_name)
    if os.path.exists(init_path):                            # same initial model as every earlier run
        init_model.load_state_dict(torch.load(init_path, map_location='cpu'))
    else:
        os.makedirs(os.path.dirname(init_path), exist_ok=True)
        torch.save(init_model.state_dict(), init_path)

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    n_data = np.concatenate([np.asarray(y).reshape(-1) for y in data_obj.clnt_y]).shape[0] / n_client
    n_minibatch = int(a.epoch * np.ceil(n_data / a.batch_size))
    trainer = M.FastTrainer(data_obj, model_func, a.batch_size, n_minibatch, a.weight_decay,
                            data_on_gpu=a.data_on_gpu, chunk=a.chunk)
    if not trainer.batched_ok:
        sys.exit('contact_hfl.py needs equal client data sizes and a model without BatchNorm buffers')
    print('device:', trainer.dev, '| parameters:', trainer.n_par, '| local steps per edge round:', n_minibatch)
    lean, z_cpu = plan_memory(a, trainer, n_client)
    init_vec = torch.nn.utils.parameters_to_vector(list(init_model.parameters())).detach().cpu().numpy()
    periods = [int(s) for s in a.periods.split(',')]
    hist = train_contact(trainer, init_vec, n_client, a.num_cells, a.method, a.lr, a.rounds, a.E,
                         contact=a.contact, periods=periods, topk=a.topk, ef=a.ef, stale_a=a.stale_a, agg=a.agg,
                         eval_every=a.eval_every, seed=a.seed, lean=lean, z_cpu=z_cpu)
    hist.pop('final_params')
    if torch.cuda.is_available():
        hist['peak_gpu_gb'] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
        print('peak GPU memory allocated: %.2f GB' % hist['peak_gpu_gb'])
    json.dump(dict(config=vars(a), tag=a.tag, n_minibatch=n_minibatch, **hist), open(out_path, 'w'))
    print('saved', out_path)


if __name__ == '__main__':
    main()
