"""Networks trained directly for every horizon: LSTM-SNP, BiLSTM-SNP, multihead TSK and a fuzzy transformer. All members of a
grid (sizes, learning rates, targets, seeds, test blocks) are trained side by side as one batch."""
import experiments as _m
globals().update({k: v for k, v in vars(_m).items() if not k.startswith('__')})   # every name of experiments.py, private helpers included

NG_SEEDS = 3

NG_STEPS, NG_BATCH, NG_EVAL, NG_PATIENCE, NG_CLIP = 1500, 128, 100, 5, 1.0

NG_ENC = ['none', 'last']                     # target = level, or change from the newest value

NG_FAMILIES = {
    'LSTM-SNP (direct)':   dict(shapes=[dict(H=8), dict(H=32)], lrs=[1e-3, 3e-3, 1e-2]),
    'BiLSTM-SNP (direct)': dict(shapes=[dict(H=8), dict(H=32)], lrs=[1e-3, 3e-3, 1e-2]),
    'MHTSK':               dict(shapes=[dict(R=2), dict(R=4), dict(R=8)], lrs=[1e-3, 1e-2]),
    'FISformer':           dict(shapes=[dict(D=32)], lrs=[1e-3]),
}

NG_MH_SUB = 5                                 # features per MHTSK head; heads cover every delay about twice

NG_FIS_LAYERS, NG_FIS_RULES, NG_FIS_TOKENS = 2, 3, 10

NG_EVAL_CHUNK = 512

# ---------------- batched parameters: every tensor has the member axis K first ----------------
def _ng_uniform(g, shape, bound):
    return (torch.rand(shape, generator=g) * 2 - 1) * bound


def ng_init(family, shape, L, nh, seed, Wtr_sample):
    """Parameters of ONE member (CPU tensors), initialized from its own seed."""
    g = torch.Generator().manual_seed(int(seed))
    P = {}
    if family in ('LSTM-SNP (direct)', 'BiLSTM-SNP (direct)'):
        H = shape['H']
        for d in (['f'] if family.startswith('LSTM') else ['f', 'b']):
            P[f'Wx_{d}'] = _ng_uniform(g, (4 * H,), np.sqrt(6.0 / (1 + 4 * H)))
            q = torch.empty(4 * H, H); torch.nn.init.orthogonal_(q, generator=g)
            P[f'Wu_{d}'] = q.t().contiguous()
            b = torch.zeros(4 * H); b[H:2 * H] = 1.0
            P[f'b_{d}'] = b
        Hin = H * (1 if family.startswith('LSTM') else 2)
        P['Wo'] = _ng_uniform(g, (Hin, nh), 1 / np.sqrt(Hin)); P['bo'] = _ng_uniform(g, (nh,), 1 / np.sqrt(Hin))
    elif family == 'MHTSK':
        R, s = shape['R'], min(L, NG_MH_SUB)
        nhd = int(min(24, max(2, int(np.ceil(2 * L / s)))))
        rng = np.random.default_rng(int(seed))
        P['idx'] = torch.tensor(np.stack([rng.choice(L, s, replace=False) for _ in range(nhd)]), dtype=torch.long)
        pick = rng.integers(0, len(Wtr_sample), size=(nhd, R))
        Ws = torch.tensor(2.0 * np.ascontiguousarray(Wtr_sample[:, ::-1]) - 1.0, dtype=torch.float32)   # as ng_forward sees it
        P['C'] = torch.stack([torch.stack([Ws[pick[hh, r]][P['idx'][hh]] for r in range(R)]) for hh in range(nhd)])
        sd = 2.0 * float(np.std(Wtr_sample)) + 1e-3
        P['logS'] = torch.full((nhd, R, s), float(np.log(sd)))
        P['Wc'] = torch.zeros(nhd, R, s + 1, nh)
    elif family == 'FISformer':
        D = shape['D']
        Ptok = ng_patch(L); N = L // Ptok
        P['We'] = _ng_uniform(g, (Ptok, D), 1 / np.sqrt(Ptok)); P['be'] = torch.zeros(D)
        P['pos'] = torch.randn(N, D, generator=g) * 0.02
        for l in range(NG_FIS_LAYERS):
            for nm in ('q', 'k', 'v', 'o'):
                P[f'W{nm}{l}'] = _ng_uniform(g, (D, D), 1 / np.sqrt(D))
            R = NG_FIS_RULES
            P[f'cq{l}'] = torch.linspace(-1, 1, R)[:, None].repeat(1, D); P[f'ck{l}'] = P[f'cq{l}'].clone()
            P[f'sq{l}'] = torch.full((R, D), float(np.log(0.5))); P[f'sk{l}'] = P[f'sq{l}'].clone()
            P[f'a{l}'] = torch.randn(R, D, generator=g) * 0.1; P[f'b{l}'] = torch.randn(R, D, generator=g) * 0.1
            P[f'c{l}'] = torch.zeros(R, D)
            P[f'g1{l}'] = torch.ones(D); P[f'h1{l}'] = torch.zeros(D)
            P[f'W1{l}'] = _ng_uniform(g, (D, 2 * D), 1 / np.sqrt(D)); P[f'b1{l}'] = torch.zeros(2 * D)
            P[f'W2{l}'] = _ng_uniform(g, (2 * D, D), 1 / np.sqrt(2 * D)); P[f'b2{l}'] = torch.zeros(D)
            P[f'g2{l}'] = torch.ones(D); P[f'h2{l}'] = torch.zeros(D)
        P['Wh'] = _ng_uniform(g, (N * D, nh), 1 / np.sqrt(N * D)); P['bh'] = torch.zeros(nh)
    return P


def ng_patch(L):
    for p in range(1, L + 1):
        if L % p == 0 and L // p <= NG_FIS_TOKENS:
            return p
    return L


def _ng_lstm_dir(P, d, X, reverse):
    # X (K, B, T) oldest -> newest; LSTM-SNP cell: gates by hard sigmoid, h = o * a, u = r * u - c * a
    K, B, T = X.shape
    Wu = P[f'Wu_{d}']; H = Wu.shape[1]
    pre = X[..., None] * P[f'Wx_{d}'][:, None, None, :] + P[f'b_{d}'][:, None, None, :]
    u = X.new_zeros(K, B, H); h = u
    hs_ = lambda v: torch.clamp(0.2 * v + 0.5, 0.0, 1.0)
    for t in (range(T - 1, -1, -1) if reverse else range(T)):
        z = pre[:, :, t] + torch.bmm(u, Wu)
        z0, z1, z2, z3 = z.chunk(4, dim=-1)
        r, c, o, a = hs_(z0), hs_(z1), hs_(z2), torch.tanh(z3)
        h, u = o * a, r * u - c * a
    return h


def _ng_ln(x, g, b):
    return F.layer_norm(x, (x.shape[-1],)) * g[:, None, None, :] + b[:, None, None, :]


def ng_forward(family, P, W):
    """W (K, B, L): scaled window, column 0 = newest value. Returns (K, B, nh) normalized targets."""
    X = 2.0 * W.flip(-1) - 1.0                              # oldest -> newest, about [-1, 1]
    if family == 'LSTM-SNP (direct)':
        h = _ng_lstm_dir(P, 'f', X, False)
        return torch.bmm(h, P['Wo']) + P['bo'][:, None, :]
    if family == 'BiLSTM-SNP (direct)':
        h = torch.cat([_ng_lstm_dir(P, 'f', X, False), _ng_lstm_dir(P, 'b', X, True)], -1)
        return torch.bmm(h, P['Wo']) + P['bo'][:, None, :]
    if family == 'MHTSK':
        idx = P['idx']                                      # (K, nhd, s)
        K, B, L = X.shape; nhd, s = idx.shape[1], idx.shape[2]
        Xs = torch.gather(X[:, :, None, :].expand(K, B, nhd, L), 3, idx[:, None].expand(K, B, nhd, s))
        d2 = (Xs[:, :, :, None, :] - P['C'][:, None]) ** 2 / (2 * torch.exp(2 * P['logS'])[:, None])
        fbar = torch.softmax(-d2.sum(-1), dim=-1)           # normalized firing per head (exact, no underflow)
        Xe = torch.cat([Xs, torch.ones_like(Xs[..., :1])], -1)
        cons = torch.einsum('kbhs,khrsn->kbhrn', Xe, P['Wc'])
        return (fbar[..., None] * cons).sum(3).mean(2)
    if family == 'FISformer':
        K, B, L = X.shape
        Ptok = P['We'].shape[1]; N = L // Ptok
        T_ = X.reshape(K, B, N, Ptok)
        x = torch.matmul(T_, P['We'][:, None]) + P['be'][:, None, None, :] + P['pos'][:, None]
        for l in range(NG_FIS_LAYERS):
            q = torch.matmul(x, P[f'Wq{l}'][:, None]); k_ = torch.matmul(x, P[f'Wk{l}'][:, None])
            v = torch.matmul(x, P[f'Wv{l}'][:, None])
            e = lambda t, c, s: torch.exp(-(t[:, :, :, None, :] - c[:, None, None]) ** 2 / (2 * torch.exp(2 * s)[:, None, None]))
            pi = e(q, P[f'cq{l}'], P[f'sq{l}']) * e(k_, P[f'ck{l}'], P[f'sk{l}'])        # (K, B, N, R, D)
            pi = pi / (pi.sum(3, keepdim=True) + 1e-6)
            cons = (P[f'a{l}'][:, None, None] * q[:, :, :, None, :] + P[f'b{l}'][:, None, None] * k_[:, :, :, None, :]
                    + P[f'c{l}'][:, None, None])
            fqk = (pi * cons).sum(3)                        # fuzzy interaction map (K, B, N, D)
            A = torch.softmax(fqk, dim=2)                   # over tokens, per feature
            o = torch.matmul(A * v, P[f'Wo{l}'][:, None])
            x = _ng_ln(x + o, P[f'g1{l}'], P[f'h1{l}'])
            ff = torch.matmul(F.gelu(torch.matmul(x, P[f'W1{l}'][:, None]) + P[f'b1{l}'][:, None, None]), P[f'W2{l}'][:, None]) \
                + P[f'b2{l}'][:, None, None]
            x = _ng_ln(x + ff, P[f'g2{l}'], P[f'h2{l}'])
        return torch.bmm(x.reshape(K, B, -1), P['Wh']) + P['bh'][:, None, :]
    raise ValueError(family)


def ng_cost(family, shape, L, nh):
    """Multiply-accumulates of one forecast and number of parameters (one member)."""
    if family.endswith('(direct)'):
        H, nd = shape['H'], (1 if family.startswith('LSTM') else 2)
        mac = nd * L * (4 * H * (H + 1)) + nd * H * nh
        par = nd * (4 * H * (H + 2)) + nd * H * nh + nh
    elif family == 'MHTSK':
        R, s = shape['R'], min(L, NG_MH_SUB); nhd = int(min(24, max(2, int(np.ceil(2 * L / s)))))
        mac = nhd * R * (2 * s + (s + 1) * nh)
        par = nhd * R * (2 * s + (s + 1) * nh)
    else:
        D, Ptok = shape['D'], ng_patch(L); N = L // Ptok; R = NG_FIS_RULES
        mac = N * Ptok * D + NG_FIS_LAYERS * N * (4 * D * D + 4 * D * D + 6 * R * D) + N * D * nh
        par = Ptok * D + D + N * D + NG_FIS_LAYERS * (4 * D * D + 7 * R * D + 4 * D * D + 7 * D) + N * D * nh + nh
    return int(mac), int(par)


class NgAdam:
    """Adam on K stacked members with a learning rate per member; a member that stopped early no longer moves."""
    def __init__(self, P, lr):
        self.P, self.lr = P, lr
        self.m = {k: torch.zeros_like(v) for k, v in P.items() if v.requires_grad}
        self.v = {k: torch.zeros_like(v) for k, v in self.m.items()}
        self.t = torch.zeros_like(lr)

    @torch.no_grad()
    def step(self, grads, active):
        self.t += active.float()
        t = self.t.clamp(min=1.0)
        a1, a2 = 1 - 0.9 ** t, 1 - 0.999 ** t
        for k, g in grads.items():
            p = self.P[k]; shp = (-1,) + (1,) * (p.dim() - 1); on = active.view(shp)
            self.m[k] = torch.where(on, 0.9 * self.m[k] + 0.1 * g, self.m[k])
            self.v[k] = torch.where(on, 0.999 * self.v[k] + 0.001 * g * g, self.v[k])
            upd = (self.lr / a1).view(shp) * self.m[k] / ((self.v[k] / a2.view(shp)).sqrt() + 1e-8)
            p.sub_(torch.where(on, upd, torch.zeros_like(upd)))


def ng_folds(D, L, hs):
    x = D['values']
    ok = lambda f, h: f['te_end'] - f['te_start'] - h + 1 >= 1 and f['te_start'] - f['va_start'] - h + 1 >= 1
    hs = [h for h in hs if all(ok(f, h) for f in D['folds'])]
    if not hs:
        return [], []
    hmax, out = max(hs), []
    for f in D['folds']:
        a_, b_ = x[:f['va_start']].min(), x[:f['va_start']].max(); sc = 1.0 / max(b_ - a_, 1e-12)
        z = ((x - a_) * sc).astype(np.float32)
        otr = np.arange(L, f['va_start'] - hmax + 1)
        if len(otr) < MIN_TRAIN_ROWS:
            continue
        ova_c = np.arange(f['va_start'], f['te_start'] - hmax + 1)
        if len(ova_c) < 2:
            ova_c = otr[-max(2, len(otr) // 10):]
        Ytr = np.stack([z[otr + h - 1] for h in hs], 1); A = z[otr - 1]
        st = {}
        for e in NG_ENC:
            Y = Ytr - (A[:, None] if e == 'last' else 0.0)
            st[e] = (Y.mean(0).astype(np.float32), (Y.std(0) + 1e-6).astype(np.float32))
        out.append(dict(f=f, a=a_, sc=sc, z=z, otr=otr, ova_c=ova_c, st=st,
                        Wsample=windows_at(z, L, otr[np.linspace(0, len(otr) - 1, min(len(otr), 2000)).astype(int)])))
    return out, hs


def ng_group(family, shape, L, hs, FL):
    """Train every (block, learning rate, target, seed) member of one shape side by side; returns predictions in
    the original scale at the origins va_start .. te_end - 1 of each block, plus the member table."""
    spec = NG_FAMILIES[family]; nh = len(hs)
    members = [(fi, lr, e, s) for fi in range(len(FL)) for lr in spec['lrs'] for e in NG_ENC for s in range(NG_SEEDS)]
    K = len(members)
    Ps = [ng_init(family, shape, L, nh, 1000 * s + 100 * spec['lrs'].index(lr) + 10 * NG_ENC.index(e) + fi, FL[fi]['Wsample'])
          for fi, lr, e, s in members]
    P = {k: torch.stack([p[k] for p in Ps]).to(device) for k in Ps[0]}
    for k, v in P.items():
        if v.dtype.is_floating_point:
            v.requires_grad_(True)
    lr = torch.tensor([m[1] for m in members], dtype=torch.float32, device=device)
    fold = [m[0] for m in members]
    Z = torch.tensor(np.stack([FL[fi]['z'] for fi in fold]), device=device)            # (K, n)
    enc = torch.tensor([1.0 if m[2] == 'last' else 0.0 for m in members], device=device)
    mu = torch.tensor(np.stack([FL[fi]['st'][e][0] for fi, _, e, _ in members]), device=device)
    sd = torch.tensor(np.stack([FL[fi]['st'][e][1] for fi, _, e, _ in members]), device=device)
    lo = torch.tensor([int(FL[fi]['otr'][0]) for fi in fold], device=device)
    span = torch.tensor([len(FL[fi]['otr']) for fi in fold], device=device)
    harr = torch.tensor(hs, device=device)
    lag = torch.arange(1, L + 1, device=device)

    def gather(idx):                                       # idx (K, B) origins -> windows, targets (normalized)
        W = torch.gather(Z, 1, (idx[:, :, None] - lag).reshape(K, -1)).reshape(K, idx.shape[1], L)
        Y = torch.gather(Z, 1, (idx[:, :, None] + harr - 1).reshape(K, -1)).reshape(K, idx.shape[1], nh)
        Y = (Y - enc[:, None, None] * W[:, :, :1] - mu[:, None]) / sd[:, None]
        return W, Y

    nv = max(len(FL[fi]['ova_c']) for fi in fold)
    Iv = torch.tensor(np.stack([np.pad(FL[fi]['ova_c'], (0, nv - len(FL[fi]['ova_c'])), mode='edge') for fi in fold]), device=device)
    Mv = torch.tensor(np.stack([np.arange(nv) < len(FL[fi]['ova_c']) for fi in fold]), dtype=torch.float32, device=device)
    Wv, Yv = gather(Iv)
    keys = [k for k, v in P.items() if v.requires_grad]
    best = {k: v.detach().clone() for k, v in P.items()}
    best_l = torch.full((K,), float('inf'), device=device); bad = torch.zeros(K, device=device)
    active = torch.ones(K, dtype=torch.bool, device=device)
    opt = NgAdam(P, lr)
    gen = torch.Generator(device=device).manual_seed(12345)
    steps = 0
    for step in range(1, NG_STEPS + 1):
        idx = lo[:, None] + (torch.rand(K, NG_BATCH, generator=gen, device=device) * span[:, None]).long()
        idx = torch.minimum(idx, (lo + span - 1)[:, None])
        Wb, Yb = gather(idx)
        lk = ((ng_forward(family, P, Wb) - Yb) ** 2).mean(dim=(1, 2))
        gr = torch.autograd.grad(lk.sum(), [P[k] for k in keys])
        tot = torch.sqrt(sum(g.reshape(K, -1).pow(2).sum(1) for g in gr))
        cf = (NG_CLIP / (tot + 1e-6)).clamp(max=1.0)
        opt.step({k: g * cf.view(-1, *([1] * (g.dim() - 1))) for k, g in zip(keys, gr)}, active)
        steps = step
        if step % NG_EVAL == 0 or step == NG_STEPS:
            with torch.no_grad():
                vl = (((ng_forward(family, P, Wv) - Yv) ** 2).mean(-1) * Mv).sum(1) / Mv.sum(1)
                imp = (vl < best_l) & active
                for k in P:
                    shp = (-1,) + (1,) * (P[k].dim() - 1)
                    best[k] = torch.where(imp.view(shp), P[k].detach(), best[k])
                best_l = torch.where(imp, vl, best_l); bad = torch.where(imp, torch.zeros_like(bad), bad + 1)
                active = active & (bad < NG_PATIENCE)
            if not bool(active.any()):
                break
    # predictions at origins va_start .. te_end - 1 of each member's block
    npd = max(FL[fi]['f']['te_end'] - FL[fi]['f']['va_start'] for fi in fold)
    Io = torch.tensor(np.stack([np.minimum(np.arange(FL[fi]['f']['va_start'], FL[fi]['f']['va_start'] + npd),
                                           FL[fi]['f']['te_end'] - 1) for fi in fold]), device=device)
    with torch.no_grad():
        W = torch.gather(Z, 1, (Io[:, :, None] - lag).reshape(K, -1)).reshape(K, npd, L)
        out = []
        for s0 in range(0, npd, NG_EVAL_CHUNK):
            out.append(ng_forward(family, best, W[:, s0:s0 + NG_EVAL_CHUNK]))
        Pn = torch.cat(out, 1)
        Pz = Pn * sd[:, None] + mu[:, None] + enc[:, None, None] * W[:, :, :1]       # (K, npd, nh), scaled units
    del P, best, opt, Z
    return Pz.cpu().numpy(), members, steps


def ng_lag(D, L, hs):
    rel = (NG_DIR, D['slug'], f"lag{L}_preds.csv"); relc = (NG_DIR, D['slug'], f"lag{L}_choices.csv")
    P_, C_ = tn_read(*rel), tn_read(*relc)
    if P_ is not None and C_ is not None:
        return P_, C_
    x = D['values']
    FL, hs = ng_folds(D, L, hs)
    P_, C_ = [], []
    if not FL:
        tn_csv(pd.DataFrame(), *rel); tn_csv(pd.DataFrame(), *relc)
        return pd.DataFrame(), pd.DataFrame()
    for family, spec in NG_FAMILIES.items():
        check_time_budget()
        best = {}                                        # (block, h) -> (val rmse, cfg, test pred scaled, mac, par)
        for shape in spec['shapes']:
            t0 = time.time()
            try:
                Pz, members, steps = ng_group(family, shape, L, hs, FL)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); print(f"  {D['name']} L={L} {family} {shape}: out of GPU memory, skipped"); continue
            dt = time.time() - t0
            mac, par = ng_cost(family, shape, L, 1)[0], ng_cost(family, shape, L, len(hs))[1]
            for fi, F_ in enumerate(FL):
                f, z = F_['f'], F_['z']; va, te, te_end = f['va_start'], f['te_start'], f['te_end']
                for lr in spec['lrs']:
                    for e in NG_ENC:
                        ks = [k for k, m in enumerate(members) if m[0] == fi and m[1] == lr and m[2] == e]
                        Pm = Pz[ks].mean(0)                     # mean of the seeds, (npd, nh)
                        for j, h in enumerate(hs):
                            ova = np.arange(va, te - h + 1); ote = np.arange(te, te_end - h + 1)
                            pv = Pm[ova - va, j]; pt = Pm[ote - va, j]
                            if not (np.all(np.isfinite(pv)) and np.all(np.isfinite(pt))):
                                continue
                            ev = float(np.sqrt(np.mean((pv - z[ova + h - 1]) ** 2)))
                            if (fi, h) not in best or ev < best[(fi, h)][0]:
                                best[(fi, h)] = (ev, dict(shape, lr=lr, target=e, steps=steps), pt, mac, par, dt)
            if device.type == 'cuda':
                torch.cuda.empty_cache()
        for (fi, h), (ev, cfg, pt, mac, par, dt) in best.items():
            F_ = FL[fi]; f = F_['f']; ote = np.arange(f['te_start'], f['te_end'] - h + 1)
            P_.append(pd.DataFrame({'dataset': D['name'], 'model': family, 'lag': L, 'h': h, 'test_fold': f['label'],
                                    'origin': ote, 'y': x[ote + h - 1], 'prev': x[ote - 1], 'ens_pred': pt / F_['sc'] + F_['a']}))
            C_.append({'dataset': D['name'], 'model': family, 'lag': L, 'h': h, 'fold': f['label'], 'val_rmse_scaled': ev,
                       'cfg': json.dumps(cfg), 'mac': mac, 'params': par, 'fit_s': dt})
    P_ = pd.concat(P_, ignore_index=True) if P_ else pd.DataFrame()
    C_ = pd.DataFrame(C_)
    tn_csv(P_, *rel); tn_csv(C_, *relc)
    return P_, C_
