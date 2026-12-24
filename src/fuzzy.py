"""Fuzzy and neuro-fuzzy baselines: Wang-Mendel, FCM-TSK, DENFIS, eTS, HTSK trained by minibatch gradient descent."""
import engine as _m
globals().update({k: v for k, v in vars(_m).items() if not k.startswith('__')})   # every name of engine.py, private helpers included

FZ_SEED    = 0

FZ_GRID = {
    'Wang-Mendel':     [dict(M=M) for M in (3, 5, 7, 9)],
    'FCM-TSK':         [dict(c=c, lam=l) for c in (4, 8, 16) for l in (1e-3, 1e-1, 10.0)],
    'DENFIS':          [dict(dthr=d) for d in (0.08, 0.12, 0.18, 0.27)],
    'eTS':             [dict(r=r) for r in (0.2, 0.35, 0.5)],
    'HTSK-MBGD':       [dict(R=R) for R in (16, 32)],
    'Chen FTS':        [dict(npart=n) for n in (7, 10, 20, 35, 50)],
    'Weighted HO-FTS': [dict(npart=n, order=o) for n in (7, 10, 20, 35, 50) for o in (1, 2, 3)],
}

FZ_MAX_RULES = 300          # DENFIS / eTS configurations that grow more rules than this are skipped

HTSK_EPOCHS, HTSK_PATIENCE, HTSK_BATCH, HTSK_LR, HTSK_L2, HTSK_DROP = (100, 10, 64, 0.01, 1e-4, 0.5) if not SMOKE else (5, 2, 64, 0.01, 1e-4, 0.5)

def fz_t(a):
    return torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float64, device=device)


def _ridge(X, Y, lam, w=None):
    # (weighted) ridge least squares, no penalty on the first column (bias); X: n × p, Y: n × H
    X, Y = fz_t(X), fz_t(Y)
    if w is not None:
        sw = fz_t(w).sqrt()[:, None]; X, Y = X * sw, Y * sw
    p = X.shape[1]
    Pen = lam * torch.eye(p, dtype=X.dtype, device=X.device); Pen[0, 0] = 1e-10
    return torch.linalg.solve(X.T @ X + Pen, X.T @ Y).cpu().numpy()


def _tri_partition(M, lo=0.0, hi=1.0):
    return np.linspace(lo, hi, M)


def _tri_mu(v, cen):
    # Ruspini triangular partition with centres cen (uniform); v: any shape → v.shape + (M,)
    M = len(cen); h = cen[1] - cen[0]
    pos = np.clip((v - cen[0]) / h, 0, M - 1)
    i = np.clip(np.floor(pos).astype(int), 0, M - 2); fr = pos - i
    out = np.zeros(v.shape + (M,))
    np.put_along_axis(out, i[..., None], (1 - fr)[..., None], -1)
    np.put_along_axis(out, (i + 1)[..., None], np.take_along_axis(out, (i + 1)[..., None], -1) + fr[..., None], -1)
    return out


# ---------------- Wang-Mendel (1992) ----------------
class WangMendel:
    def fit(self, X, Y, M):
        self.cen = _tri_partition(M)
        mx = _tri_mu(X, self.cen)                              # n × L × M
        ix = mx.argmax(-1); dx = np.prod(mx.max(-1), 1)        # antecedent of the sample's rule, its degree
        my = _tri_mu(Y, self.cen)                              # n × H × M
        iy = my.argmax(-1); dy = my.max(-1)
        keys, inv = np.unique(ix, axis=0, return_inverse=True)
        inv = inv.ravel()
        cons = np.zeros((len(keys), Y.shape[1]))
        for j in range(Y.shape[1]):                            # conflicting rules: keep the one of highest degree
            deg = dx * dy[:, j]
            order = np.lexsort((-deg, inv))
            first = order[np.r_[True, inv[order][1:] != inv[order][:-1]]]
            cons[inv[first], j] = self.cen[iy[first, j]]
        self.R, self.cons, self.L = keys, cons, X.shape[1]
        return self

    def predict(self, X, chunk=16):
        out = np.zeros((len(X), self.cons.shape[1])); self._fired = []
        R = torch.as_tensor(self.R, device=device)
        Rf = R.double()
        cons = fz_t(self.cons)
        ar = torch.arange(self.L, device=device)
        for i in range(0, len(X), chunk):
            mx = fz_t(_tri_mu(X[i:i + chunk], self.cen))         # c × L × M
            lg = torch.log(mx.clamp_min(1e-300))
            f = torch.exp(lg[:, ar[None, :], R].sum(-1))       # c × nr firing strengths (product t-norm)
            s = f.sum(1, keepdim=True)
            pred = (f @ cons) / s.clamp_min(1e-300)
            dead = (s[:, 0] <= 0)
            if dead.any():                                     # no rule fires: the rule with the nearest antecedent
                ix = mx[dead].argmax(-1).double()
                nn_ = torch.cdist(ix, Rf, p=1).argmin(1)
                pred[dead] = cons[nn_]
            out[i:i + chunk] = pred.cpu().numpy()
            self._fired.append(float((f > 0).sum(1).double().mean()))
        return out

    def cost(self):
        nr, L = len(self.R), self.L
        return dict(rules=nr, fired=float(np.mean(self._fired)) if getattr(self, '_fired', None) else float('nan'),
                    mac=float(nr * L + 2 * nr))


# ---------------- FCM-TSK ----------------
def _fcm(X, c, m=2.0, iters=100, seed=FZ_SEED):
    Z = fz_t(X)
    cen, _ = TraceAF.kmeans(Z, c, seed=seed)
    for _ in range(iters):
        D2 = torch.cdist(Z, cen) ** 2 + 1e-12
        U = 1.0 / (D2 ** (1 / (m - 1)))
        U = U / U.sum(1, keepdim=True)
        Um = U ** m
        new = (Um.T @ Z) / Um.sum(0)[:, None]
        if torch.max(torch.abs(new - cen)) < 1e-6:
            cen = new; break
        cen = new
    D2 = torch.cdist(Z, cen) ** 2 + 1e-12
    U = 1.0 / (D2 ** (1 / (m - 1))); U = U / U.sum(1, keepdim=True); Um = U ** m
    sig2 = (Um.T @ (Z ** 2) - 2 * cen * (Um.T @ Z) + cen ** 2 * Um.sum(0)[:, None]) / Um.sum(0)[:, None]
    return cen, sig2.clamp_min(1e-4)


def _tsk_design(Xt, cen, sig2, htsk=False):
    lg = -((Xt[:, None, :] - cen[None]) ** 2 / (2 * sig2[None])).sum(-1)       # n × c log firing (product of Gaussians)
    if htsk:
        lg = lg / Xt.shape[1]
    phi = torch.softmax(lg, 1)
    X1 = torch.cat([torch.ones(len(Xt), 1, dtype=Xt.dtype, device=Xt.device), Xt], 1)
    return (phi[:, :, None] * X1[:, None, :]).reshape(len(Xt), -1), phi


class FCMTSK:
    def fit(self, X, Y, c, lam):
        c = max(2, min(c, len(X) // 4))
        self.cen, self.sig2 = _fcm(X, c)
        P, _ = _tsk_design(fz_t(X), self.cen, self.sig2)
        self.th = _ridge(P.cpu().numpy(), Y, lam); self.c, self.L = c, X.shape[1]
        return self

    def predict(self, X):
        P, _ = _tsk_design(fz_t(X), self.cen, self.sig2)
        return P.cpu().numpy() @ self.th

    def cost(self):
        c, L = self.c, self.L
        return dict(rules=c, fired=float(c), mac=float(c * 2 * L + c + c * (L + 1)))


# ---------------- DENFIS (offline: ECM + weighted least squares) ----------------
def _ecm(X, dthr, max_rules):
    L = X.shape[1]; sq = np.sqrt(L)
    C = [X[0].copy()]; Rr = [0.0]
    for x in X[1:]:
        Ca = np.asarray(C); d = np.linalg.norm(Ca - x, axis=1) / sq
        if (d <= np.asarray(Rr)).any():
            continue
        s = d + np.asarray(Rr); a = int(s.argmin())
        if s[a] > 2 * dthr:
            C.append(x.copy()); Rr.append(0.0)
            if len(C) > max_rules:
                return None, None
        else:
            r_new = s[a] / 2
            C[a] = x + (C[a] - x) * (r_new / max(d[a], 1e-12)); Rr[a] = r_new
    return np.asarray(C), np.asarray(Rr)


class DENFIS:
    m = 3

    def fit(self, X, Y, dthr):
        C, _ = _ecm(X, dthr, FZ_MAX_RULES)
        if C is None:
            raise ValueError('too many rules')
        self.C, self.dthr, self.L = C, dthr, X.shape[1]
        Xt, Ct = fz_t(X), fz_t(C)
        D = torch.cdist(Xt, Ct) / np.sqrt(self.L)                       # n × c RMS distances
        W = torch.exp(-D ** 2 / (2 * dthr ** 2))                        # sample weights of each local model
        X1 = torch.cat([torch.ones(len(Xt), 1, dtype=Xt.dtype, device=Xt.device), Xt], 1)
        Yt = fz_t(Y)
        p = X1.shape[1]; ths = []
        for b in range(0, W.shape[1], 16):                              # clusters in blocks: bounded memory
            XW = W[:, b:b + 16].T[:, :, None] * X1[None]                 # cb × n × p
            A = XW.transpose(1, 2) @ X1 + 1e-6 * torch.eye(p, dtype=Xt.dtype, device=Xt.device)
            ths.append(torch.linalg.solve(A, XW.transpose(1, 2) @ Yt))
        self.th = torch.cat(ths, 0)                                     # c × p × H
        return self

    def predict(self, X):
        Xt, Ct = fz_t(X), fz_t(self.C)
        m = min(self.m, len(self.C))
        D = torch.cdist(Xt, Ct) / np.sqrt(self.L)
        _, idx = D.topk(m, dim=1, largest=False)
        width = 2.0 * self.dthr                                         # triangular sets of half-width 2 Dthr per input
        diff = (Xt[:, None, :] - Ct[idx]).abs()                         # n × m × L
        lg = torch.log((1 - diff / width).clamp_min(0) + 1e-300).sum(-1)
        f = torch.exp(lg - lg.max(1, keepdim=True).values)              # relative firing (scale-free)
        f = torch.where(torch.isfinite(f), f, torch.zeros_like(f))
        dead = lg.max(1).values < -600                                  # nothing fires: the nearest rule alone
        f[dead] = 0.0; f[dead, 0] = 1.0
        f = f / f.sum(1, keepdim=True)
        X1 = torch.cat([torch.ones(len(Xt), 1, dtype=Xt.dtype, device=Xt.device), Xt], 1)
        loc = torch.einsum('ni,nmih->nmh', X1, self.th[idx])
        return (f[:, :, None] * loc).sum(1).cpu().numpy()

    def cost(self):
        c, L, m = len(self.C), self.L, self.m
        return dict(rules=c, fired=float(min(m, c)), mac=float(c * L + m * L + m * (L + 1)))


# ---------------- eTS (Angelov & Filev 2004) ----------------
class ETS:
    omega = 1000.0

    def fit(self, X, Y, r):
        n, L = X.shape; H = Y.shape[1]; p = L + 1
        Z = np.hstack([X, Y]); self.L, self.r = L, r
        alpha = 4.0 / (r ** 2)
        T_ = lambda a: torch.as_tensor(a, dtype=torch.float64, device=device)
        cen = T_(X[:1]).clone(); Pc = T_([1.0])
        th = torch.zeros(1, p, H, dtype=torch.float64, device=device); th[0, 0] = T_(Y[0])
        Cm = (self.omega * torch.eye(p, dtype=torch.float64, device=device))[None].clone()
        Zt, Xt, Yt = T_(Z), T_(X), T_(Y)
        X1 = torch.cat([torch.ones(n, 1, dtype=torch.float64, device=device), Xt], 1)
        sig, beta = float(Z[0] @ Z[0]), Zt[0].clone()
        for k in range(1, n):
            z, x, y, x1 = Zt[k], Xt[k], Yt[k], X1[k]
            # recursive potential of the new sample (Angelov & Filev 2004, eqs. 9-10)
            thk = float(z @ z); nu = float(z @ beta)
            Pz = k / (k * (thk + 1) + sig - 2 * nu)
            sig += thk; beta += z
            dz2 = float(((z - Zt[k - 1]) ** 2).sum())
            if k > 1:
                Pc = k * Pc / (k - 1 + Pc + Pc * dz2)
            d2 = ((cen - x) ** 2).sum(1) / L
            pmax = float(Pc.max())
            if Pz > pmax:
                dmin = float(d2.min().sqrt())
                if Pz / pmax - dmin / r >= 1:                          # replace the nearest centre
                    j = int(d2.argmin()); cen[j] = x; Pc[j] = Pz
                else:                                                   # a new rule
                    lam_ = torch.softmax(-alpha * d2, 0)
                    cen = torch.cat([cen, x[None]]); Pc = torch.cat([Pc, T_([Pz])])
                    th = torch.cat([th, torch.einsum('c,cph->ph', lam_, th)[None]])
                    Cm = torch.cat([Cm, (self.omega * torch.eye(p, dtype=torch.float64, device=device))[None]])
                    if len(cen) > FZ_MAX_RULES:
                        raise ValueError('too many rules')
                d2 = ((cen - x) ** 2).sum(1) / L
            lam_ = torch.softmax(-alpha * d2, 0)                        # normalised firing
            Cx = Cm @ x1                                                # c × p   local fuzzily weighted RLS
            den = 1 + lam_ * (Cx @ x1)
            Cm = Cm - (lam_ / den)[:, None, None] * Cx[:, :, None] * Cx[:, None, :]
            err = y[None] - torch.einsum('p,cph->ch', x1, th)
            th = th + lam_[:, None, None] * (Cm @ x1)[:, :, None] * err[:, None, :]
        self.cen, self.th, self.alpha = cen.cpu().numpy(), th.cpu().numpy(), alpha
        return self

    def predict(self, X):
        d2 = ((X[:, None, :] - self.cen[None]) ** 2).sum(-1) / self.L
        lg = -self.alpha * d2
        lam_ = np.exp(lg - lg.max(1, keepdims=True)); lam_ /= lam_.sum(1, keepdims=True)
        X1 = np.hstack([np.ones((len(X), 1)), X])
        return np.einsum('nc,ni,cih->nh', lam_, X1, self.th)

    def cost(self):
        c, L = len(self.cen), self.L
        return dict(rules=c, fired=float(c), mac=float(c * 2 * L + c + c * (L + 1)))


# ---------------- HTSK trained by MBGD with DropRule ----------------
class HTSK(nn.Module):
    def __init__(self, cen, sig2, H):
        super().__init__()
        R, L = cen.shape
        self.c = nn.Parameter(cen.float().clone())
        self.ls = nn.Parameter(0.5 * torch.log(sig2.float().clone()))
        self.W = nn.Parameter(torch.zeros(R, L + 1, H))
        self.R, self.L = R, L

    def forward(self, x, drop=0.0):
        lg = -(((x[:, None, :] - self.c[None]) ** 2) / (2 * torch.exp(2 * self.ls)[None])).mean(-1)
        if drop > 0 and self.training:
            mask = torch.rand_like(lg) < drop
            mask[mask.all(1)] = False
            lg = lg.masked_fill(mask, float('-inf'))
        phi = torch.softmax(lg, 1)
        x1 = torch.cat([torch.ones(len(x), 1, device=x.device), x], 1)
        return torch.einsum('nr,ni,rih->nh', phi, x1, self.W)


class HTSKMBGD:
    def fit(self, X, Y, R, Xva=None, Yva=None):
        torch.manual_seed(FZ_SEED)
        Xt = fz_t(X)
        R = max(2, min(R, len(X) // 4))
        cen, _ = TraceAF.kmeans(Xt, R, seed=FZ_SEED)
        sig2 = torch.ones_like(cen) * Xt.var(0, keepdim=True).clamp_min(1e-3)
        net = HTSK(cen, sig2, Y.shape[1]).to(device)
        with torch.no_grad():                                   # consequents start at their least-squares solution
            P0, _ = _tsk_design(Xt, cen, sig2, htsk=True)
            th0 = _ridge(P0.cpu().numpy(), Y, 1e-3)
            net.W.copy_(torch.as_tensor(th0.reshape(R, -1, Y.shape[1]), dtype=torch.float32, device=device))
        opt = torch.optim.Adam(net.parameters(), lr=HTSK_LR)
        Xf, Yf = Xt.float(), fz_t(Y).float()
        Xv, Yv = fz_t(Xva).float(), fz_t(Yva).float()
        best, best_state, bad = np.inf, None, 0
        g = torch.Generator(device='cpu').manual_seed(FZ_SEED)
        for ep in range(HTSK_EPOCHS):
            net.train()
            perm = torch.randperm(len(Xf), generator=g).to(device)
            for i in range(0, len(Xf), HTSK_BATCH):
                b = perm[i:i + HTSK_BATCH]
                loss = F.mse_loss(net(Xf[b], HTSK_DROP), Yf[b]) + HTSK_L2 * (net.W[:, 1:, :] ** 2).sum()
                opt.zero_grad(); loss.backward(); opt.step()
            net.eval()
            with torch.no_grad():
                v = float(F.mse_loss(net(Xv), Yv))
            if v < best - 1e-9:
                best, bad = v, 0; best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
            else:
                bad += 1
                if bad >= HTSK_PATIENCE:
                    break
        net.load_state_dict(best_state); net.eval()
        self.net, self.R, self.L, self.H = net, R, X.shape[1], Y.shape[1]
        return self

    def predict(self, X):
        with torch.no_grad():
            return self.net(fz_t(X).float()).double().cpu().numpy()

    def cost(self):
        R, L, H = self.R, self.L, self.H
        return dict(rules=R, fired=float(R), mac=float(R * 2 * L + R + R * (L + 1)))


# ---------------- fuzzy time series (Chen 1996; weighted high-order with back-off) ----------------
class FTS:
    def __init__(self, weighted):
        self.weighted = weighted

    def fit(self, series, npart, order=1):
        lo, hi = series.min(), series.max(); pad = 0.1 * (hi - lo + 1e-12)
        self.cen = _tri_partition(npart, lo - pad, hi + pad)
        lab = _tri_mu(series, self.cen).argmax(-1)
        self.order = order
        self.tab = [dict() for _ in range(order + 1)]
        for o in range(1, order + 1):
            for t in range(o, len(lab)):
                key = tuple(lab[t - o:t]); d = self.tab[o].setdefault(key, {})
                d[lab[t]] = d.get(lab[t], 0) + 1
        return self

    def _one(self, hist_lab):
        for o in range(min(self.order, len(hist_lab)), 0, -1):
            d = self.tab[o].get(tuple(hist_lab[-o:]))
            if d:
                ks = np.fromiter(d.keys(), int); ws = np.fromiter(d.values(), float)
                if not self.weighted:
                    ws = np.ones_like(ws)
                return float((self.cen[ks] * ws).sum() / ws.sum())
        return float(self.cen[hist_lab[-1]])

    def predict(self, W, h):
        # W: windows newest first; iterate h steps, feeding back the defuzzified forecast
        out = np.zeros(len(W))
        need_ = max(self.order, 1)
        for i, w in enumerate(W):
            hist = list(w[:need_][::-1])
            for _ in range(h):
                lab = list(_tri_mu(np.asarray(hist[-need_:]), self.cen).argmax(-1))
                hist.append(self._one(lab))
            out[i] = hist[-1]
        return out

    def cost(self):
        n = len(self.cen)
        return dict(rules=int(sum(len(t) for t in self.tab)), fired=1.0, mac=float(2 * n * max(self.order, 1)))


# ---------------- one (dataset, lag): every fuzzy model, every block ----------------
def _fz_fit_predict(name, cfg, Xtr, Ytr, Xva, Yva, Wsets, series_tr, hs):
    """Returns (dict h -> list of predictions for each window set in Wsets, cost)."""
    if name in ('Chen FTS', 'Weighted HO-FTS'):
        if cfg.get('order', 1) > Xtr.shape[1]:
            raise ValueError('order > lag')
        m = FTS(weighted=(name != 'Chen FTS')).fit(series_tr, cfg['npart'], cfg.get('order', 1))
        return {h: [m.predict(Ws[h], h) for Ws in Wsets] for h in hs}, m.cost()
    if name == 'Wang-Mendel':
        m = WangMendel().fit(Xtr, Ytr, cfg['M'])
    elif name == 'FCM-TSK':
        m = FCMTSK().fit(Xtr, Ytr, cfg['c'], cfg['lam'])
    elif name == 'DENFIS':
        m = DENFIS().fit(Xtr, Ytr, cfg['dthr'])
    elif name == 'eTS':
        m = ETS().fit(Xtr, Ytr, cfg['r'])
    elif name == 'HTSK-MBGD':
        m = HTSKMBGD().fit(Xtr, Ytr, cfg['R'], Xva, Yva)
    else:
        raise KeyError(name)
    out = {h: [] for h in hs}
    for Ws in Wsets:                                            # one call per window set: every horizon's windows at once
        allW = np.concatenate([Ws[h] for h in hs], 0)
        P = m.predict(allW); k = 0
        for j, h in enumerate(hs):
            out[h].append(P[k:k + len(Ws[h]), j]); k += len(Ws[h])
    return out, m.cost()
