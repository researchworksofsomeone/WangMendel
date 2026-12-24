"""TRACE-SNP-AF: sparse-firing delay rules (triangular or Gaussian sets), state rules around k-means prototypes, linear terms and
fallbacks. All consequents of one candidate come from one Cholesky factorization with exact leave-one-out errors.
SpikeAF is the binary-spike version (rate coding over T steps)."""
import common as _m
globals().update({k: v for k, v in vars(_m).items() if not k.startswith('__')})   # every name of common.py, private helpers included

AF_BASES  = {'tri': ('tri', 2, True), 'gauss_k2': ('gauss', 2, True), 'gauss_k4': ('gauss', 4, True),
             'gauss_k8': ('gauss', 8, True)}                    # (shape, fields firing per delay, state gated)

AF_GRID   = dict(M=[16, 32], max_delay_units=2048, l0=[1e-6, 1e-4, 1e-2, 1.0], ls=[1e-5, 1e-3, 1e-1, 10.0],
                 d=[5, 10], C=[32, 64], k_active=4, lst=[1e-4, 1e-2, 1.0])        # the grid of the article

AF_WIDTHS = [1.0, 2.0]                                           # Gaussian width in centre spacings (the width factor xi)

AF_TOL    = 0.01                                                 # fixed before any evaluation; never tuned

PJ_MAC, PJ_AC = 4.6, 0.9                                         # 45 nm, 32-bit float (Horowitz 2014)

class TraceAF:
    """TRACE-SNP-AF on raw windows (newest value first) and raw targets (N × H).

    fit(Wtr, Ytr, Wva, Yva, lo_hi=None) selects one candidate by the pooled leave-one-out and validation criterion; predict(W) returns N × H.
    lo_hi: (min, max) of the training part of the series (the experiments use x[:va_start]); default: from Wtr and Ytr.
    """

    LO, HI = -1.1, 1.1

    def __init__(self, grid=None, bases=None, widths=None, tol=AF_TOL, ridge_alpha=1.0, device=None,
                 dtype=torch.float64, chunk=8192, horizons=None, dual=False):
        self.G = dict(AF_GRID if grid is None else grid)
        self.B = dict(AF_BASES if bases is None else bases)
        self.widths = list(AF_WIDTHS if widths is None else widths)
        self.tol, self.ridge_alpha, self.chunk = tol, ridge_alpha, chunk
        self.dual = dual          # True: solve in the N-dimensional dual when N < p (M4: few windows, many features)
        self._binv = {}
        self.dev = device if device is not None else torch.device('cpu')
        self.dt = dtype
        self.horizons = horizons            # None: one criterion over all H columns; else a criterion per prefix H

    # ---------- receptive fields, state neurons, design, penalty, exact LOO ----------
    def T(self, a):
        return torch.tensor(np.ascontiguousarray(a), dtype=self.dt, device=self.dev)

    def fields(self, U, base, M, w):
        shape, k, _ = self.B[base]
        LO, HI = self.LO, self.HI
        h = (HI - LO) / (M - 1)
        if shape == 'tri':
            pos = (U.clamp(LO, HI) - LO) / h
            i = pos.floor().long().clamp(0, M - 2)
            fr = pos - i
            Bm = torch.zeros(U.shape + (M,), dtype=U.dtype, device=U.device)
            Bm.scatter_(-1, i[..., None], (1 - fr)[..., None])
            Bm.scatter_add_(-1, (i + 1)[..., None], fr[..., None])
            return Bm.reshape(U.shape[0], -1)
        c = torch.linspace(LO, HI, M, dtype=U.dtype, device=U.device)
        d = (U.clamp(LO, HI)[..., None] - c).abs()
        Bm = torch.exp(-d ** 2 / (2 * (w * h) ** 2))
        if k is not None:
            thr = d.kthvalue(k, dim=-1, keepdim=True).values
            Bm = Bm * (d <= thr)
        return Bm.reshape(U.shape[0], -1)

    @staticmethod
    def kmeans(Z, C, seed=0):
        g = torch.Generator(device='cpu').manual_seed(seed)
        idx = [int(torch.randint(len(Z), (1,), generator=g))]
        dmin = ((Z - Z[idx[0]]) ** 2).sum(1)
        for _ in range(C - 1):
            j = int(torch.multinomial((dmin / dmin.sum()).cpu(), 1, generator=g)); idx.append(j)
            dmin = torch.minimum(dmin, ((Z - Z[j]) ** 2).sum(1))
        cen = Z[idx].clone()
        for _ in range(20):
            lab = torch.cdist(Z, cen).argmin(1)
            cnt = torch.bincount(lab, minlength=C).to(Z.dtype)
            s_ = torch.zeros_like(cen).index_add_(0, lab, Z)
            keep = cnt > 0
            cen[keep] = s_[keep] / cnt[keep, None]
        nn_d = torch.cdist(cen, cen) + torch.eye(C, dtype=Z.dtype, device=Z.device) * 1e9
        return cen, float(nn_d.min(1).values.median() ** 2)

    def state_feats(self, U, st, gated):
        cen, s2, d, off = st
        Z = U[:, off:off + d]
        D2 = torch.cdist(Z, cen) ** 2
        if gated:
            val, idx = D2.topk(self.G['k_active'], dim=1, largest=False)
            g = torch.exp(-val / (2 * s2)); g = g / g.sum(1, keepdim=True)
            Mu = torch.zeros_like(D2).scatter_(1, idx, g)
        else:
            Mu = torch.softmax(-D2 / (2 * s2), dim=1)
        Z1 = torch.cat([torch.ones(len(U), 1, dtype=U.dtype, device=U.device), Z], 1)
        return (Mu[:, :, None] * Z1[:, None, :]).reshape(len(U), -1)

    def design(self, U, base, M=None, w=None, st=None):
        parts = [torch.ones(len(U), 1, dtype=U.dtype, device=U.device), U]
        if M:
            parts.append(self.fields(U, base, M, w))
        if st is not None:
            parts.append(self.state_feats(U, st, self.B[base][2]))
        return torch.cat(parts, 1)

    def penalty(self, L, M, l0, ls, n_state=0, lst=0.0):
        if self.dual:                       # lazy: the dual solver needs only the block structure
            stub = torch.empty(0, dtype=self.dt, device=self.dev)
            stub._spec = (L, M or 0, l0, ls, n_state, (lst if (n_state and lst > l0) else l0))
            stub._args = (L, M, l0, ls, n_state, lst)
            return stub
        return self._penalty_dense(L, M, l0, ls, n_state, lst)

    def _penalty_dense(self, L, M, l0, ls, n_state=0, lst=0.0):
        nd = L * M if M else 0
        p = 1 + L + nd + n_state
        P = torch.zeros(p, p, dtype=self.dt, device=self.dev)
        P[1:, 1:] += l0 * torch.eye(p - 1, dtype=self.dt, device=self.dev)
        if M and ls > 0:
            D = torch.zeros(M - 2, M, dtype=self.dt, device=self.dev)
            for j in range(M - 2):
                D[j, j], D[j, j + 1], D[j, j + 2] = 1, -2, 1
            DD = ls * (D.T @ D)
            for k in range(L):
                a0 = 1 + L + k * M
                P[a0:a0 + M, a0:a0 + M] += DD
        if n_state and lst > l0:
            a0 = 1 + L + nd
            P[a0:, a0:] += (lst - l0) * torch.eye(n_state, dtype=self.dt, device=self.dev)
        P[0, 0] = 1e-10
        P._spec = (L, M or 0, l0, ls, n_state, (lst if (n_state and lst > l0) else l0))
        return P

    def _pinv_apply(self, X, spec):
        # X (N × (p-1)) @ P~^{-1}, P~ = P without the intercept: diagonal on the linear and state parts, the same
        # M × M block (l0 I + ls D'D) for every delay's fields — so the inverse costs one M × M inversion.
        L, M, l0, ls, n_state, lst_eff = spec
        out = X.clone()
        out[:, :L] /= l0
        if M:
            key = (M, l0, ls)
            if key not in self._binv:
                D = torch.zeros(M - 2, M, dtype=self.dt, device=self.dev)
                for j in range(M - 2):
                    D[j, j], D[j, j + 1], D[j, j + 2] = 1, -2, 1
                Bk = l0 * torch.eye(M, dtype=self.dt, device=self.dev) + (ls * (D.T @ D) if ls > 0 else 0)
                self._binv[key] = torch.linalg.inv(Bk)
            n = len(X)
            out[:, L:L + L * M] = (X[:, L:L + L * M].reshape(n, L, M) @ self._binv[key]).reshape(n, L * M)
        if n_state:
            out[:, L + L * M:] /= lst_eff
        return out

    def _fit_loo_dual(self, Ptr, R, Pen):
        # Exact ridge with an unpenalised intercept (the primal uses 1e-10, a difference of O(1e-10)), solved through
        # the N × N kernel K = Xc P~^{-1} Xc' of the column-centred design; LOO from the hat diagonal 1/N + [K(K+NI)^{-1}]_ii.
        N = len(Ptr)
        X = Ptr[:, 1:]; mu = X.mean(0, keepdim=True); Xc = X - mu
        rbar = R.mean(0, keepdim=True); Rc = R - rbar
        XP = self._pinv_apply(Xc, Pen._spec)                     # Xc P~^{-1}
        K = XP @ Xc.T
        Lc = torch.linalg.cholesky(K + N * torch.eye(N, dtype=self.dt, device=self.dev))
        alpha = torch.cholesky_solve(Rc, Lc)
        th_t = XP.T @ alpha                                      # P~^{-1} Xc' alpha
        b = rbar - mu @ th_t
        th = torch.cat([b, th_t], 0)
        S = torch.cholesky_inverse(Lc)
        hd = (1.0 / N + (K * S).sum(1)).clamp(max=1 - 1e-6)
        loo = (Rc - K @ alpha) / (1 - hd)[:, None]
        return th, loo

    def fit_loo(self, Ptr, R, Pen, gram=None, want_loo=True):
        # gram = Ptr.T @ Ptr / N (computed once per design)
        N = len(Ptr)
        if self.dual and N < Ptr.shape[1] and hasattr(Pen, '_spec'):
            th, loo = self._fit_loo_dual(Ptr, R, Pen)
            return (th, None) if not want_loo else (th, loo)
        if hasattr(Pen, '_args'):
            Pen = self._penalty_dense(*Pen._args)
        A = (Ptr.T @ Ptr / N if gram is None else gram) + Pen
        Lc = torch.linalg.cholesky(A)
        th = torch.cholesky_solve(Ptr.T @ R / N, Lc)
        if not want_loo:
            return th, None
        loo = []
        for i in range(0, N, self.chunk):
            P = Ptr[i:i + self.chunk]
            V = torch.linalg.solve_triangular(Lc, P.T, upper=False)
            hd = ((V ** 2).sum(0) / N).clamp(max=1 - 1e-6)
            loo.append((R[i:i + self.chunk] - P @ th) / (1 - hd)[:, None])
        return th, torch.cat(loo)

    # ---------- criterion (RMSE of [LOO residuals on training rows, validation errors]) ----------
    def _crit(self, loo_raw, e_va):
        # loo_raw: N×H, e_va: Nv×H (raw units; numpy or torch) → {H_prefix: RMSE}; 'all' = every column.
        # Column sums of squares on the device, then prefix sums: one small transfer per candidate.
        tt = lambda a: a if torch.is_tensor(a) else self.T(a)
        a, b = tt(loo_raw), tt(e_va)
        cs = torch.cumsum((a * a).sum(0) + (b * b).sum(0), 0).cpu().numpy()
        n, H = a.shape[0] + b.shape[0], a.shape[1]
        return {Hk: float(np.sqrt(cs[(H if Hk == 'all' else Hk) - 1] / (n * (H if Hk == 'all' else Hk))))
                for Hk in (self.horizons or ['all'])}

    def n_fire(self, c, L):
        if c['basis'] == 'fallback':
            return 0.0
        n = float(L * self.B[c['basis']][1])
        if 'C' in c['cfg'] and np.isfinite(c['cfg'].get('C', np.nan)):
            n += self.G['k_active']
        return n

    def n_total(self, c, L):
        if c['basis'] == 'fallback':
            return 0.0
        tot = float(L * c['cfg']['M'])
        if 'C' in c['cfg'] and np.isfinite(c['cfg'].get('C', np.nan)):
            tot += c['cfg']['C']
        return tot

    def ops(self, c, L, H=None):
        # MAC and AC of one forecast of all H outputs (H readouts share the fired features)
        H = self.H if H is None else H
        if c['basis'] == 'fallback':
            mac = {'persistence': 0.0, 'window-mean': 0.0, 'ridge': float(L * H)}.get(c['fam'], float(L * H))
            return mac, (float(L) if c['fam'] == 'window-mean' else 0.0)
        shape, k, _ = self.B[c['basis']]
        mac = 2.0 * L + (L + k * L) * H + (k * L if shape == 'gauss' else 0.0)
        ac = (float(L) if c['cfg']['anchor'] == 'mean' else 0.0) + (float(L) if c['cfg']['enc'] == 'dif' else 0.0)
        if 'C' in c['cfg'] and np.isfinite(c['cfg'].get('C', np.nan)):
            d, C, ka = float(c['cfg']['d']), float(c['cfg']['C']), float(self.G['k_active'])
            mac += C * d + ka + ka * (d + 1) * H
        return mac, ac

    # ---------- fit: enumerate every candidate , keep (cfg, criterion) only ----------
    def fit(self, Wtr, Ytr, Wva, Yva, lo_hi=None):
        Wtr, Wva = np.asarray(Wtr, float), np.asarray(Wva, float)
        Ytr = np.asarray(Ytr, float).reshape(len(Wtr), -1)
        Yva = np.asarray(Yva, float).reshape(len(Wva), -1)
        N, L = Wtr.shape
        self.L, self.H = L, Ytr.shape[1]
        G = self.G
        if lo_hi is None:
            lo_hi = (min(Wtr.min(), Ytr.min()), max(Wtr.max(), Ytr.max()))
        a, b = float(lo_hi[0]), float(lo_hi[1])
        sc = 2.0 / max(b - a, 1e-12)
        self.a, self.sc = a, sc
        s = lambda v: sc * (v - a) - 1
        self.s = s
        anc_raw = {'last': lambda Wr: Wr[:, 0], 'mean': lambda Wr: Wr.mean(1)}
        self.anc_raw = anc_raw
        dd = (Wtr[:, 1:] - Wtr[:, :1]) if L > 1 else np.zeros((N, 1))
        scd = 1.0 / max(float(np.abs(dd).max()), 1e-12)
        self.enc = {'lvl': lambda Wr: self.T(s(Wr)),
                    'dif': lambda Wr: self.T(np.column_stack([np.zeros(len(Wr)), (Wr[:, 1:] - Wr[:, :1]) * scd]) if L > 1
                                             else np.zeros((len(Wr), 1)))}
        cands = []

        Yva_t = self.T(Yva)

        def add(fam, base, cfg, loo_raw, va_pred):
            e_va = (Yva_t - va_pred) if torch.is_tensor(va_pred) else (Yva - va_pred)
            cands.append({'fam': fam, 'basis': base, 'cfg': cfg, 'pool': self._crit(loo_raw, e_va)})

        # fallbacks: persistence, window mean, ridge AR(L) (multi-output)
        for an in ('last', 'mean'):
            ar = anc_raw[an]
            add('persistence' if an == 'last' else 'window-mean', 'fallback', {'anchor': an},
                Ytr - ar(Wtr)[:, None], np.repeat(ar(Wva)[:, None], self.H, 1))
        Z = np.column_stack([Wtr, Ytr])
        zmin, zmax = Z.min(0), Z.max(0)
        rng_ = np.where(zmax - zmin > 0, zmax - zmin, 1.0)
        scale_ = 2.0 / rng_; min_ = -1 - zmin * scale_                     # sklearn MinMaxScaler((-1, 1))
        xs, xm_ = scale_[:L], min_[:L]; ys_, ym_ = scale_[L:], min_[L:]
        Xc = Wtr * xs + xm_; yy = Ytr * ys_ + ym_
        xm, ym = Xc.mean(0), yy.mean(0); Xc0 = Xc - xm
        Ai = np.linalg.inv(Xc0.T @ Xc0 + self.ridge_alpha * np.eye(L)); wr = Ai @ Xc0.T @ (yy - ym)
        hr = 1 / len(Xc) + np.einsum('ij,jk,ik->i', Xc0, Ai, Xc0)
        self._ridge = (xs, xm_, xm, wr, ym, ys_, ym_)
        add('ridge', 'fallback', {}, ((yy - (Xc0 @ wr + ym)) / (1 - hr)[:, None]) / ys_, self._ridge_pred(Wva))
        ys = self.T(s(Ytr))
        anchors = ('last', 'mean')
        Hn = self.H
        self._states = {}
        for e in ('lvl', 'dif'):
            if e == 'dif' and L < 3:
                continue
            Utr, Uva = self.enc[e](Wtr), self.enc[e](Wva)
            Atr = torch.stack([self.T(s(anc_raw[an](Wtr))) for an in anchors], 1)          # N × 2
            Ava = torch.stack([self.T(s(anc_raw[an](Wva))) for an in anchors], 1)
            R = torch.cat([ys - Atr[:, j:j + 1] for j in range(2)], 1)                    # N × 2H (anchor-major)
            dmax = L if e == 'lvl' else L - 1
            for d in sorted({min(dmax, v) for v in G['d']}):
                for C in G['C']:
                    if C * (d + 1) > N:
                        continue
                    Zs = Utr[:, :d] if e == 'lvl' else Utr[:, 1:d + 1]
                    cen, s2 = self.kmeans(Zs, C)
                    self._states[(e, d, C)] = (cen, s2, d, 0 if e == 'lvl' else 1)
            for base in self.B:
                widths = self.widths if self.B[base][0] == 'gauss' else [None]
                fam0 = f"{base}|{e}"
                for M in G['M']:
                    if L * M > G['max_delay_units'] and M != min(G['M']):
                        continue
                    if self.B[base][1] is not None and self.B[base][1] >= M:
                        continue
                    for w in widths:
                        Ptr, Pva = self.design(Utr, base, M, w), self.design(Uva, base, M, w)
                        gram = Ptr.T @ Ptr / len(Ptr)
                        for l0 in G['l0']:
                            for ls in G['ls']:
                                th, loo = self.fit_loo(Ptr, R, self.penalty(L, M, l0, ls), gram)
                                pv = Pva @ th
                                for j, an in enumerate(anchors):
                                    pvj = (pv[:, j * Hn:(j + 1) * Hn] + Ava[:, j:j + 1] + 1) / sc + a
                                    add(f"{an}|{fam0}|delay", base, {'anchor': an, 'enc': e, 'M': M, 'w': w, 'l0': l0, 'ls': ls},
                                        loo[:, j * Hn:(j + 1) * Hn] / sc, pvj)
                        del Ptr, Pva, gram
                for j, an in enumerate(anchors):
                    pool = [c for c in cands if c['fam'] == f"{an}|{fam0}|delay"]
                    if not pool:
                        continue
                    best = min(pool, key=lambda c: self._key(c))['cfg']
                    M, w, l0, ls = best['M'], best['w'], best['l0'], best['ls']
                    for (e_, d, C), st in self._states.items():
                        if e_ != e:
                            continue
                        Ptr, Pva = self.design(Utr, base, M, w, st), self.design(Uva, base, M, w, st)
                        gram = Ptr.T @ Ptr / len(Ptr)
                        Rj = R[:, j * Hn:(j + 1) * Hn]
                        for lst in G['lst']:
                            th, loo = self.fit_loo(Ptr, Rj, self.penalty(L, M, l0, ls, C * (d + 1), max(lst, l0)), gram)
                            pv = ((Ava[:, j:j + 1] + Pva @ th) + 1) / sc + a
                            add(f"{an}|{fam0}|delay+state", base, {'anchor': an, 'enc': e, 'M': M, 'w': w, 'l0': l0,
                                                                   'ls': ls, 'd': d, 'C': C, 'lst': lst},
                                loo / sc, pv)
                        del Ptr, Pva, gram
        self.cands = cands
        self.chosen = {Hk: self._choose(cands, Hk) for Hk in (self.horizons or ['all'])}
        self._Wtr, self._Ytr = Wtr, Ytr
        self._models = {}
        for Hk, c in self.chosen.items():
            self._models[Hk] = self._refit(c)
        return self

    def _key(self, c, Hk=None):
        return c['pool'][(self.horizons or ['all'])[-1] if Hk is None else Hk]

    def _choose(self, cands, Hk):
        best = min(cands, key=lambda c: c['pool'][Hk])
        if best['basis'] == 'fallback':
            return best
        ok = [c for c in cands if c['basis'] != 'fallback' and c['pool'][Hk] <= (1 + self.tol) * best['pool'][Hk]]
        return min(ok, key=lambda c: (self.n_fire(c, self.L), c['pool'][Hk]))

    def _ridge_pred(self, Wr):
        xs, xm_, xm, wr, ym, ys_, ym_ = self._ridge
        return (((Wr * xs + xm_) - xm) @ wr + ym - ym_) / ys_

    def _refit(self, c):
        # coefficients of one candidate (deterministic: the same solve as during the search)
        if c['basis'] == 'fallback':
            return None
        cfg, Wtr, Ytr = c['cfg'], self._Wtr, self._Ytr
        e, an, base, M, w = cfg['enc'], cfg['anchor'], c['basis'], cfg['M'], cfg['w']
        U = self.enc[e](Wtr)
        st = self._states[(e, cfg['d'], cfg['C'])] if 'C' in cfg else None
        P = self.design(U, base, M, w, st)
        R = self.T(self.s(Ytr)) - self.T(self.s(self.anc_raw[an](Wtr)))[:, None]
        n_state = cfg['C'] * (cfg['d'] + 1) if st is not None else 0
        Pen = self.penalty(self.L, M, cfg['l0'], cfg['ls'], n_state, max(cfg.get('lst', 0.0), cfg['l0']) if st is not None else 0.0)
        th, _ = self.fit_loo(P, R, Pen, want_loo=False)
        return {'th': th, 'st': st}

    def refit_all(self, Wall, Yall):
        """Keep every selected configuration; refit its coefficients (and state prototypes) on all windows Wall / Yall,
        e.g. training + validation once the selection is done (M4). Scaling and encodings stay those of fit()."""
        Wall = np.asarray(Wall, float); Yall = np.asarray(Yall, float).reshape(len(Wall), -1)
        self._Wtr, self._Ytr = Wall, Yall
        for key in list(self._states):
            e, d, C = key
            if C * (d + 1) > len(Wall):
                continue
            U = self.enc[e](Wall)
            Zs = U[:, :d] if e == 'lvl' else U[:, 1:d + 1]
            cen, s2 = self.kmeans(Zs, C)
            self._states[key] = (cen, s2, d, 0 if e == 'lvl' else 1)
        Z = np.column_stack([Wall, Yall]); L = Wall.shape[1]
        zmin, zmax = Z.min(0), Z.max(0)
        rng_ = np.where(zmax - zmin > 0, zmax - zmin, 1.0)
        scale_ = 2.0 / rng_; min_ = -1 - zmin * scale_
        xs, xm_, ys_, ym_ = scale_[:L], min_[:L], scale_[L:], min_[L:]
        Xc = Wall * xs + xm_; yy = Yall * ys_ + ym_
        xm, ym = Xc.mean(0), yy.mean(0); Xc0 = Xc - xm
        wr = np.linalg.solve(Xc0.T @ Xc0 + self.ridge_alpha * np.eye(L), Xc0.T @ (yy - ym))
        self._ridge = (xs, xm_, xm, wr, ym, ys_, ym_)
        self._models = {Hk: self._refit(c) for Hk, c in self.chosen.items()}
        return self

    def predict(self, Wr, Hk=None):
        Hk = (self.horizons or ['all'])[-1] if Hk is None else Hk
        c, m = self.chosen[Hk], self._models[Hk]
        Wr = np.asarray(Wr, float)
        if c['basis'] == 'fallback':
            if c['fam'] == 'ridge':
                return self._ridge_pred(Wr)
            return np.repeat(self.anc_raw[c['cfg']['anchor']](Wr)[:, None], self.H, 1)
        cfg = c['cfg']
        out = []
        for i in range(0, len(Wr), self.chunk):
            Wc = Wr[i:i + self.chunk]
            P = self.design(self.enc[cfg['enc']](Wc), c['basis'], cfg['M'], cfg['w'], m['st'])
            out.append(((self.T(self.s(self.anc_raw[cfg['anchor']](Wc)))[:, None] + P @ m['th']).cpu().numpy() + 1) / self.sc + self.a)
        return np.concatenate(out, 0)

    def summary(self, Hk=None):
        Hk = (self.horizons or ['all'])[-1] if Hk is None else Hk
        c = self.chosen[Hk]
        mac, ac = self.ops(c, self.L, None if Hk == 'all' else Hk)
        return {'field_family': c['basis'], 'family': c['fam'], 'criterion': c['pool'][Hk], 'firing_neurons': self.n_fire(c, self.L),
                'neurons': self.n_total(c, self.L), 'MAC': mac, 'AC': ac, 'pJ': PJ_MAC * mac + PJ_AC * ac, **c['cfg']}


def windows_at(x, L, origins):
    # newest value first: column k = x[o - 1 - k]
    origins = np.asarray(origins)
    return np.stack([x[origins - 1 - k] for k in range(L)], 1)


class SpikeAF(TraceAF):
    """TRACE-SNP-AF with BINARY SPIKES (rate code over spike_T time steps); everything else identical.
    Every neuron that fires emits an integer number of binary spikes in a window of spike_T steps:
      input neurons     n_k = round(spike_T * u_k)            (signed spikes; u_k in [-1, 1])
      field neurons     n_km = round(spike_T * mu_m(u_k))     (triangular: the two counts of a delay sum to spike_T)
      state neurons     n_c = round(spike_T * nu_c(z))        (zero-order Takagi-Sugeno consequent: no graded product)
    The output neurons integrate the spikes they receive (non-leaky, no threshold) and the forecast is their membrane
    potential / spike_T, so every synaptic event is one accumulate (AC). The fit is the same closed-form ridge solve on
    the spike-count features: the network is trained directly on its own spikes, without surrogate gradients."""

    def __init__(self, spike_T=8, **kw):
        super().__init__(**kw)
        self.spike_T = int(spike_T)

    def _q(self, A):
        return torch.round(A * self.spike_T) / self.spike_T

    def fields(self, U, base, M, w):
        B = super().fields(U, base, M, w)
        if self.B[base][0] == 'tri':                     # keep exactly spike_T spikes per delay
            B3 = B.reshape(U.shape[0], U.shape[1], M)
            Q = torch.round(B3 * self.spike_T)
            fix = self.spike_T - Q.sum(-1, keepdim=True)
            Q.scatter_add_(-1, B3.argmax(-1, keepdim=True), fix)
            return (Q / self.spike_T).reshape(U.shape[0], -1)
        return self._q(B)

    def state_feats(self, U, st, gated):
        cen, s2, d, off = st
        Z = U[:, off:off + d]
        D2 = torch.cdist(Z, cen) ** 2
        val, idx = D2.topk(self.G['k_active'], dim=1, largest=False)
        g = torch.exp(-val / (2 * s2)); g = g / g.sum(1, keepdim=True)
        Mu = self._q(torch.zeros_like(D2).scatter_(1, idx, g))
        Z1 = torch.zeros(len(U), d + 1, dtype=U.dtype, device=U.device); Z1[:, 0] = 1.0   # zero-order consequent
        return (Mu[:, :, None] * Z1[:, None, :]).reshape(len(U), -1)

    def design(self, U, base, M=None, w=None, st=None):
        parts = [torch.ones(len(U), 1, dtype=U.dtype, device=U.device), self._q(U)]
        if M:
            parts.append(self.fields(U, base, M, w))
        if st is not None:
            parts.append(self.state_feats(U, st, True))
        return torch.cat(parts, 1)

    def spikes(self, Wr, Hk=None):
        """Mean number of binary spikes per forecast of the chosen network on raw windows Wr (input, field, state)."""
        Hk = (self.horizons or ['all'])[-1] if Hk is None else Hk
        c, m = self.chosen[Hk], self._models[Hk]
        if c['basis'] == 'fallback':
            return {'spikes_input': 0.0, 'spikes_field': 0.0, 'spikes_state': 0.0}
        cfg = c['cfg']; U = self.enc[cfg['enc']](np.asarray(Wr, float))
        P = self.design(U, c['basis'], cfg['M'], cfg['w'], m['st'])
        L, Mf = U.shape[1], U.shape[1] * cfg['M']
        n = (P * self.spike_T).abs()
        out = {'spikes_input': float(n[:, 1:1 + L].sum(1).mean()), 'spikes_field': float(n[:, 1 + L:1 + L + Mf].sum(1).mean()),
               'spikes_state': float(n[:, 1 + L + Mf:].sum(1).mean())}
        return out

    def ops(self, c, L, H=None):
        # synaptic events of one forecast: every spike reaches the H output neurons (one AC each); the encoder
        # (locating the fields, 2L, plus k L exponentials for Gaussian fields) and the prototype search stay MACs
        H = self.H if H is None else H
        if c['basis'] == 'fallback':
            return super().ops(c, L, H)
        shape, k, _ = self.B[c['basis']]
        T_ = self.spike_T
        mac = 2.0 * L + (k * L if shape == 'gauss' else 0.0)
        ac = H * (L * T_ + (L * T_ if shape == 'tri' else k * L * T_))
        if 'C' in c['cfg'] and np.isfinite(c['cfg'].get('C', np.nan)):
            mac += float(c['cfg']['C']) * float(c['cfg']['d']); ac += H * T_
        return mac, ac
