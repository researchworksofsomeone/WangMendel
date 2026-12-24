"""Experiments of the article: two-stage selection with all candidates recorded (rv_A_lag), graded, 8-bit and binary-spike versions
(rv_D_lag), fuzzy, neuro-fuzzy and additive baselines with the preprocessing choices of the model (rv_EF_lag)."""
import fuzzy as _m
globals().update({k: v for k, v in vars(_m).items() if not k.startswith('__')})   # every name of fuzzy.py, private helpers included

RV_DIR, NG_DIR = 'two_stage', 'networks'          # folders under runs/
RV_MAIN = 'two-stage'                              # the reported selection rule
RV_PARTS = dict(A=True, B=False, D=True, E=True, F=True)
RV_SAVE_CANDS = True                               # leave-one-out, validation and test error of every candidate
BEST_EF = {}

RV_SEEDS = list(range(1, 10))                  # seed 0 gives the prototypes of the article

RV_DEFAULT = dict(basis='tri', anchor='last', enc='lvl', M=16, w=None, l0=1e-2, ls=1e-1, d=5, C=32, lst=1e-2)

RV_T = [4, 8, 16, 32]

RV_PRE = [('none', 'lvl'), ('last', 'lvl'), ('last', 'dif'), ('mean', 'lvl')]

RV_FZ = ['Wang-Mendel', 'FCM-TSK', 'DENFIS', 'eTS', 'HTSK-MBGD']

RV_GAM_GRID = [dict(K=K, lam=l) for K in (8, 16, 32) for l in (1e-3, 1e-1, 10.0)]

RV_EFUNN_GRID = [dict(M=M, sthr=s) for M in (3, 5, 7) for s in (0.9, 0.95)]

def rv_name(v):
    return f"AF/{v}"


class TraceAFR(TraceAF):
    """The TRACE-SNP-AF search of fit() for H = 1, extended so that every candidate is also scored on a test set.

    Selection modes share the delay stage; each mode runs the state stage on the delay configuration it would pick,
    as fit() does for the combined criterion, so the 'combined' mode reproduces fit() exactly. Test errors are recorded
    for the selection study only and never enter a choice."""

    MODES = {'combined': ('comb', True), 'val': ('val', True), 'loo': ('loo', True), 'nosmooth': ('comb', False)}

    def __init__(self, **kw):
        super().__init__(**kw)
        self._bases = list(self.B)
        self.B = dict(self.B, linear=('none', 0, True), stateonly=('none', 0, True))

    def n_total(self, c, L):
        if c['basis'] in ('linear', 'stateonly'):
            return float(L) * 0.0 + (float(c['cfg']['C']) if 'C' in c['cfg'] else 0.0)
        return super().n_total(c, L)

    def crit_of(self, c, kind):
        if kind == 'val':
            return c['va']
        if kind == 'loo':
            return c['lo']
        n, nv = self._n, self._nv
        return float(np.sqrt((c['lo'] ** 2 * n + c['va'] ** 2 * nv) / (n + nv)))

    def pick(self, pool, kind, tol=None):
        tol = self.tol if tol is None else tol
        if not pool:
            return None
        best = min(pool, key=lambda c: self.crit_of(c, kind))
        if best['basis'] == 'fallback':
            return best
        lim = (1 + tol) * self.crit_of(best, kind)
        ok = [c for c in pool if c['basis'] != 'fallback' and self.crit_of(c, kind) <= lim]
        return min(ok, key=lambda c: (self.n_fire(c, self.L), self.crit_of(c, kind)))

    def fit_r(self, Wtr, ytr, Wva, yva, Wte, yte, lo_hi):
        Wtr, Wva, Wte = (np.asarray(v, float) for v in (Wtr, Wva, Wte))
        ytr, yva, yte = (np.asarray(v, float).reshape(-1, 1) for v in (ytr, yva, yte))
        N, L = Wtr.shape
        self.L, self.H, self._n, self._nv = L, 1, N, len(Wva)
        G = self.G
        a, b = float(lo_hi[0]), float(lo_hi[1])
        sc = 2.0 / max(b - a, 1e-12)
        self.a, self.sc = a, sc
        s = lambda v: sc * (v - a) - 1
        self.s = s
        anc_raw = {'last': lambda Wr: Wr[:, 0], 'mean': lambda Wr: Wr.mean(1)}
        self.anc_raw = anc_raw
        dd = (Wtr[:, 1:] - Wtr[:, :1]) if L > 1 else np.zeros((N, 1))
        scd = 1.0 / max(float(np.abs(dd).max()), 1e-12)
        self.scd = scd
        self.enc = {'lvl': lambda Wr: self.T(s(Wr)),
                    'dif': lambda Wr: self.T(np.column_stack([np.zeros(len(Wr)), (Wr[:, 1:] - Wr[:, :1]) * scd]) if L > 1
                                             else np.zeros((len(Wr), 1)))}
        yva_t, yte_t = self.T(yva), self.T(yte)
        cands = []

        def add(fam, base, cfg, loo_raw, pva, pte, modes, stage):
            pva = pva if torch.is_tensor(pva) else self.T(pva)
            pte = pte if torch.is_tensor(pte) else self.T(pte)
            lr = loo_raw if torch.is_tensor(loo_raw) else self.T(loo_raw)
            cands.append({'fam': fam, 'basis': base, 'cfg': cfg, 'stage': stage, 'modes': set(modes),
                          'lo': float(torch.sqrt((lr ** 2).mean())), 'va': float(torch.sqrt(((yva_t - pva) ** 2).mean())),
                          'te': float(torch.sqrt(((yte_t - pte) ** 2).mean())),
                          'pred': pte.reshape(-1).cpu().numpy()})

        allm = set(self.MODES) | {'stateonly', 'linear'}
        for an in ('last', 'mean'):
            ar = anc_raw[an]
            add('persistence' if an == 'last' else 'window-mean', 'fallback', {'anchor': an},
                ytr - ar(Wtr)[:, None], ar(Wva)[:, None], ar(Wte)[:, None], allm, 'fallback')
        Z = np.column_stack([Wtr, ytr])
        zmin, zmax = Z.min(0), Z.max(0)
        rng_ = np.where(zmax - zmin > 0, zmax - zmin, 1.0)
        scale_ = 2.0 / rng_; min_ = -1 - zmin * scale_
        xs, xm_ = scale_[:L], min_[:L]; ys_, ym_ = scale_[L:], min_[L:]
        Xc = Wtr * xs + xm_; yy = ytr * ys_ + ym_
        xm, ym = Xc.mean(0), yy.mean(0); Xc0 = Xc - xm
        Ai = np.linalg.inv(Xc0.T @ Xc0 + self.ridge_alpha * np.eye(L)); wr = Ai @ Xc0.T @ (yy - ym)
        hr = 1 / len(Xc) + np.einsum('ij,jk,ik->i', Xc0, Ai, Xc0)
        self._ridge = (xs, xm_, xm, wr, ym, ys_, ym_)
        add('ridge', 'fallback', {}, ((yy - (Xc0 @ wr + ym)) / (1 - hr)[:, None]) / ys_, self._ridge_pred(Wva),
            self._ridge_pred(Wte), allm, 'fallback')
        ys = self.T(s(ytr))
        anchors = ('last', 'mean')
        self._states, self._U, self._A, self._R = {}, {}, {}, {}
        for e in ('lvl', 'dif'):
            if e == 'dif' and L < 3:
                continue
            Utr, Uva, Ute = self.enc[e](Wtr), self.enc[e](Wva), self.enc[e](Wte)
            Atr, Ava, Ate = (torch.stack([self.T(s(anc_raw[an](W_))) for an in anchors], 1) for W_ in (Wtr, Wva, Wte))
            R = torch.cat([ys - Atr[:, j:j + 1] for j in range(2)], 1)
            self._U[e], self._A[e], self._R[e] = (Utr, Uva, Ute), (Atr, Ava, Ate), R
            back = lambda Aj, P_th: (Aj + P_th + 1) / sc + a
            dmax = L if e == 'lvl' else L - 1
            for d in sorted({min(dmax, v) for v in G['d']}):
                for C in G['C']:
                    if C * (d + 1) > N:
                        continue
                    Zs = Utr[:, :d] if e == 'lvl' else Utr[:, 1:d + 1]
                    cen, s2 = self.kmeans(Zs, C)
                    self._states[(e, d, C)] = (cen, s2, d, 0 if e == 'lvl' else 1)
            # linear-only family (encoded inputs, no rules) and state-only family (no delay rules)
            Ptr, Pva, Pte = (self.design(U_, 'linear') for U_ in (Utr, Uva, Ute))
            gram = Ptr.T @ Ptr / N
            for l0 in G['l0']:
                th, loo = self.fit_loo(Ptr, R, self.penalty(L, None, l0, 0.0), gram)
                for j, an in enumerate(anchors):
                    add(f"{an}|linear|{e}", 'linear', {'anchor': an, 'enc': e, 'M': None, 'w': None, 'l0': l0, 'ls': 0.0},
                        loo[:, j:j + 1] / sc, back(Ava[:, j:j + 1], Pva @ th[:, j:j + 1]),
                        back(Ate[:, j:j + 1], Pte @ th[:, j:j + 1]), {'linear'}, 'linear')
            for (e_, d, C), st in self._states.items():
                if e_ != e:
                    continue
                Ptr, Pva, Pte = (self.design(U_, 'stateonly', None, None, st) for U_ in (Utr, Uva, Ute))
                gram = Ptr.T @ Ptr / N
                for l0 in G['l0']:
                    for lst in G['lst']:
                        th, loo = self.fit_loo(Ptr, R, self.penalty(L, None, l0, 0.0, C * (d + 1), max(lst, l0)), gram)
                        for j, an in enumerate(anchors):
                            add(f"{an}|stateonly|{e}", 'stateonly', {'anchor': an, 'enc': e, 'M': None, 'w': None, 'l0': l0,
                                                                    'ls': 0.0, 'd': d, 'C': C, 'lst': lst},
                                loo[:, j:j + 1] / sc, back(Ava[:, j:j + 1], Pva @ th[:, j:j + 1]),
                                back(Ate[:, j:j + 1], Pte @ th[:, j:j + 1]), {'stateonly'}, 'state')
            # delay stage (shared by every mode); ls = 0 only for the no-smoothness ablation
            for base in self._bases:
                widths = self.widths if self.B[base][0] == 'gauss' else [None]
                fam0 = f"{base}|{e}"
                for M in G['M']:
                    if L * M > G['max_delay_units'] and M != min(G['M']):
                        continue
                    if self.B[base][1] is not None and self.B[base][1] >= M:
                        continue
                    for w in widths:
                        Ptr, Pva, Pte = (self.design(U_, base, M, w) for U_ in (Utr, Uva, Ute))
                        gram = Ptr.T @ Ptr / N
                        for l0 in G['l0']:
                            for ls in list(G['ls']) + [0.0]:
                                th, loo = self.fit_loo(Ptr, R, self.penalty(L, M, l0, ls), gram)
                                modes = {'nosmooth'} if ls == 0.0 else {'combined', 'val', 'loo'}
                                for j, an in enumerate(anchors):
                                    add(f"{an}|{fam0}|delay", base, {'anchor': an, 'enc': e, 'M': M, 'w': w, 'l0': l0, 'ls': ls},
                                        loo[:, j:j + 1] / sc, back(Ava[:, j:j + 1], Pva @ th[:, j:j + 1]),
                                        back(Ate[:, j:j + 1], Pte @ th[:, j:j + 1]), modes, 'delay')
                        del Ptr, Pva, Pte, gram
                # state stage, once per distinct delay configuration that some mode would pick
                done = {}
                for mode, (kind, smooth) in self.MODES.items():
                    for j, an in enumerate(anchors):
                        pool = [c for c in cands if c['fam'] == f"{an}|{fam0}|delay" and mode in c['modes']]
                        if not pool:
                            continue
                        bc = min(pool, key=lambda c: self.crit_of(c, kind))['cfg']
                        key = (an, bc['M'], bc['w'], bc['l0'], bc['ls'])
                        if key in done:
                            for c in done[key]:
                                c['modes'].add(mode)
                            continue
                        M, w, l0, ls = bc['M'], bc['w'], bc['l0'], bc['ls']
                        new = []
                        for (e_, d, C), st in self._states.items():
                            if e_ != e:
                                continue
                            Ptr, Pva, Pte = (self.design(U_, base, M, w, st) for U_ in (Utr, Uva, Ute))
                            gram = Ptr.T @ Ptr / N
                            Rj = R[:, j:j + 1]
                            for lst in G['lst']:
                                th, loo = self.fit_loo(Ptr, Rj, self.penalty(L, M, l0, ls, C * (d + 1), max(lst, l0)), gram)
                                add(f"{an}|{fam0}|delay+state", base, {'anchor': an, 'enc': e, 'M': M, 'w': w, 'l0': l0,
                                                                       'ls': ls, 'd': d, 'C': C, 'lst': lst},
                                    loo / sc, back(Ava[:, j:j + 1], Pva @ th), back(Ate[:, j:j + 1], Pte @ th), {mode}, 'state')
                                new.append(cands[-1])
                            del Ptr, Pva, Pte, gram
                        done[key] = new
        self.cands = cands
        return self

    def fixed_config(self, yte):
        # one fixed configuration, no selection at all (RV_DEFAULT), on the training part only
        cfg = dict(RV_DEFAULT)
        e, L, N = cfg['enc'], self.L, self._n
        Utr, Uva, Ute = self._U[e]
        Atr, Ava, Ate = self._A[e]
        d = min(L, cfg['d'])
        st = self._states.get((e, d, cfg['C']))
        Ptr, Pte = self.design(Utr, 'tri', cfg['M'], None, st), self.design(Ute, 'tri', cfg['M'], None, st)
        n_state = cfg['C'] * (d + 1) if st is not None else 0
        th, _ = self.fit_loo(Ptr, self._R[e][:, :1], self.penalty(L, cfg['M'], cfg['l0'], cfg['ls'], n_state,
                                                                  max(cfg['lst'], cfg['l0']) if st is not None else 0.0),
                             want_loo=False)
        pte = ((Ate[:, :1] + Pte @ th) + 1) / self.sc + self.a
        c = {'fam': 'last|tri|lvl|fixed', 'basis': 'tri', 'cfg': dict(cfg, d=d) if st is not None else
             {k: v for k, v in cfg.items() if k not in ('d', 'C', 'lst')}, 'pred': pte.reshape(-1).cpu().numpy()}
        c['te'] = float(np.sqrt(np.mean((np.asarray(yte, float).reshape(-1) - c['pred']) ** 2)))
        return c

    def variants(self, yte):
        C_ = self.cands
        every = [c for c in C_ if 'combined' in c['modes']]
        isfb = lambda c: c['basis'] == 'fallback'
        out = {
            'combined': self.pick(every, 'comb'),
            'val-only': self.pick([c for c in C_ if 'val' in c['modes']], 'val'),
            'loo-only': self.pick([c for c in C_ if 'loo' in c['modes']], 'loo'),
            'oracle': min(every, key=lambda c: c['te']),
            'no-parsimony': min(every, key=lambda c: self.crit_of(c, 'comb')),
            'no-state': self.pick([c for c in every if isfb(c) or c['stage'] == 'delay'], 'comb'),
            'state-only': self.pick([c for c in C_ if isfb(c) or c['basis'] == 'stateonly'], 'comb'),
            'linear-only': self.pick([c for c in C_ if isfb(c) or c['basis'] == 'linear'], 'comb'),
            'level-only': self.pick([c for c in every if isfb(c) or c['cfg'].get('enc') == 'lvl'], 'comb'),
            'difference-only': self.pick([c for c in every if isfb(c) or c['cfg'].get('enc') == 'dif'], 'comb'),
            'triangular-only': self.pick([c for c in every if isfb(c) or c['basis'] == 'tri'], 'comb'),
            'gaussian-only': self.pick([c for c in every if isfb(c) or c['basis'].startswith('gauss')], 'comb'),
            'no-smoothness': self.pick([c for c in C_ if isfb(c) or 'nosmooth' in c['modes']], 'comb'),
            'no-fallback': self.pick([c for c in every if not isfb(c)], 'comb'),
            'fixed-config': self.fixed_config(yte),
            # selection that the hold-out theorem covers: the candidate set is built from the training block only
            # (LOO picks the delay configuration that receives state rules), then validation picks
            'val-loo-pool': self.pick([c for c in C_ if 'loo' in c['modes']], 'val'),
            'two-stage': self.pick(self.shortlist([c for c in C_ if 'loo' in c['modes']]), 'val'),
        }
        return {k: v for k, v in out.items() if v is not None}

    def shortlist(self, pool):
        # stage 1 (training block only): the LOO-best configuration of every rule family; fallbacks stay
        best = {}
        for c in pool:
            k = c['fam']
            if k not in best or c['lo'] < best[k]['lo']:
                best[k] = c
        return list(best.values())

    def cand_table(self):
        return pd.DataFrame([{'family': c['fam'], 'basis': c['basis'], 'stage': c['stage'], 'modes': '|'.join(sorted(c['modes'])),
                              'cfg': json.dumps(c['cfg'], default=str), 'loo': c['lo'], 'val': c['va'], 'test': c['te'],
                              'fired': self.n_fire(c, self.L) if c['basis'] != 'fallback' else 0.0} for c in self.cands])

    def proto_study(self, c, yte):
        # the selected configuration refitted with other state prototypes: k-means seeds, GMM means, random windows
        if c is None or c['basis'] == 'fallback' or 'C' not in c['cfg']:
            return []
        cfg = c['cfg']; e, d, C = cfg['enc'], cfg['d'], cfg['C']
        Utr, Uva, Ute = self._U[e]
        Atr, Ava, Ate = self._A[e]
        j = 0 if cfg['anchor'] == 'last' else 1
        off = 0 if e == 'lvl' else 1
        Zs = Utr[:, off:off + d]
        sets = [('k-means seed 0', self._states[(e, d, C)][0])]
        for sd in RV_SEEDS:
            sets.append((f'k-means seed {sd}', self.kmeans(Zs, C, seed=sd)[0]))
        try:
            from sklearn.mixture import GaussianMixture
            gm = GaussianMixture(n_components=C, covariance_type='diag', random_state=0, max_iter=200, reg_covar=1e-6)
            gm.fit(Zs.cpu().numpy())
            sets.append(('Gaussian mixture', self.T(gm.means_)))
        except Exception as ex_:
            print(f"    GMM prototypes skipped: {type(ex_).__name__}: {str(ex_)[:120]}")
        g = torch.Generator(device='cpu').manual_seed(0)
        sets.append(('random windows', Zs[torch.randperm(len(Zs), generator=g)[:C].to(Zs.device)].clone()))
        out = []
        yte = np.asarray(yte, float).reshape(-1)
        for name, cen in sets:
            nn_d = torch.cdist(cen, cen) + torch.eye(C, dtype=cen.dtype, device=cen.device) * 1e9
            st = (cen, float(nn_d.min(1).values.median() ** 2), d, off)
            Ptr, Pte = self.design(Utr, c['basis'], cfg['M'], cfg['w'], st), self.design(Ute, c['basis'], cfg['M'], cfg['w'], st)
            Pen = self.penalty(self.L, cfg['M'], cfg['l0'], cfg['ls'], C * (d + 1), max(cfg['lst'], cfg['l0']))
            th, _ = self.fit_loo(Ptr, self._R[e][:, j:j + 1], Pen, want_loo=False)
            pte = (((Ate[:, j:j + 1] + Pte @ th) + 1) / self.sc + self.a).reshape(-1).cpu().numpy()
            out.append({'prototypes': name, 'rmse': float(np.sqrt(np.mean((yte - pte) ** 2)))})
        return out


def rv_fixed(cls, D, L, h, flabel, **kw):
    # an engine whose grid holds only the configuration selected in part A for this problem;
    # anchors, encodings and the fallbacks stay candidates. Default configuration if A selected a fallback.
    S_ = tn_read(RV_DIR, D['slug'], f"A_lag{L}_selection.csv")
    cfg = base = None
    if S_ is not None and len(S_):
        r = S_[(S_['variant'] == RV_MAIN) & (S_['h'] == h) & (S_['fold'] == flabel)]
        if len(r) and r.iloc[0]['basis'] in AF_BASES:
            cfg, base = json.loads(r.iloc[0]['cfg']), r.iloc[0]['basis']
    if cfg is None:
        cfg, base = dict(RV_DEFAULT), RV_DEFAULT['basis']
    st = 'C' in cfg and cfg.get('C') is not None
    grid = dict(AF_GRID, M=[cfg['M']], l0=[cfg['l0']], ls=[cfg['ls']], d=[cfg['d'] if st else AF_GRID['d'][0]],
                C=[cfg['C'] if st else 10 ** 9], lst=[cfg['lst'] if st else AF_GRID['lst'][0]])
    widths = [cfg['w']] if cfg.get('w') else None
    return cls(grid=grid, bases={base: AF_BASES[base]}, widths=widths, device=device, **kw)


def rv_origins(f, L, h):
    otr = np.arange(L, f['va_start'] - h + 1); ova = np.arange(f['va_start'], f['te_start'] - h + 1)
    ote = np.arange(f['te_start'], f['te_end'] - h + 1)
    return otr, ova, ote


def rv_frame(D, model, L, h, f, ote, x, pred):
    return pd.DataFrame({'dataset': D['name'], 'model': model, 'lag': L, 'h': h, 'test_fold': f['label'], 'origin': ote,
                         'y': x[ote + h - 1], 'prev': x[ote - 1], 'ens_pred': np.asarray(pred, float).reshape(-1)})


# ---------------- A + B: selection, ablation, prototypes ----------------
def rv_A_lag(D, L, hs):
    rel = (RV_DIR, D['slug'], f"A_lag{L}_preds.csv"); rels = (RV_DIR, D['slug'], f"A_lag{L}_selection.csv")
    relp = (RV_DIR, D['slug'], f"B_lag{L}_prototypes.csv"); relc = (RV_DIR, D['slug'], f"A_lag{L}_candidates.csv")
    P_, S_, B_ = tn_read(*rel), tn_read(*rels), tn_read(*relp)
    if P_ is not None and S_ is not None and B_ is not None:
        return P_, S_, B_
    x, P_, S_, B_, K_ = D['values'], [], [], [], []
    for f in D['folds']:
        check_time_budget()
        lo_hi = (x[:f['va_start']].min(), x[:f['va_start']].max())
        for h in hs:
            otr, ova, ote = rv_origins(f, L, h)
            if len(otr) < MIN_TRAIN_ROWS or len(ova) < 1 or len(ote) < 1:
                continue
            t0 = time.time()
            eng = TraceAFR(device=device).fit_r(windows_at(x, L, otr), x[otr + h - 1], windows_at(x, L, ova), x[ova + h - 1],
                                                windows_at(x, L, ote), x[ote + h - 1], lo_hi)
            V = eng.variants(x[ote + h - 1])
            if RV_SAVE_CANDS:
                ct = eng.cand_table(); ct.insert(0, 'fold', f['label']); ct.insert(0, 'h', h); ct.insert(0, 'lag', L)
                ct.insert(0, 'dataset', D['name']); ct['persistence_rmse'] = float(np.sqrt(np.mean((x[ote + h - 1] - x[ote - 1]) ** 2)))
                K_.append(ct)
            K = sum('combined' in c['modes'] for c in eng.cands)
            pers = float(np.sqrt(np.mean((x[ote + h - 1] - x[ote - 1]) ** 2)))
            for v, c in V.items():
                P_.append(rv_frame(D, rv_name(v), L, h, f, ote, x, c['pred']))
                S_.append({'dataset': D['name'], 'lag': L, 'h': h, 'fold': f['label'], 'variant': v, 'test_rmse': c['te'],
                           'persistence_rmse': pers, 'family': c['fam'], 'basis': c['basis'],
                           'fired': eng.n_fire(c, L) if c['basis'] != 'fallback' else 0.0,
                           'rules': eng.n_total(c, L) if c['basis'] != 'fallback' else 0.0,
                           'mac': eng.ops(c, L, 1)[0], 'n_candidates': K, 'cfg': json.dumps(c['cfg'], default=str),
                           'same_as_combined': json.dumps(c['cfg'], default=str) == json.dumps(V['combined']['cfg'], default=str)
                           and c['fam'] == V['combined']['fam'], 'fit_s': time.time() - t0})
            if h == min(hs) and RV_PARTS['B']:
                for r in eng.proto_study(V['combined'], x[ote + h - 1]):
                    B_.append({'dataset': D['name'], 'lag': L, 'h': h, 'fold': f['label'], **r})
            del eng
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    P_ = pd.concat(P_, ignore_index=True) if P_ else pd.DataFrame()
    S_, B_ = pd.DataFrame(S_), pd.DataFrame(B_ if B_ else [{'dataset': D['name'], 'lag': L, 'prototypes': 'none'}])
    if K_:
        tn_csv(pd.concat(K_, ignore_index=True), *relc)
    tn_csv(P_, *rel); tn_csv(S_, *rels); tn_csv(B_, *relp)
    return P_, S_, B_


# ---------------- D: binarization and quantization ----------------
def rv_quantize(eng, bits=8):
    q = 2 ** (bits - 1) - 1
    for Hk, m in eng._models.items():
        if m is None:
            continue
        th = m['th'].clone()
        body = th[1:]
        s_ = body.abs().amax(0, keepdim=True).clamp_min(1e-30) / q
        th[1:] = torch.round(body / s_) * s_
        m['th'] = th
    return eng


def rv_D_lag(D, L, hs):
    rel = (RV_DIR, D['slug'], f"D_lag{L}_preds.csv"); relc = (RV_DIR, D['slug'], f"D_lag{L}_cost.csv")
    P_, C_ = tn_read(*rel), tn_read(*relc)
    if P_ is not None and C_ is not None:
        return P_, C_
    x, P_, C_ = D['values'], [], []
    for f in D['folds']:
        check_time_budget()
        lo_hi = (x[:f['va_start']].min(), x[:f['va_start']].max())
        for h in hs:
            otr, ova, ote = rv_origins(f, L, h)
            if len(otr) < MIN_TRAIN_ROWS or len(ova) < 1 or len(ote) < 1:
                continue
            args = (windows_at(x, L, otr), x[otr + h - 1], windows_at(x, L, ova), x[ova + h - 1], lo_hi)
            Wte = windows_at(x, L, ote)
            fx = lambda cls, **kw: rv_fixed(cls, D, L, h, f['label'], **kw).fit(*args)
            runs = [('graded 32-bit', lambda: fx(TraceAF), None)]
            runs.append(('graded 8-bit', lambda: fx(TraceAF), 8))
            for T_ in RV_T:
                runs.append((f'spikes T={T_}', (lambda T_=T_: fx(SpikeAF, spike_T=T_)), None))
            runs.append(('spikes T=8, 8-bit', lambda: fx(SpikeAF, spike_T=8), 8))
            for name, make, bits in runs:
                eng = make()
                if bits:
                    rv_quantize(eng, bits)
                pred = eng.predict(Wte)[:, 0]
                sm = eng.summary()
                P_.append(rv_frame(D, f"AF {name}", L, h, f, ote, x, pred))
                C_.append({'dataset': D['name'], 'model': f"AF {name}", 'lag': L, 'h': h, 'fold': f['label'],
                           'mac': sm['MAC'], 'ac': sm['AC'], 'pJ': sm['pJ'], 'basis': sm['field_family'],
                           'fired': sm['firing_neurons'], 'rules': sm['neurons']})
    P_ = pd.concat(P_, ignore_index=True) if P_ else pd.DataFrame()
    C_ = pd.DataFrame(C_)
    tn_csv(P_, *rel); tn_csv(C_, *relc)
    return P_, C_


# ---------------- E + F: fair fuzzy baselines, P-spline GAM, EFuNN ----------------
def _bspline3(xv, K):
    nint = K - 3; hh = 1.0 / nint
    knots = np.arange(-3, nint + 4) * hh
    xv = np.clip(np.asarray(xv, float), 0.0, 1.0 - 1e-9)
    B = ((xv[:, None] >= knots[None, :-1]) & (xv[:, None] < knots[None, 1:])).astype(float)
    for p in range(1, 4):
        left = (xv[:, None] - knots[None, :-(p + 1)]) / (knots[p:-1] - knots[:-(p + 1)])
        right = (knots[None, p + 1:] - xv[:, None]) / (knots[p + 1:] - knots[1:-p])
        B = left * B[:, :-1] + right * B[:, 1:]
    return B


class PSplineGAM:
    """Additive model y = b + sum_k a_k x_k + sum_k f_k(x_k), each f_k a cubic B-spline with K basis functions on
    [0, 1] and a second-difference penalty lam (P-splines, Eilers and Marx 1996), solved in closed form."""

    def fit(self, X, Y, K, lam, l0=1e-6):
        self.K = K
        P = self._design(X)
        L = X.shape[1]
        p = P.shape[1]
        Pen = l0 * np.eye(p); Pen[0, 0] = 1e-10
        Dm = np.diff(np.eye(K), 2, axis=0)
        DD = lam * Dm.T @ Dm
        for k in range(L):
            a0 = 1 + L + k * K
            Pen[a0:a0 + K, a0:a0 + K] += DD
        Pt, Yt = fz_t(P), fz_t(Y)
        A = Pt.T @ Pt / len(Pt) + fz_t(Pen)
        self.th = torch.linalg.solve(A, Pt.T @ Yt / len(Pt))
        self.L, self.H = L, Y.shape[1]
        return self

    def _design(self, X):
        return np.column_stack([np.ones(len(X)), X] + [_bspline3(X[:, k], self.K) for k in range(X.shape[1])])

    def predict(self, X):
        return (fz_t(self._design(X)) @ self.th).cpu().numpy()

    def cost(self):
        L, H, K = self.L, self.H, self.K
        return {'rules': float(L * K), 'fired': float(4 * L), 'mac': float(16 * L + 5 * L)}


class EFuNN:
    """Evolving fuzzy neural network (Kasabov 2001), one pass: triangular fuzzification of each input with M sets,
    rule nodes created when the winner's activation is below the sensitivity threshold or its output error above
    the error threshold, winner updated otherwise; crisp output weights; prediction by the m = 3 most activated
    rule nodes (activation = 1 - local normalized fuzzy distance)."""

    def fit(self, X, Y, M, sthr, errthr=0.1, lr=0.1, m=3):
        self.M, self.m = M, m
        self.cen = np.linspace(0, 1, M)
        F = self._fz(X)
        W1, W2 = [F[0].copy()], [np.asarray(Y[0], float).copy()]
        for i in range(1, len(X)):
            W = np.asarray(W1)
            Dn = np.abs(W - F[i]).sum(1) / np.maximum((W + F[i]).sum(1), 1e-12)
            A = 1 - Dn
            j = int(A.argmax())
            if (A[j] < sthr or np.max(np.abs(W2[j] - Y[i])) > errthr) and len(W1) < FZ_MAX_RULES:
                W1.append(F[i].copy()); W2.append(np.asarray(Y[i], float).copy())
                continue
            W1[j] = W1[j] + lr * (F[i] - W1[j]); W2[j] = W2[j] + lr * A[j] * (Y[i] - W2[j])
        self.W1, self.W2 = np.asarray(W1), np.asarray(W2)
        self.L, self.H = X.shape[1], self.W2.shape[1]
        return self

    def _fz(self, X):
        Xc = np.clip(X, 0, 1)
        hh = 1.0 / (self.M - 1)
        return np.maximum(0, 1 - np.abs(Xc[:, :, None] - self.cen[None, None, :]) / hh).reshape(len(X), -1)

    def predict(self, X):
        F = fz_t(self._fz(X)); W1 = fz_t(self.W1); W2 = fz_t(self.W2)
        out = []
        for i in range(0, len(F), 4096):
            Fi = F[i:i + 4096]
            num = (Fi[:, None, :] - W1[None]).abs().sum(-1)
            den = (Fi[:, None, :] + W1[None]).sum(-1).clamp_min(1e-12)
            A = 1 - num / den
            k = min(self.m, A.shape[1])
            val, idx = A.topk(k, dim=1)
            wts = val.clamp_min(1e-12); wts = wts / wts.sum(1, keepdim=True)
            out.append((wts[:, :, None] * W2[idx]).sum(1))
        return torch.cat(out).cpu().numpy()

    def cost(self):
        R = len(self.W1); LM = self.L * self.M
        return {'rules': float(R), 'fired': float(min(self.m, R)), 'mac': float(R * 2 * LM + self.m)}


RV_NEW = {'P-spline GAM': (RV_GAM_GRID, lambda cfg, X, Y: PSplineGAM().fit(X, Y, cfg['K'], cfg['lam'])),
          'EFuNN': (RV_EFUNN_GRID, lambda cfg, X, Y: EFuNN().fit(X, Y, cfg['M'], cfg['sthr']))}

def _rv_pre_apply(W, an, e, st=None):
    A = {'none': np.zeros(len(W)), 'last': W[:, 0], 'mean': W.mean(1)}[an]
    X = W if e == 'lvl' else (W - W[:, :1])
    return A, X


def rv_EF_lag(D, L, hs):
    rel = (RV_DIR, D['slug'], f"EF_lag{L}_preds.csv"); relc = (RV_DIR, D['slug'], f"EF_lag{L}_choices.csv")
    P_, C_ = tn_read(*rel), tn_read(*relc)
    if P_ is not None and C_ is not None:
        return P_, C_
    x, P_, C_ = D['values'], [], []
    hmax = max(hs)
    models = ([(n, FZ_GRID[n], None) for n in RV_FZ] if RV_PARTS['E'] else []) + \
             ([(n, g, fn) for n, (g, fn) in RV_NEW.items()] if RV_PARTS['F'] else [])
    for f in D['folds']:
        check_time_budget()
        hs_f = [h for h in hs if f['te_end'] - f['te_start'] - h + 1 >= 1 and f['te_start'] - f['va_start'] - h + 1 >= 1]
        if not hs_f:
            continue
        a_, b_ = x[:f['va_start']].min(), x[:f['va_start']].max(); sc = 1.0 / max(b_ - a_, 1e-12)
        z = (x - a_) * sc
        otr = np.arange(L, f['va_start'] - hmax + 1)
        if len(otr) < 10:
            continue
        Wtr = windows_at(z, L, otr); Ytr0 = np.stack([z[otr + h - 1] for h in hs_f], 1)
        ova = {h: np.arange(f['va_start'], f['te_start'] - h + 1) for h in hs_f}
        ote = {h: np.arange(f['te_start'], f['te_end'] - h + 1) for h in hs_f}
        Wva = {h: windows_at(z, L, ova[h]) for h in hs_f}; Wte = {h: windows_at(z, L, ote[h]) for h in hs_f}
        ova_c = np.arange(f['va_start'], f['te_start'] - hmax + 1)
        if len(ova_c) < 2:
            ova_c = otr[-max(2, len(otr) // 10):]
        Wva_c = windows_at(z, L, ova_c); Yva_c0 = np.stack([z[ova_c + h - 1] for h in hs_f], 1)
        for an, e in RV_PRE:
            if e == 'dif' and L < 2:
                continue
            Atr, Xtr = _rv_pre_apply(Wtr, an, e)
            xlo, xhi = (0.0, 1.0) if e == 'lvl' else (Xtr.min(), Xtr.max())
            xr = max(xhi - xlo, 1e-12)
            Ytr_r = Ytr0 - Atr[:, None]
            ylo, yhi = (0.0, 1.0) if an == 'none' else (Ytr_r.min(), Ytr_r.max())
            yr = max(yhi - ylo, 1e-12)
            tx = lambda W_: (_rv_pre_apply(W_, an, e)[1] - xlo) / xr
            ty_back = lambda W_, p: _rv_pre_apply(W_, an, e)[0] + ylo + p * yr
            Xtr_s, Ytr_s = (Xtr - xlo) / xr, (Ytr_r - ylo) / yr
            Ac, Xc_ = _rv_pre_apply(Wva_c, an, e)
            Xva_s, Yva_s = (Xc_ - xlo) / xr, (Yva_c0 - Ac[:, None] - ylo) / yr
            Sva = {h: tx(Wva[h]) for h in hs_f}; Ste = {h: tx(Wte[h]) for h in hs_f}
            for name, grid, fn in models:
                for cfg in grid:
                    try:
                        t0 = time.time()
                        if fn is None:
                            pr, cost = _fz_fit_predict(name, cfg, Xtr_s, Ytr_s, Xva_s, Yva_s, [Sva, Ste], z[:f['va_start']], hs_f)
                        else:
                            mdl = fn(cfg, Xtr_s, Ytr_s)
                            pr = {h: [] for h in hs_f}
                            for Ss in (Sva, Ste):
                                allW = np.concatenate([Ss[h] for h in hs_f], 0); PP = mdl.predict(allW); k = 0
                                for jh, h in enumerate(hs_f):
                                    pr[h].append(PP[k:k + len(Ss[h]), jh]); k += len(Ss[h])
                            cost = mdl.cost()
                        dt = time.time() - t0
                    except Exception as ex_:
                        if not isinstance(ex_, ValueError):
                            print(f"  {D['name']} L={L} {f['label']} {name} {cfg} {an}/{e}: {type(ex_).__name__}: {str(ex_)[:140]}")
                        continue
                    for h in hs_f:
                        pv = ty_back(Wva[h], pr[h][0]); pt = ty_back(Wte[h], pr[h][1])
                        if not (np.all(np.isfinite(pv)) and np.all(np.isfinite(pt))):
                            continue
                        e_va = float(np.sqrt(np.mean((pv - z[ova[h] + h - 1]) ** 2)))
                        key = (name, h)
                        if key not in BEST_EF or e_va < BEST_EF[key][0]:
                            BEST_EF[key] = (e_va, dict(cfg, anchor=an, enc=e), pt, dict(cost, fit_s=dt))
        for (name, h), (e_va, cfg, pt, cost) in BEST_EF.items():
            mname = f"{name} (fair)" if name in RV_FZ else name
            P_.append(pd.DataFrame({'dataset': D['name'], 'model': mname, 'lag': L, 'h': h, 'test_fold': f['label'],
                                    'origin': ote[h], 'y': x[ote[h] + h - 1], 'prev': x[ote[h] - 1], 'ens_pred': pt / sc + a_}))
            C_.append({'dataset': D['name'], 'model': mname, 'lag': L, 'h': h, 'fold': f['label'], 'val_rmse_scaled': e_va,
                       'cfg': json.dumps(cfg, default=str), **cost})
        BEST_EF.clear()
    P_ = pd.concat(P_, ignore_index=True) if P_ else pd.DataFrame()
    C_ = pd.DataFrame(C_)
    tn_csv(P_, *rel); tn_csv(C_, *relc)
    return P_, C_
