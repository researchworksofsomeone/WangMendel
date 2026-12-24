"""Studies on the reported models. Every study refits the configuration that the two-stage rule chose for a problem
(results/selection_rules.csv.gz) and reproduces its stored test error first; then it changes one thing."""
import json
import numpy as np
import pandas as pd
import torch
from sklearn.mixture import GaussianMixture
from common import RESULTS, device, gm
from engine import AF_BASES, AF_GRID, TraceAF, windows_at
from experiments import TraceAFR, rv_origins

FRACTIONS = [0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5]          # share of the active rules deleted
RANDOM_ORDERS = 20
FORGETTING = [1.0, 0.99]
PROTOTYPE_STEPS = [0.01, 0.05]
_selection = None


def chosen(name, L, h, label):
    """Family, configuration and stored test RMSE of the two-stage rule on one problem and test block."""
    global _selection
    if _selection is None:
        S = pd.read_csv(f'{RESULTS}/selection_rules.csv.gz')
        _selection = S[S.variant == 'two-stage'].set_index(['dataset', 'lag', 'h', 'fold'])
    r = _selection.loc[(name, L, h, label)]
    return r.basis, (json.loads(r.cfg) if r.basis in AF_BASES else None), float(r.test_rmse)


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


class Refit:
    """The reported model of one problem and test block, with its design matrix and consequents in reach."""

    def __init__(self, D, L, h, f):
        self.D, self.x, self.L, self.h, self.f = D, D['values'], L, h, f
        self.base, self.cfg, self.stored = chosen(D['name'], L, h, f['label'])
        self.otr, self.ova, self.ote = rv_origins(f, L, h)
        self.fallback = self.base not in AF_BASES
        if self.fallback:
            return
        x, c = self.x, self.cfg
        self.eng = eng = TraceAFR(device=device); eng.L, eng.H = L, 1
        a, b = x[:f['va_start']].min(), x[:f['va_start']].max()
        self.a, self.sc = a, 2.0 / max(b - a, 1e-12)
        W, y = windows_at(x, L, self.otr), x[self.otr + h - 1]
        self.scd = 1.0 / max(float(np.abs(W[:, 1:] - W[:, :1]).max()), 1e-12)
        self.U = self.encode(W)
        self.R = eng.T(self.scale(y))[:, None] - eng.T(self.scale(self.anchor(W)))[:, None]
        self.state, n_state = None, 0
        if c.get('C'):
            off = 0 if c['enc'] == 'lvl' else 1
            self.Z = self.U[:, off:off + c['d']]
            centres, s2 = eng.kmeans(self.Z, c['C'])
            self.state = (centres, s2, c['d'], off); n_state = c['C'] * (c['d'] + 1)
        self.penalty = (eng.penalty(L, c['M'], c['l0'], c['ls'], n_state, max(c['lst'], c['l0'])) if self.state is not None
                        else eng.penalty(L, c['M'], c['l0'], c['ls']))
        self.Phi, self.theta = self.solve(self.state)
        self.rmse = rmse(x[self.ote + h - 1], self.forecast(self.ote))

    def scale(self, v):
        return self.sc * (v - self.a) - 1

    def unscale(self, z):
        return (z + 1) / self.sc + self.a

    def encode(self, W):
        if self.cfg['enc'] == 'lvl':
            return self.eng.T(self.scale(W))
        return self.eng.T(np.column_stack([np.zeros(len(W)), (W[:, 1:] - W[:, :1]) * self.scd]))

    def anchor(self, W):
        return W[:, 0] if self.cfg['anchor'] == 'last' else W.mean(1)

    def design(self, U, state=None):
        return self.eng.design(U, self.base, self.cfg['M'], self.cfg['w'], state)

    def solve(self, state):
        P = self.design(self.U, state)
        try:
            return P, self.eng.fit_loo(P, self.R, self.penalty, want_loo=False)[0]
        except Exception:                 # numerically singular (two prototypes almost equal): the same problem solved by an SVD
            S = self.penalty if self.penalty.ndim == 2 else torch.diag(self.penalty)
            A, b = P.T @ P / len(P) + S, P.T @ self.R / len(P)
            return P, torch.as_tensor(np.linalg.lstsq(A.cpu().numpy(), b.cpu().numpy(), rcond=None)[0], device=P.device)

    def forecast(self, origins, state=None, theta=None):
        W = windows_at(self.x, self.L, origins)
        P = self.design(self.encode(W), self.state if state is None else state)
        z = self.eng.T(self.scale(self.anchor(W))) + P @ (self.theta if theta is None else theta)[:, 0]
        return self.unscale(z).cpu().numpy()


# ---------------- interpretability ----------------
def rule_groups(o):
    """Columns of the design matrix that belong to each rule (or linear term), with (kind, delay or prototype, set)."""
    L, M = o.L, o.cfg['M']
    G = [[1 + k] for k in range(L)] + [[1 + L + k * M + m] for k in range(L) for m in range(M)]
    names = [('linear', k + 1, None) for k in range(L)] + [('delay', k + 1, m) for k in range(L) for m in range(M)]
    if o.state is not None:
        d, a0 = o.cfg['d'], 1 + L + L * M
        for q in range(o.cfg['C']):
            G.append(list(range(a0 + q * (d + 1), a0 + (q + 1) * (d + 1)))); names.append(('state', q, None))
    return G, names


def rule_deletion(D, L=10):
    """Test RMSE ratio after deleting rules in order of importance (mean absolute contribution) or at random; last block, h = 1."""
    o = Refit(D, L, 1, D['folds'][-1])
    if o.fallback:
        return pd.DataFrame(), pd.DataFrame()
    G, names = rule_groups(o); th = o.theta[:, 0]
    W = windows_at(o.x, L, o.ote); P = o.design(o.encode(W), o.state); y = o.x[o.ote]
    con = torch.stack([P[:, g] @ th[g] for g in G], 1); imp = con.abs().mean(0).cpu().numpy()
    base = o.eng.T(o.scale(o.anchor(W))) + P[:, 0] * th[0]

    def error(removed):
        keep = torch.ones(con.shape[1], dtype=con.dtype, device=con.device); keep[torch.as_tensor(np.asarray(removed, int))] = 0
        return rmse(y, o.unscale(base + con @ keep).cpu().numpy())
    e0, act, rng, rows = error([]), np.where(imp > 0)[0], np.random.default_rng(0), []
    order = act[np.argsort(-imp[act])]
    for fr in FRACTIONS:
        n = int(round(fr * len(act)))
        rows.append(dict(dataset=D['name'], order='importance', fraction=fr, rmse_ratio=error(order[:n]) / e0))
        rows.append(dict(dataset=D['name'], order='random', fraction=fr,
                         rmse_ratio=float(np.mean([error(rng.permutation(act)[:n]) / e0 for _ in range(RANDOM_ORDERS)]))))
    centres, rules = np.linspace(o.eng.LO, o.eng.HI, o.cfg['M']), []
    for i in order:                                              # the six delay rules with the largest contribution, in the units of the series
        kind, k, m = names[i]
        if kind == 'delay' and len(rules) < 6:
            c = o.unscale(centres[m]) if o.cfg['enc'] == 'lvl' else centres[m] / o.scd
            rules.append(dict(dataset=D['name'], delay=k, input='level' if o.cfg['enc'] == 'lvl' else 'difference', set_centre=c,
                              consequent=float(th[G[i][0]]) / o.sc, mean_abs_effect=imp[i] / o.sc))
    return pd.DataFrame(rows), pd.DataFrame(rules)


def deletion_summary(C):
    """Mean increase of the error over the deleted shares, per series, and the ratio of the two orders."""
    A = C[C.fraction > 0].groupby(['dataset', 'order']).rmse_ratio.apply(lambda v: np.mean(v - 1)).unstack()
    return A.assign(ratio=A.importance / A.random)


def delay_curves(D, L=20, points=161):
    """Effect of every delay on the one-step forecast as a function of its value: linear term, delay rules and its share of the anchor."""
    out = []
    for f in D['folds']:
        o = Refit(D, L, 1, f)
        if o.fallback:
            continue
        M, th, grid = o.cfg['M'], o.theta[:, 0], np.linspace(-1, 1, points)
        for k in range(1, L + 1):
            if o.cfg['enc'] == 'dif' and k == 1:
                continue
            U = torch.zeros((points, L), dtype=o.U.dtype, device=o.U.device); U[:, k - 1] = o.eng.T(grid)
            idx = [k] + list(range(1 + L + (k - 1) * M, 1 + L + k * M))
            y = (o.design(U)[:, idx] @ th[idx]).cpu().numpy() / o.sc
            v = o.unscale(grid) if o.cfg['enc'] == 'lvl' else grid / o.scd
            y = y + (v / L if o.cfg['anchor'] == 'mean' else v if o.cfg['enc'] == 'lvl' and k == 1 else 0)
            q = np.quantile(o.U[:, k - 1].cpu().numpy(), [.01, .99])
            out.append(pd.DataFrame(dict(dataset=D['name'], fold=f['label'], enc=o.cfg['enc'], anchor=o.cfg['anchor'], delay=k,
                                         u=grid, x=v, f=y, ok=(grid >= q[0]) & (grid <= q[1]))))
    return pd.concat(out)


def delay_importance(D, L=20):
    """Mean absolute deviation of the effect of every delay over the training windows; the state rules are kept apart."""
    out, mad = [], lambda v: float(np.mean(np.abs(v - v.mean())))
    for f in D['folds']:
        o = Refit(D, L, 1, f); r = dict(dataset=D['name'], fold=f['label'], base=o.base)
        if not o.fallback:
            M, th, W = o.cfg['M'], o.theta[:, 0], windows_at(o.x, L, o.otr)
            r.update(enc=o.cfg['enc'], anchor=o.cfg['anchor'], C=o.cfg.get('C') or 0)
            for k in range(1, L + 1):
                idx = [k] + list(range(1 + L + (k - 1) * M, 1 + L + k * M))
                y = (o.Phi[:, idx] @ th[idx]).cpu().numpy() / o.sc
                r[f'k{k}'] = mad(y + (W[:, k - 1] / L if o.cfg['anchor'] == 'mean' else W[:, 0] if k == 1 else 0))
            if o.state is not None:
                a0 = 1 + L + L * M; r['state'] = mad((o.Phi[:, a0:] @ th[a0:]).cpu().numpy() / o.sc)
        out.append(r)
    return pd.DataFrame(out)


# ---------------- prototypes and online updating ----------------
def prototypes(o, seeds=range(1, 10)):
    """Test RMSE with other prototypes of the state rules: other k-means++ seeds, a Gaussian mixture, random windows."""
    if o.fallback or o.state is None:
        return pd.DataFrame()
    C, d, off, eng = o.cfg['C'], o.cfg['d'], o.state[3], o.eng
    sets = [('k-means seed 0', o.state[0])] + [(f'k-means seed {s}', eng.kmeans(o.Z, C, seed=s)[0]) for s in seeds]
    mix = GaussianMixture(n_components=C, covariance_type='diag', random_state=0, max_iter=200, reg_covar=1e-6).fit(o.Z.cpu().numpy())
    g = torch.Generator(device='cpu').manual_seed(0)
    sets += [('Gaussian mixture', eng.T(mix.means_)), ('random windows', o.Z[torch.randperm(len(o.Z), generator=g)[:C]].clone())]
    rows = []
    for name, cen in sets:
        near = torch.cdist(cen, cen) + torch.eye(C, dtype=cen.dtype, device=cen.device) * 1e9
        st, e = (cen, float(near.min(1).values.median() ** 2), d, off), np.nan
        if st[1] > 0 and torch.isfinite(o.design(o.U, st)).all():          # else: repeated windows give an undefined width
            e = rmse(o.x[o.ote + o.h - 1], o.forecast(o.ote, st, o.solve(st)[1]))
        rows.append(dict(dataset=o.D['name'], lag=o.L, fold=o.f['label'], prototypes=name, rmse=e))
    return pd.DataFrame(rows)


def online_updating(o):
    """One-step forecasts of the frozen model against recursive least squares on the consequents, alone or with moving prototypes.
    The forgetting factor and the prototype step are chosen on the validation block."""
    x, key = o.x, dict(dataset=o.D['name'], lag=o.L, fold=o.f['label'])
    y, pers = x[o.ote], rmse(x[o.ote], x[o.ote - 1])
    if o.fallback:
        return pd.DataFrame([dict(key, model=m, rmse=o.stored, pers=pers) for m in ('static', 'online', 'online+proto')])
    S = o.penalty if o.penalty.ndim == 2 else torch.diag(o.penalty)
    G0 = torch.cholesky_inverse(torch.linalg.cholesky(o.Phi.T @ o.Phi + len(o.Phi) * S)); b0 = o.Phi.T @ o.R

    def stream(origins, lam, eta, state):
        Gi, bv, cen = state; out = []
        for q in origins:
            w = windows_at(x, o.L, [q]); u = o.encode(w)
            phi = o.design(u, None if cen is None else (cen,) + tuple(o.state[1:]))[0]; Gp = Gi @ phi
            anchor = float(o.scale(o.anchor(w))[0]); out.append(o.unscale(anchor + float(Gp @ bv[:, 0])))
            if lam is not None:
                r = float(o.scale(x[q])) - anchor
                Gi = (Gi - torch.outer(Gp, Gp) / (lam + float(phi @ Gp))) / lam; bv = lam * bv + phi[:, None] * r
            if eta and cen is not None:
                z = u[0, o.state[3]:o.state[3] + o.state[2]]; j = int(((cen - z) ** 2).sum(1).argmin())
                cen = cen.clone(); cen[j] += eta * (z - cen[j])
        return np.asarray(out), (Gi, bv, cen)
    start = (G0, b0, None if o.state is None else o.state[0]); rows = []
    grids = {'static': [(None, 0.)], 'online': [(l, 0.) for l in FORGETTING],
             'online+proto': [(l, e if o.state is not None else 0.) for l in FORGETTING for e in PROTOTYPE_STEPS]}
    for name, grid in grids.items():
        best = None
        for lam, eta in grid:
            p, end = stream(o.ova, lam, eta, start); e = rmse(x[o.ova], p)
            if best is None or e < best[0]:
                best = (e, lam, eta, end)
        p, _ = stream(o.ote, *best[1:])
        rows.append(dict(key, model=name, rmse=rmse(y, p), pers=pers, forgetting=best[1], step=best[2]))
    return pd.DataFrame(rows)


# ---------------- sparse against dense firing ----------------
def dense_model(name, L, h, label, dense_delay, dense_state):
    """The chosen configuration with all Gaussian delay rules and/or all state rules firing. Triangular sets are sparse by definition.
    The engine needs k_f < M, so 'all' is M - 1 sets; the farthest one has a membership close to zero."""
    base, c, _ = chosen(name, L, h, label)
    if base not in AF_BASES:
        return None
    st = c.get('C') is not None
    grid = dict(AF_GRID, M=[c['M']], l0=[c['l0']], ls=[c['ls']], d=[c['d'] if st else AF_GRID['d'][0]],
                C=[c['C'] if st else 10 ** 9], lst=[c['lst'] if st else AF_GRID['lst'][0]])
    if dense_state and st:
        grid['k_active'] = c['C']
    shape, k, gated = AF_BASES[base]
    if dense_delay and shape == 'gauss':
        k = c['M'] - 1
    return TraceAF(grid=grid, bases={base: (shape, k, gated)}, widths=[c['w']] if c.get('w') else None, device=device)


def compare_versions(D, L, h, makers):
    """Test RMSE of several versions of the chosen configuration (name -> function giving an engine or None for a fallback)."""
    x, rows = D['values'], []
    for f in D['folds']:
        otr, ova, ote = rv_origins(f, L, h); key = dict(dataset=D['name'], lag=L, h=h, fold=f['label'])
        lo_hi = (x[:f['va_start']].min(), x[:f['va_start']].max()); pers = rmse(x[ote + h - 1], x[ote - 1])
        for name, make in makers.items():
            eng = make(D['name'], L, h, f['label'])
            if eng is None:
                rows.append(dict(key, variant=name, fallback=True, test=chosen(D['name'], L, h, f['label'])[2], pers=pers)); continue
            eng.fit(windows_at(x, L, otr), x[otr + h - 1], windows_at(x, L, ova), x[ova + h - 1], lo_hi)
            s = eng.summary()
            rows.append(dict(key, variant=name, fallback=False, test=rmse(x[ote + h - 1], eng.predict(windows_at(x, L, ote))[:, 0]),
                             pers=pers, mac=s['MAC'], fired=s['firing_neurons'], rules=s['neurons']))
    return pd.DataFrame(rows)
