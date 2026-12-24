"""Recomputes the tables of the article and its supplement from the stored forecasts and test errors in results/."""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from common import CHAOTIC, HOURLY, RESULTS, gm, holm

ID = ['dataset', 'lag', 'h', 'test_fold', 'origin', 'y', 'prev']
AF = 'TRACE-SNP-AF'


def load(file):
    return pd.read_csv(f'{RESULTS}/{file}')


def scores(W, lags=None):
    """Series x model table: RMSE over the five blocks relative to persistence, geometric mean over windows and horizons."""
    W = W if lags is None else W[W.lag.isin(lags)]
    out = {}
    for m in [c for c in W.columns if c not in ID]:
        d = W[W[m].notna()]
        g = d.assign(e=(d.y - d[m]) ** 2, p=(d.y - d.prev) ** 2).groupby(['dataset', 'lag', 'h'])[['e', 'p']].mean()
        out[m] = np.sqrt(g.e / g.p).groupby(level=0).apply(gm)
    return pd.DataFrame(out)


def scores_from_errors(R, variant='variant', test='test', pers='pers'):
    """The same score from the test RMSE of every block (all blocks of a problem have the same number of forecasts)."""
    g = R.assign(e=R[test] ** 2, p=R[pers] ** 2).groupby(['dataset', variant, 'lag', 'h'])[['e', 'p']].mean()
    return np.sqrt(g.e / g.p).groupby(level=[0, 1]).apply(gm).unstack(1)


def groups(T):
    ch = T.index.isin(CHAOTIC); mean = lambda A: A.apply(lambda v: gm(v.dropna()) if v.notna().any() else np.nan)
    return pd.DataFrame({'real': mean(T[~ch]), 'chaotic': mean(T[ch]), 'all': mean(T)})


def against(T, ref, names=None):
    """Wins and losses of `ref` over the series and Holm-corrected Wilcoxon p-values, one family of comparisons."""
    names = [m for m in (names or T.columns) if m != ref]
    p = [wilcoxon(np.log(T[ref]), np.log(T[m])).pvalue for m in names]
    return pd.DataFrame({'wins': [int((T[ref] < T[m]).sum()) for m in names], 'losses': [int((T[ref] > T[m]).sum()) for m in names],
                         'p': p, 'p_holm': holm(p)}, index=names)


def main_table():
    """Table III, and the per-series scores of Table S2."""
    T = scores(load('forecasts_main.csv.gz')); O = groups(T)
    O['rank'] = T.rank(axis=1).mean(); O = O.join(against(T, AF))
    S = load('selection_rules.csv.gz'); C = load('baseline_choices.csv.gz')
    O['MACs'] = C.groupby('model').mac.median(); O.loc[AF, 'MACs'] = S[S.variant == 'two-stage'].mac.median()
    return O.sort_values('all'), T


def statistical_table():
    """Table S7 and the ARIMA row of Table III."""
    W = load('forecasts_statistical.csv.gz'); T = scores(load('forecasts_main.csv.gz'))[[AF]]
    S = scores(W.drop(columns='Ridge-AR')); S['Ridge-AR'] = scores(W[ID + ['Ridge-AR']], [5, 10, 20])['Ridge-AR']
    out = {}
    for m in S:
        d = S[m].dropna(); a = T.loc[d.index, AF]
        out[m] = dict(series=len(d), **groups(d.to_frame()).iloc[0], wins=int((a < d).sum()), losses=int((a > d).sum()),
                      p=wilcoxon(np.log(a), np.log(d)).pvalue)
    O = pd.DataFrame(out).T; O['p_holm'] = holm(O.p); return O, S


def ablation_table():
    """Table IV and Table S3."""
    A = load('ablation_rows.csv.gz')[['dataset', 'lag', 'h', 'fold', 'variant', 'test', 'pers']]
    S = load('selection_rules.csv.gz').rename(columns={'test_rmse': 'test', 'persistence_rmse': 'pers'})
    A = pd.concat([A, S[S.variant.isin(['combined', 'fixed-config', 'oracle'])][A.columns]])
    T = scores_from_errors(A[~((A.dataset == 'x_ikeda') & (A.lag == 20))]); O = groups(T)
    O['ratio'] = [gm(T[m] / T['two-stage']) for m in O.index]
    return O.join(against(T, 'two-stage')[['p_holm']]).sort_values('all'), T


def versions_table():
    """Table V and Table S4: graded, 8-bit and binary-spike versions on all 138 problems with 10 or 20 inputs, with the mean
    operation counts and the 45 nm estimate."""
    T = scores(load('forecasts_versions.csv.gz')); O = groups(T); ref = 'AF graded 32-bit'
    O['ratio'] = [gm(T[m] / T[ref]) for m in O.index]
    C = load('version_costs.csv.gz')
    return O.join(C.groupby('model')[['mac', 'ac', 'pJ']].mean()), T


def fallback_table():
    """Table S6: every baseline with the three fallbacks of the model and the same validation rule."""
    F = load('studies/baselines_with_fallbacks.csv.gz'); F = F[~((F.dataset == 'x_ikeda') & (F.lag == 20))]
    T = scores(load('forecasts_main.csv.gz')); B = scores_from_errors(F, 'model', 'test_fb')
    return groups(B).join(against(B.assign(**{AF: T[AF]}), AF)).sort_values('all'), B


def long_window_table():
    """Table S8: the six hourly series with windows of 24 and 48 values added."""
    M, L, S = load('forecasts_main.csv.gz'), load('forecasts_long_windows.csv.gz'), load('forecasts_statistical.csv.gz')
    models = [c for c in L.columns if c not in ID]; A = pd.concat([M[ID + models], L]); A = A[A.dataset.isin(HOURLY)]
    R = S[S.dataset.isin(HOURLY)]; out = {}
    for name, lags in (('L = 5-20', [5, 10, 20]), ('L = 48', [48]), ('all five', [5, 10, 20, 24, 48])):
        T = scores(A, lags); T['Ridge-AR'] = scores(R[ID + ['Ridge-AR']], lags)['Ridge-AR']; out[name] = T.apply(gm)
        if name == 'L = 48':
            out['worse than the model at L = 48 on'] = pd.Series({m: int((T[AF] < T[m]).sum()) for m in T if m != AF})
    return pd.DataFrame(out).sort_values('all five')


def study_summary():
    """The study results quoted in the article (Table S5 and the text of Section V)."""
    out = {}
    B = load('studies/prototypes.csv'); key = ['dataset', 'lag', 'fold']; km = B[B.prototypes.str.startswith('k-means')]
    s0 = km[km.prototypes == 'k-means seed 0'].set_index(key).rmse
    ratio = lambda q: (q.rmse.values / s0.loc[pd.MultiIndex.from_frame(q[key])].values)
    out['other k-means++ seeds / seed 0'] = gm(ratio(km[km.prototypes != 'k-means seed 0']))
    out['best-to-worst spread over ten seeds, median'] = km.groupby(key).rmse.agg(lambda v: (v.max() - v.min()) / v.median()).median()
    for a in ('Gaussian mixture', 'random windows'):
        out[f'{a} / seed 0'] = gm(ratio(B[(B.prototypes == a) & B.rmse.notna()]))
    G = load('studies/online_updating.csv').assign(h=1); T = scores_from_errors(G, 'model', 'rmse')
    for m in ('online', 'online+proto'):
        out[f'{m} / static'] = gm(T[m] / T.static); out[f'{m}: better on'] = int((T[m] < T.static - 1e-12).sum())
        out[f'{m}: p'] = wilcoxon(np.log(T[m]), np.log(T.static)).pvalue
    C = load('studies/rule_deletion.csv'); C = C[(C.fraction > 0) & (C.order != 'fallback')]
    A = C.groupby(['dataset', 'order']).rmse_ratio.apply(lambda v: np.mean(v - 1)).unstack()
    pos = A[(A.importance > 0) & (A.random > 0)]                    # on one series random deletion lowers the test error
    out[f'deletion, important / random ({len(pos)} series)'] = gm(pos.importance / pos.random); out['deletion, important worse on'] = int((A.importance > A.random).sum())
    out['deletion: p'] = wilcoxon(np.log1p(A.importance), np.log1p(A.random)).pvalue
    I = load('studies/delay_importance.csv'); k = [f'k{i}' for i in range(1, 21)]
    share = lambda d: (lambda v: v.div(v.sum(1), axis=0).mean())(I[(I.dataset == d) & I.k1.notna()][k])
    m, hen, er = share('MackeyGlass'), share('x_henon'), share('heldout_ercot')
    out['importance, Mackey-Glass: k = 1'] = m['k1']; out['importance, Mackey-Glass: k = 17-19'] = m[['k17', 'k18', 'k19']].sum()
    out['importance, Henon: k = 1-2'] = hen[['k1', 'k2']].sum(); out['importance, ERCOT: k = 1-3'] = er[['k1', 'k2', 'k3']].sum()
    return pd.Series(out)


def firing_and_snp():
    """Sparse against dense firing, and the quantized spiking neural P version against the graded one."""
    out = []
    for file, ref in (('studies/dense_firing.csv.gz', 'sparse'), ('studies/snp_quantized.csv.gz', 'graded')):
        Q = load(file); S = load('selection_rules.csv.gz'); S = S[S.variant == 'two-stage'][['dataset', 'lag', 'h', 'fold', 'test_rmse', 'persistence_rmse']]
        Q = Q.merge(S, on=['dataset', 'lag', 'h', 'fold'])
        Q['test'] = np.where(Q.fallback, Q.test_rmse, Q.test); Q['pers'] = Q.persistence_rmse
        T = scores_from_errors(Q); O = groups(T.div(T[ref], axis=0)).add_suffix(' / ' + ref); out.append(O)
    return out
