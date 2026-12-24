"""Statistical baselines: seasonal naive, ETS, Theta and ARIMA (package statsforecast), the best of the four on the validation block,
and a direct ridge autoregression. Fitted on the points before the validation block, never refitted, and rolled over the origins."""
import numpy as np
import pandas as pd
from common import HOURLY
from engine import windows_at

SEASON = dict({d: 24 for d in HOURLY}, co2_weekly=52, elnino_monthly=12)
ARIMA_MAX_SEASON = 24          # a seasonal ARIMA with period 52 takes many minutes per fit: non-seasonal on the weekly series
RIDGE_LAGS, RIDGE_LAGS_HOURLY = [5, 10, 20], [24, 48, 168]
RIDGE_PENALTIES = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
HS, TAU = [1, 6, 24], 0.01
ORDER = ['SeasonalNaive', 'AutoETS', 'AutoTheta', 'AutoARIMA']      # simplest first


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def seasonal_naive(x, o, m, H):
    j = np.arange(H)
    return x[o + j - m * ((j // m) + 1)]


def models(m):
    from statsforecast.models import AutoARIMA, AutoETS, AutoTheta
    return {'AutoETS': AutoETS(season_length=m), 'AutoTheta': AutoTheta(season_length=m),
            'AutoARIMA': AutoARIMA(season_length=m if m <= ARIMA_MAX_SEASON else 1)}


def ridge(W, Y, lam):
    Wm, Ym = W.mean(0), Y.mean(0); A = W - Wm
    beta = np.linalg.solve(A.T @ A + lam * len(A) * np.eye(A.shape[1]), A.T @ (Y - Ym))
    return beta, Ym - Wm @ beta


def run_series(D):
    x, m = D['values'], SEASON.get(D['name'], 1); rows, choices = [], []
    lags = RIDGE_LAGS + (RIDGE_LAGS_HOURLY if D['name'] in HOURLY else [])

    def record(model, L, h, f, cfg, val, o, pred):
        y, prev = x[o + h - 1], x[o - 1]; key = dict(dataset=D['name'], model=model, lag=L, h=h)
        choices.append(dict(key, fold=f['label'], cfg=cfg, val=val, test=rmse(y, pred), persistence_rmse=rmse(y, prev)))
        rows.append(pd.DataFrame(dict(key, test_fold=f['label'], origin=o, y=y, prev=prev, ens_pred=pred)))
    for f in D['folds']:
        va, te, end = f['va_start'], f['te_start'], f['te_end']; tr = x[:va]; sc = 1.0 / max(tr.max() - tr.min(), 1e-12)
        origins, path = np.arange(va, end), {}
        if m > 1:
            path['SeasonalNaive'] = {o: seasonal_naive(x, o, m, max(HS)) for o in origins}
        for name, mod in models(m).items():
            mod = mod.fit(tr); path[name] = {o: np.asarray(mod.forward(y=x[:o], h=max(HS))['mean'], float) for o in origins}
        for h in HS:
            ov, ot = np.arange(va, te - h + 1), np.arange(te, end - h + 1); found = {}
            for name, p in path.items():
                fv, ft = np.array([p[o][h - 1] for o in ov]), np.array([p[o][h - 1] for o in ot])
                if np.all(np.isfinite(fv)) and np.all(np.isfinite(ft)):
                    found[name] = (rmse(x[ov + h - 1], fv), ft); record(name, 0, h, f, '', found[name][0], ot, ft)
            best = min(v for v, _ in found.values())
            pick = next(k for k in ORDER if k in found and found[k][0] <= (1 + TAU) * best)
            record('Stat-best', 0, h, f, pick, found[pick][0], ot, found[pick][1])
            for L in lags:
                otr = np.arange(L, va - h + 1); Wtr, Wv, Wt = (windows_at(x, L, o) for o in (otr, ov, ot)); best = None
                for enc in ('lvl', 'dif'):
                    base = lambda W: W[:, :1] if enc == 'dif' else np.zeros((len(W), 1))
                    for lam in RIDGE_PENALTIES:
                        beta, c = ridge((Wtr - base(Wtr)) * sc, (x[otr + h - 1][:, None] - base(Wtr)) * sc, lam)
                        fc = lambda W: ((((W - base(W)) * sc) @ beta + c) / sc + base(W))[:, 0]
                        v = rmse(x[ov + h - 1], fc(Wv))
                        if best is None or v < best[0]:
                            best = (v, f'{enc} lam={lam:g}', fc(Wt))
                record('Ridge-AR', L, h, f, best[1], best[0], ot, best[2])
    return pd.concat(rows, ignore_index=True), pd.DataFrame(choices)
