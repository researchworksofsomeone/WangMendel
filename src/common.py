"""Settings, storage, data loading, scores and statistics shared by every module."""
import json, math, os, time, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data')              # one CSV per series, with a column "value"
RESULTS = os.path.join(ROOT, 'results')        # the stored forecasts behind the tables of the article
RUNS = os.path.join(ROOT, 'runs')              # what the notebooks write; finished pieces are reused on a second run
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SMOKE = False
COLLECT_ONLY = False
MIN_TRAIN_ROWS = 40
WF_N_FOLDS = 5
LAGS, HORIZONS = [5, 10, 20], [1, 6, 24]

# number of points used, from the end of each series, and the sum of its five test blocks (a different file is refused)
SERIES = {
    'EPL': (3800, 584.33), 'MackeyGlass': (1082, 277.3463), 'Sunspots': (3265, 18916.3), 'co2_weekly': (2284, 110118.7),
    'elnino_monthly': (732, 5022.77), 'etth1': (4000, 2687.108), 'etth2': (4000, 11366.5355),
    'heldout_ercot': (4000, 4970140.0381), 'heldout_lorenz96': (4000, 607.1104), 'heldout_saugeen': (4000, 12696.5),
    'lorenz': (3000, 413.3764), 'lorenz_noisy': (3000, 411.8009), 'melbourne_temp': (3650, 3232.9), 'rossler': (3000, 36.2068),
    'x_chua': (4000, 28.85), 'x_duffing': (4000, -17.4174), 'x_exchange_rate': (4000, 225.3164), 'x_henon': (4000, 72.0808),
    'x_ikeda': (4000, 192.5996), 'x_m4_hourly': (1008, 6402.1), 'x_mackey_glass30': (4000, 264.6093),
    'x_monash_kdd_cup_2018': (4000, 4236.3), 'x_monash_pedestrian_counts': (4000, 23344.0)}
CHAOTIC = {'MackeyGlass', 'x_mackey_glass30', 'lorenz', 'lorenz_noisy', 'rossler', 'heldout_lorenz96', 'x_henon', 'x_ikeda',
           'x_duffing', 'x_chua'}
HOURLY = ['etth1', 'etth2', 'heldout_ercot', 'x_m4_hourly', 'x_monash_kdd_cup_2018', 'x_monash_pedestrian_counts']
KIND_OF = {s: 'chaotic' if s in CHAOTIC else 'real' for s in SERIES}


def make_folds(n, block, val):
    """Five consecutive test blocks at the end of the series, each preceded by its validation block."""
    out = []
    for k in range(WF_N_FOLDS):
        te_end = n - (WF_N_FOLDS - 1 - k) * block
        te_start = te_end - block
        out.append({'label': f't{te_start}-{te_end - 1}', 'va_start': te_start - val, 'te_start': te_start, 'te_end': te_end})
    return out


def dataset(name):
    n, check = SERIES[name]
    x = pd.read_csv(os.path.join(DATA, name + '.csv'))['value'].to_numpy(float)[-n:]
    block = 43 if name == 'elnino_monthly' else 60
    if len(x) != n or abs(x[n - 5 * block:].sum() - check) > 1e-3 * max(1.0, abs(check)):
        raise ValueError(f'{name}: this file is not the series used in the article (see data/README.md)')
    return {'name': name, 'slug': name, 'kind': KIND_OF[name], 'values': x, 'n': n, 'folds': make_folds(n, block, block)}


def available(names=None):
    """The series whose files are in data/ (the ten chaotic ones are written by data/make_chaotic.py)."""
    have = [s for s in (names or SERIES) if os.path.exists(os.path.join(DATA, s + '.csv'))]
    gone = [s for s in (names or SERIES) if s not in have]
    if gone:
        print('not in data/, skipped (see data/README.md):', ', '.join(gone))
    return have


# ---------------- storage: plain CSV files under runs/ ----------------
class LocalStore:
    def add(self, path): pass


store = LocalStore()


def tn_path(*parts):
    p = os.path.join(RUNS, *parts); os.makedirs(os.path.dirname(p), exist_ok=True); return p


def tn_csv(df, *parts):
    p = tn_path(*parts); df.to_csv(p, index=False); return p


def tn_read(*parts):
    p = os.path.join(RUNS, *parts)
    return pd.read_csv(p) if os.path.exists(p) and os.path.getsize(p) > 2 else None


def check_time_budget(): pass


def trim_ram(): pass


# ---------------- scores and tests ----------------
def gm(v):
    return float(np.exp(np.mean(np.log(np.asarray(v, float)))))


def series_scores(P):
    """Score per series and model: geometric mean over (window, horizon) of the pooled test RMSE relative to persistence."""
    g = P.assign(e=(P.y - P.ens_pred) ** 2, p=(P.y - P.prev) ** 2).groupby(['model', 'dataset', 'lag', 'h'])[['e', 'p']].mean()
    return np.sqrt(g.e / g.p).groupby(level=[0, 1]).apply(gm).unstack(0)


def holm(p):
    p = np.asarray(p, float); adj = np.empty(len(p)); run = 0.0
    for r, i in enumerate(np.argsort(p)):
        run = max(run, min(1.0, (len(p) - r) * p[i])); adj[i] = run
    return adj
