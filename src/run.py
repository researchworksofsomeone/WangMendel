"""Helpers of the notebooks: run jobs side by side and compare new forecasts with the stored ones."""
import multiprocessing as mp
import time
import numpy as np
import pandas as pd
import torch
from common import RESULTS


def _call(job):
    torch.set_num_threads(1)
    f, args = job; t = time.time(); f(*args)
    return args, time.time() - t


def run_jobs(f, jobs, processes=4):
    """f(*args) for every job, on several processes. Finished pieces are files under runs/, so a second run skips them."""
    jobs = [(f, a) for a in jobs]
    if processes == 1:
        for n, j in enumerate(jobs):
            args, s = _call(j); print(f'{n + 1}/{len(jobs)} {args} {s:.0f} s', flush=True)
        return
    with mp.get_context('fork').Pool(processes) as pool:
        for n, (args, s) in enumerate(pool.imap_unordered(_call, jobs)):
            print(f'{n + 1}/{len(jobs)} {args} {s:.0f} s', flush=True)


def compare(P, file):
    """Largest relative difference between new forecasts P and the stored file, per model (relative to the spread of the targets)."""
    W = pd.read_csv(f'{RESULTS}/{file}').set_index(['dataset', 'lag', 'h', 'origin']); rows = []
    names = {'BiLSTM-SNP (direct)': 'BiLSTM-SNP', 'LSTM-SNP (direct)': 'LSTM-SNP', 'FISformer': 'Fuzzy transformer', 'MHTSK': 'Multihead TSK',
             'AF/two-stage': 'TRACE-SNP-AF'}
    P = P.assign(model=P.model.str.replace(' (fair)', '', regex=False).replace(names))
    for (m, d), g in P[P.model.isin(W.columns)].groupby(['model', 'dataset']):
        g = g.set_index(['dataset', 'lag', 'h', 'origin']); g = g[g.index.isin(W.index)]
        if len(g):
            rows.append(dict(model=m, dataset=d, forecasts=len(g), max_difference=float(np.abs(g.ens_pred - W.loc[g.index, m]).max() / g.y.std())))
    return pd.DataFrame(rows).pivot(index='model', columns='dataset', values='max_difference')
