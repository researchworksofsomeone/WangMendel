"""Component and selection ablations of Table IV, computed from the candidate tables that rv_A_lag writes (runs/two_stage)."""
import glob
import os
import pandas as pd
from common import RUNS

TAU = 0.01


def pick(P, crit, parsimony=True):
    """Best candidate on `crit`; among the rule bases within 1% of it, the one with the fewest firing rules."""
    if len(P) == 0:
        return None
    b = P.loc[P[crit].idxmin()]
    if b.basis == 'fallback' or not parsimony:
        return b
    return P[(P.basis != 'fallback') & (P[crit] <= (1 + TAU) * b[crit])].sort_values(['fired', crit]).iloc[0]


def ablation_rows(folder='two_stage'):
    rows = []
    for file in sorted(glob.glob(os.path.join(RUNS, folder, '*', 'A_lag*_candidates.csv'))):
        C = pd.read_csv(file); C['enc'] = C.cfg.str.extract(r'"enc": "(\w+)"')[0]
        for key, P in C.groupby(['dataset', 'lag', 'h', 'fold']):
            fb, mode = P.basis == 'fallback', lambda Q, m: Q.modes.str.contains(rf'\b{m}\b')
            short = lambda Q: Q.loc[Q.groupby('family').loo.idxmin()]          # stage 1: the best of every family by leave-one-out
            loo = P[mode(P, 'loo')]; lfb = loo.basis == 'fallback'
            smooth_off = P[fb | (mode(P, 'nosmooth') & ~fb)]; smooth_off = smooth_off[(smooth_off.basis == 'fallback') | ~mode(smooth_off, 'combined')]
            V = {'two-stage': pick(short(loo), 'val'), 'val-only': pick(P[mode(P, 'val')], 'val'), 'loo-only': pick(loo, 'loo'),
                 'no-parsimony': pick(short(loo), 'val', parsimony=False), 'no-state': pick(short(loo[loo.stage != 'state']), 'val'),
                 'state-only': pick(short(P[fb | (P.basis == 'stateonly')]), 'val'), 'linear-only': pick(short(P[fb | (P.basis == 'linear')]), 'val'),
                 'level-only': pick(short(loo[lfb | (loo.enc == 'lvl')]), 'val'), 'difference-only': pick(short(loo[lfb | (loo.enc == 'dif')]), 'val'),
                 'triangular-only': pick(short(loo[lfb | (loo.basis == 'tri')]), 'val'),
                 'gaussian-only': pick(short(loo[lfb | loo.basis.str.startswith('gauss')]), 'val'),
                 'no-smoothness': pick(short(smooth_off), 'val'), 'no-fallback': pick(short(loo[~lfb]), 'val')}
            rows += [dict(zip(['dataset', 'lag', 'h', 'fold'], key), variant=v, test=c.test, pers=c.persistence_rmse, fired=c.fired, fam=c.family)
                     for v, c in V.items() if c is not None]
    return pd.DataFrame(rows)
