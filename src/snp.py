"""The delay module as a spiking neural P system on quantized inputs.

QuantizedAF is the model with inputs rounded to Q levels per set spacing and Gaussian memberships rounded to multiples of 1/P.
`neuron_rules` and `simulate` are a literal simulation of the spiking rules, used to check that both give the same output."""
import json
import math
import numpy as np
import torch
from common import device
from engine import AF_BASES, AF_GRID, TraceAF
from studies import chosen


class QuantizedAF(TraceAF):
    Q, P = 16, 16

    def counts(self, U, M):
        """Spike count of each input neuron, 0 .. (M - 1) Q."""
        h = (self.HI - self.LO) / (M - 1)
        return torch.round((U.clamp(self.LO, self.HI) - self.LO) / h * self.Q)

    def fields(self, q, base, M, w):
        shape, k, _ = self.B[base]
        dist = (q[..., None] - torch.arange(M, dtype=q.dtype, device=q.device) * self.Q).abs()
        if shape == 'tri':
            B = (self.Q - dist).clamp(min=0) / self.Q
        else:
            key = dist * M + torch.arange(M, dtype=q.dtype, device=q.device)            # equal distances: the lower set fires
            fires = key <= key.kthvalue(k, dim=-1, keepdim=True).values
            B = torch.round(self.P * torch.exp(-(dist / self.Q) ** 2 / (2 * w ** 2))) / self.P * fires
        return B.reshape(q.shape[0], -1)

    def design(self, U, base, M=None, w=None, st=None):
        if not M:
            return TraceAF.design(self, U, base, M, w, st)
        q = self.counts(U, M); Uq = self.LO + q * (self.HI - self.LO) / (M - 1) / self.Q
        parts = [torch.ones(len(U), 1, dtype=U.dtype, device=U.device), Uq, self.fields(q, base, M, w)]
        if st is not None:
            parts.append(self.state_feats(Uq, st, self.B[base][2]))
        return torch.cat(parts, 1)


def version(cls, **attributes):
    """Maker for studies.compare_versions: the chosen configuration refitted with class `cls`."""
    def make(name, L, h, label):
        base, c, _ = chosen(name, L, h, label)
        if base not in AF_BASES:
            return None
        st = c.get('C') is not None
        grid = dict(AF_GRID, M=[c['M']], l0=[c['l0']], ls=[c['ls']], d=[c['d'] if st else AF_GRID['d'][0]],
                    C=[c['C'] if st else 10 ** 9], lst=[c['lst'] if st else AF_GRID['lst'][0]])
        eng = cls(grid=grid, bases={base: AF_BASES[base]}, widths=[c['w']] if c.get('w') else None, device=device)
        for k, v in attributes.items():
            setattr(eng, k, v)
        return eng
    return make


def neuron_rules(shape, kf, w, M, Q, P, m):
    """Spiking rules a^n / a^n -> a^p of the delay neuron of set m, as {n: p}. The input neuron sends n = q + Q0 spikes, Q0 = max(P, Q),
    so that every rule consumes at least as many spikes as it emits; on any other count the neuron forgets its spikes."""
    R, Q0 = {}, max(P, Q)
    for q in range((M - 1) * Q + 1):
        if shape == 'tri':
            p = Q - abs(q - m * Q)
        else:
            rank = [abs(q - j * Q) * M + j for j in range(M)]
            p = int(round(P * math.exp(-(q / Q - m) ** 2 / (2 * w ** 2)))) if sorted(rank).index(rank[m]) < kf else 0
        if p > 0:
            R[q + Q0] = p
    return R


def simulate(q, weights, rules, scale, Q0):
    """Output potential and number of firing neurons for spike counts q (N x L) and synaptic weights (L x M)."""
    N, L = q.shape; out, fired = np.zeros(N), np.zeros(N, int)
    for n in range(N):
        for k in range(L):
            c = int(q[n, k]) + Q0
            for m, R in enumerate(rules):
                if c in R:
                    assert 1 <= R[c] <= c
                    out[n] += R[c] * weights[k, m] / scale; fired[n] += 1
    return out, fired


def check_simulation(Q=16, P=16, N=300, L=10, seed=1):
    """Largest difference between the simulated system and QuantizedAF over the 14 settings of set family, k_f, width and M."""
    rng, rows = np.random.default_rng(seed), []
    for shape, kf, w in [('tri', 2, None)] + [('gauss', k, w) for k in (2, 4, 8) for w in (1.0, 2.0)]:
        for M in (16, 32):
            eng = QuantizedAF(bases={'b': (shape, kf, True)}); eng.Q, eng.P = Q, P
            q = eng.counts(torch.tensor(rng.uniform(-1.3, 1.3, (N, L))), M)
            F = eng.fields(q, 'b', M, w).reshape(N, L, M); weights = rng.normal(size=(L, M))
            rules = [neuron_rules(shape, kf, w, M, Q, P, m) for m in range(M)]
            out, fired = simulate(q.numpy().astype(int), weights, rules, Q if shape == 'tri' else P, max(P, Q))
            ref = (F * torch.tensor(weights)[None]).sum((1, 2)).numpy()
            rows.append(dict(sets=shape, kf=kf, width=w, M=M, max_difference=float(np.abs(out - ref).max()),
                             same_neurons_fire=bool((fired == (F != 0).sum((1, 2)).numpy()).all())))
    return rows
