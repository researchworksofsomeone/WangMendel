# Code and results: event-driven fuzzy inference for time-series forecasting

Anonymous code of the article *Event-Driven Fuzzy Inference: A Sparse-Firing TSK System for Low-Cost Time-Series Forecasting*. The repository holds the model (TRACE-SNP-AF), every baseline, the notebooks of the experiments, and the stored forecasts and test errors from which the tables are computed.

## Start here

```
pip install -r requirements.txt
jupyter notebook notebooks/08_reproduce_tables.ipynb
```

This notebook recomputes the tables of the article from `results/` in a few seconds. It needs no data files and no GPU.

To run the model itself (the ten chaotic series are included):

```
python data/get_real.py          # optional: ten of the real series; the chaotic ones are included
jupyter notebook notebooks/06_reading_the_rules.ipynb
```

## Notebooks

| Notebook | What it runs | Tables and figures |
|---|---|---|
| `01_two_stage_model` | TRACE-SNP-AF with all candidates recorded; graded, 8-bit and binary-spike versions | III, IV, V, S2, S3, S4 |
| `02_fuzzy_and_additive_baselines` | Wang-Mendel, FCM-TSK, DENFIS, eTS, HTSK, EFuNN, P-spline additive model | III, S2 |
| `03_networks_gpu` | LSTM-SNP, BiLSTM-SNP, multihead TSK, fuzzy transformer (GPU) | III, S2 |
| `04_statistical_baselines` | seasonal naive, ETS, Theta, ARIMA, ridge autoregression | III (last row), S7 |
| `05_long_windows` | windows of 24 and 48 values on the hourly series | S8 |
| `06_reading_the_rules` | trained rules, delay effects and importance, rule deletion, prototypes, online updating | Fig. 2, S5 |
| `07_dense_firing_and_snp` | dense against sparse firing; the spiking neural P realization | Section V |
| `08_reproduce_tables` | every table from the stored results | III, IV, V, S2 to S8 |

Notebooks 01, 02 and 05 take many hours for all series on four CPU cores. They save every finished piece under `runs/` and continue where they stopped. Each one starts with a list of series and windows, so that a single series can be checked, and ends with a comparison with the stored forecasts.

## Folders

- `src/`: `engine.py` (the model and its binary-spike version), `experiments.py` (two-stage selection, versions, evolving and additive baselines), `fuzzy.py`, `networks.py`, `statistical.py` (baselines), `studies.py`, `snp.py`, `ablation.py`, `tables.py`, `run.py`, `common.py` (protocol, data checks, scores, tests).
- `data/`: scripts and sources for the 23 series, see `data/README.md`.
- `results/`: forecasts of every model for every test origin, test errors of every ablation, chosen configurations, operation counts and study results, see `results/README.md`.

## Protocol in short

Windows of 5, 10 and 20 values; horizons of 1, 6 and 24 steps; five consecutive test blocks at the end of each series, each preceded by its validation block; training on everything before the validation block. One problem is one series, window and horizon. Its score is the test RMSE over the five blocks divided by that of persistence. Series scores are geometric means over the problems of a series. The Ikeda series with 20 inputs is left out of the comparisons between models, because the runs of some baselines on it did not finish; 204 problems remain.

The article also summarizes an earlier comparison at published configurations (supplementary material, last section). It used a previous version of the selection rule and is not part of this repository.
