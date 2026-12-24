# Stored results

`notebooks/08_reproduce_tables.ipynb` turns these files into the tables of the article. Forecast files have one row per test origin: `dataset, lag, h, test_fold, origin, y` (true value), `prev` (newest value before the forecast, which is the persistence forecast) and one column per model.

| File | Content |
|---|---|
| `forecasts_main.csv.gz` | the twelve models of Table III on 204 problems |
| `forecasts_statistical.csv.gz` | seasonal naive, ETS, Theta, ARIMA, best of the four (`lag` 0) and ridge autoregression |
| `forecasts_versions.csv.gz` | graded, 8-bit and binary-spike versions, 138 problems with 10 or 20 inputs |
| `forecasts_long_windows.csv.gz` | windows of 24 and 48 values on the six hourly series |
| `forecasts_gam_wide_grid.csv.gz` | P-spline additive model with the penalty grid of TRACE-SNP-AF |
| `selection_rules.csv.gz` | choice, test RMSE, number of rules and operations under every selection rule and ablation; `two-stage` is the reported model, `combined` an earlier rule that pools the two errors |
| `ablation_rows.csv.gz` | test RMSE of every component ablation under the two-stage rule |
| `baseline_choices.csv.gz`, `statistical_choices.csv.gz` | chosen configurations of the baselines, with their operation counts |
| `version_costs.csv.gz` | MACs, ACs and the 45 nm energy estimate of the versions |
| `studies/` | rule deletion, largest rules, delay curves and importance, prototypes, online updating, dense firing, quantized spiking version, baselines with fallbacks |

Two of the 23 series names: `heldout_ercot` is the ERCOT load of the zone COAST, `x_monash_kdd_cup_2018` an air-quality series of the KDD Cup 2018.

Operation counts (`mac`) are for one forecast of one horizon. The networks have one output per horizon; the outputs that are not used are not counted. `params` counts all outputs.
