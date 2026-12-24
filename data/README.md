# Series

The notebooks read `data/<name>.csv`, one column `value`, in time order. `src/common.py` keeps the last points stated below and refuses a file whose test blocks differ from ours.

- The ten chaotic series are included. `python data/make_chaotic.py` generates them again.
- `python data/get_real.py` fetches ten of the thirteen real series from their public sources and writes them here (needs internet access and `statsmodels`).
- Three real series need a manual download. We do not redistribute real data.

| File | Points used | Source |
|---|---|---|
| `etth1`, `etth2` | last 4,000 | `get_real.py`: ETDataset, `ETT-small/ETTh1.csv` and `ETTh2.csv`, column `OT` |
| `melbourne_temp` | 3,650 | `get_real.py`: daily minimum temperature in Melbourne, 1981 to 1990 |
| `co2_weekly` | 2,284 | `get_real.py`: weekly CO2 at Mauna Loa, `statsmodels` |
| `elnino_monthly` | 732 | `get_real.py`: monthly sea surface temperature, `statsmodels` |
| `x_exchange_rate` | last 4,000 | `get_real.py`: first column of the daily exchange rates of Lai et al. (2018) |
| `heldout_saugeen` | last 4,000 | `get_real.py`: Monash archive, `saugeenday`, daily river flow |
| `x_m4_hourly` | 1,008 | `get_real.py`: Monash archive, `m4_hourly`, series T170 |
| `x_monash_kdd_cup_2018` | last 4,000 | `get_real.py`: Monash archive, `kdd_cup_2018`, series T211 (London, station CD1, PM2.5) |
| `x_monash_pedestrian_counts` | last 4,000 | `get_real.py`: Monash archive, `pedestrian_counts`, series T9 |
| `Sunspots` | 3,265 | by hand: WDC-SILSO, monthly mean total sunspot number, January 1749 to January 2021, https://www.sidc.be/SILSO/datafiles |
| `EPL` | 3,800 | by hand: column `BbAvAHA` (average Asian-handicap away odds) of the 3,800 matches of the seasons 2009/10 to 2018/19, in file order, https://www.kaggle.com/datasets/marcohuiii/english-premier-league-epl-match-data-2000-2025 |
| `heldout_ercot` | last 4,000 | by hand: Chronos benchmark collection, `ercot`, series `COAST`, hourly load |

Gaps are interpolated linearly. The chaotic files are `MackeyGlass` (delay 17), `x_mackey_glass30`, `lorenz`, `lorenz_noisy`, `rossler`, `heldout_lorenz96`, `x_henon`, `x_ikeda`, `x_duffing` and `x_chua`; their equations are in `make_chaotic.py`.
