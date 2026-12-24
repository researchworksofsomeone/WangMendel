"""Fetches ten of the thirteen real series from their public sources and writes them to data/<name>.csv.

    python data/get_real.py

The other three (Sunspots, EPL, heldout_ercot) need a manual download, see data/README.md. src/common.py checks every file
against the one used in the article."""
import gzip
import io
import os
import urllib.request
import zipfile
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ETT = 'https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/{}.csv'
MELBOURNE = 'https://raw.githubusercontent.com/jbrownlee/Datasets/master/daily-min-temperatures.csv'
EXCHANGE = 'https://raw.githubusercontent.com/laiguokun/multivariate-time-series-data/master/exchange_rate/exchange_rate.txt.gz'
MONASH = 'https://zenodo.org/api/records/{}/files/{}.zip/content'
MONASH_SERIES = {                     # record, file, name of the series in the archive
    'heldout_saugeen': (4656058, 'saugeenday_dataset', None),
    'x_m4_hourly': (4656589, 'm4_hourly_dataset', 'T170'),
    'x_monash_pedestrian_counts': (4656626, 'pedestrian_counts_dataset', 'T9'),
    'x_monash_kdd_cup_2018': (4656719, 'kdd_cup_2018_dataset_with_missing_values', 'T211')}


def fetch(url):
    with urllib.request.urlopen(url, timeout=300) as r:
        return r.read()


def save(name, values):
    v = pd.Series(np.asarray(values, float)).interpolate(limit_direction='both')
    pd.DataFrame({'value': v}).to_csv(os.path.join(HERE, name + '.csv'), index=False)
    print(f'{name:28s} {len(v)} values')


def monash(record, file, series):
    z = zipfile.ZipFile(io.BytesIO(fetch(MONASH.format(record, file))))
    for line in z.read(z.namelist()[0]).decode('latin1').split('@data')[1].strip().split('\n'):
        parts = line.strip().split(':')
        if series is None or parts[0] == series:
            return [np.nan if v == '?' else float(v) for v in parts[-1].split(',')]
    raise ValueError(f'{series} not in {file}')


def main():
    for name, file in (('etth1', 'ETTh1'), ('etth2', 'ETTh2')):
        save(name, pd.read_csv(io.BytesIO(fetch(ETT.format(file))))['OT'])
    save('melbourne_temp', pd.to_numeric(pd.read_csv(io.BytesIO(fetch(MELBOURNE)))['Temp'], errors='coerce'))
    save('x_exchange_rate', np.loadtxt(io.StringIO(gzip.decompress(fetch(EXCHANGE)).decode()), delimiter=',')[:, 0].astype(np.float32))
    for name, (record, file, series) in MONASH_SERIES.items():
        save(name, monash(record, file, series))
    import statsmodels.api as sm
    save('co2_weekly', sm.datasets.co2.load_pandas().data['co2'])
    save('elnino_monthly', sm.datasets.elnino.load_pandas().data.iloc[:, 1:].to_numpy(float).ravel())


if __name__ == '__main__':
    main()
