"""Inspect a CSV even when its columns do not match the default field aliases."""
import argparse
from pathlib import Path
import pandas as pd
from data_pipeline import csv_read_options
p=argparse.ArgumentParser()
p.add_argument('path',nargs='?',default=Path(__file__).with_name('demo_channel.csv'))
a=p.parse_args()
path=Path(a.path)
if not path.exists():raise FileNotFoundError(f'CSV not accessible: {path}')
df=pd.read_csv(path,nrows=5,**csv_read_options(path))
print('PATH:',path)
print('COLUMNS:',list(df.columns))
print('HEAD:\n',df.to_string(index=False))
print('DTYPES:',df.dtypes.to_dict())
