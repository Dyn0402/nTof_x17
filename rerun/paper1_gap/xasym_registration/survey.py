"""survey.py -- one event table per board from the raw October survey (NB_RAW, default ~/x17/nb_asym_raw; desktop only).

Columns of the table: sess, c, r (X and Y position index of the peak strip, 0..511, geometric order), s1 = alpha(+1) + alpha(-1)
and a1 = alpha(+1) - alpha(-1) of the X view, with +1 the neighbour at LARGER c (the DAQ order runs backwards inside each
64-channel connector, so the sign is flipped with respect to the October scripts), ay the same for Y, s1y the Y share.
alpha = in-phase content of a neighbour relative to the peak strip. Events 4 channels or less from a connector edge are left out.
"""
import os
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
warnings.filterwarnings('ignore')
os.environ.setdefault('NB_RAW', os.path.expanduser('~/x17/nb_asym_raw'))
G4 = Path(os.environ.get('MX17_GEANT', os.path.expanduser('~/CLionProjects/MX17_Geant')))
WORK = Path(os.environ.get('WORK_DATA', os.path.expanduser('~/x17_local'))) / 'nTof_x17/xasym_registration'
NAME = {'det3 June-15': 'A', 'det2': 'B', 'det6': 'C', 'det7': 'D', 'det4': 'E', 'det3 May': 'May', 'det1': 'det1'}


def geo(p):
    p = p % 512
    return 64 * (p // 64) + 63 - p % 64


def table(b):
    f = WORK / f'survey_{NAME[b]}.parquet'
    if f.exists():
        return pd.read_parquet(f)
    sys.path.insert(0, str(G4 / 'scratchpad/2026-10-20/r5'))
    import r5lib as R
    e = R.ev(R.BUILDS[b])
    d = pd.DataFrame(dict(sess=e['sess'], c=geo(e['px']), r=geo(e['py']), s1=e['alx'][:, 5] + e['alx'][:, 3],
                          a1=e['alx'][:, 3] - e['alx'][:, 5], ay=e['aly'][:, 3] - e['aly'][:, 5], s1y=e['ysh']))
    WORK.mkdir(parents=True, exist_ok=True)
    d.to_parquet(f)
    return d


if __name__ == '__main__':
    for b in NAME:
        d = table(b)
        print(NAME[b], len(d), d.groupby('sess').size().to_dict(), d[['s1', 'a1', 'ay', 's1y']].median().round(3).to_dict())
