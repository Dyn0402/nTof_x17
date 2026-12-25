import warnings; warnings.filterwarnings('ignore')
import pandas as pd,numpy as np
from edge2 import *
C=pd.read_parquet('live_cand.parquet')
for lab,c0 in(('t>12',C[C.t>12]),('t<8',C[C.t<8])):
    print(lab)
    for a,k,c in CH:
        d,x0=sel(c0,a,k,c); y=d.x/x0; b=[.7,.8,.85,.9,.94,.97,1,1.03,1.06,1.1,1.15,1.2,1.3,1.4,1.6,2]; g=d.groupby(pd.cut(y,b)).f; m=g.mean().round(2).tolist(); print('ABCD'[a],k[:2],c,f'{x0:.0f}',m,g.size().tolist())
