"""fl.py -- shared loaders: clean cosmic columns of one chamber, box fit of the median column, half-max width, cells and bootstrap."""
import os; os.environ.setdefault('OMP_NUM_THREADS','1')
import sys,numpy as np
from pathlib import Path
R=Path('/home/dylan/PycharmProjects/nTof_x17'); H=Path(__file__).resolve().parent
sys.path[:0]=[str(R/'rerun/ntof/pass2/gaps'),str(R),str(R/'rerun/model_audit/followups/fa_gas_v_tilt'),str(R/'rerun/ntof/vt')]
import gap_methods, colsum, vt_table as V
def fitter(arm,ns=20):
    _,g,t=V.bundle_facts(arm); return colsum.GridFit(colsum.Kern(g,t),ns)
med=lambda S: np.median(S/S.max(1,keepdims=True),0)
def hw(m):
    """width between the half-maximum crossings of a median column (linear interpolation), ns; plateau = mean of the top 5 samples"""
    h=np.sort(m)[-5:].mean()/2; i=np.flatnonzero(m>h)
    if not len(i): return np.nan,np.nan
    a,b=i[0],i[-1]
    l=a-(m[a]-h)/(m[a]-m[a-1]) if a>0 else 0; r=b+(m[b]-h)/(m[b]-m[b+1]) if b<len(m)-1 else len(m)-1
    return 60*l,60*(r-l)
def load(arm,view):
    z=np.load(H/f'cos_{arm}.npz'); p=view
    k=(z[f'{p}_sat']==0)&(z[f'{p}_nsig']>=5)&(z[f'{p}_ncl']==1)
    d={n:z[f'{p}_{n}'][k] for n in ('S','nsig','q','tan_pass','rms','smax')}
    d.update(u=199.29-z['x_cen'][k],v=z['y_cen'][k]-199.29,run=z['run'][k],tm=z['tm'][k],vf=z['v_fit'][k],eid=z['eid'][k],sub=z['sub'][k],xn=z['x_ncl'][k],yn=z['y_ncl'][k])
    d['S']=d['S'].astype(float); return d
