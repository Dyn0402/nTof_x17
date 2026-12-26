"""sens.py -- measured d ln(rate)/d ln(threshold) of captures (4-12 ms) and 12B (40-74 ms) for the plastic and the wall cut, per arm, from the full-tree candidates. -> sens.csv"""
from cells import *; import glob
H='/media/ucla/work/ntof_pass2/holistic/scint/'; N={}
def cnt(d,fp,fw):
    a=d.arm.to_numpy(); return np.bincount(a[((d[['p1','p2']].to_numpy()/TP[a]).max(1)>=fp)&((d[['s0','s1','s2','s3']].to_numpy()/TW[a]).max(1)>=fw)],minlength=4).astype(float)
V=dict(base=(1.06,1.06),pl=(1.12,1.06),wa=(1.06,1.12),wa2=(1.06,1.06/1.0))
A={(v,w):np.zeros(4) for v in('base','pl','wa') for w in('cap','b12')}
for f in sorted(glob.glob(H+'cand2/*.parquet')):
    c=pd.read_parquet(f,columns=['s0','s1','s2','s3','p1','p2','arm','t'])
    for w,(l,h) in dict(cap=(4,12),b12=(40,74)).items():
        q=c[(c.t>l)&(c.t<h)]
        for v in('base','pl','wa'): A[v,w]+=cnt(q,*V[v])
C=pd.read_parquet('cos.parquet'); r=[]
for w,dt in(('cap',8),('b12',34)):
    y={v:A[v,w]-cnt(C,*V[v])/X['cos_live_ms']*dt*X['bunches'] for v in('base','pl','wa')}; k=np.log(1.12/1.06)
    for v in('pl','wa'): s=np.log(y[v]/y['base'])/k; r.append(dict(window=w,cut=v,**dict(zip(ARM,s)),all=np.log(y[v].sum()/y['base'].sum())/k))
R=pd.DataFrame(r); R.to_csv('sens.csv',index=False); print(R.round(3).to_string())
