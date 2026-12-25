"""gana.py -- per source: chance per gamma (or capture) of a wall single >= 25 mV, a plastic single in 1.0-1.75 / 3-7 MeV, a trigger; ratios and topology against the data excess -> gana.csv"""
import os; os.environ.setdefault('PT','2.64')
from mcdata import *; from wallrate import TH
import re; PE=[2.8,2.35,2.6,2.05]; AR='DBAC'; VOL=dict(front='TestLayer',board='TestLayer',wrap='BackScintTape',al='Mech')   # plastic edges on the gamma-step scale: mV edge / (MV*1.2): D 2.29 B 2.0 A 2.64 C 2.0
PEg=np.array([2.30,1.78,2.55,1.85])
def one(tag,vol=None):
    f=D+f'sim/{tag}_nsingles.csv'; d=pd.read_csv(f,header=None,names=['arm','g0','g1','g2','g3','p0','p1','E','t','vol','proc','first']); n=int(open(f.replace('_nsingles.csv','_n.txt')).read())
    if vol: c=pd.read_csv(f.replace('_nsingles.csv','_tally.csv'),keep_default_na=False); n=c[c.vol.str.startswith(vol)&(c.proc=='nCapture')].n.sum(); d=d[d.vol.str.startswith(vol)]
    d[['g0','g1','g2','g3','p0','p1']]=smear(d[['g0','g1','g2','g3','p0','p1']].to_numpy()); return d,n
def row(d,n):
    a=d.arm.to_numpy(int); Gm=d[['g0','g1','g2','g3']].to_numpy(); Pm=d[['p0','p1']].to_numpy(); th=np.array([TH[AR[x]] for x in a]); W=(Gm>th[:,None]).sum(); H=((Pm>1)&(Pm<1.75)).sum(); K=((Pm>3)&(Pm<7)).sum(); tr=(Gm.max(1)>.3)&(Pm.max(1)>PEg[a]); g=Gm.argmax(1); b=Pm.argmax(1); q=tr
    return dict(n=n,W=W/n,H=H/n,hard=K/n,trig=tr.sum()/n,W_H=W/max(H,1),W_hard=W/max(K,1),trig_hard=tr.sum()/max(K,1),e_th=tr.sum()**.5/max(K,1),wtail=(Gm.max(1)>.76)[q].mean() if q.any() else 0,cross=(((g==0)&(b==1))|((g==3)&(b==0)))[q].mean() if q.any() else 0,two=((Gm>=.285).sum(1)>=2)[q].mean() if q.any() else 0,ntr=q.sum())
if __name__=='__main__':
    R=[]
    for f in sorted(glob.glob(D+'sim/[cgh]*_nsingles.csv')):
        t=os.path.basename(f)[:-13]
        if t=='g22_test' or not os.path.exists(f.replace('_nsingles.csv','_n.txt')): continue
        R.append(dict(src=t,**row(*one(t,VOL[t.split('_')[1]] if t[0]=='c' else None))))
    d=MC['s3he']; d=d[(d.t>1.008)&(d.t<20.32)]
    for nm,m in(('sim 3He all',d.vol!=''),('sim capsule Al',d.vol=='He3Cap_Al'),('sim H counters',d.vol.isin(['BackScintL','BackScintR','LiqScint_1','PlasticScint']))): R.append(dict(src=nm,**row(d[m],9e6/5.33e6)))
    R=pd.DataFrame(R); R.to_csv(D+'gana.csv',index=False); pd.set_option('display.width',250); print(R.to_string(float_format=lambda x:f'{x:.4g}'))
