"""main12b.py -- 12B lifetime, both samples, start-time scans, splits, systematic variations -> scan.csv, splits.csv, syst.csv. All lifetimes BLINDED."""
from fit import *
import sys
H=(8.5,13.); L=(3.3,7.5); T0H=12.; T0L=20.; d=data(); ev=(d.R.run%2==0).to_numpy(); od=~ev; ALL=np.ones(len(d.R),bool)
S=pd.read_csv('slow.csv',index_col=0) if os.path.exists('slow.csv') else None
def slow(E,g=None):
    """constant from 8Li [Hz per window], and its error: A8 x (index of the earlier pulses + 8Li of the present pulse); the present pulse follows the charge per bunch of the subsample g"""
    if S is None: return (0.,0.)
    r=S.loc[f'{E[0]}-{E[1]}']; w=d.R.nb0+d.R.nb1; own=(g['Q']/g['nb'] if g is not None else (d.R.q0+d.R.q1).sum()/w.sum())*np.exp(-.045/1.21); i=np.average(d.R.i_li8,weights=w)+own; return float(r.A8)*i,float(r.eA8)*i
X13=.011*20.2/17.16*.0+0.011            # 13B atoms / 12B atoms (role yield: < 7 of 628) -> used only as a variation
def capshape(t0,t1=79.,runs=None,**k):
    """capture time profile per bin: L sample minus its fitted 12B, cosmics; smooth power law after 25 ms"""
    g=get(L,t0=t0,t1=t1,runs=runs,**k); g2=get(L,t0=25.,runs=runs,**k); o=fitL(g2,slow=slow(L)[0]); T=g['T']; A=o['p'][0]*(g2['n']-g2['cos']-smooth(g2['acc'])).sum()/(np.exp(-25/29)-np.exp(-79/29)); tau=o['tau']
    c=g['n']-A*P(T,tau)-g['cos']-g['acc']; late=T[:-1]>=25; c[late]=0; tl=tail(T,o['p'][4]*5,25.)*o['p'][3]*(g2['n']-g2['cos']-smooth(g2['acc'])).sum()/500; c=np.where(late,tl,np.maximum(c,tl)); return np.maximum(c,1e-9)
def H_(t0=12.,E=H,leak=True,runs=None,**k):
    f={a:k.pop(a) for a in('slow','x13','gain') if a in k}; g=get(E,t0=t0,runs=runs,**k); ck={a:v for a,v in k.items() if a!='t1'}; s=f.get('slow',slow(H,g)); return fitH(g,shape=capshape(t0,runs=runs,**ck)[:len(g['n'])] if leak else None,slow=s[0],eslow=s[1],x13=f.get('x13',0.),gain=f.get('gain'))
def L_(t0=25.,E=L,runs=None,**k):
    f={a:k.pop(a) for a in('slow','x13','n','free_const','shape') if a in k}; g=get(E,t0=t0,runs=runs,**k); s=f.pop('slow',slow(L,g)); return fitL(g,slow=s[0],eslow=s[1],**f)
if __name__=='__main__':
    print('runs',len(d.R),'bunches',int(d.R.nb0.sum()+d.R.nb1.sum()),'nominal pulses',round(d.R.q0.sum()+d.R.q1.sum()),'beam-off s',round(d.Toff))
    rows=[]
    for nm,rr in(('even',ev),('odd',od),('all',ALL)):
        for t0 in(8,10,12,14,16,20,25,30):
            for lk in(True,False): o=H_(float(t0),leak=lk,runs=rr); rows.append(dict(sample='H',runs=nm,leak=lk,t0=t0,tau=bl(o['tau']),err=o['err'],chi2=o['chi2'],ndf=o['ndf'],extra=o['p'][3])); 
        for t0 in(18,20,22,25,28,32,36,40): o=L_(float(t0),runs=rr); rows.append(dict(sample='L',runs=nm,t0=t0,tau=bl(o['tau']),err=o['err'],chi2=o['chi2'],ndf=o['ndf'],extra=o['p'][4]*5,tail=o['p'][3]))
    R=pd.DataFrame(rows); R.to_csv('scan.csv',index=False); print(R.round(3).to_string())
