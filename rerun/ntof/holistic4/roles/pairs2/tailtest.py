"""tailtest.py -- the side-band test (30-60 mm from the axis, A-C): crossing electrons of the new geometry against the data; signal region NOT printed. Also the same estimator on the old sample (acscat: with the sheet, 0.9 mm fibre).
Extra Gaussian s fitted on the side band at 150-180 deg only (1-deg... 5-deg bins). -> tail.csv"""
import sys; from simlib import *; from lib import load; O=[]; EB=np.arange(150,181,5.); BOFF=52.9*3600; LIVE=pd.read_csv('cache/live.csv').live_s.to_numpy()
FLD=dict(pl=85985,wa=38871,li=139281,ls=53675)     # births per class in arms A and C, even 12B field (geant)
def crossing(classes=('pl','wa','li','ls')):
    J=[]
    for c in classes:
        b=runs(c+'_*')
        if not b: print('no',c); continue
        d,N=read(b); j=twoarm(d); j['wt']=j.wt1*j.h*FLD[c]/N; j['cls']=c; J.append(j); print(c,'born',N,'ordered pairs',len(j),'weight',j.wt.sum().round(4))
    return pd.concat(J,ignore_index=True)
def old():
    from cross import g4; j=g4('[wp][al]?.parquet'); return j.rename(columns={f'{q}{x}0{i}':f'{q}{x}{i}' for q in 'gp' for x in 'xyz' for i in '12'}).assign(wt=j.wt1,T1=j.T1)
def spec(T,f12):                                        # weight that turns the 12B spectrum above 3.5 MeV into f12 x 12B + (1-f12) x flat 3.5-7.7
    s=lambda t:np.sqrt(t*t+2*t*.511)*(t+.511)*(13.369-t)**2; t=np.linspace(3.5,13.369,2000); n=np.trapezoid(s(t),t); return f12+(1-f12)*np.where(T<7.7,(1/4.2)/(s(T)/n),0)
def data():
    d=load(); d=d[(d.w>=0)&(d.pair=='AC')].drop_duplicates(['run','sub','pid','inn','off']); o=pd.read_parquet('cache/pairs_off.parquet'); o=o[o.pair=='AC']; b=(o.doca<20)&(o.vy.abs()<45); return d,o.assign(sig=b&(o.vax<20),sb=b&o.vax.between(30,60))
def tailof(m,w,lo,hi): x=m.open.to_numpy(); k=m.sb.to_numpy(); return w[k&(x>lo)&(x<=hi)].sum()
if __name__=='__main__':
    d,o=data(); q=d[d.sb]; h=lambda x:np.histogram(x,EB)[0].astype(float); n=h(q.open[q.inn]); u=h(q.open[q.off])*16/450; c=h(o.open[o.sb])/BOFF*LIVE.sum(); T=[(100,150)]; nt=((q.open>100)&(q.open<=150)); D=(nt&q.inn).sum(); U=(nt&q.off).sum()*16/450; K=(o.sb&(o.open>100)&(o.open<=150)).sum()/BOFF*LIVE.sum()
    print('side band data 150-180:',n,'unrelated',u.round(1),'cosmic',c.round(1),'| 100-150 data',D,'unrelated %.2f cosmic %.2f'%(U,K))
    samples=dict(new=crossing()); samples['old']=old()
    for nm,j in samples.items():
        for f12 in (1.,.75):
            wj=(j.wt*spec(j.T1.to_numpy(),f12)).to_numpy() if nm=='new' else j.wt.to_numpy()
            if nm=='old' and f12<1: continue
            for kind in ('gauss','cos'):
                for s in ((.045,.050,.055,.060,.065) if kind=='gauss' else (0.,.02,.03,.035,.04,.045,.05,.055)):
                    m=smear(j,kind,s,names='AC' if nm=='new' else None) if nm=='old' else smear(j,kind,s); w=wj[m.k]*m.w.to_numpy(); r=np.array([tailof(m,w,a,b) for a,b in zip(EB[:-1],EB[1:])]); X=(n-u-c).sum(); mu=u+c+X*r/r.sum(); t=X*tailof(m,w,100,150)/r.sum(); k=m.sb&(m.open>100)&(m.open<=150); ne=np.bincount(m.k[k],w[k]); et=X/r.sum()*np.sqrt((ne**2).sum()); chi=2*(mu-n+n*np.log(np.maximum(n,1e-9)/mu)).sum(); O.append(dict(sample=nm,f12=f12,kind=kind,s=s,chi2=chi,tail=t,etail=et,exp=t+U+K,data=D,factor=(D-U-K)/t,sig_ratio=w[m.sig].sum()/w[m.sb].sum()))
    O=pd.DataFrame(O); O.to_csv('tail.csv',index=False); print(O.round(3).to_string())
