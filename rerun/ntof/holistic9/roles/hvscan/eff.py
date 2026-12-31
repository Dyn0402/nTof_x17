"""eff.py -> eff.csv: one row per acquisition, chamber, view (x, y, xy = both): efficiency at late times, charge quantiles, size, duration"""
from lib import *
import sys,warnings; warnings.filterwarnings('ignore')
NMIN=3
def effi(kon,non,koff,noff):
    p,b=kon/non,koff/noff; e=(p-b)/(1-b); s=np.hypot(np.sqrt(max(p*(1-p),.5/non)/non)/(1-b),(1-p)/(1-b)**2*np.sqrt(max(b*(1-b),.5/noff)/noff)); return e,s,b
def rows(R,k,plast=1.1,wall=1.15,t0=25,t1=76,tag='common'):
    F=R['F']; arm=sel(F,t0,t1,plast,wall); out=[]
    for i,a in enumerate(ARMS):
        on,off=arm==i,(arm>=0)&(arm!=i)&~F[f'wall_{a}'].fillna(False).to_numpy(bool)
        if on.sum()<30: continue
        D=R[a]; H={v:(D[v].n>=NMIN).to_numpy() for v in 'xy'}; H['xy']=H['x']&H['y']; H1={v:(D[v].nst>=1).to_numpy() for v in 'xy'}
        for v in ('x','y','xy'):
            h=H[v]; e,s,b=effi(h[on].sum(),on.sum(),h[off].sum(),off.sum()); r=dict(acq=k,tag=tag,run=k.split('__')[0],sub=k.split('__')[1],ch=a,view=v,Vm=R['set'][a][0],Vd=R['set'][a][1],non=int(on.sum()),noff=int(off.sum()),eff=e,err=s,acc=b)
            if v!='xy':
                d=D[v]; I=R[a+v+'info']; q=np.where(h,d.q.fillna(0),0); A=np.where(h,d.a.fillna(0),0)
                for nm,x in (('q',q),('a',A)):
                    for qq in (.5,.6,.7): r[f'{nm}{int(qq*100)}']=np.quantile(x[on],qq)
                rng=np.random.default_rng(1); idx=np.where(on)[0]; bs=np.quantile(q[rng.choice(idx,(200,len(idx)))],[.5,.6,.7],axis=1)
                with np.errstate(all='ignore'): L=np.log(bs); r['lq60e']=np.std(L[1][np.isfinite(L[1])]); r['lq50e']=np.std(L[0][np.isfinite(L[0])]); r['lq70e']=np.std(L[2][np.isfinite(L[2])])
                m=on&h; r['nstr']=np.median(d.n[m]); r['nstr_mean']=d.n[m].clip(upper=40).mean(); r['sat']=(d.sat[m]>0).mean(); r['qmed']=np.median(d.q[m]); r['amed']=np.median(d.a[m]); r['tspan']=np.median((d.t1-d.t0)[m&(d.n>=5)]) if (m&(d.n>=5)).sum()>20 else np.nan
                r['tp_first']=np.median(d.tp0[m]); r['tp_last']=np.quantile(d.tp1[m],.8); r.update(sig=I['sig'],raw=I['raw'],cm=I['cm'],dead=I['dead'],nstrip_off=d.nst[off].mean(),nhit_pre=d.nhit_pre[(R['dt']>25)].mean(),ns=I['ns'])
            out.append(r)
    return out
if __name__=='__main__':
    T=[]
    for f in sorted(glob.glob('meas/*.pkl')):
        R=pd.read_pickle(f); k=os.path.basename(f)[:-4]
        if R['F'] is None: continue
        T+=rows(R,k); T+=rows(R,k,plast=0.,wall=0.,tag='loose')
    T=pd.DataFrame(T); T.to_csv('eff.csv',index=False); print(len(T))
