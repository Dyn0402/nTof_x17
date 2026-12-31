"""epoch.py -- flash charge from single pulses: current stacked on the pulse time, pulses with no other pulse in [-G, +G] s, own baseline from [-4.5,-1.5] s, integral [-1.5, 6.5] s. HV times are local (Europe/Zurich), pulses are unix. -> epoch.csv (sub-run, chamber), epoch_shape.csv"""
import glob,os,sys,numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor
D='/media/ucla/work/nTof_x17/gamma_flash/hvmon/'; CH=dict(A='5:1',B='5:2',C='5:3',D='5:4')
P=pd.read_parquet('../gainmem/pulses.parquet').sort_values('unix_ts'); PT,PV=P.unix_ts.values,P.intensity_e10.values/100
E=np.arange(-6,12.01,.5)
def one(a):
    run,sub=a; f=f'{D}run_{run}/{sub}/hv_monitor.csv'
    try: d=pd.read_csv(f,usecols=['timestamp']+[c+' imon' for c in CH.values()]+[c+' vmon' for c in CH.values()])
    except Exception as e: return []
    if len(d)<60: return []
    t=pd.to_datetime(d.timestamp).dt.tz_localize('Europe/Zurich').astype('int64').values
    t=t/1e9 if t.max()>1e15 else t.astype(float); t=t/(1e-3 if t.max()<1e7 else 1); dt=np.median(np.diff(t))
    i=np.where((PT>t[0]+8)&(PT<t[-1]-14))[0]; o=[]
    for G in (5.5,8.):
        k=[j for j in i if PT[j]-PT[j-1]>G and PT[j+1]-PT[j]>G]
        for ch,c in CH.items():
            I=d[c+' imon'].values; Q=[]; H=np.zeros(len(E)-1); N=np.zeros(len(E)-1)
            for j in k:
                u=t-PT[j]; m=(u>-7)&(u<13); uu,x=u[m],I[m]; b=(uu>-4.5)&(uu<-1.5); s=(uu>-1.5)&(uu<G)
                if b.sum()<2 or s.sum()<5: continue
                b0=x[b].mean(); Q.append(((x[s]-b0).mean()*(G+1.5)*1000,PV[j])); h=np.clip(np.digitize(uu,E)-1,0,len(H)-1); np.add.at(H,h,(x-b0)*1000); np.add.at(N,h,1)
            if len(Q)<5: continue
            Q=np.array(Q); r=Q[:,0]; w=np.clip(r,np.median(r)-6*1.48*np.median(abs(r-np.median(r))),np.median(r)+6*1.48*np.median(abs(r-np.median(r))))
            o.append(dict(run=run,subrun=sub,det=ch,G=G,n=len(Q),t=t.mean(),q=w.sum()/Q[:,1].sum(),e=np.std(w)*len(w)**.5/Q[:,1].sum(),v=d[c+' vmon'].median(),dt=dt,p=Q[:,1].mean(),H=(H/np.maximum(N,1)).round(3).tolist()))
    return o
if __name__=='__main__':
    J=[(int(r[4:]),s) for r in os.listdir(D) if r[4:].isdigit() and int(r[4:])>=75 for s in os.listdir(D+r)]
    with ProcessPoolExecutor(2) as ex: O=[x for l in ex.map(one,J,chunksize=8) for x in l]
    O=pd.DataFrame(O); S=O[O.G==8].copy(); O.drop(columns='H').to_csv('epoch.csv',index=False)
    for a in 'ABCD':
        s=S[(S.det==a)&(S.v.sub(S[S.det==a].v.median()).abs()<1.5)]; h=np.average(np.array(s.H.tolist()),axis=0,weights=s.n); print(a,'n',s.n.sum(),'shape nA per .5 s from -6 s:',h.round(1).tolist())
