"""leak.py -- current of the resist supply between the pulses: against the time since the last pulse and the protons of the last 5 min. A and C at the production voltage, runs >= 75. Pairs inside one acquisition. -> leak.csv"""
import os,sys,numpy as np,pandas as pd; sys.path.insert(0,'../../holistic9/flashbeam'); os.chdir('../../holistic9/flashbeam'); import epoch as X; os.chdir('/media/ucla/work/ntof_pass2/holistic10/flash10')
from concurrent.futures import ProcessPoolExecutor
TB=np.array([-1.5,0,1,2,3,4,5,7,10,15,30,60,300,1800,1e6]); V0=dict(A=539.75,C=524.75)
def one(a):
    run,sub=a
    try: d=pd.read_csv(f'{X.D}run_{run}/{sub}/hv_monitor.csv',usecols=['timestamp']+[X.CH[c]+k for c in 'AC' for k in(' imon',' vmon')])
    except Exception: return []
    if len(d)<200: return []
    t=pd.to_datetime(d.timestamp,format='%Y-%m-%d %H:%M:%S').dt.tz_localize('Europe/Zurich'); t=(t-pd.Timestamp('1970-01-01',tz='UTC')).dt.total_seconds().values
    i=np.clip(np.searchsorted(X.PT,t,'right'),1,len(X.PT)-1); s=t-X.PT[i-1]; nx=X.PT[i]-t; cp=np.r_[0,np.cumsum(X.PV)]; P5=(cp[np.searchsorted(X.PT,t)]-cp[np.searchsorted(X.PT,t-600)])/600   # 1e12 p/s
    o=[]
    for c in 'AC':
        I,V=d[X.CH[c]+' imon'].values*1000,d[X.CH[c]+' vmon'].values; ok=np.isfinite(I)&(abs(V-V0[c])<1.3)&(nx>1.5)
        if ok.sum()<100: continue
        g=np.digitize(s[ok],TB)-1
        for b in range(len(TB)-1):
            m=g==b
            if m.sum(): x=I[ok][m]; o.append((run,sub,c,b,m.sum(),x.mean(),np.median(x),P5[ok][m].mean(),t.mean(),x.std()))
    return o
if __name__=='__main__':
    J=[(int(r[4:]),s) for r in os.listdir(X.D) if r[4:].isdigit() and int(r[4:])>=75 for s in os.listdir(X.D+r)]
    with ProcessPoolExecutor(2) as ex: O=pd.DataFrame([x for l in ex.map(one,J,chunksize=8) for x in l],columns='run sub det b n mean med P t sd'.split())
    O.to_csv('leak.csv',index=False)
    for c,s in O.groupby('det'):
        p=s.pivot_table(index=['run','sub'],columns='b',values='mean'); N=s.pivot_table(index=['run','sub'],columns='b',values='n').fillna(0); ref=p[5].fillna(p[6]) if 5 in p else p[6]
        print(c,'runs',s.run.nunique(),'subruns',len(p))
        for b in p.columns:
            d=(p[b]-p[6]); w=np.minimum(N[b],N[6]).where(d.notna(),0); k=w>3
            if k.sum()>3: m=np.average(d[k],weights=w[k]); e=np.sqrt(np.average((d[k]-m)**2,weights=w[k])/k.sum()); print(f'  {TB[b]:7.1f}-{TB[b+1]:9.1f} s: mean {np.average(p[b].dropna(),weights=N[b][p[b].notna()]):7.2f} nA | minus 5-7 s {m:7.3f} +- {e:.3f} nA  n {int(N[b].sum())}')
        q=s[s.b.between(6,8)].groupby(['run','sub']).apply(lambda x:pd.Series(dict(I=np.average(x['mean'],weights=x.n),P=x.P.mean(),t=x.t.mean()))); off=s[(s.b>=12)].groupby(['run','sub']).apply(lambda x:pd.Series(dict(I=np.average(x['mean'],weights=x.n),t=x.t.mean())))
        print('  between pulses 5-15 s: median',q.I.median().round(2),'quartiles',q.I.quantile([.25,.75]).round(2).tolist(),'| more than 5 min after the last pulse: median',off.I.median().round(2),off.I.quantile([.25,.75]).round(2).tolist(),len(off))
        q['day']=(q.t//86400); r=[]
        for dd,y in q.groupby('day'):
            if len(y)>10: r.append(np.polyfit(y.P,y.I,1)[0])
        print('  slope of the between-pulse current with the protons of the last 10 min, per day [nA per 1e12 p/s]: median %.2f, scatter of the mean %.2f, n %d'%(np.median(r),np.std(r)/len(r)**.5,len(r)))
