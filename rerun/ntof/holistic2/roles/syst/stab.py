"""stab.py -- stability of the key rates by run, by pulse type, by day and night (within runs), odd / even runs. Late = 28-74 ms (track shapes 26-76), captures = 9-12 ms.
inputs: cache/bunch.parquet (c_trig.py), cache/late_trk.parquet (c_trk.py), trigger/livetime_sub.csv. -> stab_run.csv (per run), stab_split.csv (per split and quantity)"""
import numpy as np,pandas as pd
from sept26_prelim_analysis.pass1_tracks import hv_ok
B=pd.read_parquet('cache/bunch.parquet'); T=pd.read_parquet('cache/late_trk.parquet'); L=pd.read_csv('/media/ucla/work/ntof_pass2/holistic/trigger/livetime_sub.csv')
h=pd.to_datetime(B.t0,unit='s').dt.tz_localize('UTC').dt.tz_convert('Europe/Paris'); print('clock check', h.iloc[0], B.run.iloc[0]); B['day']=h.dt.hour.between(8,19); B['date']=h.dt.strftime('%m-%d'); B['cls']=np.where(B.I>=600,'ded','par')
T['run']=T.run.astype(str); th=pd.to_datetime(T.t_wall,unit='s').dt.tz_localize('UTC').dt.tz_convert('Europe/Paris'); T['day']=th.dt.hour.between(8,19); T['cls']=np.where(T.intensity_e10>=600,'ded','par')
B['cls']=B.cls.astype(str); COS=dict(l=23.5*.046,e=23.5*.003); COSA=dict(A=5.89,B=5.90,C=5.97,D=5.70)
# live fraction per run and class: recorded / true in each fine bin, then applied as an average weight in the slice
def lf(lo,hi):
    q=L[(L.lo>=lo-.01)&(L.hi<=hi+.01)].groupby(['run','cls','lo'])[['nb','protons','ms_total','live_ms','k_live','k_all']].sum(); true=q.k_live/q.live_ms*q.ms_total; g=pd.DataFrame(dict(true=true,rec=q.k_all,v=(q.ms_total/q.live_ms)**2*q.k_live)).groupby(['run','cls']).sum(); g['w']=g.true/g.rec; g['rel']=np.sqrt(g.v)/g.true; return g
W={'l':lf(28,74),'e':lf(9,12)}; ZS=dict(A=.18,B=.42,C=.22,D=.18); RUN=sorted(B.run.unique(),key=lambda r:int(r[4:]))
def rate(b,s,a=None):
    # ZS: arm shares of the triggers without a Micromegas hit (trigger T5), which carry no arm flag
    """dead-time corrected triggers per 7e12 protons, cosmics subtracted, and its statistical error"""
    if a=='A': b=b[hv_ok(b.t0,'A')]
    y=v=0.
    for (r,c),g in b.groupby(['run','cls']):
        w=W[s].w.get((r,c),np.nan); n=g[f'n_{s}'].sum()
        if not np.isfinite(w): continue
        if a: k=g[f'{a}_{s}'].sum()+ZS[a]*g[f'z_{s}'].sum(); y+=k*w; v+=k*w*w
        else: y+=n*w; v+=n*w*w
    P=b.I.sum()*1e10/7e12; c=(COSA[a]*(.046 if s=='l' else .003) if a else COS[s])*len(b); return (y-c)/P,np.sqrt(v)/P
def med(x):
    x=np.sort(np.asarray(x,float)); x=x[np.isfinite(x)]; n=len(x)
    if n<50: return np.nan,np.nan
    q=np.quantile(x,[.5,.5+.5/np.sqrt(n),.5-.5/np.sqrt(n)]); return q[0],(q[1]-q[2])/2
def frac(k,n): p=k/n; return p,np.sqrt(max(p*(1-p),1./n)/n)
def tq(t,b,a):
    """track quantities of chamber a: own-arm events"""
    o={}; t=t[(t.arm==a)&t.trig_this_arm&~t.corner_fake.astype(bool)]; pl=t.point_like.fillna(False).astype(bool); cl=t[~pl]; key=['run','subrun','tag','event_id']
    e=cl.groupby(key,observed=True).size(); N=len(e)
    if N<300: return o
    b=b[hv_ok(b.t0,'A')] if a=='A' else b; k=b[f'{a}_l'].sum()+ZS[a]*b.z_l.sum(); k2=cl[cl.t_since_flash_ns.between(28e6,74e6)]; ne=len(k2.drop_duplicates(key)); o['tracked per own trigger']=frac(ne,k)
    sg=cl.groupby(key,observed=True).s.first(); o['pointing |s|<30 mm']=frac((sg.abs()<30).sum(),N); o['far |s|>60 mm']=frac((sg.abs()>60).sum(),N)
    o['second track (raw)']=frac((e>1).sum(),N); o['X-ray point']=frac(pl.sum(),N)
    p=cl[cl.s.abs()<40]; o['wall signal [mV]']=med(p.wall_mv_this_arm); o['plastic signal [mV]']=med(p.plastic_mv_this_arm); o['gas charge [ADC]']=med(p.q_total)
    q=np.quantile(sg.dropna(),[.16,.84]); o['68 % width of s [mm]']=((q[1]-q[0])/2,(q[1]-q[0])/2*1.3/np.sqrt(2*N)); return o
def allq(b,t):
    o={}; o[('late triggers per 7e12 p','sum')]=rate(b,'l'); o[('capture triggers per 7e12 p','sum')]=rate(b,'e')
    for a in 'ABCD': o[('late triggers per 7e12 p',a)]=rate(b,'l',a); o[('capture triggers per 7e12 p',a)]=rate(b,'e',a)
    for a in 'ACD':
        for k,v in tq(t,b,a).items(): o[(k,a)]=v
    return o
if __name__=='__main__':
    R=[]; gb={r:g for r,g in B.groupby('run')}; gt={r:g for r,g in T.groupby('run')}
    for r in RUN:
        b=gb[r]; t=gt[r]
        for sp,f in (('all',lambda x:np.ones(len(x),bool)),('ded',lambda x:(x.cls=='ded').to_numpy()),('par',lambda x:(x.cls=='par').to_numpy()),('day',lambda x:x.day.to_numpy()),('night',lambda x:~x.day.to_numpy())):
            bb=b[f(b)]
            if len(bb)<200: continue
            for (q,a),(y,e) in allq(bb,t[f(t)]).items(): R.append(dict(run=int(r[4:]),split=sp,q=q,arm=a,y=y,e=e,pulses=len(bb),t0=b.t0.mean(),date=b.date.iloc[0]))
        print(r,len(b),flush=True)
    pd.DataFrame(R).to_csv('stab_run.csv',index=False)
