import numpy as np,pandas as pd
S=pd.read_csv('sparks.csv'); S=S[(S.run>=84)&(S.dip>3)]; st=S.t.to_numpy()
C=['run','tag','ev','t','ms','x_local','y_local','x_p0','y_p0','x_w','y_w','x_t0','y_t0','x_q_u90','y_q_u90','x_q_uend','y_q_uend','wall_B','coinc_B','gated','x_q_sum','y_q_sum','x_n_strips','tanx','censored_window']
def fit(x,w,it=15,s0=None):
    k=np.isfinite(x)&np.isfinite(w); x=x[k];w=w[k]; a,b=np.polyfit(x,w,1)
    for _ in range(it):
        r=w-a*x-b; s=1.4826*np.median(abs(r-np.median(r))); k=abs(r)<2*s; a,b=np.polyfit(x[k],w[k],1)
    r=w-a*x-b; s=1.4826*np.median(abs(r)); return a,b,s,s/np.std(x)/len(x)**.5*1.25
if __name__=='__main__':
    for arm in 'AC':
        d=pd.read_parquet(f'cache/trk_{arm}.parquet',columns=C,filters=[('gated','==',True),('ms','>=',25),('run','>=',140),('run','<',147)]); d=d[(d.x_local.abs()<110)&(d.y_local.abs()<110)]
        for p in 'xy': a,b,s,e=fit(d[p+'_local'].to_numpy(float),d[p+'_w'].to_numpy(float)*1000); print(arm,p,len(d),'slope*239.1',round(a*239.1,2),'+-',round(e*239.1,2),'s/v',round(s/abs(a*239.1),4), 'offset x=',round(-b/a,1))
    d=pd.read_parquet('cache/b.parquet',columns=C,filters=[('ms','>=',20)]); d=d[d.wall_B&d.t.notna()]
    i=np.searchsorted(st,d.t.to_numpy()+1.5,'right')-1; d['s']=np.where(i>=0,d.t-st[np.maximum(i,0)],np.nan); d.to_parquet('cache/v0.parquet'); d=d[(d.x_local.abs()<110)&(d.y_local.abs()<110)]
    e=[-1,1,3,6,10,15,20,30,45,60,90,120,180,240,360,600,1200,3600]
    for lo,hi in zip(e[:-1],e[1:]):
        g=d[(d.s>=lo)&(d.s<hi)]; o=[]
        for p in 'xy':
            a,b,s,er=fit(g[p+'_local'].to_numpy(float),g[p+'_w'].to_numpy(float)*1000); r=np.corrcoef(g[p+'_local'],g[p+'_w'])[0,1]; o.append(f'{p}: v {a*239.1:7.2f}+-{er*239.1:.2f} s/v {s/abs(a*239.1):.3f} r {r:.2f} x0 {-b/a:6.1f}')
        print(f'{lo:5}-{hi:5} s n={len(g):6}',' | '.join(o),f'| u90 {g.x_q_u90.median():.0f} {g.y_q_u90.median():.0f} uend {g.x_q_uend.median():.0f} q {g.x_q_sum.median():.0f} {g.y_q_sum.median():.0f} ns {g.x_n_strips.median():.0f} t0 {g.x_t0.median():.0f} {g.y_t0.median():.0f}')
