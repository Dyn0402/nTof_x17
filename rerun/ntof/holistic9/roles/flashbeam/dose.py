"""dose.py -- flash charge per proton of every production sub-run against the gain memory of role gainmem (parameters from cosmic muons and 12B electrons, NOT from the flash). -> subrun_gain.csv, run_gain.csv, dose.json"""
import json,numpy as np,pandas as pd
G='../gainmem/'; R='/home/dylan/PycharmProjects/nTof_x17/ntof_gamma_flash/charge_configs/results/'
E=pd.read_parquet(G+'env.parquet'); F=json.load(open(G+'fit.json')); u=E.u.values; I=E.I.values/180.
def q_(k,T):
    q=np.zeros(len(u)); x=k/(k+1/T)*.8
    for i in range(len(u)): r=k*I[i]+1/T; x=k*I[i]/r+(x-k*I[i]/r)*np.exp(-r/60); q[i]=x
    return q
S=pd.read_csv(R+'flash_charge_all_subruns.csv'); S['rn']=S.run.str.extract(r'_(\d+)').astype(int)
S=S[(S.t_start>1.785050e9)&S.quality.isin(['ok','detrended'])&(S.n_pulses>=60)].copy(); vmed=S.groupby('det').resist_v.median(); print('V',vmed.to_dict(),S.drift_v.unique()[:8]); S=S[(S.resist_v-S.det.map(vmed)).abs()<1.2]; S=S[S.drift_v.sub(700).abs()<5]
S['mid']=S.t_start+S.dur_s/2; S['y']=np.log(S.q_per_1e12p_nc); S['e']=S.q_per_1e12p_err_nc/S.q_per_1e12p_nc; lead=pd.Timestamp('2026-08-04 06:45').timestamp(); O={}; L=[]
for a in 'ABCD':
    s=S[S.det==a].copy(); p=F['A' if a=='B' else a]['v']; g=-p[2]*q_(p[0],p[1])   # pulse-weighted mean over the sub-run
    cw=np.cumsum(g*I); ci=np.cumsum(I); f=lambda c,t:np.interp(t,u+30,c); s['g']=[(f(cw,b)-f(cw,x))/max(f(ci,b)-f(ci,x),1e-9) for x,b in zip(s.t_start,s.t_start+s.dur_s)]; s['P']=np.interp(s.mid,u,E.P)*p[3]
    w=1/np.hypot(s.e,.03); post=(s.t_start>lead).astype(float).values; o={}
    bl=s.rn.values; rng=np.random.default_rng(1)
    def fit(M,y): c=np.linalg.lstsq(M*w.values[:,None],y*w.values,rcond=None)[0]; return c
    def rob(M,y):
        c=fit(M,y); k=np.ones(len(y))
        for _ in range(8): r=(y-M@c)*w.values; k=np.minimum(1,1.5/np.maximum(np.abs(r),1e-9)); W2=w.values*np.sqrt(k); c=np.linalg.lstsq(M*W2[:,None],y*W2,rcond=None)[0]
        return c
    def boot(mk,n=300):
        B=[]; ur=np.unique(bl); ix={r:np.where(bl==r)[0] for r in ur}; w0=w.values
        for _ in range(n):
            i=np.concatenate([ix[r] for r in rng.choice(ur,len(ur))]); M,y=mk(); M,y,ww=M[i],y[i],w0[i]
            try: B.append(np.linalg.lstsq(M*ww[:,None],y*ww,rcond=None)[0])
            except Exception: pass
        return np.std(B,0)
    y=s.y.values; one=np.ones(len(s)); g_=s.g.values; pc=s.P.values
    c=rob(np.c_[one,g_,pc],y); e=boot(lambda:(np.c_[one,g_,pc],y)); o['slope on gain model']=[c[1],e[1]]; o['slope on pressure term']=[c[2],e[2]]
    o['lead ratio raw']=[*np.exp(rob(np.c_[one,post],y)[1:2]),boot(lambda:(np.c_[one,post],y))[1]]; o['lead ratio corrected']=[*np.exp(rob(np.c_[one,post],y-g_-pc)[1:2]),boot(lambda:(np.c_[one,post],y-g_-pc))[1]]
    near=(np.abs(s.t_start-lead)<4*86400).values; o['lead ratio corrected, +-4 days']=[float(np.exp(np.median((y-g_-pc)[near&(post>0)])-np.median((y-g_-pc)[near&(post<1)]))),int(near.sum())]; o['raw, +-4 days']=[float(np.exp(np.median(y[near&(post>0)])-np.median(y[near&(post<1)])))]
    s['c']=y-g_-pc; s['c0']=y; r=s.groupby('rn').agg(t=('mid','mean'),n=('y','size'),raw=('c0','median'),cor=('c','median'),g=('g','median'),pul=('n_pulses','sum'),err=('e',lambda x:1/np.sqrt((1/x**2).sum()))).reset_index(); r['det']=a; r.raw-=r.raw.median(); r.cor-=r.cor.median(); L.append(r)
    rm=lambda v:float(np.sqrt(np.mean(v**2))); o['run rms raw / corrected']=[rm(r.raw),rm(r.cor)]; o['subrun rms']=[rm(s.c0-s.c0.median()),rm(s.c-s.c.median())]; o['n']=len(s); O[a]=o; s.to_csv(f'sub_{a}.csv',index=False)
    print(a,len(s),{k:np.round(v,3).tolist() for k,v in o.items()})
r=pd.concat(L); r.to_csv('run_gain.csv',index=False); json.dump(O,open('dose.json','w'),indent=1)
p=r.pivot(index='rn',columns='det',values=['raw','cor','g']); print((100*p[[(k,a) for k in('raw','cor') for a in 'ACD']]).round(0).loc[[84,96,98,106,118,120,122,124,126,128,130,132,135,139,141,143,145,147,150,160]].to_string())
