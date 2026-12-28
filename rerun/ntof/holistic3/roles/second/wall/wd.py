"""wd.py -- every plastic pulse >= 1.4 MeV of the 36 production sub-runs with the wall group that goes with it (both ends within 60 ns, sum of mV), at the true time and at 4 shifted times. -> wall/wd.parquet"""
import sys,glob,numpy as np,pandas as pd
sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic2/escale'); import scint_cal as SC
H='/media/ucla/work/ntof_pass2/holistic/trigger/pulses/'; fs=sorted(f for f in glob.glob(H+'run_*.parquet') if 'bunches' not in f); k0=int(sys.argv[1]); O=[]; B=[]; OFF={}
def near(ks,kt,w):        # index of nearest in sorted ks
    j=np.clip(np.searchsorted(ks,kt),1,len(ks)-1); j=np.where(np.abs(ks[j]-kt)<np.abs(ks[j-1]-kt),j,j-1); return j,ks[j]-kt
for n,f in enumerate(fs):
    if n%2!=k0: continue
    d=pd.read_parquet(f); b=pd.read_parquet(f.replace('.parquet','.bunches.parquet')); d=d[d.bunch.isin(b.bunch)&(d.t_ns>5e5)]; B.append(dict(f=n,ppp=b.intensity_e10.sum()/700.,nb=len(b))); d['k']=(d.bunch-d.bunch.min()).astype('f8')*1e8+d.t_ns
    for a in range(4):
        A='ABCD'[a]; w=d[d.det==a]; W=[]
        for g in range(4):
            u=w[w.detn==2*g+1].sort_values('k'); v=w[w.detn==2*g+2].sort_values('k'); j,dt=near(v.k.to_numpy(),u.k.to_numpy(),60); ok=np.abs(dt)<60; s=u.mV.to_numpy()[ok]+v.mV.to_numpy()[j[ok]]; W.append((u.k.to_numpy()[ok]+dt[ok]/2,s,np.log(u.mV.to_numpy()[ok]/v.mV.to_numpy()[j[ok]])))
        p=d[d.det==a+4].copy(); p['E']=np.where(p.detn==1,SC.plastic_MeV(p.mV,A+'1')[0],SC.plastic_MeV(p.mV,A+'2')[0]); p=p.sort_values('k'); q=p[(p.E>=1.4)|(p.E<0)]; r=pd.DataFrame(dict(f=n,arm=a,bar=q.detn,t=q.t_ns/1e6,E=q.E,mV=q.mV))
        for bb in(1,2):        # other bar within 12 ns
            o=p[p.detn==3-bb]; m=(q.detn==bb).to_numpy(); j,dt=near(o.k.to_numpy(),q.k.to_numpy()[m],12); r.loc[m,'Eo']=np.where(np.abs(dt)<12,o.E.to_numpy()[j],0)
        for g in range(4):
            tk,s,lr=W[g]; m=s>=.5*SC.edge(f'W{A}{g+1}'); tk,s,lr=tk[m],s[m],lr[m]
            j,dt=near(tk,q.k.to_numpy(),0); hb=[]
            for bb in(1,2):
                x=dt[(q.detn==bb).to_numpy()&(np.abs(dt)<100)&(q.E>2.5).to_numpy()]; h,e=np.histogram(x,np.arange(-100,101,2)); c=e[h.argmax()]+1; hb.append(np.median(x[np.abs(x-c)<8]))
            OFF[n,a,g]=hb; c=np.where(q.detn==1,hb[0],hb[1])
            for i,sh in enumerate((0,60,-60,120,-120)): j,dt=near(tk,q.k.to_numpy()+c+sh,0); ok=np.abs(dt)<12; r[f'w{g}_{i}']=np.where(ok,SC.wall_MeV(s[j],f'{A}{g+1}')[0],0).astype('f4'); 
            j,dt=near(tk,q.k.to_numpy()+c,0); r[f'l{g}']=np.where(np.abs(dt)<12,lr[j],np.nan).astype('f4'); r[f'dt{g}']=np.where(np.abs(dt)<60,dt,np.nan).astype('f4')
        O.append(r)
    print(f,len(d),flush=True)
pd.concat(O).to_parquet(f'wall/wd_{k0}.parquet',index=False); pd.DataFrame(B).to_csv(f'wall/wd_b{k0}.csv',index=False)
z=pd.DataFrame([dict(n=k[0],a=k[1],g=k[2],o1=v[0],o2=v[1]) for k,v in OFF.items()]); print(z.groupby(['a','g'])[['o1','o2']].agg(['median','std']).round(1))
