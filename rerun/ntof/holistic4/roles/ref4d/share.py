import pandas as pd,numpy as np
t=pd.read_csv('tr.csv'); F=pd.read_csv('../../holistic2/far/live.csv'); E=pd.read_csv('../captrk/eff_early.csv'); w=dict(ded=122762,par=106672); print('eff_early top',E.hi.max(), 'far live hi',F.hi.max())
# pulses with chamber on: LV sums /259118 pulses; late live share from far/live.csv
lf=[];ef={'A':[],'C':[]}
for r in t.itertuples():
    q=E[(E.lo==r.lo)&(E.hi==r.hi)] if r.hi-r.lo==1 else E[:0]
    if len(q): 
        z=q[q.arm=='A'].set_index('cls').live; lf.append((z.ded*w['ded']+z.par*w['par'])/sum(w.values()))
        for a in 'AC': z=q[q.arm==a].set_index('cls'); l=z.live*pd.Series(w); ef[a].append((z.eff*l).sum()/l.sum())
    else:
        lf.append(np.nan); [ef[a].append(1.) for a in 'AC']
t['live']=lf; k=t.live.isna(); m=(F.lo+F.hi)/2; 
g=np.r_[19.5,m]; h=np.r_[t.live[t.lo==19].iloc[0],F.frac]; t.loc[k,'live']=np.interp((t.lo+t.hi)/2,g,h)[k]
print(t.live.round(3).tolist()); lv8=t.live[t.lo.between(8,11)].mean(); print('mean live share 8-12 %.3f (pairs2 .217)'%lv8, '12-26 %.3f (.547)'%t.live[t.lo.between(12,25)].mean())
tau=29.35
for a in 'AC':
    I=tau*(np.exp(-t.lo/tau)-np.exp(-t.hi/tau))*t.live*ef[a]; dt=(t.hi-t.lo)*t.live*ef[a]; L=t.lo>=30; X=np.c_[I,dt][L]; y=t[a][L]; s=np.sqrt(y); p=np.linalg.lstsq(X/s.to_numpy()[:,None],y/s,rcond=None)[0]; b=p[0]*I; c=p[1]*dt; t['b12_'+a]=b/t[a]; t['cos_'+a]=c/t[a]
    print(a,'amplitude, constant',p.round(2),'late residuals',((y-X@p)/s).round(1).tolist())
    for lo,hi in ((8,12),(12,26),(26,76)): q=(t.lo>=lo)&(t.hi<=hi); n=t[a][q].sum(); print('  %d-%d tracked own triggers %d: 12B %.3f cosmic/const %.3f rest (captures) %.3f'%(lo,hi,n,b[q].sum()/n,c[q].sum()/n,1-(b[q].sum()+c[q].sum())/n))
