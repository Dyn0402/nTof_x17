"""closure.py -- late triggers above one common deposited energy in every bar (40-78 ms, wall group above 1.15 x edge, cosmics subtracted) over the capsule 12B simulation with scint_cal: decays per 7e12 p that each bar needs. One number for all bars = the scales agree. Even and odd runs. -> closure.csv"""
from stage1 import *; import scint_cal as SC_; b12,n=sim('b12_[0-9]'); inv_s={v:k for k,v in SIM.items()}; fr=np.exp(-40/29.14)-np.exp(-78/29.14); ur=np.unique(run); R=[]
WE=np.array([[1.15*EW[f'{a}{g}'] for g in(1,2,3,4)] for a in ARM])
for b in BARS:
    a=b[0]; j=int(b[1])-1; ai=ARM.index(a); q=b12[b12[:,1]==inv_s[ai]]; rng=np.random.default_rng(8); acc={}
    pm=np.stack([SC_.smear_mV(np.tile(q[:,i],4),f'{a}{k+1}',rng) for k,i in enumerate((3,10))],1); w=np.stack([SC_.smear_wall_mV(np.tile(q[:,i],4),f'{a}{k+1}',rng) for k,i in enumerate((17,20,23,26))],1); o=(w>WE[ai]).any(1)&(pm[:,j]/K0[b]>pm[:,1-j]/K0[a+str(2-j)])
    for sel,rr in(('all',None),('even',ur[ur%2==0]),('odd',ur[ur%2==1])):
        pr=D['meta'][np.ones(len(run),bool) if rr is None else np.isin(run,rr),1].sum()
        for ec in(3.3,3.8,4.5,5.5):
            m=float(SC_.plastic_mV(ec,b)); y,v=b12data(b,np.array([m,1e4]),rr); s=(o&(pm[:,j]>m)).sum()/4/n; de=float(np.interp(ec,SC_._G,SC_.P.loc[b,[f'err_{g:g}' for g in SC_._G]].to_numpy(float))); s2=(o&(pm[:,j]*(1+de)>m)).sum()/4/n
            R.append(dict(bar=b,sel=sel,Ecut=ec,decays=y[0]/pr/fr/s,stat=np.sqrt(v[0])/pr/fr/s,scale=abs(s2/s-1)*y[0]/pr/fr/s))
R=pd.DataFrame(R); R.to_csv(H+'closure_'+POSE+'.csv',index=False)
for s in('all','odd'): x=R[R.sel==s]; print(s); print(x.pivot(index='Ecut',columns='bar',values='decays').round(0).to_string())
x=R[R.sel=='all']; print(x.pivot(index='Ecut',columns='bar',values='scale').round(0).to_string()); print(x.groupby('Ecut').decays.agg(lambda q:q.std()/q.mean()).round(3).to_dict())
