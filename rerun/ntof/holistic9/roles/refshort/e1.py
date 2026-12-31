from d2 import *
print('--- wall pulses .3-2 per 1000 decays, bars 1-3, 3-9')
for f,d in (('bp_cap','../short9/sim/'),('bp_w20','sim/'),('bp_w12','sim/'),('f_al','../short9/sim/'),('f_w12','sim/'),('n_al','../short9/sim/'),('n_w12','sim/'),('bp_coil','../short9/sim/')):
    h,he=tm(f,d=d); print(f,'%.1f +- %.1f | %.1f | %.2f'%(1e3*h[1:10].sum(),1e3*np.sqrt((he[1:10]**2).sum()),1e3*h[14:18].sum(),1e3*h[18:20].sum()))
print('--- 97.5 %')
lim('3He',d=3.84,lab='default 97.5 %'); lim('3He',d=3.84,ne=.3,nc=.2,nw=.06,nb=.05,lab='worst 97.5 %')
g=pd.read_csv('../short9/al28_vol.csv').set_index('name'); c=C[C.target=='3He'].groupby('name').nw.sum()*.96*.86; r={}
for k in K: ns=PL[k] if k!='al_far' else [n for n in g.index if n not in allv]; r[k]=round(float(c.reindex(ns).fillna(0).sum()/g.loc[ns].dec.sum()),2)
print('share of the 28Al made at 1-20 ms, by place',r,'weighted with bars: %.2f'%(sum(r[k]*A0[ib][2:6,i].sum() for i,k in enumerate(K))/A0[ib][2:6].sum()))
# short part: shapes against sums with my yields, and mixed fit capsule + photons from below
S=np.r_[DW[:,0],DB[:,0],DY[:,0]]; eS=np.r_[DW[:,1],DB[:,1],DY[:,1]]; Tm={k:tm(k)[0] for k in('bp_cap','bp_coil','bp_plate','g178','g613','f_al','n_al','bp_frame','al_cap','al_far','al_frame','al_post','c10_cap')}
def nn(ks,s=slice(0,29)):
    M=np.array([Tm[k][s] for k in ks]).T/eS[s,None]; x,r=nnls(M,S[s]/eS[s]); 
    try: er=np.sqrt(np.diag(np.linalg.inv(M.T@M)))
    except Exception: er=np.zeros(len(ks))
    return x,er,r**2
print('--- short part: one source, all bins (29) and split')
for k in Tm: x,er,c=nn([k]); m=Tm[k]*x[0]; ch=((S-m)/eS)**2; print(f'{k:9s} decays {x[0]:7.0f}+-{er[0]:5.0f} chi2 {c:6.1f} (walls {ch[iw].sum():.0f}, bars {ch[ib].sum():.0f}, height {ch[iy].sum():.0f}) walls .3-2 {m[1:10].sum():.0f}')
for ks in(('bp_cap','g613'),('bp_cap','g178'),('bp_cap','bp_plate'),('bp_cap','al_far'),('bp_cap','al_frame'),('bp_cap','al_post'),('bp_cap','f_al'),('bp_cap','f_al','al_far')): x,er,c=nn(ks); print('+'.join(ks),'chi2 %.1f'%c,[f'{(Tm[k]*a)[1:10].sum():.0f}+-{Tm[k][1:10].sum()*q:.0f}' for k,a,q in zip(ks,x,er)])
