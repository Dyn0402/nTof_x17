"""wrapana.py -- true pairs per tracked own-arm trigger with a 0.9 and a 1.9 mm wrap (wraprun.sh), folded with the efficiency of geant's digitised pairs by separation; change of the expected second tracks -> builds_raw.csv"""
from lib2 import *; import glob; sys_=__import__('sys'); sys_.path.insert(0,W2+'holistic2/geant'); import truth2 as T2; O=pd.read_csv(S+'norm.csv').set_index(['arm','half']); SQ=np.array([0,12,24,40,60,80,120,180,1e4]); R=pd.read_csv(S+'ratio_base.csv').set_index(['arm','half']); P=pd.read_parquet(S+'sim_pairs.parquet'); TN=pd.read_parquet(W2+'holistic2/geant/dig/truth_normal.parquet'); w='w_10.9_7'; E={}; N={}
for t in ('w19','w09','p12'):
    L=[T2.one((j+dict(w19=500,w09=700,p12=900)[t],f)) for j,f in enumerate(sorted(glob.glob(S+f'wr/{t}_*_arms.parquet')))]; N[t]=sum(x[0] for x in L); E[t]=pd.concat([x[2] for x in L]); E[t][w]=1.
E['full']=TN; N['full']=np.nan; TH=pd.read_parquet(W2+'holistic2/geant/dig/truth_heavy.parquet'); E['dens1.6']=TH; N['dens1.6']=np.nan; out=[]
for a in 'AC':
    t=TN[(TN.arm==G4[a])]; h0=np.histogram(t.s[t.kind=='pair'],SQ,weights=t[w][t.kind=='pair'])[0]/t[w].sum()*1e5; q=P[(P.arm==a)&(P.kind=='pair')]; eff=np.histogram(q.s,SQ,weights=q.w)[0]/h0; r=R.loc[(a,'all')]; base=None; print(a,'efficiency by separation',eff.round(3))
    for k in ('full','w09','w19','p12','dens1.6'):
        e=E[k]; e=e[e.arm==G4[a]]; p=e[e.kind=='pair']; n=e[w].sum(); h=np.histogram(p.s,SQ,weights=p[w])[0]/n*1e5; v=np.histogram(p.s,SQ,weights=p[w]**2)[0]/n**2*1e10; y=(h*eff).sum(); ey=((v*eff**2).sum())**.5; nr=1e5*e[w][e.kind=='near'].sum()/n; m=p.s>24; b=(1e5*p[m].groupby('born')[w].sum()/n).round(0).to_dict()
        if k=='full': base,eb,nb=y,ey,nr
        rest=r.rest*nr/nb; X=r.expected-r.pair-r.rest; tot=y+rest+X; out.append(dict(arm=a,sample=k,decays=N[k],tracked=len(e),tracked_per_decay=len(e)/N[k] if N[k]==N[k] else np.nan,pairs=len(p),true24=h[2:].sum(),true24_err=v[2:].sum()**.5,near=nr,found=y,found_err=ey,expected=tot,ratio=r.data/tot,ratio_err=r.data/tot*np.hypot(r.err/r.ratio,ey/tot),change=tot/r.expected-1,change_err=np.hypot(ey,eb)/r.expected,born=str(b)))
o=pd.DataFrame(out); o.to_csv(S+'builds_raw.csv',index=False); print(o.round(3).to_string())
