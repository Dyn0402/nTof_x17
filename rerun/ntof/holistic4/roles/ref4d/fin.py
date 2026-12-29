import pandas as pd,numpy as np,uproot
D=pd.read_csv('../captrk/den.csv'); D=D[(D.arm=='A')&(D.lo==20.)]; w=D.groupby('cls').pulses.sum(); pr=D.groupby('cls').protons.sum(); print('pulses',w.to_dict(),'protons',pr.to_dict(),pr.sum())
src=open('share.py').read().replace("w=dict(ded=122762,par=106672)","w="+repr({k:int(v) for k,v in w.items()})); exec(src)
# 3He captures per ms, live weighted by protons of the class
E2=E[E.arm=='A']; R='/home/dylan/PycharmProjects/nTof_x17/ear2_beam/data/'; v,e=uproot.open(R+'Final_evaluated_flux_Phase4_EAR2.root')['h_flux_ear2'].to_numpy(); T=19.65/(299792458.*np.sqrt(2*e/939.565e6))*1e3; n=v*np.log(e[1:]/e[:-1])*.96; cum=np.r_[0,np.cumsum(n)]; N=lambda t:np.interp(-np.log(t),-np.log(T),cum)
tot=0; rows={}
for lo in list(range(8,20))+[20,26]:
    hi=lo+1 if lo<20 else (26 if lo==20 else 76); c=(N(lo)-N(hi))*.3124*55e-6/5333/7e12
    if lo<20: z=E2[E2.lo==lo].set_index('cls').live; l=(z.ded*pr.ded+z.par*pr.par)/pr.sum()
    else: l=.70 if lo==20 else .85
    x=c*pr.sum()*l; k='8-12' if lo<12 else '12-26' if lo<26 else '26-76'; r=rows.setdefault(k,[0,0]); r[0]+=c*pr.sum(); r[1]+=x
print('captures, live captures by slice, live weighted by capture time and class',{k:np.round(v,1).tolist() for k,v in rows.items()},'sum live %.0f'%sum(v[1] for v in rows.values()))
# pairs2 table with other 12B shares
M=pd.read_csv('snap/model2.csv'); G=pd.read_csv('snap/model2_region.csv'); NEW={'A':{},'C':{}}
SW={'8-12':(.15,),'12-26':(.62,),'26-76':(.96,)}
for nm,F in (('simple ratio',{'8-12':.47,'12-26':.79,'26-76':.96}),('per-ms fit, A and C averaged',{'8-12':.57,'12-26':.92,'26-76':1.0}),('captrk capture share 12-26',{'8-12':.57,'12-26':.86,'26-76':1.0})):
    for lab,X in (('all',M),('A-C region',G[G.pair=='AC'])):
        o=X.win.map({k:v[0] for k,v in SW.items()}); f=X.win.map(F); b=X.b12*f/o; a=(X.al+X.alpair)*(1-f)/(1-o); ex=X.displaced+X.cosmic+X.crossing+a+b; s=X.win!='26-76'; print(nm,'|',lab,'| 12B %.1f Al %.1f total %.1f (was %.1f); 8-26 ms total %.1f (was %.1f), Al there %.1f (was %.1f)'%(b.sum(),a.sum(),ex.sum(),X.exp.sum(),ex[s].sum(),X.exp[s].sum(),a[s].sum(),(X.al+X.alpair)[s].sum()))
        if lab=='all': nb=~X.pair.isin(['AC','BD']); print('   neighbours %.1f (was %.1f), seen 35'%(ex[nb].sum(),X.exp[nb].sum()))
Q=pd.read_csv('snap/accept.csv').set_index(['source','pair']); C=pd.read_csv('snap/ncap.csv').set_index('win').captures_live; s=t=0
for p in ('AC','BD','AB','AD','BC','CD'):
    for win in C.index:
        if 'D' in p and win!='26-76': continue
        s+=C[win]*Q.in_region['X17 4.9 ps',p]*1e-3; t+=C[win]*Q.with_track_eff['X17 4.9 ps',p]*1e-3
for br,n_ in ((5.25e-5,'2.5e-2 x 2.1e-3'),(2.5e-2*4.7e-3,'2.5e-2 x 4.7e-3'),(5.8e-6,'5.8e-6 (8Be, per gamma)')): print(n_,'made in live time %.2g; x 4.06e-3 all pairs all times %.2g; D only after 26 ms %.2g; in region %.2g'%(238.5*br,238.5*br*4.056e-3,t*br,s*br))
