"""elmix.py -- share of aluminium allowed in the extra captures when the rest is iron or chlorine (share of the hard pulses); kg needed; closure of the two incidence models on aluminium -> elmix.csv, elneed.csv, fig_elfit.png"""
import elfit as F,numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
hd=(F.EB[:-1]>=3)&(F.EB[:-1]<7); T0=F.tmpl; O=[]; n=lambda t:t/t[hd].sum()
for o in('Fe','Cl','Cu'):
    for em in(3.,1.):
        for f in np.arange(0,1.01,.1):
            F.tmpl=lambda e,r='iso',d=False:f*n(T0('Al',r,d))+(1-f)*n(T0(o,r,d)); c,nd,par,A=F.fit('x',tail=True,emin=em); O.append(dict(rest=o,emin=em,share_Al=f,chi2=c,ndf=nd,gain=100*par[0]))
F.tmpl=T0; O=pd.DataFrame(O); O.to_csv('elmix.csv',index=False); print(O.pivot(index='share_Al',columns=['rest','emin'],values='chi2').round(0).to_string())
k=lambda t,a,b:t[(F.EB[:-1]>=a)&(F.EB[:-1]<b)].sum()
for e in('Al','Fe'):
    m=F.Z[f'Z{F.EL[e]}_3He'].sum(1)[0]; print(e,'room',[round(k(m,a,b)/k(m,3,7),3) for a,b in((1,2),(5,7),(7,9))],{r:[round(k(T0(e,r),a,b)/k(T0(e,r),3,7),3) for a,b in((1,2),(5,7),(7,9))] for r in('iso','front')})
# size: 130 kg of steel at .57 m gives 28.6 / 30.6 / 116 hard pulses (../metal); other elements scaled with sigma/A x hard counts per capture
S={'Al':(.231,26.98),'Fe':(2.56,55.85),'Cu':(3.78,63.55),'Ni':(4.49,58.69),'Cr':(3.05,52.),'N':(.0747,14.01),'Cl':(33.5,35.45),'Mn':(13.3,54.94)}; q=lambda e:S[e][0]/S[e][1]*T0(e)[hd].sum(); R=[]
for e in S: R.append(dict(el=e,hard_per_1e3_captures=1e3*T0(e)[hd].sum(),per_kg_rel_Fe=q(e)/q('Fe'),**{f'kg_{p}':m/(g/130)/(q(e)/q('Fe')) for p,m,g in(('none',86,28.6),('B4C',183,30.6),('3He',651,116))}))
R=pd.DataFrame(R); R.to_csv('elneed.csv',index=False); print(R.round(2).to_string())
fg,ax=plt.subplots(1,3,figsize=(12,4.2),sharey=True); c=(F.E2[1:]+F.E2[:-1])/2; C=dict(mix='#777777',Al='#2c7fb8',Fe='#d95f02',Cl='#1b7837',Ni='#762a83')
for x,(p,l) in zip(ax,(('none','no target'),('B4C','B$_4$C'),('3He','$^3$He'))):
    for e,cl in C.items():
        chi,nd,par,A=F.fit(e,tail=True,emin=3.); a,d,s,qq,g,t=A[p]; u=c>3; x.errorbar(c[u]+.06*(list(C).index(e)-2),(d/qq)[u],(s/qq)[u],fmt='o',ms=3,lw=.8,color=cl,label=f'{"Geant4 mixture" if e=="mix" else e}: χ² {chi:.0f}/{nd}')
    x.axhline(1,color='k',lw=.7); x.set(title=l,xlabel='energy in the plastic [MeV]',ylim=(.4,1.7),xlim=(3,10)); x.grid(alpha=.25)
ax[0].set_ylabel('data / best fit'); ax[0].legend(frameon=False,fontsize=7.5); fg.tight_layout(); fg.savefig('fig_elfit.png',dpi=150)
