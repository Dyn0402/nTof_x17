"""budget12.py -- 12B measured / predicted for four capsules, errors sampled; atoms from prof12, acceptance from fibre_fn. No case is chosen here. -> budget12.csv, sens12.csv, ../fig_profile12.png, ../fig_budget.png"""
from prof12 import *; from scipy.interpolate import RegularGridInterpolator as RG; import fibre_fn as ff
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
n=400000; r=np.random.default_rng(5); J=(10.9,7.); mass=lambda O,l=1.:volume(O,l).sum()*1.55; Ds=(23.6,24.2,24.8,25.4,26.,26.6,27.2)
P0=(yA,np.where(rA>0,rA*PUBL+1.2,0)); C={'c':(lambda s:outer('drawn'),1.,.6,0.),'a':(lambda D:case_ab(D),1.,.6,.6),'b':(lambda D:case_ab(D,'may'),1.,.6,.6),'d':(lambda s:P0,PUBL,.5,0.)}
off=r.multivariate_normal(J,[[1.7**2,.33],[.33,1.5**2]],n); D=np.clip(r.normal(25.4,.6,n),23.6,27.2); bws=(.8,.9,1.,1.1,1.2); b=np.clip(r.normal(1,.08,n),.8,1.2); common=np.exp(r.normal(0,.05,n)+r.normal(0,.05,n)+r.normal(0,.05,n)); base=970*np.exp(r.normal(0,.10,n)); ear=r.normal(1,np.hypot(np.hypot(.07,.08),.04),n); mod=r.normal(.87,.11,n); ax_=(5,8,11,14,17); az_=(1,4,7,10,13); ends=r.normal(0,.15,n); less=1-abs(r.normal(0,.12,n)); rows=[]; sens=[]; pc=lambda v:np.percentile(v,[2.5,16,50,84,97.5])
for k,(O,l,wl,eD) in C.items():
    o0=O(25.4); c0=capsule(o0,J,l,wl); N0=c0.sum()*K; ref=capsule(o0,J,l,wl,dy=1.).sum(); g=np.array([[capsule(o0,(p,q),l,wl,dy=1.).sum() for q in az_] for p in ax_])/ref; P=np.clip(RG((ax_,az_),g,bounds_error=False,fill_value=None)(off),.2,3); W=np.interp(b,bws,[capsule(o0,J,l,wl,wid=v,dy=1.).sum() for v in bws])/ref; acc=lambda O_:ff.acc(volume(O_,l))/ff.acc(ff.VD); u=np.full(n,1/acc(o0)); F=np.ones(n); en=np.ones(n)
    if eD: F=np.interp(D,Ds,[capsule(O(d),J,l,wl,dy=1.).sum() for d in Ds])/ref; u=np.interp(D,Ds,[1/acc(O(d)) for d in Ds])
    if k=='b': en=1+ends*(1-c0[1]/c0.sum()); u=u*(1+.03*ends)
    for x,e in (('EAR1 with TALYS shape',ear),('EAR1 + modern data',mod)):
        for res in (0,1):
            f=less if res and k!='c' else 1.; 
            if res and k=='c': continue
            p=N0*P*W*F*en*e*common*f; q=base*(1+(u-1)*f)/p; a=pc(q); z=np.log(q); rows.append(dict(case=k,cross_section=x,pores_or_resin=bool(res),mass_g=mass(o0,l),atoms=N0,**{'N_'+t:v*K for t,v in zip(PARTS,c0)},acceptance_vs_drawn=acc(o0),measured=970/acc(o0),central=970/acc(o0)/N0/(.87 if 'modern' in x else 1),ratio=a[2],r16=a[1],r84=a[3],r2p5=a[0],r97p5=a[4],sigma=np.median(z)/((np.percentile(z,84)-np.percentile(z,16))/2)))
    sens.append(dict(case=k,barrel_diameter=np.log(F/u).std(),ends_volume=np.log(en).std(),beam_offset=np.log(P).std(),beam_width=np.log(W).std(),EAR1=.106,shape=.04,measured=.10,density_carbon=.05,EAR2_flux=.05,protons_2026=.05))
B=pd.DataFrame(rows); B.to_csv('budget12.csv',index=False); s=pd.DataFrame(sens).set_index('case').T; s.to_csv('sens12.csv'); print(B.drop(columns=['N_'+p for p in PARTS]).round(2).to_string()); print(s.round(3).to_string())
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False}); col=dict(c='.45',a='#2a6fbb',b='#c8553d',d='#6b7f3a'); L=dict(c='(c) drawn capsule',a='(a) barrel 25.4 mm, drawn ends',b='(b) barrel 25.4 mm, May ends',d='(d) published build, 25.0 mm')
fig,(a,d)=plt.subplots(2,1,figsize=(7.4,7.6))
for k in 'cabd': o=C[k][0](25.4); a.plot(o[0],2*o[1],color=col[k],label=L[k],lw=1.6)
a.plot(yA,2*rA,':',color='k',label='Aluminium liner as drawn (hidden, assumed)'); a.set(xlabel='Height along the capsule, nose to valve (mm)',ylabel='Outside diameter (mm)',ylim=(0,40),xlim=(-45,64)); a.legend(frameon=False,fontsize=8.5,ncol=2,loc='upper right')
x=np.arange(4)
for i,k in enumerate('cabd'): t=B[B.case==k].iloc[0]; d.bar(x+(i-1.5)*.21,[t['N_'+p] for p in PARTS],.19,color=col[k],alpha=.8,label=f'{L[k]}: {t.atoms:.0f} in total')
d.set_xticks(x,['Nose','Barrel','Shoulder','Neck']); d.set(ylabel='Predicted ¹²B atoms per 7×10¹² protons'); d.legend(frameon=False,fontsize=8.5); fig.tight_layout(); fig.savefig('../fig_profile12.png',dpi=160)
fig,a=plt.subplots(figsize=(7.8,5.)); yt=[]
for y,(_,t) in enumerate(B.iterrows()): a.plot([t.r2p5,t.r97p5],[-y]*2,color='.75',lw=1); a.errorbar(t.ratio,-y,xerr=[[t.ratio-t.r16],[t.r84-t.ratio]],fmt='s' if t.pores_or_resin else 'o',color=col[t.case] ,mfc='w' if 'modern' in t.cross_section else col[t.case],capsize=3); yt.append(L[t.case]+(', pores or resin' if t.pores_or_resin else ''))
a.axvline(1,color='.6',lw=1); a.set_yticks([-i for i in range(len(B))],yt,fontsize=8.5); a.set(xlabel='¹²B measured / predicted (bars 68 %, thin lines 95 %)',xlim=(.3,3.7)); a.plot([],[],'o',color='k',label='EAR1, TALYS shape'); a.plot([],[],'o',mfc='w',color='k',label='EAR1 and modern data'); a.legend(frameon=False,fontsize=8.5,loc='lower right'); fig.tight_layout(); fig.savefig('../fig_budget.png',dpi=160)
