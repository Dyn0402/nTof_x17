"""final12.py -- 12B measured / predicted for the 3He capsule with ref3's UPDATE 2. Liner drawn (A) or published (B); ends as documented (1) or as thick as the barrel (2); C all as drawn. Atoms prof12, acceptance fibre_fn. -> final12.csv, final12_sens.csv, ../fig_profile12.png, ../fig_budget.png"""
from prof12 import *; from scipy.interpolate import RegularGridInterpolator as RG; import fibre_fn as ff
sg=np.arange(-46,60,.1); WAVE=np.interp(sg,(-20,-18,0,18,20),(26.4,26.4,24.5,26.,26.))-25.3
def shape(ln,ends,D=25.3):
    """outer radius; ln liner scale, ends 'doc' (wrap of the drawing 0.9 mm, or of the paper 1.2 mm) or 'thick' (as the barrel; neck 11.8 mm at D=25.3)"""
    L=ln*np.interp(sg,yA,rA,left=0,right=0); t=.9 if ln==1 else 1.2; tb=D/2-ln*10.6; e=t if ends=='doc' else tb; R=np.where(L>0,L+e,0.); b=abs(sg)<=20; R[b]=D/2+WAVE[b]/2
    if ends=='doc': k=(abs(sg)>20)&(abs(sg)<23); R[k]+=(R[np.argmin(abs(sg-20))]-L[np.argmin(abs(sg-20))]-e)*(23-abs(sg[k]))/3
    else: k=sg>35; R[k&(L>0)]=np.maximum(R[k&(L>0)],5.9+(D-25.3)/2)
    return sg,R
M0=float(__import__('os').environ['M0']); EM=float(__import__('os').environ['EM']); SH=float(__import__('os').environ['SH']); DSH=float(__import__('os').environ['DSH'])
CASE=dict(A1=(1.,'doc',.6),A2=(1.,'thick',.6),B1=(PUBL,'doc',.5),B2=(PUBL,'thick',.5),C=(1.,'drawn',.6)); NAME=dict(A1='A1 drawn liner, ends as drawn',A2='A2 drawn liner, ends as thick as the barrel',B1='B1 published liner, ends as published',B2='B2 published liner, ends as thick as the barrel',C='C everything as drawn')
get=lambda k,D=25.3:outer('drawn') if k=='C' else shape(*CASE[k][:2],D)
if __name__=='__main__':
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    n=400000; r=np.random.default_rng(7); J=(10.9,7.); Ds=(23.8,24.3,24.8,25.3,25.8,26.3,26.8); off=r.multivariate_normal(J,[[1.7**2,.33],[.33,1.5**2]],n); D=np.clip(r.normal(25.3,.5,n),23.8,26.8); bws=(.8,.9,1.,1.1,1.2); b=np.clip(r.normal(1,.08,n),.8,1.2); common=np.exp(r.normal(0,.05,(4,n)).sum(0)); shr=np.clip(r.normal(SH,DSH,n),0,.6) if DSH>=0 else r.uniform(SH+DSH,SH-DSH,n); base=M0*(1-shr)/(1-SH)*np.exp(r.normal(0,EM,n))*np.exp(r.normal(0,.01,n)); ear=r.normal(1,np.hypot(np.hypot(.07,.08),.04),n); mod=r.normal(.87,.11,n); ax_=(5,8,11,14,17); az_=(1,4,7,10,13); nose=np.clip(r.normal(0,.4,n),-.9,2); pores=1-abs(r.normal(0,.12,n)); tt=r.uniform(.1,.3,n); tc=r.uniform(.5,.8,n); rows=[]; sens=[]; ALL={}; T=pd.read_csv('fibre_test.csv').set_index('case').geant4.to_dict() if __import__('os').path.exists('fibre_test.csv') else {}; pc=lambda v:np.percentile(v,[2.5,16,50,84,97.5])
    for k,(l,ed,wl) in CASE.items():
        o0=get(k); c0=capsule(o0,J,l,wl); N0=c0.sum()*K; v0=volume(o0,l); ref=capsule(o0,J,l,wl,dy=1.).sum(); g=np.array([[capsule(o0,(p,q),l,wl,dy=1.).sum() for q in az_] for p in ax_])/ref; P=np.clip(RG((ax_,az_),g,bounds_error=False,fill_value=None)(off),.2,3); W=np.interp(b,bws,[capsule(o0,J,l,wl,wid=v,dy=1.).sum() for v in bws])/ref; A0=ff.acc(v0)/ff.acc(ff.VD); F=np.ones(n); u=np.full(n,1/A0); cov=np.ones(n); no=np.ones(n)
        AG=T.get({'B1':'pubd'}.get(k,k),A0)       # Geant4's own value where a sample of this shape exists
        if k!='C':
            F=np.interp(D,Ds,[capsule(get(k,d),J,l,wl,dy=1.).sum() for d in Ds])/ref; u=np.interp(D,Ds,[ff.acc(ff.VD)/ff.acc(volume(get(k,d),l)) for d in Ds]); u=u*A0/AG; no=1+nose*c0[0]/c0.sum(); tb=25.3/2-l*10.6; cov=1-tt/tb*(1-tc)*(c0[0]*(ed=='thick')+c0[1]*.8)/c0.sum()      # cover: barrel up to 2/3 of the capsule (80 % of it) and the nose
        for x,e in (('EAR1 with TALYS shape',ear),('EAR1 + modern data',mod)):
            for res in ((0,1) if k!='C' else (0,)):
                p=N0*P*W*F*no*cov*e*common*(pores if res else 1); q=base*u/p; a=pc(q); z=np.log(q); ALL[k,x[:9]+x[9:],res]=q; rows.append(dict(share=SH,dshare=DSH,case=k,cross_section=x,pores_or_resin=bool(res),mass_g=v0.sum()*1.55,atoms=N0,**{'N_'+t:v*K for t,v in zip(PARTS,c0)},cover_factor=np.median(cov),acceptance_vs_drawn=AG if k!='C' else 1.,acceptance_function=A0,measured=M0/(AG if k!='C' else 1.),ratio=a[2],r16=a[1],r84=a[3],r2p5=a[0],r97p5=a[4],sigma=np.median(z)/((np.percentile(z,84)-np.percentile(z,16))/2)))
        sens.append(dict(case=k,barrel_diameter=np.log(F/u).std(),nose=np.log(no).std(),cover_median_shift=1-np.median(cov),cover_95pct=1-np.percentile(cov,2.5),beam_offset=np.log(P).std(),beam_width=np.log(W).std(),EAR1=.106,shape=.04,measured=EM,outside_share=abs(DSH)/3**.5/(1-SH),density_carbon=.05,EAR2_flux=.05,protons_2026=.05,acceptance=.02 if 0 else 0.))
    B=pd.DataFrame(rows); B.to_csv('final12.csv',index=False); s=pd.DataFrame(sens).set_index('case').T.drop('acceptance'); s.to_csv('final12_sens.csv'); print(B.round(2).to_string()); print(s.round(3).to_string()); [print('A2 and B2, equal weight,',x,'pores' if v else '',pc(np.r_[ALL['A2',x,v],ALL['B2',x,v]]).round(2)) for x in ('EAR1 with TALYS shape','EAR1 + modern data') for v in (0,1)]
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False}); col=dict(C='.45',A1='#7fb0e0',A2='#2a6fbb',B1='#e3a08f',B2='#c8553d')
    fig,(a,d)=plt.subplots(2,1,figsize=(7.6,7.8))
    for k in ('C','A1','A2','B1','B2'): o=get(k); a.plot(o[0],2*o[1],color=col[k],label=NAME[k],lw=1.6)
    a.errorbar([-18,0,18],[26.4,24.5,26.],yerr=.58,fmt='ko',ms=4,capsize=3,label='Photos of 22 July (role ref3)'); a.errorbar([44],[11.8],yerr=.6,fmt='ko',ms=4,capsize=3); a.set(xlabel='Height along the capsule, nose to valve (mm)',ylabel='Outside diameter (mm)',ylim=(0,44),xlim=(-42,56)); a.legend(frameon=False,fontsize=8,ncol=2,loc='upper right'); x=np.arange(4)
    for i,k in enumerate(('C','A1','A2','B1','B2')): t=B[B.case==k].iloc[0]; d.bar(x+(i-2)*.17,[t['N_'+p] for p in PARTS],.155,color=col[k],label=f'{NAME[k]}: {t.atoms:.0f} in total')
    d.set_xticks(x,['Nose','Barrel','Shoulder','Neck']); d.set(ylabel='Predicted ¹²B atoms per 7×10¹² protons'); d.legend(frameon=False,fontsize=8); fig.tight_layout(); fig.savefig('fig_profile12.png',dpi=160)
    fig,a=plt.subplots(figsize=(8.2,4.8)); yt=[]; yy=[]; y=0
    for k in ('C','A1','A2','B1','B2'):
        yt.append(NAME[k]); yy.append(y)
        for j,(_,t) in enumerate(B[(B.case==k)&~B.pores_or_resin].iterrows()): w=y-(j-.5)*.3; a.plot([t.r2p5,t.r97p5],[w]*2,color='.78',lw=1); a.errorbar(t.ratio,w,xerr=[[t.ratio-t.r16],[t.r84-t.ratio]],fmt='o',color=col[k],mfc=col[k] if j==0 else 'w',capsize=3)
        y-=1
    a.axvline(1,color='.6',lw=1); a.set_yticks(yy,yt,fontsize=9); a.set(xlabel='¹²B measured / predicted (bars 68 %, thin lines 95 %)',xlim=(.4,4.2)); a.plot([],[],'o',color='k',label='EAR1, TALYS shape'); a.plot([],[],'o',mfc='w',color='k',label='EAR1 and modern data'); a.legend(frameon=False,fontsize=8.5,loc='lower right'); fig.tight_layout(); fig.savefig('fig_budget.png',dpi=160)
