"""wrap.py -- 12B atoms per 7e12 protons against wrap thickness, two shapes of the wrap: 'radial' (as drawn: radius + t at every height, nothing in front of the nose) and 'normal' (a skin of constant thickness t, also over the nose);
thickness that gives the measured 970, with the electron feedback. Beam, flux and EAR1 scaling = ref_yield/fold_own.py (its code is executed up to the scans). -> wrap_scan.csv, wrap_need.csv, fig_wrap.png"""
import io,contextlib,os,numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.ndimage import distance_transform_edt
R2='/media/ucla/work/ntof_pass2/holistic2/ref_yield/'; src=open(R2+'fold_own.py').read().split("W=[]\nfor n,(ax,az,off) in PO.items()")[0].replace("R.to_csv('fold_own.csv',index=False)","0")
with contextlib.redirect_stdout(io.StringIO()): exec(src)
yA[-1]=51.; MASS=1.55; F98=.98
# distance map to the aluminium surface in (s, r), 0.1 mm
sg=np.arange(-45,56,.1); rg=np.arange(0,30,.1); inside=rg[None,:]<np.interp(sg,yA,rA,left=-1,right=-1)[:,None]; full=np.concatenate([inside[:,:0:-1],inside],1); dist=distance_transform_edt(~full)[:,len(rg)-1:]*.1
def col(off,t,kind='normal',ax=-.049,az=.159,wid=1.,dy=.5,att=True,neck=None,dome=None,dL=0.):
    """carbon-fibre path [mm] averaged over the beam, attenuation by the material below (removal cross sections as in yield/geom.py)"""
    n=(1+ax*ax+az*az)**.5; tot=0; D0=[dens(19.475+dL+q,off,wid,0.) for q in(-.05,.05)]; T=np.ones_like(GX)
    for y in np.arange(-44,58,dy):
        s=(ax*GX+y+az*GZ)/n; r=np.sqrt(np.maximum(GX**2+y*y+GZ**2-s*s,0)); ra=np.interp(s,yA,rA,left=-9,right=-9); al=r<ra; tt=t*np.ones_like(s)
        if neck: tt=np.where(s>30,neck,tt)
        if dome: tt=tt+dome*np.clip((-s-21)/14,0,1)
        if kind=='radial': m=(r>=ra)&(ra>0)&(r<ra+tt)
        else: d=map_coordinates(dist,[(s-sg[0])/.1,r/.1],order=1,mode='nearest'); m=(~al)&(d<tt)&(s<51)
        q=np.clip((y+50)/100,0,1); w=((1-q)*D0[0]+q*D0[1])*m; tot+=(w*(T if att else 1)).sum()*.16*dy
        if att: he=r<np.maximum(ra-.6,0)*(s<21); T=T*np.exp(-dy/10*(m*.0862+(al&~he)*.0753+he*.0075))
    return tot
def mass(t,kind='normal'): # g
    V=((dist<t)&(dist>0)&(sg[:,None]<51)) if kind=='normal' else ((rg[None,:]>=np.interp(sg,yA,rA,left=-99,right=-99)[:,None])&(rg[None,:]<np.interp(sg,yA,rA,left=-99,right=-99)[:,None]+t)&(np.interp(sg,yA,rA,left=-99,right=-99)[:,None]>0))
    return (V*2*np.pi*rg[None,:]).sum()*.01*MASS*1e-3
if __name__=='__main__':
    J=(10.9,7.0); K=AT*FOLD*F98; ts=np.array([.6,.9,1.2,1.5,1.8,2.1,2.5,3.]); rows=[]
    for kind in('radial','normal'):
        for t in ts: rows.append(dict(kind=kind,t=t,mm=(c:=col(J,t,kind)),N=c*K,mass_g=mass(t,kind),N_at_10_4p5=col((10,4.5),t,kind,-.02,.111)*K))
    S=pd.DataFrame(rows); S.to_csv('wrap_scan.csv',index=False); print(S.round(2).to_string())
    print('no attenuation, drawn',col(J,.9,'radial',att=False)*K,' neck 1.85 and barrel 0.9 normal:',col(J,.9,neck=1.85)*K,' neck 2.7',col(J,.9,neck=2.7)*K,' dome +0.9:',col(J,.9,dome=.9)*K)
    # feedback: decays needed rise with the wrap mass. poses.log: mass x1.6 -> hw 978->1056 (q10), 962->1041 (q12)
    fb=lambda m:970*(1+.135*(m-1)); r=np.random.default_rng(1); n=100000; out=[]
    N0=S[(S.kind=='radial')&(S.t==.9)].N.iloc[0]; 
    offs=r.multivariate_normal(J,[[1.7**2,.13*1.7*1.5],[.13*1.7*1.5,1.5**2]],60); rel=[]
    grid={(a,b):col((a,b),.9,'radial',dy=1.)/col(J,.9,'radial',dy=1.) for a in(6,9,12,15) for b in(3,6,9,12)}; from scipy.interpolate import RegularGridInterpolator as RG
    f=RG(((6,9,12,15),(3,6,9,12)),np.array([[grid[a,b] for b in(3,6,9,12)] for a in(6,9,12,15)]),bounds_error=False,fill_value=None); o=r.multivariate_normal(J,[[1.7**2,.13*1.7*1.5],[.13*1.7*1.5,1.5**2]],n); g_pose=f(o)
    e=np.exp(r.normal(0,np.sqrt(.07**2+.05**2+.08**2+.05**2+.04**2+.05**2),n)); w_=np.interp(r.normal(1,.08,n),[.8,.9,1,1.1,1.2],[1.18,1.08,1,.93,.86]); meas=np.exp(r.normal(0,.10,n))
    for kind in('radial','normal'):
        q=S[S.kind==kind]; m0=S[(S.kind=='radial')&(S.t==.9)].mass_g.iloc[0]; tf=np.linspace(.3,6,400); p=np.polyfit(q.t,q.N,2); Nt=np.polyval(p,tf); mt=np.interp(tf,q.t,q.mass_g,right=np.nan); mt=np.where(np.isnan(mt),np.polyval(np.polyfit(q.t,q.mass_g,2),tf),mt); H=Nt/fb(mt/m0)   # predicted / measured
        need=np.interp(1.,H,tf); t_mc=np.interp(meas/(g_pose*e*w_),H,tf); a=np.percentile(t_mc,[2.5,16,50,84,97.5]); out.append(dict(kind=kind,t_central=need,mass_central=np.interp(need,tf,mt),t2p5=a[0],t16=a[1],t50=a[2],t84=a[3],t97p5=a[4],ratio_at_0p9=1/np.interp(.9,tf,H),ratio_at_1p2=1/np.interp(1.2,tf,H),ratio_at_1p9=1/np.interp(1.9,tf,H),ratio_at_2=1/np.interp(2.,tf,H)))
    O=pd.DataFrame(out); O.to_csv('wrap_need.csv',index=False); print(O.round(2).T.to_string()); print('pred. error without wrap thickness: %.3f'%np.log(g_pose*e*w_).std())
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False}); fig,a=plt.subplots(figsize=(7.2,4.8)); q=S[S.kind=='normal']; m=q.mass_g/S[(S.kind=='radial')&(S.t==.9)].mass_g.iloc[0]; s_=np.log(g_pose*e*w_).std()
    a.plot(q.t,q.N,color='#2a6fbb',lw=2,label='Predicted, wrap of constant thickness'); a.fill_between(q.t,q.N*np.exp(-s_),q.N*np.exp(s_),color='#2a6fbb',alpha=.13,lw=0); a.plot(q.t,S[S.kind=='radial'].N,color='#2a6fbb',lw=1,ls='--',label='Predicted, wrap as drawn (none in front of the nose)'); a.plot(q.t,fb(m),color='#c8553d',lw=2,label='Measured'); a.fill_between(q.t,fb(m)*.9,fb(m)*1.1,color='#c8553d',alpha=.13,lw=0)
    for i,(x,l) in enumerate(((.9,'0.9 drawn, talk 2025'),(1.,'1.0 talk 2026'),(1.2,'1.2 design for 1200 bar'),(2.,'2.0 EPJ Web Conf. 2026'))): a.axvline(x,color='.75',lw=1,zorder=0); a.text(x+.015,120+i*58,l,fontsize=8,color='.3')
    a.errorbar(1.8,60,xerr=.35,fmt='o',color='k',capsize=3); a.text(2.2,60,'From the photos, if the liner is as drawn',fontsize=8,va='center'); a.set(xlabel='Thickness of the carbon-fibre wrap (mm)',ylabel='¹²B atoms in the capsule per 7×10¹² protons',xlim=(.6,3),ylim=(0,1650)); a.legend(frameon=False,loc='upper left',fontsize=8.5,bbox_to_anchor=(0,.9)); fig.tight_layout(); fig.savefig('fig_wrap.png',dpi=160)
