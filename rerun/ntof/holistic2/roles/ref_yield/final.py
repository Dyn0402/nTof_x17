"""final.py -- 12B budget at the joint pose, pose summary and figures. -> budget_final.csv, pose_final.csv, fig_*.png"""
import re,io,contextlib,numpy as np,pandas as pd,pickle,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
src=open('fold_own.py').read().split("W=[]\nfor n,(ax,az,off) in PO.items()")[0]
with contextlib.redirect_stdout(io.StringIO()): exec(src)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False}); K1,K2,K3='#2a6fbb','#c8553d','#6b7f3a'
S1=pd.read_csv('posefit_sys1.csv'); S2=pd.read_csv('posefit_sys2.csv'); J=S1[(S1.name.str.contains('rates')|S1.name.str.contains('other start'))&(S1.chi2<60)]; T=S1[~S1.name.str.contains('rates')&~S1.name.str.contains('other start')]
tr=lambda n:(6,0) if 'caps (6' in n else tuple(float(v) for v in re.search(r'\((\d+), ?([\d.]+)\)',n).groups()); S2['tx']=[tr(n)[0] for n in S2.name]; S2['tz']=[tr(n)[1] for n in S2.name]; w=S2.name.str.contains('w/o'); S2['bx']=S2.dx-S2.tx; S2['bz']=S2.dz-S2.tz
print(S2.groupby([w,'tx'])[['bx','bz']].agg(['mean','std','count']).round(2)); bz=S2[~w].bz.mean()
q,C,*_=pickle.load(open('cache/x_joint.pkl','rb')); A=np.array([[-1,0,0,0,1,0],[0,-1,0,0,0,1]]); Cs=A@C@A.T; c=np.array([J.dx.mean(),J.dz.mean()-bz]); Cv=Cs+np.cov(J.dx,J.dz)+np.diag([1.,S2[~w].bz.std()**2/2]); print('joint offset',c.round(1),'+-',np.sqrt(np.diag(Cv)).round(1),'corr %.2f'%(Cv[0,1]/np.sqrt(Cv[0,0]*Cv[1,1])),'variants',J[['name','dx','dz']].round(1).to_string())
pd.DataFrame([dict(dx=c[0],dz=c[1],e_dx=Cv[0,0]**.5,e_dz=Cv[1,1]**.5,cov_xz=Cv[0,1],x_c=q[0],z_c=q[1],ax=q[2],az=q[3],pipe_x=q[4],pipe_z=q[5])]).to_csv('pose_final.csv',index=False)
gx,gz=np.arange(5,17.1,3),np.arange(1,14,3.); N=np.array([[column(-.045,.155,(x,z),dy=1.)*AT*FOLD*ATT for z in gz] for x in gx]); wd=np.array([column(-.045,.155,tuple(c),wid=v,dy=1.) for v in(.8,.9,1.,1.1,1.2)]); wd/=wd[2]; from scipy.interpolate import RegularGridInterpolator as RG
r=np.random.default_rng(1); n=200000; f=RG((gx,gz),N,bounds_error=False,fill_value=None); o=r.multivariate_normal(c,Cv,n); p0=f(c)[0]; p=f(o)*np.interp(r.normal(1,.08,n),[.8,.9,1.,1.1,1.2],wd)*(1-.41*r.uniform(0,.1,n))*np.exp(r.normal(0,np.hypot(.104,.04),n)+r.normal(0,.05,n)+r.normal(0,.11,n)); m=970*np.exp(r.normal(0,.10,n)); R=m/p; q_=lambda v:np.percentile(v,[2.5,16,50,84,97.5]).round(2)
print('prediction at the pose',round(p0),q_(p),'(10,4.5)',round(float(f((10,4.5)))),'(6,0)',round(float(f((6,0))))); print('ratio',q_(R),'P(<1)',(R<1).mean()); print('relative errors: pose',(f(o).std()/p0).round(3))
pd.DataFrame(dict(q=['2.5','16','50','84','97.5'],predicted=q_(p),measured=q_(m),ratio=q_(R))).to_csv('budget_final.csv',index=False)
fig,a=plt.subplots(figsize=(6.6,4.4)); from matplotlib.patches import Ellipse
def ell(c,C,col,l,**k): v,V=np.linalg.eigh(C); a.add_patch(Ellipse(c,2*v[1]**.5,2*v[0]**.5,angle=np.degrees(np.arctan2(V[1,1],V[0,1])),fill=False,ec=col,lw=2,label=l,**k))
Y,Cy=np.array([6.8,1.5]),np.diag([1.5**2,1.8**2]); a.errorbar(*Y,xerr=1.5,yerr=1.8,fmt='s',color='.5',label='yield, tracks only'); a.errorbar(13.5,7.2,xerr=1.2,yerr=1.4,fmt='D',color=K3,label='yield, arm rates only'); t0=T[T.name=='extra spread, tracks'].iloc[0]; a.errorbar(t0.dx,t0.dz,xerr=t0.e_dx,yerr=t0.e_dz,fmt='o',color=K1,label='this work, tracks of four chambers'); a.plot(*c,'*',ms=13,color=K2); ell(c,Cv,K2,'this work, tracks and rates (68 % of one axis)')
a.set(xlabel='Beam offset from the capsule axis towards D (mm)',ylabel='Beam offset towards A (mm)',xlim=(3,17),ylim=(-2,12)); a.legend(frameon=False,fontsize=8.5,loc='lower right'); fig.tight_layout(); fig.savefig('fig_pose.png',dpi=160)
fig,a=plt.subplots(figsize=(6.6,4.2))
for k,(l,col,mk) in enumerate((('fit without the extra angle spread',"0.5",'s'),('fit with it',K1,'o'))): z=S2[(w if k==0 else ~w)]; a.errorbar(z.tx+(k-.5)*.35+np.linspace(-.1,.1,len(z)),z.dx,yerr=z.e_dx,fmt=mk,color=col,label=l,ms=5)
a.plot([4,14],[4,14],color='.7',lw=1); a.set(xlabel='True beam offset towards D in the simulation (mm)',ylabel='Offset returned by the track fit (mm)',xlim=(4,14)); a.legend(frameon=False); fig.tight_layout(); fig.savefig('fig_closure.png',dpi=160)
fig,a=plt.subplots(figsize=(6.6,4.2)); lab=[('yield, (10, 4.5), beam centre misplaced',531,100),('Corrected, (10, 4.5)',603,115),(f'Corrected, joint pose ({c[0]:.0f}, {c[1]:.0f})',np.median(p),(np.percentile(p,84)-np.percentile(p,16))/2),('Measured, yield',1030,100),('Measured, this work',970,100)]
for i,(l,v,e) in enumerate(lab): a.errorbar(v,-i,xerr=e,fmt='o',color=K2 if i>2 else K1); 
a.set_yticks([-i for i in range(5)],[l[0] for l in lab]); a.set(xlabel='¹²B decays in the capsule per pulse of 7×10¹² protons',xlim=(300,1300)); fig.tight_layout(); fig.savefig('fig_yield.png',dpi=160)
D=pd.read_csv('farclass.csv'); fig,a=plt.subplots(figsize=(6.6,4.2))
for k,(ar,col) in enumerate(zip('ACD',(K1,K2,K3))): z=D[D.arm==ar]; a.errorbar(np.arange(4)+(k-1)*.12,z.tau,yerr=z.e_tau,fmt='o',color=col,label=f'Arm {ar}')
a.axhline(29.14,color='.6',lw=1); a.text(3.4,29.25,'¹²B',color='.4'); a.set_xticks(range(4),['0–30','60–100','100–160','160–400']); a.set(xlabel='Horizontal miss of the capsule axis (mm)',ylabel='Fitted lifetime (ms)',ylim=(25,32)); a.legend(frameon=False,loc='lower left'); fig.tight_layout(); fig.savefig('fig_far_lifetime.png',dpi=160)
