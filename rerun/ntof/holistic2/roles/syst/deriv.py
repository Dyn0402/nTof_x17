"""deriv.py -- partial derivatives of the n_TOF results with respect to the shared inputs, joint propagation, dominant input.
Prediction: ref_yield's convention (pipe axis at the offset) with yield/geom.column. Measured decays per arm at any pose: ref_yield posefit.Rate (geant b12test, 6e6 decays at (10,4.5), weighted). Second tracks: csecond/side4.csv (re-weighted library).
-> deriv.csv (d ln output in % per one sigma of the input), deriv_raw.csv (per unit), budget_joint.csv.  All inputs of others are only read."""
import os,sys; sys.dont_write_bytecode=True; H='/media/ucla/work/ntof_pass2/holistic2/'; S=H+'syst/'
import numpy as np,pandas as pd,io,contextlib
os.chdir(H+'yield'); sys.path.insert(0,'.'); import geom as G
c_=np.arange(-44.5,45); HH_=G.z['july2021_19.475']; CX,CZ=(HH_.sum(1)*c_).sum(),(HH_.sum(0)*c_).sum(); FOLD=2.283e7
def pred(off=(10.919,7.034),ax=-.0489,az=.1594,**k): return G.column(ax,az,(off[0]+CX,off[1]+CZ),**k)[0]*FOLD
os.chdir(H+'ref_yield'); sys.path.insert(0,H+'ref_yield'); from posefit import Rate
R=Rate(sel='all'); XP=np.array([-15.2,-8.1,-.020,.111,-5.2,-3.6]); q=pd.read_csv(H+'ref_yield/pose_final.csv').iloc[0]; J0=(q.dx,q.dz); X0=np.array([q.x_c,q.z_c,q.ax,q.az,q.x_c+q.dx,q.z_c+q.dz])   # derivatives at the adopted offset (10.9,7.0)
P0=pred(); N0=R.N(X0); print('prediction at the adopted offset',round(P0),' (6,0)',round(pred((6,0),-.082,.097)),' measured per arm',{a:round(v) for a,v in N0.items()})
arms='ABCD'; mean=lambda n:np.mean([n[a] for a in arms]); ratio=lambda n:(n['A']+n['D'])/(n['B']+n['C'])
W=pd.read_csv(H+'csecond/side4.csv').rename(columns={'dx':'x','dz':'z'}); T=lambda x,z,a:W[(W.x==x)&(W.z==z)&(W.arm==a)].lib_only.iloc[0]
OUT=['predicted 12B decays','measured 12B decays','measured / predicted','arm ratio (A+D)/(B+C)','12B mean life','second tracks A, data/sim','second tracks C, data/sim','second tracks C/A','angle scale']
D={}; sg={}
def put(name,sigma,unit,**k): D[name]={o:k.get(o,0.) for o in OUT}; sg[name]=(sigma,unit)
def pose(dq,h):     # central difference of ln N per unit, dq over q-vector
    p,m=R.N(X0+h*dq),R.N(X0-h*dq); return 100*np.log(mean(p)/mean(m))/2/h,100*np.log(ratio(p)/ratio(m))/2/h
O=OUT
for nm,i,(xa,xb),(za,zb) in (('beam offset x',4,(12.6,9.2),(7.,7.)),('beam offset z',5,(10.9,10.9),(8.5,5.5))):
    e=np.zeros(6); e[i]=1; m,r=pose(e,1.5); d=(1.5,0) if i==4 else (0,1.5); p=100*np.log(pred((J0[0]+d[0],J0[1]+d[1]))/pred((J0[0]-d[0],J0[1]-d[1])))/3
    s={a:-100*np.log(T(xa,za,a)/T(xb,zb,a))/((xa-xb)+(za-zb)) for a in 'AC'}
    put(nm,np.nan,'mm',**{O[0]:p,O[1]:m,O[2]:m-p,O[3]:r,O[5]:s['A'],O[6]:s['C'],O[7]:s['C']-s['A']})
# capsule moved together with the beam (offset fixed), and its lean
q0=(-.0489,.1594)
for nm,qv,h,sig,u in (('capsule x (offset fixed)',[1,0,0,0,1,0],1.5,1.0,'mm'),('capsule z (offset fixed)',[0,1,0,0,0,1],1.5,1.0,'mm'),('lean dx/dy',[0,0,1,0,0,0],.03,.030,'rad'),('lean dz/dy',[0,0,0,1,0,0],.03,.030,'rad')):
    m,r=pose(np.array(qv,float),h); a=qv[2]*h; b=qv[3]*h; p=100*np.log(pred(ax=q0[0]+a,az=q0[1]+b)/pred(ax=q0[0]-a,az=q0[1]-b))/2/h if a or b else 0.; put(nm,sig,u,**{O[0]:p,O[1]:m,O[2]:m-p,O[3]:r})
# energy scale: slope of the simulated rate above 3.3 MeV (acceptance 3.3 -> 4.0 MeV of yield/arms2)
A=pd.read_csv('/media/ucla/work/ntof_pass2/holistic2/yield/arms2_right_tables_new.csv'); A=A[(A.bar=='arm')&(A.sel=='all')].copy(); A['E']=A.E.astype(str); acc=A.pivot(index='E',columns='arm',values='acc1000'); sl={a:-np.log(acc.loc['4.0',a]/acc.loc['3.3',a])/np.log(4/3.3) for a in arms}
print('d ln(rate above 3.3 MeV) / d ln E',{a:round(v,2) for a,v in sl.items()})
# measured decays = rate / acceptance; if the true energy at the data cut is 1 % higher, the data hold fewer decays: N must rise
n=np.array([N0[a] for a in arms]); f=n/n.sum(); up=dict(zip(arms,f))
SE=dict(A=.026,B=.026,C=.026,D=.026)
put('energy scale, common',2.,'%',**{O[5]:.6,O[6]:.85,O[7]:.25,O[1]:sum(up[a]*sl[a] for a in arms),O[2]:sum(up[a]*sl[a] for a in arms),O[3]:(n[0]*sl['A']+n[3]*sl['D'])/(n[0]+n[3])-(n[1]*sl['B']+n[2]*sl['C'])/(n[1]+n[2])})
for a in arms:
    sgn=1 if a in 'AD' else -1; den=(n[0]+n[3]) if a in 'AD' else (n[1]+n[2]); put(f'energy scale, arm {a}',2.6,'%',**{O[1]:up[a]*sl[a],O[2]:up[a]*sl[a],O[3]:sgn*N0[a]*sl[a]/den})
put('wrap mass',12.1,'%',**{O[0]:100*np.log(pred(wrap=1.0)/pred(wrap=.8))/(100*np.log(1.0/.8)),O[1]:.15,O[5]:-np.nan,O[6]:-np.nan})
D['wrap mass'][O[2]]=D['wrap mass'][O[1]]-D['wrap mass'][O[0]]
g=pd.read_csv(H+'csecond/../geant/heavy.csv') if os.path.exists(H+'geant/heavy.csv') else None
for o,v in ((O[5],-.01/.6),(O[6],-.03/.6),(O[7],-.02/.6),(O[3],-.06/1.2/.6)): D['wrap mass'][o]=v     # yield/poses: arm ratio 1.20 -> 1.14 with a wrap x1.6; geant B6 first look: true fraction x1.01+-.10 (A), 1.03+-.09 (C) for +60 % wrap
put('12C(n,p) cross section',8.,'%',**{O[0]:1.,O[2]:-1.}); put('fast flux of the beam',6.3,'%',**{O[0]:1.,O[2]:-1.})
w8=100*np.log(pred(wid=1.08)/pred(wid=.92))/16; put('beam width',8.,'%',**{O[0]:w8,O[2]:-w8})
# 8Li from the E x t scan of ref_life (29.66, 29.26, 28.86 ms at 7, 11.3, 16 Hz)
put('8Li constant',1.6,'Hz',**{O[4]:100*(28.86-29.66)/29.26/9})
put('gain change at 25 ms',.3,'%',**{O[4]:100*.109/29.5})
put('chamber distance',1.,'mm',**{O[8]:100/239.6})
raw=pd.DataFrame(D).T
ref=(q.e_dx,q.e_dz,q.cov_xz)
sets={'adopted offset (10.9+-1.7, 7.0+-1.5)':ref}
# central values at the three offsets; nonlinear prediction error at the joint offset
NJ=N0; NP=R.N(XP); NT=R.N(np.array([q.x_c,q.z_c,q.ax,q.az,q.x_c+9.3,q.z_c+6.7])); N12=R.N(np.array([-15.2,-8.1,-.02,.111,-3.2,-2.1])); X6=np.array([-12.2,-5.7,-.082,.097,-6.2,-5.7]); N6=R.N(X6); 
CV=pd.DataFrame([dict(offset='(6,0)',predicted=pred((6,0),-.082,.097),measured=mean(N6),arm_ratio=ratio(N6)),dict(offset='(10,4.5)',predicted=pred((10,4.5),-.02,.111),measured=mean(NP),arm_ratio=ratio(NP)),dict(offset='tracks alone (9.3,6.7)',predicted=pred((9.3,6.7)),measured=mean(NT),arm_ratio=ratio(NT)),dict(offset='(12,6)',predicted=pred((12,6),-.02,.111),measured=mean(N12),arm_ratio=ratio(N12)),dict(offset=f'joint ({q.dx:.1f},{q.dz:.1f})',predicted=pred((q.dx,q.dz),q.ax,q.az),measured=mean(NJ),arm_ratio=ratio(NJ))]); CV['ratio']=CV.measured/CV.predicted; CV.to_csv(S+'central.csv',index=False); print(CV.round(3).to_string()); print('per arm at the joint offset',{a:round(v) for a,v in NJ.items()})
rg=np.random.default_rng(5); oo=rg.multivariate_normal((q.dx,q.dz),[[q.e_dx**2,q.cov_xz],[q.cov_xz,q.e_dz**2]],250); pp=np.array([pred(tuple(o),q.ax,q.az) for o in oo]); nn=[R.N(np.array([q.x_c,q.z_c,q.ax,q.az,q.x_c+o[0],q.z_c+o[1]])) for o in oo]; ar=np.array([ratio(n) for n in nn]); print('offset alone, not linear: predicted 16/50/84 %',np.percentile(pp,[16,50,84]).round(0),'arm ratio',np.percentile(ar,[16,50,84]).round(3),'corr %.2f'%np.corrcoef(pp,ar)[0,1])
r_=nn; rest=rg.normal(size=(250,)); np.savez(S+'cache/joint_mc.npz',o=oo,p=pp,ar=ar)
B=[]
for nm,(ex,ez,cv) in sets.items():
    C=np.diag([ex if k=='beam offset x' else ez if k=='beam offset z' else sg[k][0] for k in raw.index])**2; i,j=list(raw.index).index('beam offset x'),list(raw.index).index('beam offset z'); C[i,j]=C[j,i]=cv; J=raw.to_numpy(); V=J.T@C@J; tot=np.sqrt(np.diag(V))
    grp={k:('beam offset' if k.startswith('beam offset') else 'capsule position, lean' if k.startswith(('capsule','lean')) else 'energy scale' if k.startswith('energy') else k) for k in raw.index}
    for m,o in enumerate(OUT):
        for g_ in dict.fromkeys(grp.values()):
            k=[a for a,b in enumerate(raw.index) if grp[b]==g_]; v=J[k,m]@C[np.ix_(k,k)]@J[k,m]; B.append(dict(errors=nm,output=o,input=g_,percent=np.sqrt(max(v,0)),share=v/max(tot[m]**2,1e-12),total_inputs=tot[m]))
    if nm.startswith('adop'): cor=pd.DataFrame(V/np.outer(tot,tot),OUT,OUT); cor.round(2).to_csv(S+'corr_outputs.csv')
B=pd.DataFrame(B); B.to_csv(S+'budget_joint.csv',index=False); raw.insert(0,'sigma',[ref[0] if k=='beam offset x' else ref[1] if k=='beam offset z' else sg[k][0] for k in raw.index]); raw.insert(1,'unit',[sg[k][1] for k in raw.index]); raw.to_csv(S+'deriv.csv',index_label='input')
pd.set_option('display.width',300); pd.set_option('display.max_columns',30); print(raw.round(3).to_string()); print(cor.round(2).to_string())
for nm in sets: print(nm); print(B[B.errors==nm].pivot(index='input',columns='output',values='percent')[OUT].round(2).to_string()); print(B[B.errors==nm].groupby('output').total_inputs.first()[OUT].round(1).to_dict())
