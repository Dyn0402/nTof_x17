"""final.py -- second tracks of A and C, f < 0.85 (cut frozen last round), all / even / odd runs, against 12B: every correction of tonight added one after the other.
steps: 0 last round; 1 randoms x their overlay efficiency; 2 response from all overlay runs (b2_ratio.csv, donors re-weighted); 3 12B at the production pose, beam (10, 4.5) mm from the capsule axis, own arm (side3.py: reweighted library, caps, b12test combined). -> final.csv, final_steps.csv
Errors: stat = pairs + randoms of the class; common = digitised statistics, response, truth statistics, pose (+-1.3, +-1.6 mm), edges, plastic-born share, random efficiency +-0.10."""
import sys,os,io,contextlib; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic/close'); from cut import *; O2='/media/ucla/work/ntof_pass2/holistic2/csecond/'; T=.85
C_=pd.read_csv(H+'close/cut_ratio.csv'); C_=C_[C_['T']==T].set_index('arm'); par=lambda s:s.astype(str).str[4:].astype(int)%2; X=pd.read_csv(O2+'b2_ratio.csv'); X=X[(X.real=='all real')&(X.digi=='all digi')&(X.reweighted==1)].set_index('arm'); EFF={'A':.829,'C':.736}; TR0={'A':.602,'C':.644}; NR0={'A':1.667,'C':1.761}; FP={'A':1-53.4/259.7*.895,'C':1-46.5/271.3*.842}   # share of the found second tracks that comes from true pairs (accept.py)
if not os.path.exists(O2+'pose_weights.csv'):
    sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic2/yield'); os.chdir('/media/ucla/work/ntof_pass2/holistic2/yield'); import beamoff as bo
    K=pd.read_parquet(O2+'cache_side.parquet'); c=(K.phi//15).astype(int).to_numpy()*7+np.clip(((K.s+35)//12).astype(int).to_numpy(),0,6); W_=[]
    for dx,dz in ((10,4.5),(11.3,4.5),(8.7,4.5),(10,6.1),(10,2.9),(6,0)):
        q=bo.dens(dx,dz); h=np.bincount(bo.cell,q,168)/q.sum(); w=np.where(bo.g>1e-5,h/np.maximum(bo.g,1e-9),0)[c]
        for a in 'AC': m=(K.ch==a).to_numpy(); p=K.pair.to_numpy()[m]; nr=K.near.to_numpy()[m]; v=w[m]; W_.append(dict(dx=dx,dz=dz,arm=a,true=100*(v*p).sum()/v.sum(),err=100*np.sqrt((v**2*p).sum())/v.sum(),near=100*(v*nr).sum()/v.sum()))
    pd.DataFrame(W_).to_csv(O2+'pose_weights.csv',index=False)
P=pd.read_csv(O2+'pose_weights.csv').set_index(['dx','dz','arm']); print(P.unstack('arm').round(3).to_string()); out=[]; S=[]
TBA=pd.read_csv(O2+'truth_best.csv')
for a in 'AC':
    d=D[(D.arm==a)&(D.fm<T)]; rel_dig=np.sqrt((d.wt**2).sum())/d.wt.sum(); t=P.true[(10,4.5,a)]; G=lambda dx,dz:FP[a]*P.true[(dx,dz,a)]/TR0[a]+(1-FP[a])*P.near[(dx,dz,a)]/NR0[a]; pose=np.hypot((G(11.3,4.5)-G(8.7,4.5))/2,(G(10,6.1)-G(10,2.9))/2)/G(10,4.5); tst=P.err[(10,4.5,a)]/t; r=X.ratio[a]; er=X.err[a]/r
    e0=C_.expected[a]; e2=e0*r/F.response[a]; BEST={r.arm:(r.true_pct,r.true_err,r.near_pct) for r in TBA[TBA.pose=='(10,4.5)'].itertuples()}[a]; BJ={r.arm:(r.true_pct,r.true_err,r.near_pct) for r in TBA[TBA.pose=='(10.9,7.0)'].itertuples()}[a]; e4=e2*(FP[a]*BJ[0]/TR0[a]+(1-FP[a])*BJ[2]/NR0[a]); tst=BEST[1]/BEST[0]; e3=e2*(FP[a]*BEST[0]/TR0[a]+(1-FP[a])*BEST[2]/NR0[a])   # best estimate of three Geant4 samples (side3.py); near: mean of reweighted library and b12test
    for nm,sel in (('all',(0,1)),('even',(0,)),('odd',(1,))):
        f=lambda s:par(s).isin(sel).to_numpy(); o=ON[(ON.K==a)&(ON.b>=6)&(ON.ntr>=1)]; N=o[f(o.run)].n.sum(); b=B[B.arm==a]; n=(b[f(b.run)].fm<T).sum(); rn=RN[(RN.K==a)&RN.trg.isin(['B','D'])]; nn=rn[f(rn.run)].n.sum(); g=R[(R.arm==a)&(R.f<T)]; g=g[f(g.run)]; k1,h1=g.tb.between(200,480).sum(),g.tb.between(480,700).sum(); q=1e5*(k1/280*600+h1)/nn; eq=1e5*np.hypot(k1**.5/280*600,h1**.5)/nn
        dat=lambda ef:n/N*1e5-ef*q-C_.cosmic[a]; es=np.hypot(n**.5/N*1e5,eq*EFF[a])
        cm=lambda ex,dd,*z:dd/ex*np.sqrt(sum(v*v for v in z)+(0.10*q/dd)**2+.029**2+F.rel_edges[a]**2+rel_dig**2)
        rows=[('last round',dat(1),e0,(F.rel_response[a],)),('+ random efficiency',dat(EFF[a]),e0,(F.rel_response[a],)),('+ response of three runs',dat(EFF[a]),e2,(er,)),('+ 12B at pose (10,4.5)',dat(EFF[a]),e3,(er,tst,pose)),('+ 12B at joint pose (10.9,7.0)',dat(EFF[a]),e4,(er,tst,pose))]
        for s,dd,ex,z in rows: S.append(dict(arm=a,runs=nm,step=s,data=dd,stat=es,expected=ex,ratio=dd/ex,err_stat=es/ex,err_common=cm(ex,dd,*z)))
S=pd.DataFrame(S); print(S.round(3).to_string()); S.to_csv(O2+'final_steps.csv',index=False)
z=S.pivot_table(index=['step','runs'],columns='arm',values=['ratio','err_stat','err_common'],sort=False); ca=z['ratio']['C']/z['ratio']['A']; print('C / A of the ratios'); print(pd.DataFrame(dict(ca=ca,err_stat=ca*np.hypot(z['err_stat']['C']/z['ratio']['C'],z['err_stat']['A']/z['ratio']['A']))).round(3).to_string())

TB=TBA[TBA.pose=='(10,4.5)'].set_index('arm')
for k in (3,4): f=S[(S.step==S.step.iloc[k])&(S.runs=='all')].set_index('arm'); own={a:np.sqrt((X.err[a]/X.ratio[a])**2+(TB.true_err[a]/TB.true_pct[a])**2+((D[(D.arm==a)&(D.fm<T)].wt**2).sum()**.5/D[(D.arm==a)&(D.fm<T)].wt.sum())**2+F.rel_edges[a]**2) for a in 'AC'}; r=f.ratio.C/f.ratio.A; print(S.step.iloc[k],'C / A %.3f stat %.3f, all errors that differ between the chambers + pose 0.03: %.3f'%(r,r*np.hypot(*(f.err_stat/f.ratio)),r*np.sqrt(own['A']**2+own['C']**2+.03**2+((f.err_stat/f.ratio)**2).sum())))
