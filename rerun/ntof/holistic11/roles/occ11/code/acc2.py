"""acc2.py -- K4: own events of sig.py with the selection and the measured angle resolution of round 5 (simlib.smear: beam-off muon residuals + 12 mrad), vertex box, |tan| < .5, one trigger + wall signal in the other arm. -> accept2.csv
Uses the smearing function of holistic4/pairs2/simlib.py (read only), so the resolution is not an independent check; events, geometry and light response are."""
import os,sys; import sig; from sig import *; HERE=os.getcwd(); P2=H+'holistic4/pairs2'; sys.path.insert(0,P2); os.chdir(P2); import simlib as SL; os.chdir(HERE)
O=[]
for tag,lab in(('q_x17','X17'),('q_ipc','IPC E1 > 90 deg')):
    N=20000; g=events(tag); D=g[['dx','dy','dz']].to_numpy(); z=np.isin(g.arm,(2,3)); w=np.where(z,D[:,2],D[:,0]); h=np.where(z,D[:,0],D[:,2])/w; P=line(g)[0]
    g=g.assign(gx=P[:,0],gy=P[:,1],gz=P[:,2],px=D[:,0],py=D[:,1],pz=D[:,2])[(np.abs(h)<.5)&(np.abs(D[:,1]/w)<.5)]; g['wl']=g.w>12.; j=g[g.tr].merge(g[g.wl],on='ev',suffixes=('1','2')); j=j[j.arm1!=j.arm2].reset_index(drop=True); j['h']=np.where(j.tr2,.5,1.)
    e=(j.h*j.n1.map(EFF)*j.n2.map(EFF)).to_numpy(); ac=(j.n1.isin(['A','C'])&j.n2.isin(['A','C'])).to_numpy()
    O.append(dict(sample=lab,step='both tracks',all=1e3*j.h.sum()/N,AC=1e3*j.h[ac].sum()/N))
    for s in(0.,.012,.043):
        m=SL.smear(j,'cos',s,rep=20,cap=C0); k=m.k.to_numpy(); q=m.sig.to_numpy(); a=m.open.to_numpy(); f=lambda c:1e3*(m.w.to_numpy()*e[k])[c].sum()/N; n=len(np.unique(k[q]))
        O.append(dict(sample=lab,step=f'vertex, eff, {1e3*s:.0f} mrad',all=f(q),AC=f(q&ac[k]),in100_140=f(q&(a>100)&(a<140)),above109=f(q&(a>109)),rel_err=n**-.5))
O=pd.DataFrame(O); O.to_csv('../accept2.csv',index=False); print(O.round(3).to_string())
