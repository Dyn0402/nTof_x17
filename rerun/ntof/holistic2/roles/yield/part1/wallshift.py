"""wallshift.py -- how far must the wall groups move in the model to give the measured group shares of 12B triggers? Electrons of the posed 12B sample (g4lib2/parts_pose_b12_moved) that trigger are extrapolated straight to the wall;
the window offset that reproduces (i) the full simulation, (ii) the data is fitted per arm; the difference is the shift. -> wallshift.csv"""
from cells import *; import glob
from scipy.optimize import minimize_scalar as ms
L=[]
for f in sorted(glob.glob('/media/ucla/work/ntof_pass2/g4lib2/parts_pose_b12_moved/*.parquet')):
    d=pd.read_parquet(f,columns=['arm','op','u0','v0','w0','gx0','gz0','px0','py0','pz0','wall_bar_eV','plas_bar_eV']); L.append(d[(d.op=='Radioactivation')&(d.wall_bar_eV>.29e6)&(d.plas_bar_eV>2.6e6)])
L=pd.concat(L); n={0:(1,0),1:(-1,0),2:(0,1),3:(0,-1)}; L['A']=L.arm.map(SA); pw=L.arm.map(lambda k:n[k][0])*L.px0+L.arm.map(lambda k:n[k][1])*L.pz0; pu=-L.arm.map(lambda k:n[k][1])*L.px0+L.arm.map(lambda k:n[k][0])*L.pz0
# structure frame: tangential coordinate of the global position
us=-L.arm.map(lambda k:n[k][1])*L.gx0+L.arm.map(lambda k:n[k][0])*L.gz0; L=L.assign(uw=us+pu/pw*(127.5-L.w0)); L=L[(pw>.2)]
for s in(1,-1): print('sign',s,(np.histogram(s*L.uw,[-300,-225,-125,-25,75,175,300])[0]/len(L)).round(3))
D=pd.read_parquet('cache40.parquet'); d=data(D); c=data(pd.read_parquet('cos.parquet'))*fo; s0=sim(EP,EW)[0]; E0=np.array([-225,-125,-25,75,175.]); rows=[]
share=lambda h:h/h.sum()
for i,a in enumerate(ARM):
    for name,H,V in(('sim',s0[i].sum(0),s0[i].sum(0)*NS),('data',(d-c)[i].sum(0),(d+c*fo)[i].sum(0))):
        t=share(H); e=np.sqrt(V)/V.sum(); best=None
        for sg in(1,-1):
            x=sg*L.uw[L.A==i].to_numpy()
            fun=lambda o:(((share(np.histogram(x,E0+o)[0])-t)/np.hypot(e,.004))**2).sum(); g=np.arange(-60,60,2.); q=g[np.argmin([fun(o) for o in g])]; z=(fun(q),q,sg,share(np.histogram(x,E0+q)[0]))
            best=z if best is None or z[0]<best[0] else best
        rows.append(dict(arm=a,what=name,chi2=best[0],offset_mm=best[1],sign=best[2],share=t.round(3),model=best[3].round(3)))
R=pd.DataFrame(rows); R.to_csv('wallshift.csv',index=False); print(R.to_string())
