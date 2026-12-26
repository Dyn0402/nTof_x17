"""cross.py -- crossing electrons: angle smearing of the Geant4 counter-born electrons (acscat/sim, capsule at the measured pose) from the side band of the A-C data (even runs), and with it the ratio signal / side band per angle bin.
-> cross_fit.csv, cache/cross.npz"""
from lib import *; import glob
from pairs import lines,CAP,AX
from sept26_prelim_analysis.same_chamber_g4 import frame
S='/media/ucla/work/ntof_pass2/holistic/acscat/sim/'; E=np.arange(100,181,10.); BOFF=52.9*3600
def g4(pat):
    o=[]
    for f in sorted(glob.glob(S+pat)):
        L=pd.read_parquet(f); L=L[(L.w_max-L.w_min)>=20]
        for a in (2,3): q=L[L.arm==a]; d=np.c_[q.px0,q.py0,q.pz0]@frame(q,a)[0].T; o.append(q[(abs(d[:,0]/d[:,2])<.5)&(abs(d[:,1]/d[:,2])<.5)].assign(file=f))
    q=pd.concat(o); q['f']=(q.wall_bar_eV>=.285e6)&(q.plas_bar_eV>=2.4e6); q['ev']=q.file+'_'+q.event.astype(str); q=q[q.groupby('ev').f.transform('any')&(q.wall_bar_eV>1e5)].sort_values('ke0',ascending=False).drop_duplicates(['ev','arm']); return q[q.arm==2].merge(q[q.arm==3],on='ev',suffixes=('1','2'))
def smear(j,s,rep=20,seed=1,cap=CAP):
    rng=np.random.default_rng(seed); H=[]; k=np.tile(np.arange(len(j)),rep); P=lambda i:j[[f'g{x}0{i}' for x in 'xyz']].to_numpy(float)[k]
    def D(i): d=j[[f'p{x}0{i}' for x in 'xyz']].to_numpy(float); d/=np.linalg.norm(d,axis=1)[:,None]; d=d[k]+rng.normal(size=(len(k),3))*s; d/=np.linalg.norm(d,axis=1)[:,None]; return d*np.sign((P(i)*d).sum(1))[:,None]
    doca,V,c=lines(P('1'),D('1'),P('2'),D('2')); v=V-cap; vax=np.linalg.norm(v-(v@AX)[:,None]*AX,axis=1); b=(doca<20)&(abs(v[:,1])<45); return np.degrees(np.arccos(np.clip(c,-1,1))),b&(vax<20),b&(vax>30)&(vax<60),j.wt1.to_numpy()[k]/rep,k
def hist(j,s):
    o,g,b,w,k=smear(j,s); A=[]
    for m in (g,b):
        h=np.histogram(o[m],E,weights=w[m])[0]; e=[]                       # error from the independent Geant4 events, not from the copies
        for i in range(len(E)-1): z=m&(o>E[i])&(o<=E[i+1]); u=np.bincount(k[z],w[z]); e.append(np.sqrt((u**2).sum()))
        A+= [h,np.array(e)]
    return A
def offshape():
    o=pd.read_parquet('cache/pairs_off.parquet'); o=o[o.pair=='AC']; b=(o.doca<20)&(o.vy.abs()<45); t=(o.t_arr_ns1.abs()<150)&(o.t_arr_ns2.abs()<150)|o.t_arr_ns1.isna(); return o,b&(o.vax<20),b&o.vax.between(30,60)
LIVE=np.array([570.,2540.,10500.])   # live seconds of the three slices (far/live.csv, match/livetime; run >= 84); replaced below by denominators if present
import os
if os.path.exists('cache/live.csv'): LIVE=pd.read_csv('cache/live.csv').live_s.to_numpy()
if __name__=='__main__':
    d=load(); d=d[(d.w>=0)&(d.pair=='AC')]; o,os_,ob=offshape(); print('beam off A-C pairs',len(o),'signal',os_.sum(),'side band',ob.sum()); cs=np.histogram(o.open[ob],E)[0]/BOFF; j=g4('[wp][al]?.parquet'); print('G4 pairs',len(j)); R=[]; half=dict(even=d.run%2==0,odd=d.run%2==1); n=dict(even=.88,odd=.12)
    for s in (.025,.035,.045,.055,.065,.075,.085):
        g,eg,b,eb=hist(j,s); r=dict(smear=s,ratio=g.sum()/b.sum())
        for h,m in half.items():
            q=d[m&d.sb]; x=np.histogram(q.open[q.inn],E)[0].astype(float); u=np.histogram(q.open[q.off],E)[0]*16/450; f=d[m&d.inn].shape[0]/d[d.inn].shape[0]; c=cs*LIVE.sum()*f; N=x.sum()-u.sum()-c.sum(); mu=u+c+N*b/b.sum(); e2=mu+(N*eb/b.sum())**2; k=mu>3; r['chi2_'+h]=((x-mu)**2/e2)[k].sum()+(x[~k].sum()-mu[~k].sum())**2/max(e2[~k].sum(),1e-9); r['bins_'+h]=k.sum()
        R.append(r)
    R=pd.DataFrame(R); print(R.round(3).to_string()); R.to_csv('cross_fit.csv',index=False); print('data sb even',x)
