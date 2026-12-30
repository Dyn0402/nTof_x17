"""nbx.py -- crossing electrons in NEIGHBOUR arms (A-B, A-D, B-C, C-D) with the full isotropic sample, normalised like model3.run (side band of A-C). -> nbx.csv"""
from xs import *; from wts import *
J=crossing(verbose=False); J['part_']=J.part; ev=[]
E={}
for c in PT:
    for p in ('in','box','iso'):
        for i,b in enumerate(files(c,p)): E[c,p,i]=pd.read_parquet(b+'_events.parquet',columns=['event','y']).set_index('event').y
J['by']=0.
for (c,p,r),g in J.groupby(['cls','part','run1' if 'run1' in J else 'run']): J.loc[g.index,'by']=E[c,p,int(r)].reindex((g['id']%10**8).to_numpy()).to_numpy()
w=J.wt.to_numpy()*np.array([CW[c] for c in J.cls])*flat(J.cls.to_numpy(),J.by.to_numpy()); opp=((J.arm1+J.arm2==5)&(J.arm1>1)).to_numpy(); nb=(J.arm1+J.arm2).isin([2,3,4]).to_numpy()&~((J.arm1+J.arm2==1)|opp).to_numpy()
import simlib as SL; NX=np.array([61.9,213.8,275.9]); eff=dict(A=.955,B=.141,C=.837,D=.616); src=open(P2+'/simlib.py').read().replace("pd.DataFrame(dict(open=","pd.DataFrame(dict(vax=vax,vy=v[:,1],doca=doca,open="); ns={}; h=os.getcwd(); os.chdir(P2); exec(src,ns); os.chdir(h)
a=ns['smear'](J[opp].reset_index(drop=True),'cos',0.,rep=8); wa=w[opp][a.k]*a.w; den=wa[(a.sb)&(a.open>150)].sum(); O=[]
b=ns['smear'](J[nb].reset_index(drop=True),'cos',0.,rep=20); q=J[nb].reset_index(drop=True); wb=w[nb][b.k]*b.w







R=[]; b['vax']=b.vax
for p in ('AB','AD','BC','CD'):
    f=.5*eff[p[0]]*eff[p[1]]/eff['A']/eff['C']/den; k=((b.doca<20)&(b.vy.abs()<45)&(b.vax<150)).to_numpy()
    for s in range(3):
        if 'D' in p and s<2: continue
        R.append(pd.DataFrame(dict(open=b.open[k],vax=b.vax[k],vy=b.vy[k],doca=b.doca[k],w=NX[s]*wb[k]*f,pair=p,s=s,kind='cross',id=-1-b.k[k])))
R=pd.concat(R,ignore_index=True); R.to_parquet('/media/ucla/work/ntof_pass2/holistic6/neigh/cross_nb.parquet'); print(R.groupby(pd.cut(R.vax,[0,20,60,100,150])).w.sum())
