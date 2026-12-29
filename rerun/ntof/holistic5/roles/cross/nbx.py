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
for part in ('in','all'):
    k0=(q.part=='in').to_numpy()[b.k] if part=='in' else np.ones(len(b),bool)
    for lab,ring in (('0-20',(0,20)),('20-60',(20,60))):
        k=k0&(b.doca<20)&(b.vy.abs()<45)&(b.vax>=ring[0])&(b.vax<ring[1])&(b.open<141); tot=0
        for p in ('AB','AD','BC','CD'): t=NX[2]/den*wb[k].sum()*.5*eff[p[0]]*eff[p[1]]/eff['A']/eff['C']; t0=(NX[:2].sum()/den*wb[k].sum()*.5*eff[p[0]]*eff[p[1]]/eff['A']/eff['C']) if 'D' not in p else 0; tot+=t+t0
        kk=np.bincount(b.k[k],wb[k]); O.append(dict(sample=part,ring=lab,expected=tot,rel_err=np.sqrt((kk**2).sum())/max(kk.sum(),1e-9)))
O=pd.DataFrame(O); O.to_csv('nbx.csv',index=False); print('neighbour ordered pairs',nb.sum(),'A-C',opp.sum()); print(O.round(2).to_string())
