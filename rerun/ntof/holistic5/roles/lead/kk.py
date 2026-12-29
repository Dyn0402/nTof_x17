"""kk.py -- plastic pulses without target against Geant4 with and without lead in the lower pipe; Geant4 also scaled by K = (3He - none) data / MC. Windows 0.12-1.3 ms (blind) and 1.3-20 ms (seen). -> kk.csv"""
import sys,os,glob,numpy as np,pandas as pd; H='/media/ucla/work/ntof_pass2/holistic3/room/'; sys.path[:0]=[H,'/media/ucla/work/ntof_pass2/holistic2/escale']; os.chdir(H); import ana; from ll import mv,smear,BARS
O='/media/ucla/work/ntof_pass2/holistic5/lead/'; P=pd.read_csv('/media/ucla/work/ntof_pass2/holistic2/escale/tables/plastic.csv').set_index('bar'); GN=pd.read_csv('../ref3/room2/gains_c.csv').set_index(['per','bar']).H; CL=dict(soft=(1,1.75),hard=(3,7)); TB=np.array([.12,.3,.6,1.3,4,20.])
ex=lambda a,b:np.exp(-a/29.14)-np.exp(-b/29.14); FT=dict(none=.154,B4C=.314,**{'3He':.9}); RN=dict(none=['224345','224347','224353'],B4C=['224450'],**{'3He':['224457']}); L0,L1=32.,79.
def sing(per,b,lo,hi,t0,t1,gp=None):
    n=q=0; gp=gp or per
    for r in RN.get(per,['224570']):
        z=np.load(f'../ref3/room2/r_{r}.npz'); u,v=np.searchsorted(z['TE'],[t0,t1]); n+=np.diff(np.interp(mv(np.array([lo,hi]),GN[gp,b]*P.k[b],P.c[b]*GN[gp,b]),z['AE'],np.r_[0,np.cumsum(z['H_'+b][u:v].sum(0))]))[0]; q+=float(z['Q_'+b[0]])
    return n/q,n/q/q
R=[]
for per in RN:
    for c,(lo,hi) in CL.items():
        for i in range(5):
            y=e=0
            for b in BARS:
                v,w=sing(per,b,lo,hi,TB[i],TB[i+1]); l,_=sing('prod',b,lo,hi,L0,L1); y+=v-FT[per]*ex(TB[i],TB[i+1])/ex(L0,L1)*l; e+=w
            R.append(dict(src='data '+per,cls=c,i=i,n=y,e=e**.5))
W=pd.read_csv('../xs/cap/reweight_capture.csv').pivot(index='Z',columns='Edep_lo',values='weight').ffill(axis=1).clip(.1,8).fillna(1.); LU=np.ones((120,24))
for z in W.index: LU[z]=W.loc[z].to_numpy()
M={'none':('eos/nplate','condor/nplate.sub','npn_'),'3He':('eos/nplate','condor/nplate.sub','nph_'),'B4C':('eos/b4n','condor/b4n.sub','b4n_'),'edge lead':('eos/mains2','condor/mains2.sub','rn_no_ins'),'edge nolead':('eos/mains2','condor/mains2.sub','rn_no_nopb')}; rng=np.random.default_rng(6)
for s,(d,sub,pre) in M.items():
    J={t:j for t,j in ana.jobs([sub]).items() if t.startswith(pre) and os.path.exists(f'{d}/{t}_clu.root')}; n={}; X=[]
    for j in J.values(): n[j['lo']]=n.get(j['lo'],0)+j['n']
    for t,j in J.items():
        a=ana.uproot.open(f'{d}/{t}_clu.root')['clu'].arrays(['p','arm','t','kind','Z'],library='np'); w=(ana.halo_n(j['opt'],j['lo'],j['hi']) if '--halo@' in j['opt'] else ana.npulse(j['lo'],j['hi']))/n[j['lo']]
        k=(a['t']>1.2e5)&(a['t']<2e7)&(a['kind']!=3)
        for i in(0,1): X.append(np.c_[a['t'][k]/1e6,a['p'][k][:,i],a['arm'][k]*2+i,a['kind'][k],a['Z'][k],np.full(k.sum(),w)])
    X=np.concatenate(X); X=X[X[:,1]>.3]; wt=X[:,5]*np.where(X[:,3]==1,LU[X[:,4].astype(int),np.minimum((X[:,1]*2).astype(int),23)],1.)
    acc=np.zeros((2,5,2))
    for r in range(8):
        E=np.zeros(len(X))
        for u in range(8): b='DBAC'[u//2]+str(u%2+1); k=X[:,2]==u; E[k]=smear(X[k,1],rng.normal(size=k.sum()),P.a[b],P.b[b])
        for ic,(lo,hi) in enumerate(CL.values()):
            m=(E>lo)&(E<hi); acc[ic,:,0]+=np.histogram(X[m,0],TB,weights=wt[m])[0]/8; acc[ic,:,1]+=np.histogram(X[m,0],TB,weights=wt[m]**2)[0]/8
    for ic,c in enumerate(CL):
        for i in range(5): R.append(dict(src='MC '+s,cls=c,i=i,n=acc[ic,i,0],e=acc[ic,i,1]**.5))
R=pd.DataFrame(R); R.to_csv(O+'kk.csv',index=False); print(R.assign(x=[f'{a:.1f}+-{b:.1f}' for a,b in zip(R.n,R.e)]).pivot(index=['cls','i'],columns='src',values='x').to_string())
