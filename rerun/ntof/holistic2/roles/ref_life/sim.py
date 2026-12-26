"""sim.py -- triggers of simulated decays (light sums of escale's binary) in calo's MeV, same edges and the same merge rule as the data -> spectra per arm and per decay"""
import sys,numpy as np,pandas as pd,glob; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic2/escale'); import scint_cal as S
K=np.array([[38.55,42.87],[50.,50.],[71.22,68.25],[45.64,58.01]]); r=pd.read_csv('/media/ucla/work/ntof_pass2/holistic/calo/b12_response.csv'); F=r.f.to_numpy().reshape(4,2); C=r.c.to_numpy().reshape(4,2)
e=pd.read_csv('/media/ucla/work/ntof_pass2/holistic/scint/edges_final.csv'); WE=e[e.kind=='wall'].T_mV.to_numpy().reshape(4,4); PE=e[e.kind=='plastic'].T_mV.to_numpy().reshape(4,2)
G4={0:2,1:1,2:3,3:0}   # our arm -> detector number in Geant4
def load(tags,D='/media/dylan/data/x17/holistic2/ref_life/sim/'):
    a=[];n=0
    for t in tags: x=np.fromfile(f'{D}{t}_light.f32','f4'); a.append(x[:len(x)//29*29].reshape(-1,29)); n+=int(open(f'{D}{t}_n.txt').read())
    return np.concatenate(a),n
def trig(a,K_=8,seed=3,scale=1.,offs=True):
    """returns arrays arm, bar, E(calo MeV), weight 1/K_"""
    rng=np.random.default_rng(seed); O=[]
    for i,A in enumerate('ABCD'):
        s=a[a[:,1]==G4[i]]
        for _ in range(K_):
            p=np.stack([S.smear_mV(s[:,c],f'{A}{k+1}',rng) for k,c in enumerate((3,10))],1)*scale; w=np.stack([S.smear_wall_mV(s[:,c],f'{A}{k+1}',rng) for k,c in enumerate((17,20,23,26))],1)
            q=np.where(p>=PE[i],p,0); b=q.argmax(1); m=q.max(1); ok=(m>0)&(w>=WE[i]).any(1); b=b[ok]; m=m[ok]; P_=m/K[i,b]; O.append(np.stack([np.full(len(b),i),b,P_/np.maximum(F[i,b]-C[i,b]*P_,.05)],1))
    return np.concatenate(O)
def spec(t,n,edges,K_=8,arms=range(4)):
    k=np.isin(t[:,0],list(arms)); h=np.histogram(t[k,2],edges)[0]; return h/K_/n,np.sqrt(h/K_)/n
if __name__=='__main__':
    ED=np.array([2.5,2.9,3.3,3.7,4.1,4.5,5.1,5.7,6.5,7.5,8.5,9.5,10.5,13,20])
    import os; b12=sorted(glob.glob('/media/dylan/data/x17/holistic2/escale/sim/b12r*_n.txt')); R={}
    for nm,tags,D in(('12B',sys.argv[1].split(','),sys.argv[2]),*[(x.split('=')[0],x.split('=')[1].split(','),'/media/dylan/data/x17/holistic2/ref_life/sim/') for x in sys.argv[3:]]):
        a,n=load(tags,D); t=trig(a); R[nm]=spec(t,n,ED); L=[spec(t,n,[3.3,7.5],arms=(i,))[0][0]*100 for i in range(4)]; al,ea=spec(t,n,[0,99]); l,el=spec(t,n,[3.3,7.5]); print(f'{nm}: decays {n}, triggers per decay all {al[0]*100:.3f}+-{ea[0]*100:.3f} %, 3.3-7.5 MeV {l[0]*100:.3f}+-{el[0]*100:.3f} %, arms',np.round(L,3))
    for k in R:
        if k!='12B': r=R[k][0]/R['12B'][0]; er=r*np.hypot(R[k][1]/np.maximum(R[k][0],1e-12),R['12B'][1]/R['12B'][0]); print(k,'/12B per decay',list(zip(ED[:-1],r.round(3),er.round(3))))
    np.savez('sim.npz',ED=ED,**{k:np.array(v) for k,v in R.items()})
