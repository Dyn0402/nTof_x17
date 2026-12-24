"""Data vs Geant4 over ALL triggers, same MeV edges in both: plastic spectrum, wall multiplicity in the firing arm, activity in other arms."""
import pandas as pd,numpy as np
rng=np.random.default_rng(2); MS,MP=.4751,3.3494; nm={0:'A',1:'B',2:'C',3:'D'}; W={0:92.77,1:120.,2:129.62,3:124.64}; K={(0,1):38.55,(0,2):42.87,(2,1):71.22,(2,2):68.25,(3,1):45.64,(3,2):58.01,(1,1):50.,(1,2):50.}
WT={0:26.,1:35.,2:38.,3:37.}; PT={0:112.,1:136.,2:151.,3:130.}; EC=3.2  # common plastic edge MeV, above every arm's hardware edge
D=pd.read_parquet('data_alltrig.parquet'); 
for g in range(4):
    for l in('on','off'): D[f'E{g}_{l}']=D[f'g{g}_{l}']/D.arm.map(W)
D['P']=np.maximum(D.p1_on/D.arm.map({a:K[a,1] for a in range(4)}),D.p2_on/D.arm.map({a:K[a,2] for a in range(4)})); D['Poff']=np.maximum(D.p1_off/D.arm.map({a:K[a,1] for a in range(4)}),D.p2_off/D.arm.map({a:K[a,2] for a in range(4)}))
D['ev']=D['sub']+'_'+D.eventId.astype(str)
A=pd.read_parquet('g4_arms.parquet').rename(columns={f'g{i}':f'E{i}_on' for i in range(4)}); s={0:3,1:1,2:0,3:2}; A['arm']=A.arm.map(s)
RW={0:.12,1:.16,2:.16,3:.18}; RP={0:.23,1:.18,2:.19,3:.14}
for g in range(4): A[f'E{g}_on']=np.clip(A[f'E{g}_on']+rng.normal(size=len(A))*A.arm.map(RW)*np.sqrt(A[f'E{g}_on']*MS),0,None)
A['P']=np.maximum(*[np.clip(A[c]+rng.normal(size=len(A))*A.arm.map(RP)*np.sqrt(A[c]*MP),0,None) for c in('pL','pR')]); A['ev']=A.fn.astype('int64')*10**8+A.event
def ana(X,lab,off=''):
    G=X[[f'E{g}_on' for g in range(4)]].to_numpy(); X=X.assign(gm=G.max(1),ng=(G>=.6*MS).sum(1),far=((G[:,0]>=.285)&(G[:,2]>=.285))|((G[:,1]>=.285)&(G[:,3]>=.285))|((G[:,0]>=.285)&(G[:,3]>=.285)))
    f=X[(X.gm>=.6*MS+.02)&(X.P>=EC)]; ot=X.groupby('ev').agg(nw=('ng',lambda s:(s>0).sum()),np=('P',lambda s:(s>1.).sum()))
    f=f.join(ot,on='ev'); 
    for a in ('A','C','D','all'):
        q=f if a=='all' else f[f.arm.map(nm)==a]; 
        if lab=='data' and a=='all': q=f[f.arm!=1]
        n=len(q); e=lambda m:f'{m.mean()*100:.2f}+-{np.sqrt(m.sum())/n*100:.2f}'
        print(f'{lab:5s} {a:3s} n={n:7d} P q25/50/75/90={np.round(q.P.quantile([.25,.5,.75,.9]).to_numpy(),2)} >=2grp {e(q.ng>=2)}% far {e(q.far)}% wall>1.6MIP {e(q.gm>1.6*MS)}% >2.4 {e(q.gm>2.4*MS)}% | other arm wall {e(q.nw>=2)}% other plastic>1MeV {e(q.np>=2)}%')
ana(D,'data'); ana(A,'G4')
