"""mclate.py -- Geant4 12B without wall condition: P(wall | plastic) per birth class and arm; mixture with the outside share of 'yield' (15.4 +- 3 % of the hardware triggers); against data at 45-78 ms"""
import glob,os,sys,numpy as np,pandas as pd
sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic2/escale'); import scint_cal as SC
CL=dict(caps=(['c0','c1'],100.),plastic=(['pl0'],2.0652),liquid=(['liq0'],3.3491),lsvessel=(['ves0'],1.2942),wall=(['wall0'],.94874),chamber=(['cham0'],.47058)); EB=np.array([3,3.6,4.4,5.2,6.4,9.]); rng=np.random.default_rng(3); R={}
ed=lambda a:[SC.wall_MeV(SC.edge(f'W{a}{g+1}'),f'{a}{g+1}')[0] for g in range(4)]
for c,(tags,w) in CL.items():
    N=0; D=[]
    for t in tags:
        f=f'wall/sim/{t}_arms.parquet'
        if os.path.exists(f): N+=pd.read_csv(f'wall/sim/{t}_skim.csv').events[0]; D.append(pd.read_parquet(f))
    if not N: continue
    D=pd.concat(D)
    for i,a in enumerate('DBAC'):
        q=D[D.arm==i]; p=np.stack([SC.smear_mV(q[k].to_numpy(),f'{a}{j+1}',rng) for j,k in enumerate(('pL','pR'))],1); E=np.stack([SC.plastic_MeV(p[:,j],f'{a}{j+1}')[0] for j in(0,1)],1).max(1); g=np.stack([SC.wall_MeV(SC.smear_wall_mV(q[f'g{j}'].to_numpy(),f'{a}{j+1}',rng),f'{a}{j+1}')[0] for j in range(4)],1); hit=(g>ed(a)).any(1)
        hw=hit&(p>[SC.edge(a+'1'),SC.edge(a+'2')]).any(1); R[c,a]=dict(n=np.histogram(E,EB)[0]/N*w,p=np.histogram(E[hit],EB)[0]/N*w,hw=hw.sum()/N*w,raw=np.histogram(E,EB)[0].sum())
A='ABCD'; cl=[c for c in CL if (c,'A') in R]; out=[c for c in cl if c!='caps']
print('P(wall | plastic 3-9 MeV) by class'); 
for c in cl: print(f'{c:9s}',{a:round(R[c,a]['p'].sum()/R[c,a]['n'].sum(),3) for a in A},'all',round(sum(R[c,a]['p'].sum() for a in A)/sum(R[c,a]['n'].sum() for a in A),4),'raw',sum(R[c,a]['raw'] for a in A),'singles/100 caps decays',round(sum(R[c,a]['n'].sum() for a in A),4),'hw',round(sum(R[c,a]['hw'] for a in A),4))
if 'caps' in cl:
    C=sum(R['caps',a]['hw'] for a in A); O=sum(R[c,a]['hw'] for c in out for a in A); print('outside/capsule triggers, field of geant',O/C)
    d=pd.read_parquet('wall/wds.parquet',columns=['arm','t','E','Eo','hit','acc'],filters=[('t','>=',45)]); d=d[(d.E>0)&(d.E>=d.Eo)]; Y={}
    for i,a in enumerate(A): q=d[d.arm==i]; h=lambda v:np.histogram(q.E,EB,weights=v)[0]; Y[a]=(h(np.ones(len(q))),h(q.hit-q.acc))
    for sh in(.0,.027,.124,.154,.184):
        s=sh/(1-sh)*C/O; m={a:(R['caps',a]['n']+s*sum(R[c,a]['n'] for c in out),R['caps',a]['p']+s*sum(R[c,a]['p'] for c in out)) for a in A}
        P=lambda M,a,k=slice(None):M[a][1][k].sum()/M[a][0][k].sum(); print(f'outside share {sh} scale of field {s:.1f}:',{a:(round(P(Y,a),3),round(P(m,a),3),round(P(Y,a)/P(m,a),3)) for a in A},'all',round(sum(Y[a][1].sum() for a in A)/sum(Y[a][0].sum() for a in A),3),round(sum(m[a][1].sum() for a in A)/sum(m[a][0].sum() for a in A),3))
        S=lambda M,j:sum(M[a][j] for a in A); print('     by energy data',(S(Y,1)/S(Y,0)).round(3),'G4',(S(m,1)/S(m,0)).round(3),' singles spectrum data/G4 (norm. to pairs)',(S(Y,0)/S(m,0)*S(m,1).sum()/S(Y,1).sum()).round(3),'pairs',(S(Y,1)/S(m,1)*S(m,1).sum()/S(Y,1).sum()).round(3))
