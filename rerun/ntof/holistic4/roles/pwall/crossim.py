"""crossim.py -- the tag-and-probe quantity of cross.py in Geant4 (xs/nosheet/sim, classes; escale resolution and edges), against data (12B part: cosmics from the flat part, accidentals from the control window). -> cross_cmp.csv"""
import glob,numpy as np,pandas as pd,scint_cal as SC
S='/media/ucla/work/ntof_pass2/holistic3/xs/nosheet/sim/'; L={0:'D',1:'B',2:'A',3:'C'}; R=[]; C=['event','arm','g0','g1','g2','g3','pL','pR']; OP=dict(A='C',C='A',B='D',D='B')
for cl in('plastic','liquid','lsvessel','wall','chamber','drawn'):
    for f in sorted(glob.glob(S+cl+'_[0-9]_arms.parquet')):
        t=pd.read_parquet(f,columns=C); n=int(open(f.replace('_arms.parquet','_n.txt')).read())
        for rep in range(5):
            F={}
            for a,l in L.items():
                x=t[t.arm==a]; r=np.random.default_rng([rep,a,7]); m=np.stack([SC.smear_mV(x[c].to_numpy(float),f'{l}{i+1}',r) for i,c in enumerate(('pL','pR'))],1); E=np.stack([SC.plastic_MeV(m[:,i],f'{l}{i+1}')[0] for i in(0,1)],1).max(1); p=np.stack([m[:,i]/SC.edge(f'{l}{i+1}') for i in(0,1)],1).max(1); w=np.stack([SC.smear_wall_mV(x[f'g{i}'].to_numpy(float),f'{l}{i+1}',r)/SC.edge(f'W{l}{i+1}') for i in range(4)],1).max(1); F[l]=pd.DataFrame(dict(event=x.event.to_numpy(),E=E,p=p,w=w,w0=x[['g0','g1','g2','g3']].to_numpy().max(1)))
            for X in 'ABCD':
                T=F[X][(F[X].p>1)&(F[X].w>1)][['event']]; 
                for Y in 'ABCD':
                    if X!=Y: q=T.merge(F[Y][(F[Y].E>3)&(F[Y].E<9)],on='event'); R.append(dict(cls=cl,X=X,Y=Y,own=len(T)/5,N=n/5,n=len(q)/5,hit=(q.w>1).sum()/5,half=(q.w>.5).sum()/5,true=(q.w0>1e-3).sum()/5))
R=pd.DataFrame(R).groupby(['cls','X','Y']).sum().reset_index(); R.to_csv('cross_sim.csv',index=False); R['opp']=[OP[x]==y for x,y in zip(R.X,R.Y)]
z=R.groupby(['cls','opp'])[['own','N','n','hit','half','true']].sum(); z['P']=z.hit/z.n; z['Phalf']=z.half/z.n; z['Ptrue']=z.true/z.n; print(z.round(3)); p=R[(R.cls=='plastic')&R.opp]; print(p.assign(P=p.hit/p.n,Ph=p.half/p.n).round(3).to_string())
