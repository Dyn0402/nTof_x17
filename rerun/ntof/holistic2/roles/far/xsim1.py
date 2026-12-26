"""xsim1.py -- calo's isotropic 12B decays (born in arms A and C only): own-arm triggers per decay (any arm), with a track, opposite wall crossings (wall > 0.24 MeV in both, one arm triggering), per volume"""
import glob,numpy as np,pandas as pd; g=np.random.default_rng(1)
WE=np.array([.33,.29,.33,.32]); PE=np.array([3.05,2.08,2.25,2.5]); S={0:3,1:1,2:0,3:2}
for k in ('swl','spl','sls','b12m'):
    F=glob.glob(f'../../holistic/calo/sim/{k}_*.parquet'); d=pd.concat([pd.read_parquet(f) for f in F]); n=sum(pd.read_parquet(f,columns=['nsim']).nsim.iloc[0] for f in F); a=d.arm.map(S).to_numpy(); w=d[['g0','g1','g2','g3']].max(axis=1).to_numpy(float); p=d[['pL','pR']].max(axis=1).to_numpy(float); d['a']=a; d['w']=w+g.normal(size=len(d))*.11*np.sqrt(w*.47); d['p']=p+g.normal(size=len(d))*.12*np.sqrt(p*3.455); d['trg']=(d.w>WE[a])&(d.p>PE[a]); d['ev']=d.job.astype(str)+'_'+d.event.astype(str); t=d[d.trg]; o=[t[t.a==i].shape[0] for i in range(4)]; q=d.pivot_table(index='ev',columns='a',values=['w','p','trg'],fill_value=0); r={}
    for i,j,nm in ((0,2,'AC'),(1,3,'BD')):
        m=(q['w'][i]>.24)&(q['w'][j]>.24)&((q['trg'][i]>0)|(q['trg'][j]>0)); b=m&(q['p'][i]>.65)&(q['p'][j]>.65); r[nm]=(int(m.sum()),int(b.sum()))
    print(k,'decays',n,'own triggers/decay %.4f'%(len(t)/n),'by arm',o,'with track %.3f'%(t.ntrk>0).mean(),'crossers',r,'per 1e5 own (all arms) AC %.0f'%(1e5*r['AC'][0]/len(t)),'both share %.2f'%(r['AC'][1]/max(r['AC'][0],1)))
