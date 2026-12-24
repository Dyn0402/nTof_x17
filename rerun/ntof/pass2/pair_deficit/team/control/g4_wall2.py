import pandas as pd, numpy as np
rng=np.random.default_rng(2)
g=pd.read_parquet('g4_tracklike.parquet',columns=['file','event','armL','track','tu','tv','trig_arms','wall_eV','plas_eV','u0','v0']); g['acc']=(g.tu.abs()<.5)&(g.tv.abs()<.5); g['k']=pd.factorize(g.file.astype(str)+'_'+g.event.astype(str))[0]
P0=3.3494
for lab,tp in (('0.5 MIP',(1.675,1.675)),('A edges',(2.88,2.59)),('C edges',(2.11,2.20)),('0.9 MIP',(3.01,3.01)),('1.1 MIP',(3.68,3.68))):
  for mode in ('own lepton','arm sum'):
    R=[]
    for rep in range(6):
        G=g.groupby(['k','armL'])[['wall_eV','plas_eV']].agg('max' if mode=='own lepton' else 'sum')/1e6
        e=G.plas_eV+rng.normal(size=len(G))*.2*np.sqrt(G.plas_eV.clip(0)*P0); w=G.wall_eV+rng.normal(size=len(G))*.16*np.sqrt(G.wall_eV.clip(0)*.4751)
        G['f']=(e>=np.where(rng.random(len(G))<.5,*tp))&(w>=.28); G['w']=w>=.28
        G['n']=g[g.acc].groupby(['k','armL']).size(); G['n']=G.n.fillna(0); U=G[['f','w','n']].unstack(fill_value=0)
        o={}
        s1=k2=0; adjn=adjt=adjw=adjwt=0
        for x in 'ABCD':
            s=(U['f'][x]==True)&(U['n'][x]>0); s1+=s.sum(); k2+=(s&(U['n'][x]>1)).sum()
            for y in ('BD' if x in 'AC' else 'AC'):
                adjt+=(s&(U['n'][y]>0)).sum(); adjw+=(s&(U['w'][y]==True)).sum(); adjwt+=(s&(U['w'][y]==True)&(U['n'][y]>0)).sum()
        R.append((s1,k2,adjt/2,adjw/2,adjwt/2))
    r=np.array(R).mean(0); n=r[0]; print(f'{lab:8s} {mode:10s} n {n:.0f} r2 {100*r[1]/n:.2f}+-{100*r[1]**.5/n:.2f} | per adjacent arm: track {100*r[2]/n:.3f}+-{100*(r[2]/2)**.5/n:.3f} wall {100*r[3]/n:.3f} wall&track {100*r[4]/n:.3f}')
