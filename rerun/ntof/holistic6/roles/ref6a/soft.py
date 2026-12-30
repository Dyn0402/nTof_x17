import pandas as pd,numpy as np,sys; H='/media/ucla/work/ntof_pass2/holistic5/pairs3/dig/'; rng=np.random.default_rng(1)
sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic4/pairs2'); import os; h=os.getcwd(); os.chdir('/media/ucla/work/ntof_pass2/holistic4/pairs2'); sys.argv=['x']; import simlib as S; os.chdir(h)
for a in 'ACD':
    v=pd.read_parquet(H+f'ev_{a}{"n" if a=="D" else ""}.parquet'); s=v[(v.wmv>12)&v.found&(v.tu.abs()<.5)&(v.tv.abs()<.5)]
    for lo,hi in ((0,1.5),(1.5,3),(3,6),(6,20)):
        q=s[(s.ke>lo)&(s.ke<=hi)]; e=np.maximum((q.ex-s.ex.median()).abs(),(q.ey-s.ey.median()).abs()); T=np.repeat(q[['tu','tv']].to_numpy(float),200,0); g=.080*(q.ke+.511)/(q.ke*(q.ke+1.022)); g=np.repeat(g.to_numpy(),200)[:,None]; m=S.err(T,a,rng,'cos',0.)+rng.standard_t(5,size=T.shape)/1.12*g*(1+T**2); m=np.abs(m).max(1)
        print(a,f'{lo}-{hi} MeV','n',len(q),'| digitised > 100, 150, 250 mrad',[int((e>x).sum()) for x in (.1,.15,.25)],'| model expects',[round((m>x).mean()*len(q),1) for x in (.1,.15,.25)])
