"""jk.py [rep] -- run-to-run scatter of the A-C region / side band ratio (crossing term only): each run of the box and iso parts alone, with the full inner-box sample; smearing repeated with several seeds. -> jk.csv"""
import sys; REP=int(sys.argv[1]) if len(sys.argv)>1 else 8
from xs import *; from wts import *; sys.argv=['x']
AX=simlib.AX; CAP=simlib.CAP; S=pd.read_parquet('cache/sim.parquet'); nr=S[S.part!='in'].f.max()+1; O=[]
def geo(j,s,seed,rep):
    r=np.random.default_rng(seed); k=np.tile(np.arange(len(j)),rep); X=[]
    for i in '12':
        a=j['arm'+i].to_numpy()[k]; P=j[[f'g{c}{i}' for c in 'xyz']].to_numpy(float)[k]; v=j[[f'p{c}{i}' for c in 'xyz']].to_numpy(float)[k]; T=v[:,:2]/v[:,2:]; e=np.zeros_like(T)
        for l,c in ((2,'A'),(3,'C')): e[a==l]=simlib.err(T[a==l],c,r,'cos',s)
        d=np.c_[T+e,np.ones(len(T))]*np.sign(P[:,2])[:,None]; d/=np.linalg.norm(d,axis=1)[:,None]; X+=[P,d]
    do,V,c=simlib.lines(*X); v=V-CAP; vax=np.linalg.norm(v-(v@AX)[:,None]*AX,axis=1); return k,do,vax,v[:,1],np.degrees(np.arccos(np.clip(c,-1,1)))
w0=weights(S,fr=(.62,.265,.35)); f=S.f.to_numpy(); out=(S.part!='in').to_numpy()
for s in (0.,.015):
    for seed in range(1,7):
        k,do,vax,vy,o=geo(S,s,seed,REP); b=(do<20)&(np.abs(vy)<45); sb=b&(vax>30)&(vax<60)&(o>150); rg=b&(vax<20)&(o>129.1)&(o<=164.5); ab=b&(vax<20)&(o>164.5)
        for r in ['all']+list(range(nr)):
            m=np.ones(len(S)) if r=='all' else np.where(out,np.where(f==r,nr,0),1.)
            for t,N in (('8-12',61.9),('12-26',213.8),('26-76',275.9)): w=(w0[t]*m)[k]/REP; O.append(dict(s=s,seed=seed,run=r,win=t,reg=N*w[rg].sum()/w[sb].sum(),abv=N*w[ab].sum()/w[sb].sum(),cont_in=(w*~out[k])[rg].sum()/w[rg].sum()))
O=pd.DataFrame(O); O['win2']=O.win.map({'8-12':'8-26','12-26':'8-26','26-76':'26-76'}); q=O.groupby(['s','seed','run','win2'])[['reg','abv']].sum().reset_index(); O.to_csv('jk.csv',index=False); print(q.groupby(['s','run','win2'])[['reg','abv']].agg(['mean','std']).round(2).to_string()); print('share of the inner box in the region',O[O.run=='all'].cont_in.mean())
