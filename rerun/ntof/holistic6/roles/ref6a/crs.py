"""crs.py -- crossing electrons in neighbour arms from ref5c's plain 12B ions (Geant4 decay, ALL energies, all directions; births in A and C counters: plastic, wall, liquid, vessel; `side` = plastics of B and D). Normalised to the A-C side band 30-60 mm, > 150 deg as neigh. Rows: ring; also births < 3.5 MeV."""
import sys,os,glob; sys.argv=['x']; HOME6=os.getcwd(); sys.path.insert(0,'../neigh'); os.chdir('../neigh'); import nb4 as M; from nb4 import *; os.chdir(HOME6); H='/media/ucla/work/ntof_pass2/holistic5/ref5c/sim/'
F=dict(pl=85985,wa=38871,li=139281,ls=53675); CW=dict(pl=1.,wa=.25/.452,li=2.164/1.62,ls=.827/.624); NM=dict(pl='plastic',wa='wall',li='liquid',ls='lsvessel'); NX=np.array([61.9,213.8,275.9]); eff=dict(A=.91,B=.13,C=.79,D=.57)
def sm(z,rep,seed=1):
    names=np.array(list(S.L)); out=[]
    for (a,b),g in z.groupby(['arm1','arm2']): g=g.reset_index(); m=smear(g,names[a]+names[b],rep,seed); out.append(m.assign(j=g['index'].to_numpy()[m.k],a=names[a],b=names[b]))
    return pd.concat(out,ignore_index=True)
O=[];SB=0
for c in ('pl','wa','li','ls','side'):
    b=sorted(f[:-6] for f in glob.glob(H+('ion_side_*' if c=='side' else f'ion_{NM[c]}_*')+'_n.txt')); d,N=readw(b); j=twoarm(d); q='pl' if c=='side' else c; j['w']=j.h*F[q]*CW[q]/N; j['cls']=c; s=j.arm1+j.arm2; op=(s==5)&(j.arm1>1); bd=s==1
    if c!='side':
        z=S.smear(j[op].reset_index(drop=True),'cos',0.,rep=20); w=j[op].w.to_numpy()[z.k]*z.w; SB+=w[z.sb&(z.open>150)].sum()
    n=j[~op&~bd].reset_index(drop=True); m=sm(n,40); m['w']=n.w.to_numpy()[m.j]/40; m['T']=n['T1' if 'T1' in n else 'T'].to_numpy()[m.j]; m['cls']=c; m['id']=n.id.to_numpy()[m.j]; print(c,'births %.1e'%N,'A-C',op.sum(),'neighbour ordered pairs',len(n)); O.append(m)
R=pd.concat(O,ignore_index=True); R['pair']=[x+y if x<y else y+x for x,y in zip(R.a,R.b)]; e=R.pair.map(lambda p:eff[p[0]]*eff[p[1]]/eff['A']/eff['C']); R['n']=R.w*e/SB*np.where(R.pair.str.contains('D'),NX[2],NX.sum()); R['ring']=pd.cut(R.vax,[0,20,60,100,150],right=False)
f=R[R.cls!='side']; g=lambda q:pd.DataFrame(dict(n=q.groupby('ring',observed=False).n.sum(),err=np.sqrt(q.groupby(['ring','cls','id'],observed=True).n.sum().pow(2).groupby('ring',observed=False).sum())))
R.assign(ring=R.ring.astype(str)).to_parquet('crs.parquet'); print('births in A, C (all four pairs):'); print(g(f).round(2)); print('by class'); print(f.groupby(['cls','ring'],observed=False).n.sum().unstack().round(2)); print('T < 3.5 MeV:'); print(g(f[(f['T']<3.5)&(f['T']>=0)]).round(2)); print('plastics of A, C / of B, D (must agree by symmetry before efficiency)')
for c in ('pl','side'): print(c,R[R.cls==c].groupby('ring',observed=False).w.sum().div(SB).round(5).to_dict())
print('births in B, D by symmetry: times 2 =',g(f).n.mul(1).round(2).to_dict())
