"""sens3.py = sens.py with the electrons' extra 43 mrad and region.csv kept fixed (edges chosen before the data were compared). sens.py -- input for a sensitivity estimate. Acceptance of two chambers with trigger for X17 (16.8 MeV, prompt and tau 4.9 ps) and internal pairs (M1, E0) from 3He(n,g)4He at 20.58 MeV, born where thermal neutrons stop in the gas; X17 opening-angle region = central 90 % of the reconstructed pairs; expected numbers of 3He captures in the live time. -> accept3.csv, region.csv, sens.csv"""
from simlib import *; from lib import load,PAIRS,OPP,TW; from model2 import EFFD,ID; pd.set_option('display.width',220)
sh=pd.read_csv('share.csv').set_index('arm').share; EFF={a:min(EFFD[a]/(.82*sh[a]),1.) for a in 'ABCD'}; O=[]; REG={}; M={}
for k,nm in (('x17t','X17 4.9 ps'),('x17p','X17 prompt'),('m1','3He pairs M1'),('e0','3He pairs E0')):
    if not runs(k+'_*'): print('missing',k); continue
    d,N=read(runs(k+'_*'),seed=7); j=twoarm(d); m=smear(j,'cos',.043,rep=20); l=np.array(list(L)); a1,a2=l[j.arm1.to_numpy()],l[j.arm2.to_numpy()]; pr=np.where(a1<a2,np.char.add(a1.astype(str),a2.astype(str)),np.char.add(a2.astype(str),a1.astype(str))); e=np.array([EFF[x]*EFF[y] for x,y in zip(a1,a2)]); m['p']=pr[m.k]; m['w0']=m.w*j.h.to_numpy()[m.k]; m['w1']=m.w0*e[m.k]; m['ev']=j.id.to_numpy()[m.k]; M[k]=(m,N); nev_=d.groupby('id'); trg=d[d.tr].id.nunique()
    for g,s in [('all',np.ones(len(m),bool)),('without D',~m.p.str.contains('D').to_numpy())]+[(p,(m.p==p).to_numpy()) for p in PAIRS]:
        if k=='x17t' and g not in('all','without D'):
            t=m[s&m.sig.to_numpy()].sort_values('open'); c=np.cumsum(t.w1)/t.w1.sum() if len(t) else []
            if len(t): REG[g]=(np.interp(.05,c,t.open),np.interp(.95,c,t.open))
        q=m[s]; z=q[q.sig]; O.append(dict(source=nm,pair=g,generated=N,both_tracks=1e3*q.w0.sum()/N,in_signal=1e3*z.w0.sum()/N,with_track_eff=1e3*z.w1.sum()/N,rel_err=1/np.sqrt(max(z.ev.nunique(),1))))
print({p:tuple(round(x,1) for x in v) for p,v in REG.items()}); REG['opposite']=REG['neighbours']=None
for g,ps in (('opposite',OPP),('neighbours',[p for p in PAIRS if p not in OPP])): m,N=M['x17t']; t=m[m.p.isin(ps)&m.sig].sort_values('open'); c=np.cumsum(t.w1)/t.w1.sum(); REG[g]=(np.interp(.05,c,t.open),np.interp(.95,c,t.open))
print('new 90 % intervals',{k:np.round(v,1) for k,v in REG.items()}); _q=pd.read_csv('region.csv').set_index('pair'); REG={p:(_q.lo[p],_q.hi[p]) for p in _q.index}; A=pd.DataFrame(O)
for i,r in A.iterrows():
    if r.source not in A.source.unique(): continue
    k={'X17 prompt':'x17p','X17 4.9 ps':'x17t','3He pairs M1':'m1','3He pairs E0':'e0'}[r.source]; m,N=M[k]; ps=PAIRS if r.pair=='all' else [p for p in PAIRS if 'D' not in p] if r.pair=='without D' else [r.pair]; A.loc[i,'in_region']=1e3*sum(m.w1[(m.p==p)&m.sig&(m.open>REG[p][0])&(m.open<=REG[p][1])].sum() for p in ps if p in REG)/N
A.to_csv('accept3.csv',index=False); print('per 1000 decays'); print(A.round(3).to_string())
