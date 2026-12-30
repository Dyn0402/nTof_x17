"""comp.py tag [open] -- expected (nb4{tag}.parquet) against seen (obs.parquet). Without `open` only the expectation is printed. Splits as fixed on the board; chi2 = Poisson deviance against a common factor with toys that carry the simulation error."""
import sys,numpy as np,pandas as pd; tag=sys.argv[1]; OP='open' in sys.argv; R=pd.read_parquet(f'nb4{tag}.parquet'); D=pd.read_parquet('obs.parquet'); g=np.random.default_rng(1); NT=40000
def se(q): z=q[q.kind=='b12']; c=q[q.kind=='cross']; return np.sqrt((z.groupby('id').w.sum()**2).sum()+(c.groupby('id').w.sum()**2).sum()+(.3*c.w.sum())**2+(.5*q.w[q.kind.isin(['al','alm1','ale1'])].sum())**2)
RG=[(0,20),(20,60),(60,100),(100,150)]; T=[]
for a,b in RG:
    q=R[(R.vax>=a)&(R.vax<b)]; o=D[(D.vax>=a)&(D.vax<b)]; u=-o.wt[o.off].sum(); T.append(dict(ring=f'{a}-{b}',b12=q.w[q.kind=='b12'].sum(),al=q.w[q.kind.isin(['al','alm1','ale1'])].sum(),cross=q.w[q.kind=='cross'].sum(),unrel=u,exp=q.w.sum()+u,e_sim=se(q),seen=int(o.inn.sum()) if OP else -1))
T=pd.DataFrame(T); T['ratio']=(T.seen-T.unrel)/(T.exp-T.unrel); T['e_data']=np.sqrt(T.seen)/(T.exp-T.unrel) if OP else 0; print(T.round(2).to_string()); T.to_csv(f'rings{tag}.csv',index=False)
def test(nm,cells,q,o):
    """cells: list of (label, mask function)"""
    m=np.array([q.w[f(q)].sum()+(-o.wt[f(o)&o.off].sum()) for _,f in cells]); e=np.array([se(q[f(q)]) for _,f in cells]); n=np.array([(f(o)&o.inn).sum() for _,f in cells]); print(nm,' | '.join(f'{l}: exp {a:.1f} +- {b:.1f}'+(f' seen {c} ({c/a:.2f})' if OP else '') for (l,_),a,b,c in zip(cells,m,e,n)),end=' ')
    if not OP: print(); return
    dev=lambda y,mu:2*(mu-y+y*np.log(np.maximum(y,1e-9)/mu)); f=lambda y:dev(y,m*(y.sum(-1,keepdims=True)/m.sum())).sum(-1); lam=n.sum()/m.sum(); mt=np.clip(m*lam*(1+g.normal(size=(NT,len(m)))*e/m),.02,None); y=g.poisson(mt).astype(float); print('=> chi2 %.1f / %d, p %.3f'%(f(n.astype(float)),len(m)-1,(f(y)>=f(n.astype(float))).mean()))
q,o=R[R.vax<20],D[D.vax<20]; md=np.interp([1/3,2/3],np.cumsum(q.sort_values('open').w)/q.w.sum(),q.sort_values('open').open); print('thirds of the angle',md.round(1))
test('pair',[(p,lambda z,p=p:z.pair==p) for p in ('AB','BC','AD','CD')],q,o); test('time',[('8-26',lambda z:z.s<2),('26-76',lambda z:z.s==2)],q,o); test('time, A-B and B-C only',[('8-26',lambda z:(z.s<2)),('26-76',lambda z:(z.s==2)&~z.pair.str.contains('D'))],q,o)
test('angle',[('<90',lambda z:z.open<90),('>90',lambda z:z.open>=90)],q,o); test('angle thirds',[(f'{a:.0f}-{b:.0f}',lambda z,a=a,b=b:(z.open>=a)&(z.open<b)) for a,b in ((0,md[0]),(md[0],md[1]),(md[1],180))],q,o); test('height',[(f'{a}..{b}',lambda z,a=a,b=b:(z.vy>=a)&(z.vy<b)) for a,b in ((-45,-15),(-15,15),(15,45))],q,o)
q,o=R[R.vax<60],D[D.vax<60]; test('distance',[(f'{a}-{b}',lambda z,a=a,b=b:(z.vax>=a)&(z.vax<b)) for a,b in ((0,10),(10,20),(20,30),(30,45),(45,60))],q,o)
if OP:
    test('outer rings',[(f'{a}-{b}',lambda z,a=a,b=b:(z.vax>=a)&(z.vax<b)) for a,b in RG[1:]],R,D)
    print('all four rings',end=' '); test('',[(f'{a}-{b}',lambda z,a=a,b=b:(z.vax>=a)&(z.vax<b)) for a,b in RG],R,D)
    n0,m0,e0=T.seen[0],T.exp[0],T.e_sim[0]
    P=lambda lam:(g.poisson(np.clip((m0+g.normal(size=NT)*e0)*lam,0,None))<=n0).mean()
    for s in (0,.10,.15): print('absolute, common error %.0f %%: exp %.1f +- %.1f, p %.4f'%(100*s,m0,np.hypot(e0,s*m0),P(np.clip(1+g.normal(size=NT)*s,.1,None))))
    print('absolute x 1.09 +- .07 (second tracks) and 7 %% for the efficiency: exp %.1f, p %.4f'%(1.09*m0,P(np.clip((1.09+g.normal(size=NT)*.07)*(1+g.normal(size=NT)*.07),.1,None))))
    for nm,i in (('20-60',[1]),('20-150',[1,2,3])): n,m,e=T.seen[i].sum(),T.exp[i].sum(),np.sqrt((T.e_sim[i]**2).sum()); lam=g.gamma(n+.5,size=NT)/(m+g.normal(size=NT)*e); print('scaled to',nm,'factor %.2f +- %.2f, exp %.1f +- %.1f, p %.4f'%(n/m,lam.std(),m0*n/m,np.std(lam*(m0+g.normal(size=NT)*e0)),P(lam)))
