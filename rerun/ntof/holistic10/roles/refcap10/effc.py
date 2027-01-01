"""effc.py -- second estimate of the factors measured / 11.4: chance of a hard pulse against photon energy eps(E) (all elements together, near and far, single photons), folded with the two photon lists of each element; bootstrap over capture points. The absolute rate is not used, only the ratio -> effc.csv"""
from fan2 import *
d,n=flat(); print('flat runs',n); b=np.arange(2.7,11.01,.2); g=np.arange(2.7,11,.01)+.005; ib=np.digitize(g,b)-1; ib=ib.clip(0,len(b)-2); r=np.random.default_rng(4); O=[]; T=pd.read_csv('fan2.csv').set_index(['place','Z'])
S={(s,z):spec(s,int(z),g) for s in 'GM' for z in sorted(d.Z.unique()) if z not in(1,13)}
for l,m in(('near',d.D<1300),('far',d.D>=1300)):
    q=d[m].copy(); q['w']=np.minimum(q.w,q.w.quantile(.9995)); P=q.pt.unique(); q['b']=np.digitize(q.E,b)-1; H=q.groupby(['pt','b']).w.sum().unstack(fill_value=0).reindex(columns=range(len(b)-1),fill_value=0).to_numpy(); E=[H.sum(0)]+[H[r.integers(0,len(H),len(H))].sum(0) for _ in range(100)]
    F={z:np.array([(e[ib]*S['M',z]).sum()/max((e[ib]*S['G',z]).sum(),1e-30) for e in E]) for (s,z) in S if s=='M'}
    A=[]
    for z in F:
        if (l,z) in T.index and T.room.get((l,z),0)>.3: A.append((T.room[l,z],F[z])); O.append(dict(place=l,Z=z,f=F[z][0],e=F[z][1:].std(),room=T.room[l,z],direct=T.f[l,z],e_direct=T.e[l,z]))
    W=sum(a for a,_ in A); v=sum(a*f for a,f in A)/W; print(l,'mean factor weighted with the ROOM1231 counts %.3f +- %.3f'%(v[0],v[1:].std()))
O=pd.DataFrame(O); O.to_csv('effc.csv',index=False); print(O.round(2).to_string())
