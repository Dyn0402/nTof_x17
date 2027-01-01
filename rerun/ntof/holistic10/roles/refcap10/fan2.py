"""fan2.py -- factors measured / 11.4 for hard pulses with 3He: places within 1.3 m from complete cascades (cM, cG runs, same points), farther places from single photons; closure against raw ROOM1231 split at 1.3 m; the two methods compared near the set-up; far runs (seed >= 100) weighted .8. -> fan2.csv"""
import re; from fan import *
def flat(nr=6):
    F=[f for f in sorted(glob.glob(B+'f_3he_*_clu.root')) if 'Run Summary' in open(f.replace('_clu.root','.log')).read()]; sd=lambda f:int(re.search(r'_(\d+)_clu',f)[1]); NF=sum(sd(f)>=100 for f in F); NN=len(F)-NF; r=np.random.default_rng(1); PT=[(lambda p:np.sqrt(p.x**2+p.y**2+p.z**2).to_numpy())(p[p.Z!=1]) for p in(pd.read_parquet(B+'pts_f.parquet'),pd.read_parquet(B+'pts_3he.parquet'))]; O=[]
    for f in F:
        s=sd(f); x=uproot.open(f)['clu'].arrays(['ev','p','arm'],library='np'); q=np.load(B+f'src_3he_{s}.npz'); k=hard(x['p'][:,0],x['p'][:,1],x['arm'],'pre',r,nr); e=x['ev'][k]; D=PT[s>3][q['pt'][e]]; v=np.where(D>1300,(.8/NF if s>=100 else .2/NN) if NF else 1/NN,1/NN); O.append(pd.DataFrame(dict(w=q['w'][e]*8.3/nr*v,E=q['E'][e],Z=q['Z'][e],reg=q['reg'][e],lo=q['lo'][e],pt=q['pt'][e]+(s>3)*10**7,D=D,id=e+s*10**7)))
    d=pd.concat(O,ignore_index=True)
    for s in 'GM':
        d[s]=0.
        for z,i in d.groupby('Z').groups.items(): d.loc[i,s]=d.w[i].to_numpy()*spec(s,int(z),d.E[i].to_numpy())
    return d,len(F)
def casc(nr=6):
    O=[]; r=np.random.default_rng(3); P=pd.read_parquet(B+'pts_3he.parquet')
    for s in 'GM':
        F=[f for f in sorted(glob.glob(B+f'c{s}_3he_*_clu.root')) if 'Run Summary' in open(f.replace('_clu.root','.log')).read()]; print(s,'cascade runs',len(F))
        for f in F:
            sd=re.search(r'_(\d+)_clu',f)[1]; x=uproot.open(f)['clu'].arrays(['ev','p','arm'],library='np'); q=np.load(B+f'src_c{s}_{sd}.npz'); k=hard(x['p'][:,0],x['p'][:,1],x['arm'],'pre',r,nr); e=x['ev'][k]; w=q['w'][e]/nr/len(F); O.append(pd.DataFrame(dict(G=w*(s=='G'),M=w*(s=='M'),Z=q['Z'][e],reg=q['reg'][e],lo=q['lo'][e],pt=q['pt'][e],id=e)))
    return pd.concat(O,ignore_index=True)
if __name__=='__main__':
    d,n=flat(); c=casc(); print('flat runs',n); R=pd.read_parquet(B+'room_3he.parquet'); r=np.random.default_rng(2); k=hard(R.p0.to_numpy(),R.p1.to_numpy(),R.arm.to_numpy(),'pre',r,6); R=R.iloc[k].assign(id=k); R['w']/=6; R['near']=np.sqrt(R.x**2+R.y**2+R.z**2)<1300; e2=lambda q,c,i:np.sqrt((q.groupby(i)[c].sum()**2).sum())
    n_=d.D<1300; far=d[~n_]
    for nm,f in(('Al',lambda q:q.Z==13),('not Al, H',lambda q:~q.Z.isin([1,13]))):
        a,b,g,y,yn=c[f(c)],d[n_&f(d)],far[f(far)],R[f(R)&R.near],R[f(R)&~R.near]; print(f'{nm:10s} near: ROOM {y.w.sum():.1f} +- {e2(y,"w","id"):.1f} | cascades 11.4 {a.G.sum():.1f} +- {e2(a,"G","pt"):.1f}, measured {a.M.sum():.1f} +- {e2(a,"M","pt"):.1f} | single photons 11.4 {b.G.sum():.1f} +- {e2(b,"G","pt"):.1f}, measured {b.M.sum():.1f}'); print(f'{"":10s} far : ROOM {yn.w.sum():.1f} +- {e2(yn,"w","id"):.1f} | single photons 11.4 {g.G.sum():.1f} +- {e2(g,"G","pt"):.1f}, measured {g.M.sum():.1f} +- {e2(g,"M","pt"):.1f}  (< 2 eV: ROOM {yn.w[yn.lo<1].sum():.1f}, 11.4 {g.G[g.lo<1].sum():.1f}, measured {g.M[g.lo<1].sum():.1f})')
    O=[]; far=far.assign(pl='far'); c=c.assign(pl='near')
    for q,l in((c,'near'),(far,'far')):
        q=q[q.Z!=13]; b=boot(q,['Z'],80); T=pd.DataFrame(dict(G=b[0].G,M=b[0].M,f=b[0].M/b[0].G,e=np.nanstd([(x.M/x.G).reindex(b[0].index) for x in b[1:]],0))); T['room']=R[(R.near==(l=='near'))].groupby('Z').w.sum(); 
        if l=='near': s=d[n_].groupby('Z')[['G','M']].sum(); T['f_single']=s.M/s.G
        t=q[~q.Z.isin([1,13])]; bb=boot(t.assign(a=1),['a'],80); print(l,'all not Al, H: measured / 11.4 = %.3f +- %.3f'%(bb[0].M.iloc[0]/bb[0].G.iloc[0],np.std([x.M.iloc[0]/x.G.iloc[0] for x in bb[1:]]))); O.append(T.assign(place=l).reset_index())
    T=pd.concat(O).set_index(['place','Z']); T.to_csv('fan2.csv'); print(T[T.room>.3].round(2).to_string())
