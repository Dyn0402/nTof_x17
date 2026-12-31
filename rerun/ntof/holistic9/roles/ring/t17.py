from t1 import *; from t9q import wq
w=data(); w=w[~w.gr].copy(); w['a2l']=w.arm2; w=w[w.c1.abs()<20]
for sm in ('u2','r2'):
    m=pd.read_parquet(f'scan_{sm}_1.0.parquet'); m['a2l']=np.where(m.t==m.pair.str[0],m.pair.str[1],m.pair.str[0]); m=m[(m.c1.abs()<20)&m.own2.notna()&m.ke2.notna()].copy(); r=np.random.default_rng(2); m['sg']=m.own2*(1+.15*r.normal(size=len(m)))
    F={'as simulated':[1,1,1],'(a) soft x3.5':[3.48,1.32,.65],'(a) by arm r2: soft x5.2':[5.22,1.18,.52]}; X=[]
    for l in 'ACD':
        n,f=[w.mv2[(w.a2l==l)&w.c2.abs().between(*c)].to_numpy(float) for c in ((0,45),(45,300))]; R=lambda n,f:(np.median(f)/np.median(n),(f<.5*np.median(n)).mean(),(n<.5*np.median(n)).mean()); b=np.array([R(r.choice(n,len(n)),r.choice(f,len(f))) for _ in range(500)]).std(0); d=R(n,f); print(sm,l,'data ratio %.2f+-%.2f, share<half near median: far %.2f+-%.2f near %.2f+-%.2f (n %d %d)'%(d[0],b[0],d[1],b[1],d[2],b[2],len(n),len(f)))
        for nm,x in F.items():
            k=m.a2l==l; W=(m.w*np.array(x)[np.digitize(m.ke2,[.9,1.5])]).to_numpy(); a=(k&(m.c2.abs()<45)).to_numpy(); c=(k&(m.c2.abs()>45)).to_numpy(); s=m.sg.to_numpy(float); q=wq(s[a],W[a],[.5])[0]; q2=wq(s[c],W[c],[.5])[0]; print('    ',nm,'ratio %.2f far<half %.2f near<half %.2f'%(q2/q,W[c&(s<q/2)].sum()/W[c].sum(),W[a&(s<q/2)].sum()/W[a].sum())); X.append((l,nm,q2/q,W[c&(s<q/2)].sum()/W[c].sum(),d[0],b[0],d[1],b[1]))
    X=pd.DataFrame(X,columns='l nm r s dr er ds es'.split()); print(X.groupby('nm').apply(lambda g:pd.Series(dict(chi2_ratio=(((g.r-g.dr)/g.er)**2).sum(),chi2_share=(((g.s-g.ds)/g.es)**2).sum(),pull=((g.dr-g.r)/g.er**2).sum()/(1/g.er**2).sum()**.5)),include_groups=False).round(1))
