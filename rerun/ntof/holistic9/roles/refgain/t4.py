from fit import *
H=pd.read_parquet('../../holistic2/tables/cache/hv.parquet',columns=['t','A_rs_vmon']); hu=np.sort(H.t.values.astype('datetime64[ms]').astype(float)/1e3-7200); hu=hu[hu>1785.14e6]; g=np.diff(hu); G=[(hu[i],hu[i+1]) for i in np.where(g>600)[0]]
print('HV record gaps > 10 min [UTC start, h]:',[(pd.Timestamp(x,unit='s').strftime('%d %Hh%M'),round((y-x)/3600,1)) for x,y in G][:40])
off=np.zeros(N,bool); 
for x,y in G: off[(U>x)&(U<y)]=True
age=np.nan_to_num((U-pd.Series(np.where(off,U,np.nan)).ffill().values)/3600,nan=200.); E['s24']=np.sin(2*np.pi*U/86400); E['c24']=np.cos(2*np.pi*U/86400)
rng=np.random.default_rng(5); sh=np.r_[np.arange(12,320,5.)]
for a in 'ACD':
    q=S[(S.arm==a)&(S.u<1786.35e6)]; M=design(q,['P','Tm2','To']); w=1/q.e.values
    x0=lsq(M,q.r.values,w)[1]; xa=min((lsq(np.c_[M,np.exp(-np.interp(q.u,U,age)/t)],q.r.values,w)[1],t) for t in (.3,.7,1.5,3,6,12,24)); b=scan(q,M)
    pl=np.array([scan(q,M,s)[0] for s in sh]); mu=q[q.cos]; Mm=design(mu,['P','Tm2','To']); bm=scan(mu,Mm); pm=np.array([scan(mu,Mm,s)[0] for s in sh])
    print(f'{a} no p {x0:.0f}, HV-gap age {xa[0]:.0f}, true protons {b[0]:.0f}; {len(sh)} shifts best {pl.min():.0f} (at {sh[pl.argmin()]:.0f} h) median {np.median(pl):.0f} | muons: true {bm[0]:.0f}, shifts best {pm.min():.0f} ({sh[pm.argmin()]:.0f} h), median {np.median(pm):.0f}; n shifts better {(pm<=bm[0]).sum()}')
    # separate amplitude at joint k,T; block bootstrap
    i,j=KS.index(b[1]),TS.index(b[2]); z=np.interp(q.u,gI,Q[i,j]); M2=np.c_[M,z*q.cos,z*(~q.cos)]; c,x2=lsq(M2,q.r.values,w); bl=(q.u//21600).astype(int).values; ub=np.unique(bl); bs=[];pr=[]
    for _ in range(200):
        n=np.bincount(rng.choice(len(ub),len(ub)),minlength=len(ub)); ww=w*np.sqrt(n[np.searchsorted(ub,bl)]); bs.append(lsq(M2,q.r.values,ww)[0]); 
        if _<100: pr.append(scan(q,M,w=ww+1e-9)[1:4])
    bs=np.array(bs); pr=np.array(pr); full=[ (k/(k+1/T))*A for k,T,A in pr]; 
    print(f'   k {b[1]} T {b[2]} A {b[3]:.3f}; boot 16-84: k {np.quantile(pr[:,0],[.16,.84])} T {np.quantile(pr[:,1],[.16,.84])} A {np.quantile(pr[:,2],[.16,.84]).round(3)}; loss at full steady beam {1-np.exp(-b[3]*b[1]/(b[1]+1/b[2])):.3f} {(1-np.exp(-np.quantile(full,[.16,.84]))).round(3)} | amp muons {-c[-2]:.3f}+-{bs[:,-2].std():.3f} electrons {-c[-1]:.3f}+-{bs[:,-1].std():.3f} (chi2 {x2:.0f}) offset e-mu {c[1]-c[0]:.3f}+-{(bs[:,1]-bs[:,0]).std():.3f} P coeff {c[2]:.4f}')
    zon=np.interp(q.u[~q.cos],gI,Q[i,j]); zof=np.interp(q.u[q.cos],gI,Q[i,j]); print('   q covered: electrons 5-95 %',np.quantile(zon,[.05,.95]).round(2),'muons min-max',zof.min().round(2),zof.max().round(2))
