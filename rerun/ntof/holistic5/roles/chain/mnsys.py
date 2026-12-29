"""mnsys.py -- how much 56Mn: 24Na fixed to f x Geant4 (117 counts > .6 MeV per 7e12 p over all times), pauses apart, free half-life, history of protons -> mnsys.csv"""
exec(open('f28.py').read().split("E_=[(")[0]); g0=np.zeros(len(t),int); L2=np.log(2); TMn=2.5789*3600/L2; TMg=9.458*60/L2; TNa=14.96*3600/L2
for x in(TMn,TMg,TNa): I[x]=idx(x)
g=pd.read_parquet('dec_nph.parquet'); g=g[(g.A==24)&g.Z.isin([11,12])]; 
def na(a,b): return sum((((g[c]>a)&(g[c]<b))*g.w).sum() for c in('p0','p1'))/(1-np.exp(-1e4/TNa))
print('24Na Geant4 counts',{(a,b):round(na(a,b)) for a,b in((.6,1),(1,1.6),(1.6,2.5),(2.5,4.5))},'56Mn G4',round(4.88/(1-np.exp(-1e4/TMn)),1))
off=~on; P1=off&(run<224620)&(run>224600); P2=off&(run>=224678)&(run<=224687); print('last-pulse gaps h: P1',((t[P1]-lastgap[P1])/3600).min().round(2),((t[P1]-lastgap[P1])/3600).max().round(2),'P2',((t[P2]-lastgap[P2])/3600).min().round(2),((t[P2]-lastgap[P2])/3600).max().round(2))
for nm,T0 in(('P1',t[P1].min()),('P2',t[P2].min())): k=(tq<T0)&(tq>T0-3*86400); h=np.histogram((T0-tq[k])/3600,np.arange(0,73,6),weights=q[k])[0]; print(nm,'protons (7e12) per 6 h before',h.round(0))
R=[]
for s,sn in((np.ones(len(t),bool),'all'),(on|P1,'beam+P1'),(on|P2,'beam+P2'),(P1,'P1'),(P2,'P2'),(on,'beam')):
    for f in(0,.6,1.):
        for a,b in((.6,1),(1,1.6),(1.6,2.5),(.6,2.5)):
            i,j=np.searchsorted(EB,[a-1e-6,b-1e-6]); y=H[s][:,:,i:j].sum((1,2))-f*na(a,b)/TNa*I[TNa][s]*LIVE; cs=(10.29,T28,TMg,TMn) if sn not in('P1','P2') else (TMg,TMn); X=np.stack([I[c][s] for c in cs],1); y0=H[s][:,:,i:j].sum((1,2)).astype(float)
            A=np.c_[X,np.ones(s.sum())]*LIVE; w=np.full(s.sum(),y0.mean()); C=np.linalg.pinv((A/w[:,None]).T@A); p=C@((A/w[:,None]).T@y); c2=((y-A@p)**2/w).sum(); R.append(dict(sel=sn,fNa=f,band=f'{a}-{b}',nMn=p[-2]*TMn,e=C[-2,-2]**.5*TMn,const=p[-1],chi=c2))
R=pd.DataFrame(R); R.to_csv('mnsys.csv',index=False); print(R.pivot_table(index=['sel','fNa'],columns='band',values=['nMn','e','const']).round(1).to_string()); print(R[R.band=='0.6-2.5'][['sel','fNa','chi']].round(0).to_string())
