"""cu66.py -- time fit with 66Cu / 27Mg next to 28Al and 56Mn, bands of the bars -> cu66.csv; shape of the slow part against 56Mn / 41Ar templates"""
exec(open('f28.py').read().split("E_=[(")[0]); g0=np.zeros(len(t),int)
TMn=2.5789*3600/np.log(2); TMg=9.458*60/np.log(2); TCu=5.12*60/np.log(2); TNa=14.96*3600/np.log(2)
for x in(TMn,TMg,TCu,TNa): I[x]=idx(x)
R=[]
for lab,cs,nm in(('Cu',(1.21,10.29,T28,TCu,TMn),'LNACM'),('Cu+Mg',(1.21,10.29,T28,TCu,TMg,TMn),'LNACGM'),('Mg',(1.21,10.29,T28,TMg,TMn),'LNAGM')):
    X=np.stack([I[c] for c in cs],1)
    for a,b in((.6,1),(1,1.6),(1.6,2.5),(.6,2.5),(.6,4.5)):
        i,j=np.searchsorted(EB,[a-1e-6,b-1e-6]); y=H[:,:,i:j].sum((1,2)).astype(float); p,e,c=fit(y,X,g0); R.append(dict(m=lab,band=f'{a}-{b}',**{f'n{k}':p[q]*cs[q] for q,k in enumerate(nm)},**{f'e{k}':e[q]*cs[q] for q,k in enumerate(nm)}))
R=pd.DataFrame(R); R.to_csv('cu66.csv',index=False); print(R[['m','band','nA','eA','nC','eC','nG','eG','nM','eM']].round(1).to_string())
D=pd.read_csv('slow56.csv'); D=D[D.model=='Mn']; rng=np.random.default_rng(2); BE=np.r_[D.lo,D.hi.iloc[-1]]; S='/media/ucla/work/ntof_pass2/holistic2/lifetime/r2/sim/'; T={}
for f in('Mn56_frame','Mn56_splate','Mn56_post','Mn56_cap','Mn56_wbar','Mn56_flange','Ar41_air'):
    d=pd.read_csv(S+f+'_singles.csv',names='e a k c E'.split()); E=d.E[d.k=='p'].to_numpy(); h=0
    for _ in range(4): h=h+np.histogram(E*(1+np.sqrt(.18**2/np.maximum(E,.05)+.1**2)*rng.normal(size=len(E))),BE)[0]/4
    T[f]=h/float(open(S+f+'_n.txt').read()); y=D.nX.to_numpy(); s=np.hypot(D.eX,.1*y); a=(T[f]*y/s**2).sum()/(T[f]**2/s**2).sum(); print(f,'counts per decay >.6',T[f].sum().round(4),'atoms per 7e12p %.0f'%a,'chi2 %.0f / %d'%((((y-a*T[f])/s)**2).sum(),len(y)-1),(y/(a*T[f]+1e-9)).round(2))
