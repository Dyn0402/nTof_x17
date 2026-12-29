"""slow56.py -- long activities in the bars by 0.2 MeV bins: constant (cosmics, room) + 28Al + 27Mg + X, X = 56Mn or 41Ar, with and without 24Na. -> slow56.csv"""
exec(open('f28.py').read().split("E_=[(")[0]); 
I[21600*1.0]=None; TNa=14.96*3600/np.log(2); TMn=2.5789*3600/np.log(2); TAr=1.8267*3600/np.log(2); TMg=9.458*60/np.log(2)
for x in(TNa,TMn,TAr,TMg): I[x]=idx(x)
g0=np.zeros(len(t),int); BE=[.6,.8,1,1.2,1.4,1.6,1.8,2,2.2,2.5,3,3.5,4.5]; off=~on; hrs=(t-lastgap)/3600; print('beam-off windows',off.sum(),'hours since last pulse',np.percentile(hrs[off],[0,25,50,75,100]).round(2)); print('index Mn, Na, Ar beam off median',np.median(I[TMn][off]),np.median(I[TNa][off]),np.median(I[TAr][off]))
R=[]
for lab,cs in(('Mn',(1.21,10.29,T28,TMg,TMn)),('Ar',(1.21,10.29,T28,TMg,TAr)),('Mn+Na',(1.21,10.29,T28,TMg,TMn,TNa)),('Ar+Na',(1.21,10.29,T28,TMg,TAr,TNa)),('Mn+Ar',(1.21,10.29,T28,TMg,TMn,TAr))):
    X=np.stack([I[c] for c in cs],1); D=0
    for a,b in zip(BE[:-1],BE[1:]):
        i,j=np.searchsorted(EB,[a-1e-6,b-1e-6]); y=H[:,:,i:j].sum((1,2)).astype(float); p,e,c=fit(y,X,g0); mu=np.maximum((np.c_[X,np.ones(len(y))]*LIVE)@p,1e-3); dev=2*(mu-y+np.where(y>0,y*np.log(np.maximum(y,1e-9)/mu),0)).sum(); D+=dev
        R.append(dict(model=lab,lo=a,hi=b,const=p[-1],ec=e[-1],**{f'n{k}':p[m]*cs[m] for m,k in enumerate(('8Li','16N','28Al','27Mg','X','Na')[:len(cs)])},**{f'e{k}':e[m]*cs[m] for m,k in enumerate(('8Li','16N','28Al','27Mg','X','Na')[:len(cs)])},dev=dev))
    print(lab,'total deviance',round(D,1))
R=pd.DataFrame(R); R.to_csv('slow56.csv',index=False); print(R[['model','lo','hi','const','ec','n28Al','e28Al','n27Mg','e27Mg','nX','eX','nNa','eNa']].round(1).to_string())
