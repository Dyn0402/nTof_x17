"""mn.py -- slow activities: 56Mn with 24Na free / fixed, half-life of the slow part, dependence on the runs -> mn.csv"""
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): 
    import a28
from a28 import *
import pandas as pd
g=pd.read_parquet('../chain/dec_nph.parquet'); sm=np.random.default_rng(1)
def g4(A,Z,a,b): d=g[(g.A==A)&g.Z.isin(Z)]; x=d[['p0','p1']].to_numpy(float); x=x*(1+.12*sm.standard_normal(x.shape)/np.sqrt(np.maximum(x,.05))); return ((x>a)&(x<b)).sum(1)@d.w
BB=((.6,1),(1,1.4),(1.4,1.8),(1.8,2.2),(2.2,3),(3,4.5)); GN={b:g4(24,[11,12],*b)/(1-np.exp(-1e4/T['Na'])) for b in BB}; GM={b:g4(56,[25,26],*b)/(1-np.exp(-1e4/T['Mn'])) for b in BB}; print('Geant4 24Na',{k:round(v,1) for k,v in GN.items()},'56Mn',{k:round(v,1) for k,v in GM.items()},'27Mg',round(g4(27,[12,13],.6,4.5),1),'66Cu',round(g4(66,[29,30],.6,4.5),1))
p1=ok&(t<t[run==224614].min() if (run==224614).any() else t>0); u=np.unique(run[ok&~on]); print('beam-off runs',u)
allb=0
S1=ok&(on|np.isin(run,range(224608,224614)))&(run<224660); S2=ok&(on|np.isin(run,range(224678,224688)))&(run>224614); R=[]
for lab,s in(('all',ok),('pause 1',S1),('pause 2',S2)):
    for fna in(0,.6,1,'free'):
        tot=0;et=0;rr=[];na=0
        for b in BB:
            y=Y(*b)[s]; c=['Li','N','Al','Mg','Mn']+(['Na'] if fna=='free' else []); X=np.stack([I[x] for x in c],1)[s]; 
            if fna!='free' and fna: y=y-fna*GN[b]*I['Na'][s]*LIVE
            u_,gg=np.unique(one[s],return_inverse=True); A=np.c_[X,np.ones(len(y))]*LIVE; m=np.full(len(y),max(y.mean(),.05))
            for _ in range(8): W_=A/m[:,None]; Cc=np.linalg.pinv(W_.T@A); p=Cc@(W_.T@y); m=np.maximum(A@p,.01)
            tot+=p[4]; et+=Cc[4,4]; rr.append(round(p[4],1)); na+=p[5] if fna=='free' else fna*GN[b]
        R.append(dict(sel=lab,Na=fna,Mn=tot,e=et**.5,NaC=na,**{f'{b[0]}-{b[1]}':r for b,r in zip(BB,rr)}))
R=pd.DataFrame(R); R.to_csv('mn.csv',index=False); print(R.round(1).to_string())
for lab,s in(('pause 1',S1),('pause 2',S2)):
    D=[]
    for th in(60,80,100,120,155,200,300,500):
        x=idx(th*60/ll)/(th*60/ll); D.append(fit(Y(.6,3)[s],np.stack([I['Li'],I['N'],I['Al'],I['Mg'],x],1)[s],one[s])[2])
    print(lab,'half-life slow [min]',dict(zip((60,80,100,120,155,200,300,500),(np.array(D)-min(D)).round(1))))
