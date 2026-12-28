"""ratio.py -- own data counts per nominal pulse in the soft (1-1.75) and hard (3-7 MeV) window on the line scale, against room's Geant4 smeared with the measured resolution, per target and arm. Scale variants. -> ratio.csv"""
import numpy as np,pandas as pd,sys,os; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic2/escale'); import ll
P=pd.read_csv(ll.H+'tables/plastic.csv').set_index('bar'); GA={0:pd.read_csv('gains.csv'),1:pd.read_csv('gains_c.csv')}; RUN=dict(none=224345,B4C=224450,**{'3He':224457},prod=224570); SM=dict(none='jn',B4C='b4h',**{'3He':'w20'},prod='w20'); F=dict(none=.154,B4C=.314,**{'3He':.9},prod=1.); W=((1,1.75),(3,7.)); AR='DBAC'; Z={k:np.load(f'r_{r}.npz') for k,r in RUN.items()}; S={k:dict(np.load(f'sim_{k}.npz')) for k in('jn','b4h','w20','he')}; rng=np.random.default_rng(3)
ex=lambda a,b:np.exp(-a/29.14)-np.exp(-b/29.14); TE,AE=Z['prod']['TE'],Z['prod']['AE']; i,j,l,m=np.searchsorted(TE,[1.0079,20.2,32,79]); fl=ex(TE[i],TE[j])/ex(TE[l],TE[m]); print('window',TE[[i,j,l,m]],fl)
def data(per,b,sc,comp,a,c):
    G=GA[comp].set_index(['per','bar']).H; Q=lambda p:Z[p]['Q_'+b[0]]
    def cnt(p,u,v):
        k=G[p,b]*P.k[b]*sc; cc=P.c[b]*(G[p,b] if comp else 1); e=ll.mv(np.array([a,c]),k,cc); h=np.r_[0,np.cumsum(Z[p]['H_'+b][u:v].sum(0))]; return np.diff(np.interp(e,AE,h))[0]
    n=cnt(per,i,j); return (n/Q(per)-F[per]*fl*cnt('prod',l,m)/Q('prod')),n**.5/Q(per)
def mc(per,b,a,c,res,s=None):
    x=S[s or SM[per]]; q=(x['arm']==AR.index(b[0]))&(x['bar']==int(b[1])-1)&(x['t']>TE[i]*1e6)&(x['t']<TE[j]*1e6)&(x['kind']!=3); e=x['e'][q]; w=x['w'][q]; v=0; 
    for _ in range(4): u=ll.smear(e,rng.normal(size=len(e)),res[0],res[1]) if res is not None else e*(1+.06*rng.normal(size=len(e))/np.sqrt(e)); v=v+w*((u>a)&(u<c))/4
    return v.sum(),(v*v).sum()**.5
R=[]
for per in RUN:
    for b in ll.BARS:
        r=(P.a[b],P.b[b])
        for wn,(a,c) in zip(('soft','hard'),W):
            d={f'd{comp}_{sc}':data(per,b,sc,comp,a,c)[0] for comp in(0,1) for sc in(.95,1.,1.05,1.2)}; M=mc(per,b,a,c,r); M6=mc(per,b,a,c,None); R.append(dict(per=per,bar=b,w=wn,ed=data(per,b,1.,1,a,c)[1],mc=M[0],em=M[1],mc6=M6[0],**d))
R=pd.DataFrame(R); R.to_csv('ratio.csv',index=False); pd.set_option('display.width',250); 
T=R.groupby(['per','w']).sum(numeric_only=True); T['em']=R.groupby(['per','w']).em.apply(lambda v:(v**2).sum()**.5); print(T.round(1).to_string())
Q=T[[c for c in T if c[0]=='d']].div(T.mc,axis=0); Q['d0_1.2/mc6']=T['d0_1.2']/T.mc6; Q['rel_em']=T.em/T.mc; print(Q.round(2).to_string())
R['arm']=R.bar.str[0]; U=R.groupby(['per','w','arm']).sum(numeric_only=True); print((U['d1_1.0']/U.mc).unstack().round(2)); print((R.assign(r=R['d1_1.0']/R.mc)).pivot_table(index=['per','w'],columns='bar',values='r').round(2))
