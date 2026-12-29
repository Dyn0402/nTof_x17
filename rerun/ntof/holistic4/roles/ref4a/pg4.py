"""pg4.py -- Geant4 P(wall | plastic 3-9 MeV) for four combinations of plastic and wall response, the data P with the same plastic response, and the inner share that each asks for. Data: p1_*.parquet (raw mV, +-40 ns, 42-79 ms), cosmics from mu_ev.parquet. Classes without a wall condition: second/wall/sim/*n. -> pg4.csv"""
import numpy as np,pandas as pd; from ntof_calorimetry import scint_cal as S
W_='/media/ucla/work/ntof_pass2/holistic3/second/wall/sim/'; new=pd.read_csv('../spec/resp_2_K.csv').set_index('bar'); nob=pd.read_csv('../spec/resp_9_K.csv').set_index('bar'); ns=pd.read_csv('/media/ucla/work/ntof_pass2/holistic3/xs/nosheet/escale/tables/plastic.csv').set_index('bar'); wn=pd.read_csv('../spec/wall_new.csv').set_index('grp'); g=np.linspace(0,60,12001); BARS=[a+b for a in 'ABCD' for b in '12']
def cv(R,b):
    p=R.loc[b]
    if 'L0' in R: return np.where(g<p.L0,p.k*g,p.k*(p.L0+(g-p.L0)/(1+p.c*np.maximum(g-p.L0,0))))
    return p.k*g/(1+p.c*g)
RS=dict(old=ns,new=new,no12B=nob); inv={(r,b):cv(R,b) for r,R in RS.items() for b in BARS}
T=dict(caps=['c0n','c1n'],plastic=['pl0n'],liquid=['liq0n'],lsvessel=['ves0n'],wall=['wall0n'],chamber=['cham0n']); D={}
for c,tt in T.items():
    D[c]=(pd.concat([pd.read_parquet(W_+t+'_arms.parquet',columns=['arm','g0','g1','g2','g3','pL','pR']) for t in tt]),sum(int(pd.read_csv(W_+t+'_skim.csv').events[0]) for t in tt))
G4=dict(D=0,B=1,A=2,C=3); CG=dict(plastic=9062.2,liquid=19611,lsvessel=7498.9)
raw=pd.concat([pd.read_parquet(f'p1_{i}.parquet',columns=['mv','Eo','E','t','arm','bar','h0_40','f','nb']) for i in(0,1)]); raw=raw[(raw.t>=42)&(raw.t<79)&(raw.E>=raw.Eo)]; nb=5632; mu=pd.read_parquet('mu_ev.parquet'); fo=nb*.037/(35355*.0785)
R=[]
for pr in RS:
    # data
    n=h=0.; pa={}
    for a in range(4):
        x=y=0.
        for b in(1,2):
            k=f"{'ABCD'[a]}{b}"; q=raw[(raw.arm==a)&(raw.bar==b)]; e=np.interp(q.mv,inv[pr,k],g)/S.LE; m=(e>=3)&(e<9); c=mu[mu.bar==k]; ec=np.interp(c.mv,inv[pr,k],g)/S.LE; o=k[0]+str(3-b); eo=np.interp(c.other,inv[pr,o],g)/S.LE; mc=(ec>=3)&(ec<9)&(ec>=eo); x+=m.sum()-fo*mc.sum(); y+=(m&q.h0_40).sum()-fo*(mc&(c.w>1)).sum()
        n+=x;h+=y;pa['ABCD'[a]]=round(y/x,3)
    P=h/n
    for wr in('old','new'):
        Q={}
        for c,(d,N) in D.items():
            hw=n1=h1=0.
            for a,i in G4.items():
                x=d[d.arm==i]; r=np.random.default_rng([4,i])
                for _ in range(4):
                    e=[];p=[]
                    for j,k in enumerate(('pL','pR')): t=x[k].to_numpy(float); b=f'{a}{j+1}'; L=np.where(t>0,S._pearson(t*S.LE,r.normal(size=len(t)),RS[pr].a[b],RS[pr].b[b]),0); p.append(np.interp(L,g,inv[pr,b])/S.edge(b)); e.append(L/S.LE)
                    w=[]
                    for q in range(4):
                        t=x[f'g{q}'].to_numpy(float); z=r.normal(size=len(t)); gr=f'{a}{q+1}'
                        kk=wn.k_new[gr] if wr=='new' and gr!='D4' else S.W.k[gr]; w.append(np.where(t>0,kk*(S._pearson(t,z,wn.a[gr] if wr=='new' else S.W.a[gr],0. if wr=='new' else S.W.b[gr])),0)/S.edge('W'+gr))
                    w=np.max(w,0)>1; e=np.max(e,0); s=(e>=3)&(e<9); hw+=(w&(np.max(p,0)>1)).sum()/4; n1+=s.sum()/4; h1+=(s&w).sum()/4
            Q[c]=np.array([hw,n1,h1])/N
        I=sum(v*Q[c] for c,v in CG.items())/sum(CG.values())
        for wc in((.0072,.0571),(.02,.033)):
            f=lambda s:(lambda v:v[2]/v[1])((1-s-sum(wc))*Q['caps']/Q['caps'][0]+s*I/I[0]+wc[0]*Q['wall']/Q['wall'][0]+wc[1]*Q['chamber']/Q['chamber'][0]); ss=np.linspace(0,.4,401); fv=np.array([f(s) for s in ss]); inn=np.interp(-P,-fv,ss); R.append(dict(plastic=pr,wall=wr,wc=str(wc),P_data=P,P154=f(.154-sum(wc)),P18=f(.18-sum(wc)),r154=P/f(.154-sum(wc)),r18=P/f(.18-sum(wc)),inner=inn,total=inn+sum(wc),caps_hw=Q['caps'][0],Pcaps=Q['caps'][2]/Q['caps'][1],inn976=np.interp(-P/.976,-fv,ss)+sum(wc)))
    print(pr,'data P',round(P,4),pa)
R=pd.DataFrame(R); R.to_csv('pg4.csv',index=False); print(R.round(3).to_string())
