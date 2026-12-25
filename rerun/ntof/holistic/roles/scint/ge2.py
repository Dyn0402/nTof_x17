"""12B triggers at 40-74 ms (emulated, full trees, cosmics subtracted): fraction with >= 2 wall groups, wall tail, liquid; data vs 12B simulation, same MeV cuts per bar and group, simulation smeared. -> ge2.csv"""
import warnings; warnings.filterwarnings('ignore')
import pandas as pd,numpy as np,glob
from offl import off
Rr=pd.read_csv('escale_40_74.csv'); r=Rr[Rr.ch.str[0]=='P']; r=r[((r.ch.str[2]=='1')&(r.sim=='L'))|((r.ch.str[2]=='2')&(r.sim=='R'))].set_index('ch'); w=Rr[Rr.ch.str[0]=='W'].set_index('ch'); SC=['s0','s1','s2','s3']
S=pd.concat([pd.read_parquet(f) for f in glob.glob('../calo/sim/b12m*.parquet')]); S['A']=S.arm.map({0:3,1:1,2:0,3:2}); D=[];nb=0
for f in sorted(glob.glob('cand2/*.parquet')):
    c=pd.read_parquet(f,columns=SC+['p1','p2','arm','t','bunch']); nb+=c.bunch.nunique(); c=c[(c.t>40)&(c.t<74)]; D.append(c[(c[SC].max(axis=1)>25)&(c[['p1','p2']].max(axis=1)>110)])
D=pd.concat(D); O,expo=off(); O=pd.DataFrame.from_records(O); fo=nb*34/expo; rng=np.random.default_rng(1); out=[]
def props(W,P):
    n2=(W>=.285).sum(1)>=2; adj=((W[:,:-1]>=.285)&(W[:,1:]>=.285)).any(1); hi2=(W>=.40).sum(1)>=2; lo2=(W>=.20).sum(1)>=2; m=W.max(1); both=(P>=1.).all(1); return dict(ge2=n2,ge2_nonadj=n2&~adj,ge2_020=lo2,ge2_040=hi2,wall16=m>1.6*.475,wall24=m>2.4*.475,bothbars=both,p6=P.max(1)>6)
for ai,a in enumerate('ABCD'):
    kw=np.array([w.k_12B[f'W{a}{g}'] for g in(1,2,3,4)]); kp=np.array([r.k_12B[f'P{a}{b}'] for b in(1,2)]); ng=3 if a=='D' else 4; kw=kw[:ng]
    d=D[D.arm==ai]; o=O[O.a==ai]; s=S[S.A==ai]; W=d[SC[:ng]].to_numpy()/kw; P=d[['p1','p2']].to_numpy()/kp; Wo=o[SC[:ng]].to_numpy()/kw; Po=o[['p1','p2']].to_numpy()/kp
    G=s[['g0','g1','g2','g3']].to_numpy()[:,:ng]; G=np.maximum(G+rng.normal(size=G.shape)*.10*np.sqrt(G*.462),0); Q=s[['pL','pR']].to_numpy(); Q=np.maximum(Q+rng.normal(size=Q.shape)*.15*np.sqrt(Q*3.4),0)
    cut=lambda W,P:(W.max(1)>.38)&(P.max(1)>3.3); kd,ko,ks=cut(W,P),cut(Wo,Po),cut(G,Q); nd,no,ns=kd.sum(),ko.sum()*fo,ks.sum(); fd,ff,fs=props(W[kd],P[kd]),props(Wo[ko],Po[ko]),props(G[ks],Q[ks])
    for q in fd: x=(fd[q].sum()-ff[q].sum()*fo)/(nd-no); out.append(dict(arm=a,q=q,data=100*x,derr=100*np.sqrt(fd[q].sum()+ff[q].sum()*fo**2)/(nd-no),sim=100*fs[q].mean(),serr=100*np.sqrt(fs[q].sum())/ns,cosmic=100*ff[q].mean(),n=nd))
T=pd.DataFrame(out); T['ratio']=T.data/T.sim; T['rerr']=T.ratio*np.hypot(T.derr/T.data,T.serr/T.sim); T.to_csv('ge2.csv',index=False); print(T.round(3).to_string())
