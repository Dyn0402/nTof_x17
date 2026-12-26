"""cells.py -- 12B triggers per nominal pulse, per bar and wall group, 40-74 ms, data (cosmics subtracted) against the simulation at scint's edges in MeV, and its derivatives. -> cells.csv"""
import pandas as pd,numpy as np,json
X=json.load(open('expo.json')); Q=X['Q']; TF=np.exp(-40/29.14)-np.exp(-74/29.14); fo=X['bunches']*34/X['cos_live_ms']
ED=pd.read_csv('../../holistic/scint/edges_final.csv'); ED_={k:ED[ED.kind==k].set_index('ch') for k in('plastic','wall')}; SA={0:3,1:1,2:0,3:2}; ARM='ABCD'
S=pd.read_parquet('../../holistic/calo/sim/b12m_000.parquet'); S['A']=S.arm.map(SA); NS=1e6
rng=np.random.default_rng(4); GS=S[['g0','g1','g2','g3']].to_numpy(float); GS=np.clip(GS+rng.normal(size=GS.shape)*.1*np.sqrt(GS*.47),0,None); zp=rng.normal(size=(len(S),2)); PS=S[['pL','pR']].to_numpy(float)
def sim(ep,ew,res=.12):
    """hardware trigger in MeV per arm: ep (4,2), ew (4,4) -> counts per decay [arm,bar,group] (largest relative signal), and mask"""
    a=S.A.to_numpy(); p=np.clip(PS+zp*res*np.sqrt(PS*3.4),0,None)/ep[a]; g=GS/ew[a]; k=(p.max(1)>=1)&(g.max(1)>=1); H=np.zeros((4,2,4)); np.add.at(H,(a[k],p[k].argmax(1),g[k].argmax(1)),1); return H/NS,k
EP=np.array([[ED_['plastic'].edge_MeV[f'{a}{b}'] for b in(1,2)] for a in ARM]); EW=np.array([[ED_['wall'].edge_MeV[f'{a}{g}'] for g in(1,2,3,4)] for a in ARM]); TP=np.array([[ED_['plastic'].T_mV[f'{a}{b}'] for b in(1,2)] for a in ARM]); TW=np.array([[ED_['wall'].T_mV[f'{a}{g}'] for g in(1,2,3,4)] for a in ARM])
def data(d):
    a=d.arm.to_numpy(); p=d[['p1','p2']].to_numpy()/TP[a]; g=d[['s0','s1','s2','s3']].to_numpy()/TW[a]; k=(p.max(1)>=1)&(g.max(1)>=1); H=np.zeros((4,2,4)); np.add.at(H,(a[k],p[k].argmax(1),g[k].argmax(1)),1); return H
if __name__=='__main__':
    D=pd.read_parquet('cache40.parquet'); d4=(D.arm==3)&D.run.between(133,146); print('bunches',X); d=data(D); c=data(pd.read_parquet('cos.parquet'))*fo; Y=(d-c)/Q/TF; EY=np.sqrt(d+c*fo)/Q/TF
    s,_=sim(EP,EW); up=sim(EP*1.05,EW)[0]; uw=sim(EP,EW*1.05)[0]
    print('data 12B-equivalent per pulse per arm',Y.sum((1,2)).round(2),'sum',Y.sum().round(1),'cosmic share',(c.sum((1,2))/d.sum((1,2))).round(3)); print('sim per 1000 decays per arm',(1e3*s.sum((1,2))).round(2),'sum',(1e3*s.sum()).round(2)); N=Y.sum()/s.sum(); print('decays per pulse implied',N)
    print('ratio per arm (rel. to mean)',(Y.sum((1,2))/s.sum((1,2))/N).round(3)); print('ratio per bar',(Y.sum(2)/s.sum(2)/N).round(3).tolist()); print('dlnN/dlnE plastic per bar',(np.log(up.sum(2)/s.sum(2))/np.log(1.05)).round(2).tolist(),' wall per arm',(np.log(uw.sum((1,2))/s.sum((1,2)))/np.log(1.05)).round(2))
    for i,a in enumerate(ARM):
        for b in(0,1): print(a,b+1,'ratio g1-4',(Y[i,b]/s[i,b]/N).round(2),'+-',(np.hypot(EY[i,b]/Y[i,b],1/np.sqrt(s[i,b]*NS))*Y[i,b]/s[i,b]/N).round(2),'data',Y[i,b].round(2),'sim',(s[i,b]*N).round(2))
    rows=[dict(arm=ARM[i],bar=b+1,group=g+1,data=Y[i,b,g],err=EY[i,b,g],sim_per_1000=1e3*s[i,b,g],ratio=Y[i,b,g]/max(s[i,b,g],1e-9)/N) for i in range(4) for b in(0,1) for g in range(4)]; pd.DataFrame(rows).to_csv('cells.csv',index=False)
    import glob; q={0:0.,1:0.}
    for f in sorted(glob.glob('/media/ucla/work/ntof_pass2/holistic/scint/cand2/*.parquet')): z=pd.read_parquet(f,columns=['run','bunch','ppp']); q[int(z.run.iloc[0])%2]+=z.groupby('bunch').ppp.first().sum()*1e10/7e12
    tot=sum(q.values())
    for o in(0,1):
        if q[o]>0: h=(data(D[D.run%2==o])-c*q[o]/tot)/q[o]/TF; print('runs','odd' if o else 'even','Q',round(q[o]),'per arm',h.sum((1,2)).round(2),'sum',h.sum().round(2))
    lo,hi=(np.array([[ED_['plastic'].edge_MeV[f'{a}{b}']+k*ED_['plastic'].edge_MeV_err[f'{a}{b}'] for b in(1,2)] for a in ARM]) for k in(-1,1)); sl,sh_=(sim(e,EW)[0].sum(2) for e in(lo,hi)); print('edge error band of the simulation per bar',((sl-sh_)/2/s.sum(2)).round(3).tolist())
    com=sim(np.full((4,2),2.6),EW)[0].sum(2); print('common edge 2.6 MeV: ratio per bar rel. mean',(Y.sum(2)/com/(Y.sum()/com.sum())).round(3).tolist(),'N',round(Y.sum()/com.sum()))
