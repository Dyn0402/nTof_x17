"""own X17 acceptance: own track choice, own thresholds in MeV, own angle errors"""
import numpy as np,pandas as pd
S='../pairs2/sim/'; c0=np.array([-12.2,-35.,-5.7]); ax=np.array([-.082,1.,.097]); ax/=np.linalg.norm(ax); EFF={0:.616,1:.141,2:.955,3:.837}; NM='DBAC'; REG=pd.read_csv('snap/region.csv').set_index('pair')
RS={2:(.016,.016),3:(.02,.02),0:(.05,.05),1:(.09,.09)}
for k in ('x17t_1','x17p_1'):
  for PT in (2.4,3.2):
    N=int(open(S+k+'_n.txt').read()); A=pd.read_parquet(S+k+'_arms.parquet'); T=pd.read_parquet(S+k+'_tracks.parquet'); A['trig']=(A[['g0','g1','g2','g3']].max(axis=1)>.285)&(A[['pL','pR']].max(axis=1)>PT); A['wall']=A[['g0','g1','g2','g3']].max(axis=1)>.10
    T=T[(T.w_hi-T.w_lo>=20)&(T.tu.abs()<.5)&(T.tv.abs()<.5)].merge(A[['event','arm','trig','wall']],on=['event','arm']); T=T.sort_values('ke').groupby(['event','arm']).tail(1); j=T.merge(T,on='event',suffixes=('1','2')); j=j[(j.arm1<j.arm2)&((j.trig1&j.wall2)|(j.trig2&j.wall1))]
    rng=np.random.default_rng(11); J=pd.concat([j]*20,ignore_index=True); V=[]
    for i in '12':
        p=J[['px'+i,'py'+i,'pz'+i]].to_numpy(float); p/=np.linalg.norm(p,axis=1)[:,None]; a=J['arm'+i].to_numpy(); s=np.array([RS[x][0] for x in range(4)])[a]; z=a>1; n=np.where(z[:,None],[0,0,1.],[1.,0,0]); u=np.where(z[:,None],[1.,0,0],[0,0,1.]); D=p/np.abs((p*n).sum(1))[:,None]+u*(rng.normal(size=len(p))*s)[:,None]; D[:,1]+=rng.normal(size=len(p))*s; D/=np.linalg.norm(D,axis=1)[:,None]; V.append((J[['gx'+i,'gy'+i,'gz'+i]].to_numpy(float),D))
    (P1,D1),(P2,D2)=V; O=lambda P,D:D*np.sign((P[:,[0,2]]*D[:,[0,2]]).sum(1))[:,None]; D1,D2=O(P1,D1),O(P2,D2); n=np.cross(D1,D2); q=np.linalg.norm(n,axis=1); r=P2-P1; doca=np.abs((r*n).sum(1))/q; t=(np.cross(r,D2)*n).sum(1)/q**2; s=(np.cross(r,D1)*n).sum(1)/q**2; M=(P1+t[:,None]*D1+P2+s[:,None]*D2)/2-c0; J['op']=np.degrees(np.arctan2(q,(D1*D2).sum(1))); ok=(doca<20)&(abs(M[:,1])<45)&(np.linalg.norm(np.cross(M,ax),axis=1)<20)
    J['pair']=[''.join(sorted(NM[a]+NM[b])) for a,b in zip(J.arm1,J.arm2)]; J['w']=J.arm1.map(EFF)*J.arm2.map(EFF)/20/N*1e3; z=J[ok]; r=z.groupby('pair').w.sum(); print(k,'plastic >',PT,r.round(3).to_dict(),'all %.2f'%r.sum(),'events AC',z[z.pair=='AC'].event.nunique())
