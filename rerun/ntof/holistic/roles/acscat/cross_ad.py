"""cross_ad.py -- A-D and C-D at 26-76 ms: random part with the measured width. Random tracks in A / C: off-time silent-arm tracks (tb >= 240) for triggers of D. Random tracks in D: all gated D tracks in silent D arms (drate.csv), share of off-time ones = mean of A and C (0.58 +- 0.15, assumption, no arrival time in D).
Data classes by walls: random events have a silent arm. -> cross_ad.csv"""
import sys; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic/pairs'); from lib import *; from cross_tab import lines,CAP,AX; import glob
G=['p0_x','p0_y','p0_z','d_x','d_y','d_z']; rng=np.random.default_rng(6); A=load(['track_id']+G,arms='ACD',lo=26.); A=A[A.ms<76]; A['arm']=A.arm.astype(str)
R=pd.read_parquet(H+'r2/rand_tracks.parquet')[['ev','arm','track_id','tb','a']].drop_duplicates(['ev','arm','track_id']); R['arm']=R.arm.astype(str); R=R[R.tb.between(240,560)&(R.a=='D')].merge(A[['ev','arm','track_id']+G],on=['ev','arm','track_id'])
s=A[A.arm=='D'].copy(); s['r']=s.run.astype(str)+'_'+s.subrun.astype(str); Z=[]
for r,g in s.groupby('r'):
    f=H+f'../match/flags3/{r}.parquet'
    if os.path.exists(f): q=pd.read_parquet(f,columns=['eventId','arm','wmv_D','pmv_D']); Z.append(g.merge(q.rename(columns={'arm':'trg'}),left_on='event_id',right_on='eventId'))
s=pd.concat(Z); sil=(s.wmv_D.fillna(0)<8)&(s.pmv_D.fillna(0)<20); fire=(s.wmv_D>31)&(s.pmv_D>110); RD=s[sil]; ND=s[fire].ev.nunique(); print('tracked D events with own arm',ND,'of',A[A.arm=='D'].ev.nunique(),'silent-arm D tracks',len(RD))
N=pd.read_csv(H+'r2/rand_n.csv').groupby(['K','trg']).n.sum(); DR=pd.read_csv('drate.csv').set_index(['K','trg']).per1e5; NT={x:.953*A[A.arm==x].ev.nunique() for x in 'AC'}; NT['D']=ND; WE={'A':784*(560-240)/320,'C':774.}; J=pd.read_parquet('sel_beam.parquet'); J=J[J.ms>=26]; O=[]
def mix(x,y,m=400000):
    i,j=rng.integers(len(x),size=m),rng.integers(len(y),size=m); P1,P2=x[G[:3]].to_numpy(float)[i],y[G[:3]].to_numpy(float)[j]; f=lambda q,k,p:(lambda d:d*np.sign((p*d).sum(1))[:,None])(q[G[3:]].to_numpy(float)[k]/np.linalg.norm(q[G[3:]].to_numpy(float)[k],axis=1)[:,None]); doca,V,b=lines(P1,f(x,i,P1),P2,f(y,j,P2)); v=V-CAP; vax=np.linalg.norm(v-(v@AX)[:,None]*AX,axis=1); op=np.degrees(np.arccos(np.clip(b,-1,1))); g=(doca<20)&(abs(v[:,1])<45); return dict(signal=(g&(vax<20)).mean(),c109=(g&(vax<20)&(op>109)&(op<150)).mean(),sb=(g&(vax>30)&(vax<60)).mean())
for x in 'AC':
    q=R[R.arm==x]; rho=len(q)/320/N[x,'D']; m1=mix(A[A.arm=='D'],q); m2=mix(A[A.arm==x],RD); j=J[J.pair==x+'D']; one=((j[f'wmv_{x}']>12)!=(j.wmv_D>12))
    for c in ('signal','c109','sb'):
        k=j.sig if c=='signal' else j.sig&j.open.between(109,150) if c=='c109' else j.sb; r1=ND*rho*(784 if x=='A' else 774)*m1[c]; r2=NT[x]*DR['D',x]*1e-5*.58*m2[c]; O.append(dict(pair=x+'D',cut=c,data=k.sum(),one_wall=(k&one).sum(),both=(k&(j[f'wmv_{x}']>12)&(j.wmv_D>12)).sum(),random=r1+r2,err=np.hypot(.15*(r1+r2),r2*.26),r1=r1,r2=r2))
O=pd.DataFrame(O); O['excess']=O.data-O.random; O['e']=np.sqrt(O.data+O.err**2); print(O.round(1).to_string(index=False)); O.to_csv('cross_ad.csv',index=False)
print('A,C tracked with own arm share check',NT)
