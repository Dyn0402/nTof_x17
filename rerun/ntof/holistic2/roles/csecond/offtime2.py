"""offtime2.py -- as offtime.py, finer: ratio own arm / silent arm against the arrival time of the second track, both signs, f<0.85, s>40 mm; and the overlay efficiency expected for random tracks (separation of randoms folded with digi's bench) -> offtime2.csv"""
import sys; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic/close'); from cut import *; O2='/media/ucla/work/ntof_pass2/holistic2/csecond/'; rng=np.random.default_rng(3); T=[-300,-200,-150,200,250,300,360,420,480,540,600,700]; out=[]
for a in 'AC':
    N=nT(a); b=B[(B.arm==a)&(B.fm<.85)]; nr=RN[(RN.K==a)&RN.trg.isin(['B','D'])].n.sum(); r=R[(R.arm==a)&(R.f<.85)]; s1=S1[(S1.arm==a)&(S1.f<.85)][['x_local','y_local']].to_numpy(); r1=r[['x_local','y_local']].to_numpy(); S=abs(r1[rng.integers(len(r1),size=400000)]-s1[rng.integers(len(s1),size=400000)]).max(1); far=(S>40).mean()
    q=Q[(Q.arm==a)&(Q.scale==1)&(Q.src=='real')].eff.values; h=np.histogram(S[S>40],BB)[0]; print(a,'overlay efficiency of a random track, s > 40 mm: %.3f; all s: %.3f'%((h*q).sum()/h.sum(),(np.histogram(S,BB)[0]*q).sum()/len(S)),' share s>40 %.3f'%far)
    t2=np.where(abs(b.tb1)>abs(b.tb2),b.tb1,b.tb2); ok=b.s>40
    for lo,hi in zip(T[:-1],T[1:]):
        k=((t2>lo)&(t2<=hi)&ok).sum(); n=r.tb.between(lo,hi).sum()*far; o,s=k/N*1e5,n/nr*1e5; out.append(dict(arm=a,lo=lo,hi=hi,n_own=k,own=o,silent=s,ratio=o/s,err=o/s*np.hypot(1/max(k,1)**.5,1/max(n,1)**.5)))
X=pd.DataFrame(out); print(X.round(2).to_string()); X.to_csv(O2+'offtime2.csv',index=False)
