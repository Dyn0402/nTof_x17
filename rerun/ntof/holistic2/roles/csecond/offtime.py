"""offtime.py -- are random second tracks found beside another track as often as alone?  The random rate is taken from silent arms (one track, alone), so it must be multiplied by the overlay efficiency.
Test on data: second tracks whose arrival is 300-650 ns after the trigger, own arm (per tracked event) / silent arms (per trigger), f < 0.85, by separation. Real pairs from one decay are prompt and do not enter. -> offtime.csv"""
import sys; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic/close'); from cut import *; O2='/media/ucla/work/ntof_pass2/holistic2/csecond/'; out=[]; rng=np.random.default_rng(3); BE=[0,40,80,120,200,400]
for a in 'AC':
    N=nT(a); b=B[(B.arm==a)&(B.fm<.85)]; nr=RN[(RN.K==a)&RN.trg.isin(['B','D'])].n.sum(); r=R[(R.arm==a)&(R.f<.85)]; s1=S1[(S1.arm==a)&(S1.f<.85)][['x_local','y_local']].to_numpy()
    t2=np.where(abs(b.tb1)>abs(b.tb2),b.tb1,b.tb2); t1=np.where(abs(b.tb1)>abs(b.tb2),b.tb2,b.tb1); print(a,'arrival of single tracks (16/50/84 %):',np.percentile(r.tb,[16,50,84]).round(),'nearer leg',np.percentile(t1,[16,50,84]).round())
    for lo,hi in ((300,480),(480,650),(300,650)):
        m=(t2>lo)&(t2<hi); g=r[r.tb.between(lo,hi)]; r1=g[['x_local','y_local']].to_numpy(); h=np.histogram(abs(r1[rng.integers(len(r1),size=200000)]-s1[rng.integers(len(s1),size=200000)]).max(1),BE)[0]/2e5*len(g)/nr*1e5; k=np.histogram(b.s[m],BE)[0]; o=k/N*1e5; e=np.sqrt(k)/N*1e5
        er=o.sum()/h.sum()*np.hypot(1/m.sum()**.5,1/len(g)**.5); print(a,f'{lo}-{hi} ns: own {o.sum():.1f} silent {h.sum():.1f} ratio {o.sum()/h.sum():.2f}±{er:.2f}','by separation',[f'<{BE[i+1]}: {o[i]:.1f}/{h[i]:.1f}={o[i]/h[i]:.2f}±{e[i]/h[i]:.2f}' for i in range(5)])
        out.append(dict(arm=a,lo=lo,hi=hi,own=o.sum(),silent=h.sum(),ratio=o.sum()/h.sum(),err=er,ratio_far=o[2:].sum()/h[2:].sum(),err_far=o[2:].sum()/h[2:].sum()*np.hypot(1/k[2:].sum()**.5,1/len(g)**.5)))
X=pd.DataFrame(out); X.to_csv(O2+'offtime.csv',index=False); print(X.round(3).to_string())
