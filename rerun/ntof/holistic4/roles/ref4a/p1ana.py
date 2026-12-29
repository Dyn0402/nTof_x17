"""p1ana.py -- P(wall|plastic 3-9 MeV) against the window, accidentals from shifted times and from another bunch, beam-off cosmics removed -> p1.csv"""
import numpy as np,pandas as pd,glob
D=pd.concat([pd.read_parquet(f'p1_{i}.parquet').assign(part=i) for i in(0,1)]); print(len(D))
W=(8,12,20,30,40,60,100,200); T=29.14; L=D[(D.E>=D.Eo)&(D.E>=3)&(D.E<9)]
def P(q,w,acc='s'):
    h=q[f'h0_{w}'].mean(); wa=max(w,40); c=[f'h{s}_{wa}' for s in(-900,900,-1700,1700)] if acc=='s' else [f'hmix_{wa}']; a=q[c].to_numpy().mean()*w/wa; return h,a,(h-a)/(1-a),(h*(1-h)/len(q))**.5
R=[]
for (lo,hi) in((32,79),(42,79),(45,79)):
    q=L[(L.t>=lo)&(L.t<hi)]
    for w in W: h,a,p,e=P(q,w); _,am,pm,_=P(q,w,'mix'); R.append(dict(t=f'{lo}-{hi}',W=w,raw=h,acc_shift=a,acc_mix=am,P_shift=p,P_mix=pm,e=e,n=len(q)))
R=pd.DataFrame(R); R.to_csv('p1.csv',index=False); print(R.round(4).to_string())
q=L[L.t>=42]; print('per arm',{('ABCD'[a],w):round(P(g,w)[2],3) for a,g in q.groupby('arm') for w in(12,40,200)})
print('per bar definition (every bar pulse)'); z=D[(D.E>=3)&(D.E<9)]
for lo,hi in((32,79),(42,79),(45,79)): y=z[(z.t>=lo)&(z.t<hi)]; print(lo,[round(P(y,w)[2],4) for w in(12,40)],len(y))
print('by run (first 6), W12, W40:'); g=q.groupby(['part','f']); r=pd.DataFrame({k:(P(x,12)[2],P(x,40)[2],len(x)) for k,x in g}).T; print(r.describe().round(4)); print('chi2 of W40 between runs',(((r[1]-np.average(r[1],weights=r[2]))**2)/(.63*.37/r[2])).sum(),len(r))
