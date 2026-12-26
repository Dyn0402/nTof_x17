"""resana2.py -- what the event-to-event residual depends on: strip -1, 0, +1 (sum of samples t0+1..t0+7, % of the peak-strip charge there) against sub-strip offset, position on the board, channel; reproducibility per place"""
from resana import *
W=lambda Z:np.nansum(Z[:,7:10,1:8],2)
for a in 'AC':
    P,D,R=load(a)
    for p in 'yx':
        k=((P.plane==p)&(P['sat']==0)&(P.peak>300)&(abs(P.tan)<.2)).to_numpy(); q=P[k].reset_index(drop=True); d=W(align(D[k],q.t0.to_numpy())); r=W(align(R[k],q.t0.to_numpy())); n=np.nansum(d,1); m=100*r/n[:,None]; sh=100*d/n[:,None]; q['m1'],q['m0'],q['p1']=m.T; q['cen']=q.m0-(q.m1+q.p1)/2; q['asy']=q.p1-q.m1; q['share0']=sh[:,1]
        s=lambda v:np.diff(np.percentile(v.dropna(),[16,84]))[0]/2
        print(f"\n{a} {p} n={len(q)} residual % of 3-strip charge: -1 {q.m1.median():.1f}±{s(q.m1):.1f}  0 {q.m0.median():.1f}±{s(q.m0):.1f}  +1 {q.p1.median():.1f}±{s(q.p1):.1f}  corr(-1,+1) {q.m1.corr(q.p1,method='spearman'):.2f}  centre-minus-sides {q.cen.median():.1f}±{s(q.cen):.1f} asym ±{s(q.asy):.1f}")
        o=pd.cut(q.off,np.linspace(-.39,.39,7)); print('  by sub-strip offset: centre',q.groupby(o,observed=True).cen.median().round(1).tolist(),'asym',q.groupby(o,observed=True).asy.median().round(1).tolist())
        for v in 'xy': 
            b=pd.cut(q[v],np.arange(-200,201,40)); g=q.groupby(b,observed=True).cen; print(f'  centre by {v}:',[(int(i.left),round(z,1),int(c)) for i,z,c in zip(g.median().index,g.median(),g.size()) if c>8])
        gx,gy=np.floor(q.x/20),np.floor(q.y/20); c=q.groupby([gx,gy]).cen; big=c.transform('size')>=3; w=(q.cen-c.transform('mean'))[big]*np.sqrt(c.transform('size')/(c.transform('size')-1))[big]; print('  spread of centre: all %.1f, inside one 20 mm cell %.1f (n %d)'%(q.cen[big].std(),w.std(),big.sum()),'  by |tan| <.05/.1/.2:',[round(s(q.cen[(abs(q.tan)>=l)&(abs(q.tan)<h)]),1) for l,h in ((0,.05),(.05,.1),(.1,.2))],' by charge quartile median',q.groupby(pd.qcut(q.q,4)).cen.median().round(1).tolist())
        q.to_parquet(O+f'cen_{a}{p}.parquet')
