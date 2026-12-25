from fit import *
e=np.arange(-240,721,80); np.set_printoptions(linewidth=200,suppress=True)
for a in 'AC':
    for bs in ([0],[1],[2,3],[4,5]):
        for t in 'ABCD':
            if t==a: continue
            r=R1[(R1.arm==a)&(R1.a==t)&R1.b.isin(bs)]; n=N1[(N1.K==a)&(N1.trg==t)&N1.b.isin(bs)].n.sum(); print(a,bs,'trg',t,n,'1e-4/80ns',(np.histogram(r.tb,e)[0]/n*1e4).round(1))
        q=pB[(pB.arm==a)&pB.b.isin(bs)]; N=ON[(ON.K==a)&ON.b.isin(bs)&(ON.ntr>=1)].n.sum(); s=S[S.arm==a].tb.median(); far=np.where(abs(q.t1)>abs(q.t2),q.t1,q.t2); print('    pairs, later leg        ',(np.histogram(far,e)[0]/N*1e4).round(1))
