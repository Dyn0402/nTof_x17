from mcdata import *
X={c:load(G[c]) for c in('B4C','3He','none','3He prod')}; g=gains(X,X['3He prod'],list(MV),MV); EL=np.array([.1,.125,.15,.175,.2,.225,.25,.275,.3,.325,.35,.4,.45,.5])
i,j=np.searchsorted(X['B4C'][3],[.99,19.9]); print('MeV',EL[:-1])
for c in X:
    P,H,Q,TE,AE=X[c]
    for k in('PSSA1','PSSA2','PSSB2','PSSC1','PSSC2','PSSD1'): print(c,k,(np.diff(cum(H[k][:,i:j].sum((0,1)),AE/(MV[k]*1.2*g[c,k][1]),EL))/Q.sum()).round(0))
for t in('sb4c','s3he'): d=MC[t]; q=d[(d.t>1.008)&(d.t<20.32)]; print(t,'per bar',(sum(np.histogram(q[b],EL)[0] for b in('p0','p1'))*d.w[0]/8).round(0)); print('  wall groups per group',[ (np.histogram(q[f'g{i}'],[.1,.15,.2,.3,.45,.7,1,2,4])[0]*d.w[0]/4).round(0).tolist() for i in range(4)])
