from t6 import *
nA=dict(A=1,C=-1,D=1,B=-1); w['ps']=w.su*w.arm1.map(nA); w['ts']=w.tu*w.arm1.map(nA); m['ps']=m.su*m.t.map(nA); m['ts']=m.tmu*m.t.map(nA)
B=[.1,.2,.3,.4,.5,.6,.8]
def row(x,y,W):
    if len(x)<4: return '-'
    i=np.argsort(y); c=np.cumsum(W[i]); med=y[i][np.searchsorted(c,.5*c[-1])]; return '%d: med %.2f <0 %.2f'%(W.sum(),med,W[y<0].sum()/W.sum())
for l in ('ACD','A','C','D'):
    for nm,xc,yc,sg in (('side, trigger half','ps','ts',1),('side, far half','ps','ts',-1),('height','sv','tv',0)):
        print(l,nm)
        for a,b in zip(B[:-1],B[1:]):
            o=[]
            for q,W,yy in ((w,w.dl.to_numpy()*0+1,yc),(m,m.w.to_numpy(float),yc if yc!='tv' else 'tmv')):
                x=q[xc].to_numpy(float); y=q[yy].to_numpy(float); S_=np.sign(x) if sg==0 else sg; x=x*S_; y=y*S_; k=((q.c1.abs()<20)&q.a2l.isin(list(l))).to_numpy()&(x>=a)&(x<b); o.append(row(x[k],y[k],W[k]))
            print('   chord %.1f-%.1f'%(a,b),'data',o[0],'| Geant4',o[1])
# 'random slope' check: distribution of measured slope for chord .2-.45 trigger half
for l in ('ACD',):
    k=lambda q,x:(q.c1.abs()<20)&q.a2l.isin(list(l))&x.between(.2,.45); H=np.arange(-.5,.51,.1)
    print('slope side, chord .2-.45, trigger half data',np.histogram(w.ts[k(w,w.ps)],H)[0],'G4',np.histogram(m.ts[k(m,m.ps)],H,weights=m.w[k(m,m.ps)])[0].round(0)); print('  far half (mirrored)',np.histogram(-w.ts[k(w,-w.ps)],H)[0],np.histogram(-m.ts[k(m,-m.ps)],H,weights=m.w[k(m,-m.ps)])[0].round(0))
    sv,tv=w.sv.abs(),w.tv*np.sign(w.sv); mv,mt=m.sv.abs(),m.tmv*np.sign(m.sv); print('  height',np.histogram(tv[k(w,sv)],H)[0],np.histogram(mt[k(m,mv)],H,weights=m.w[k(m,mv)])[0].round(0))
