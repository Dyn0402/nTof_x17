"""drift2.py -- (1) data / Geant4 per time with a constant and with a time-dependent scale (drift.csv, 2.2 MeV line, mean over bars of the period relative to the constant scale); upper limit = largest drift of any period + 2 sigma + baseline 0.03 MeV; (2) pile-up: tau * (r conv r) of the measured spectrum per bar and time bin, minus the pulses lost, tau 20 and 50 ns"""
import dm; from dm import *; import os
SMN=dict(none='npn',B4C='b4n' if os.path.exists('full_b4n.npz') else 'b4h',**{'3He':'nph'}); 
for p,s in SMN.items(): X[p]=dict(np.load(f'full_{s}.npz',allow_pickle=True))
X['E_none']=dict(np.load('full_rn_no_ins.npz',allow_pickle=True)); X['E_3He']=dict(np.load('full_rn_he_ins.npz',allow_pickle=True)); X['E_B4C']=X['E_none']; print(SMN)
DR=pd.read_csv('drift.csv'); FI=[1.0079,2,4,7,12,19.95]; W=((1,1.75),(3,7.)); tc=np.sqrt(np.array(FI[1:])*FI[:-1]); gp=[G['prod',b] for b in BARS]
def counts(p,g_t,shift=0.):   # g_t[5]: factor on the constant scale
    z=np.load(f'r_{RUN[p]}.npz'); o=np.zeros((5,2)); 
    for i,b in enumerate(BARS):
        H=z['H_'+b]; Q=z['Q_'+b[0]]; c=P.c[b]; k=G[p,b]*P.k[b]; HP=np.r_[0,np.cumsum(ZP['H_'+b][L0:L1].sum(0))]
        for t in range(5):
            u,v=np.searchsorted(TE,FI[t:t+2]); y=np.r_[0,np.cumsum(H[u:v].sum(0))]
            for w,(a,e) in enumerate(W):
                E=np.array([a,e]); o[t,w]+=np.diff(np.interp(mv(E,k,c*G[p,b])*g_t[t]+shift*k,AE,y))[0]/Q-F[p]*np.diff(np.interp(mv(E,gp[i]*P.k[b],c*gp[i]),AE,HP))[0]/ZP['Q_'+b[0]]*ex(FI[t],FI[t+1])/ex(TE[L0],TE[L1])
    return o
def mcc(p):
    x=X[p]; rng=np.random.default_rng(1); o=np.zeros((5,2)); v=o.copy()
    for i,b in enumerate(BARS):
        q=(x['arm']=='DBAC'.index(b[0]))&(x['bar']==int(b[1])-1); e=x['e'][q]; t=x['t'][q]/1e6; w=x['w0'][q]
        for _ in range(3):
            u=smear(e,rng.normal(size=len(e)),P.a[b],P.b[b])
            for k,(a,c) in enumerate(W): m=(u>a)&(u<c); o[:,k]+=np.histogram(t[m],FI,weights=w[m])[0]/3; v[:,k]+=np.histogram(t[m],FI,weights=w[m]**2)[0]/3
    return o,v
def pile(p,tau):
    z=np.load(f'r_{RUN[p]}.npz'); n=np.zeros((5,2)); base=n.copy(); ed=np.arange(0,12.01,.05); mid=ed[:-1]+.025; R=np.zeros(5)
    for i,b in enumerate(BARS):
        k=G[p,b]*P.k[b]; c=P.c[b]*G[p,b]
        for t in range(5):
            u,v=np.searchsorted(TE,FI[t:t+2]); h=np.diff(np.interp(mv(ed,k,c),AE,np.r_[0,np.cumsum(z['H_'+b][u:v].sum(0))])); 
            for s in range(u,v):
                h=np.diff(np.interp(mv(ed,k,c),AE,np.r_[0,np.cumsum(z['H_'+b][s])]))/z['Q_'+b[0]]; dt=(TE[s+1]-TE[s])*1e6; cv=np.convolve(h,h)[:len(h)]*tau/dt; R[t]+=h.sum()/8/(FI[t+1]-FI[t])/1e3
                for w,(a,e) in enumerate(W): m=(mid>a)&(mid<e); n[t,w]+=cv[m].sum()-2*h[m].sum()*h.sum()*tau/dt; base[t,w]+=h[m].sum()
    return n,base,R
GR=((0,2),(2,3),(3,5)); f=lambda a:np.array([a[i:j].sum(0) for i,j in GR]); r3=lambda x:np.round(x,3).tolist()
dr={}
for p in RUN:
    q=DR[DR.per==p]; g=G.loc[p]; m=q.assign(r=[a/1. for a in q.a]).pivot(index='bar',columns='t',values='r'); m=m.loc[[b for b in BARS]]; cst=counts(p,np.ones(5))
    wt=cst[:,0]/cst[:,0].sum(); m=m.div((m*wt).sum(axis=1),axis=0); dr[p]=(m.mean().to_numpy(),(m.std()/8**.5).to_numpy())
top=np.max([dr[p][0]+2*dr[p][1] for p in dr],0); low=np.min([dr[p][0]-2*dr[p][1] for p in dr],0); print('steepest drift allowed',r3(np.r_[top[:2],low[2:]*.5+.5*top[2:]]))
for p in RUN:
    M,VM=mcc(p); E,_=mcc('E_'+p); D0=counts(p,np.ones(5)); D1=counts(p,dr[p][0]); ex_=np.r_[top[:3],low[3:]]; ex_[2]=max(ex_[2],1); D2_=counts(p,ex_,0.); D3=counts(p,ex_,.03)
    print('==',p,'drift',r3(dr[p][0]),'+-',r3(dr[p][1]))
    for w,nm in((0,'soft'),(1,'hard')):
        for lab,d in(('constant',D0),('drift',D1),('limit drift',D2_),('limit drift + 0.03 MeV',D3)): print('  ',nm,lab.ljust(24),'5 bins',(d[:,w]/M[:,w]).round(2),'| 1-4, 4-7, 7-20:',(f(d)[:,w]/f(M)[:,w]).round(2),'| all %.2f'%(d[:,w].sum()/M[:,w].sum()),'| with edge source',(f(d)[:,w]/f(M+E)[:,w]).round(2),'%.2f'%(d[:,w].sum()/(M+E)[:,w].sum()))
        print('  ',nm,'MC error 3 bins',(np.sqrt(f(VM)[:,w])/f(M)[:,w]).round(3))
    for tau in(20,50): n,ba,R=pile(p,tau); print('   pile-up tau',tau,'ns: net share of measured soft',(n[:,0]/ba[:,0]).round(4),'hard',(n[:,1]/ba[:,1]).round(4),'all %.4f'%(n[:,1].sum()/ba[:,1].sum()),'rate/bar [1/us]',R.round(2))
