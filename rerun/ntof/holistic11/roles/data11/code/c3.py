"""c3.py TARGET -- C3: hard counts of the n_TOF PSA and of my finder in the same bunches (gain corrected; amplitude scales matched per bar on the spectrum 2-7 MeV at 2.4-7.5 ms). -> c3_<target>.csv"""
import sys; exec(open('/media/ucla/work/ntof_pass2/holistic3/flight/xio.py').read()); from common import *; from pu import RR
tg=sys.argv[1]; G=np.load('gains.npz')['g_'+tg]; T=TB[:25]; P=np.zeros((2,24)); M=P.copy(); Mh=P.copy(); n=0; BB=[]
for r in RR[tg]:
    try: z=np.load(f'r_{r}.npz')
    except Exception: continue
    A=z['LST']; e=ev(r); f=uproot.open(XF('root://eospublic.cern.ch/'+url(r)[0]))['index'].arrays(['BunchNumber','PulseIntensity'],library='np'); k=f['PulseIntensity']>1e11; ub=np.sort(f['BunchNumber'][k])[:len(e['Q'])]; L=e['L']; bn=ub[L['b']]; sel=np.intersect1d(np.unique(A['b']),ub); n+=len(sel); W=np.zeros((2,24,len(sel))); WC=None; m=np.isin(bn,sel); cl=dict(zip(ub.tolist(),e['c'].tolist())); ca=np.array([cl.get(x,-1) for x in A['b']]); A=A[ca>=0]; ca=ca[ca>=0]
    for i,b in enumerate(BAR):
        q=m&(L['bar']==i); E,t=e['E'][q],e['t'][q]; c=e['c'][L['b'][q]]; a=A['bar']==i; ta=A['t'][a]/1e3; cA=ca[a]; ref=(t>TB[19])&(t<TB[23]); ra=(ta>TB[19])&(ta<TB[23])
        for X,nm in((P,None),(M,'f'),(Mh,'h')):
            if nm is None: EE,tt,cc,bb=E,t,c,bn[q]
            else:
                v=A[nm][a].astype(float); R=np.sort(E[ref&(E>2.7)])[::-1]; ga=np.arange(.85,1.2,.005); u=[((np.histogram(sc.plastic_MeV(v[ra]*g,b,run=r)[0],np.arange(2.8,7.1,.6))[0]-np.histogram(E[ref],np.arange(2.8,7.1,.6))[0])**2).sum() for g in ga]; u=np.convolve(u,np.ones(5)/5,'same'); u[:2]=u[-2:]=1e18; EE=sc.plastic_MeV(v*ga[int(np.argmin(u))],b,run=r)[0]; tt,cc,bb=ta,cA,A['b'][a]
            kk=np.digitize(tt,T)-1; o=(kk>=0)&(kk<24); w=EE[o]/G[cc[o],i,kk[o]]; h=(w>3)&(w<7); np.add.at(X,(cc[o][h],kk[o][h]),1)
            if nm!='h': np.add.at(W,(0 if nm is None else 1,kk[o][h],np.searchsorted(sel,bb[o][h])),1)
    BB.append((W,np.array([cl.get(x,-1) for x in sel.tolist()])))
W=np.concatenate([x[0] for x in BB],2); cc=np.concatenate([x[1] for x in BB])
def rat(m):
    a,b=W[0][:,m],W[1][:,m]; r=a.sum(1)/b.sum(1); return r,(a-r[:,None]*b).std(1,ddof=1)*m.sum()**.5/b.sum(1)      # error from the bunch-to-bunch scatter
ra_,ea=rat(cc>=0); rp,ep=rat(cc==0); rd,ed=rat(cc==1); rn=P[:,19:23].sum()/M[:,19:23].sum()
R=pd.DataFrame(dict(lo=T[:-1].round(1),PSA=P.sum(0),fit=M.sum(0),height=Mh.sum(0),r_fit=ra_,e=ea,r_height=P.sum(0)/Mh.sum(0),r_par=rp,e_par=ep,r_ded=rd,e_ded=ed)); print(tg,'bunches',n,'ratio at 2.4-7.5 ms %.3f'%rn); print(R.round(3).to_string(index=False)); R.to_csv(f'c3_{tg}.csv',index=False)
