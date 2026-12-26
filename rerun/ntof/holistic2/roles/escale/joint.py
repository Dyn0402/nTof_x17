"""joint.py [even|odd|all] [opt=val ...] -- one light model per bar fitted at once to Cs-137, Y-88, the 2.2 MeV capture step, 12B electrons and the muon peak.
mV = g_s k L/(1+c L); L = Birks(+Cherenkov) light x position map; Pearson-III photon statistics a, constant term b; g_src, g_mu gain nuisances (2 %). Free norms per sample. -> joint_<sel>.csv, pulls per sample."""
from stage1 import *; import time
FM=pd.read_csv('/media/dylan/data/x17/calorimetry/wp/face_map.csv')
def pmap(bar,x,on=True):
    a,b=bar[0],int(bar[1]); g=FM[(FM.arm==a)&(FM.bar==b)]; mu=1.
    if not on or not len(g): return np.ones(len(x),'f4'),1.
    mu=g[g.u.isna()].R.iloc[0]; g=g[g.u.notna()]; M=np.full((20,6),np.nan); M[((g.u+250)//25).astype(int),((g.v+150)//50).astype(int)]=g.R
    prof=np.nanmean(M,0); 
    for i in range(20):
        for j in range(6):
            if np.isnan(M[i,j]): q=np.where(~np.isnan(M[:,j]))[0]; M[i,j]=M[q[np.abs(q-i).argmin()],j] if len(q) else prof[j]
    u=x[:,3].copy(); same=(b==1)==(u<0); u=np.where(same,u,-u)     # bar 1 = u<0; gamma samples pool both bars
    return M[np.clip(((u+250)//25).astype(int),0,19),np.clip(((x[:,4]+150)//50).astype(int),0,5)].astype('f4'),mu
MP=None; GAP=dict(A=-16.35,B=-15.75,C=-17.3,D=-15.5)
def map2(bar,x):
    """new maps (lmap.py, even runs): local coordinates, all eight bars; second value = mean over the crossings of the cosmic muons"""
    global MP,CM
    if MP is None:
        MP=pd.read_csv(H+f'lmap_{POSE}_{os.environ.get("MAPSEL","even")}.csv'); sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17'); from ntof_calorimetry import mip_sample as MS,scint_ecal as SE; CM=MS.load('cosmic'); CM=CM[SE.mip_selection(CM)]
    g=MP[MP.bar==bar]; M=np.full((20,6),np.nan); E=np.full((20,6),1.); iu=((g.u+250)//25).astype(int); iv=((g.v+150)//50).astype(int); M[iu,iv]=g.R; E[iu,iv]=g.err
    ok=np.argwhere(~np.isnan(M)); F=np.array([[M[tuple(ok[((ok-[i,j])*[1,2])**2 @ np.ones(2) == (((ok-[i,j])*[1,2])**2 @ np.ones(2)).min()][0])] for j in range(6)] for i in range(20)])
    look=lambda u,v:F[np.clip(((u+250)//25).astype(int),0,19),np.clip(((v+150)//50).astype(int),0,5)].astype('f4'); u=x[:,3]; u=np.where((bar[1]=='1')==(u<0),u,-u); m=CM[(CM.arm==bar[0])&(CM.bar==int(bar[1]))]; mu=float(look((m.u_p-GAP[bar[0]]).to_numpy(),m.v_p.to_numpy()).mean()) if len(m) else 1.
    return look(u,x[:,4]),mu
rs=int(os.environ.get('SEED',4)); RG=np.random.default_rng(rs); inv_s={v:k for k,v in SIM.items()}
def cap(x,n): return x if len(x)<=n else x[RG.permutation(len(x))[:n]]
CE=None
def capt(bar,ed,runs=None):
    """wall x plastic spectrum of the capture triggers (3-8 ms), the second component of the late sample (free norm)"""
    global CE
    if CE is None: CE=pd.read_parquet(H+'red/cand.parquet',filters=[('t','>',3.),('t','<',8.)]); CE=CE[wallok(CE)]
    a=ARM.index(bar[0]); p,o=f'p{bar[1]}',f'p{3-int(bar[1])}'; c=CE if runs is None else CE[CE.run.isin(runs)]; x=c[p][(c.arm==a)&(c[p]/K0[bar]>c[o]/K0[bar[0]+str(3-int(bar[1]))])]; h=hist(x,ed).astype(float); return h/h.sum()*1e4
GS=None; HB='hb=1' in sys.argv
def gsim():
    global GS
    if GS is None:
        GS=dict(cs=np.concatenate([bars(sim('cs_Lb')[0],[2],'L'),bars(sim('cs_Lf')[0],[2],'L')]),y=np.concatenate([bars(sim('y_Lb')[0],[2],'L'),bars(sim('y_Lf')[0],[2],'L')]),h=np.concatenate([bars(sim(q)[0],emin=.6) for q in (('h_board','h_near') if HB else ('h_plas','h_liq'))]),hard=bars(sim('hard_board','hard_front','hard_near')[0],emin=.6)); GS['b12']=sim('b12_[0-9]')[0]
        for k,n in(('cs',60000),('y',90000),('h',80000),('hard',80000)): GS[k]=cap(GS[k],n)
    return GS
def data(bar,runs=None,rng_=dict(cs=(.3,.72),y=(.42,2.3),h=(1.2,3.1),b12=(1.,9.))):
    k0=K0[bar]; o={}
    for s,n,m in(('cs','Cs137',2),('y','Y88',4)):
        y,v=srcdata(bar,n); ed=LE[::m]; y,v=y.reshape(-1,m).sum(1),v.reshape(-1,m).sum(1); q=(ed[:-1]>=rng_[s][0]*k0)&(ed[1:]<=rng_[s][1]*k0); i=np.where(q)[0]; o[s]=(ed[i[0]:i[-1]+2],y[q],v[q]+(.02*y[q])**2+1)
    i=BARS.index(bar); r=np.ones(len(run),bool) if runs is None else np.isin(run,runs); y=X[r][:,i,1:4].sum((0,1)).astype(float); w=max(int(k0/16),1); n=1000//w*w; y=y[:n].reshape(-1,w).sum(1); ed=np.arange(0,n+1,w).astype(float); q=(ed[:-1]>=max(rng_['h'][0]*k0,22))&(ed[1:]<=rng_['h'][1]*k0); i=np.where(q)[0]; o['h']=(ed[i[0]:i[-1]+2],y[q],y[q]+(.02*y[q])**2+1)
    ed=np.exp(np.linspace(np.log(max(rng_['b12'][0]*k0,21)),np.log(rng_['b12'][1]*k0),40)); y,v=b12data(bar,ed,runs); o['b12']=(ed,y,v+(.02*y)**2+1,capt(bar,ed,runs)); return o
def setup(bar,opt):
    G=gsim(); t={}; b=int(bar[1])-1
    s=bars(G['b12'],[inv_s[ARM.index(bar[0])]],'LR'[b],emin=.3); s=s[s[:,0]>s[:,7]]; W=G['b12'][s[:,9].astype(int)][:,[17,20,23,26]].max(1); s=s[W>.36]
    for k,x in(('cs',G['cs']),('y',G['y']),('h',G['h']),('hard',G['hard']),('b12',s)):
        if k in('cs','y'): u=np.where(np.ones(len(x),bool),x[:,3],0); x=x.copy(); x[:,3]=u
        R,mu=map2(bar,x) if opt.get('map',0)==2 else pmap(bar,x,opt.get('map',0)); L=light(x,opt.get('birks',1.),opt.get('kC',.012))*R; n=opt.get('nz',2) if k!='b12' else 4; t[k]=(L,RG.normal(size=(n,len(L))),n)
    return t,mu
MU=pd.read_csv('/media/dylan/data/x17/calorimetry/c1/mip_per_bar.csv'); MU=MU[MU['sample']=='cosmic']; MU=MU.set_index(MU.ch.str[3:]); ANCH=pd.read_csv('/media/dylan/data/x17/calorimetry/wp/anchors.csv'); ANCH=ANCH[ANCH.layer=='plastic']; ANCH=ANCH.set_index(ANCH.ch.str[3:]).anchor
def model(p,t,d,opt):
    k,c,a,b,gs=p[:5]; nz_=p[5] if len(p)>5 else 0.; o={}
    for s in d:
        ed=d[s][0]; g=gs if s in('cs','y') else 1.
        T=[hist(mv(smear(t[n][0],t[n][1],a,b,opt.get('sk'),nz_),k*g,c).ravel(),ed,t[n][2]) for n in((s,'hard') if s=='h' else (s,))]+([d[s][3]] if s=='b12' and opt.get('capt',1) else []); o[s]=T
    return o
def chi(p,t,d,mu,bar,opt,full=False):
    k,c,a,b,gs=p[:5]
    if not(.3*K0[bar]<k<2.5*K0[bar] and -.05<c<.25 and .02<a<.6 and 0<=b<.3 and .8<gs<1.25 and (len(p)<6 or 0<=p[5]<.6)): return 1e9 if not full else None
    M=model(p,t,d,opt); X2={}; P={}
    for s,T in M.items():
        e,y,v=d[s][:3]
        if not opt.get('u_'+s,1): continue
        cf,_=nnls2(y,v,T); m=sum(q*u for q,u in zip(cf,T)); v2=v+sum(q*q*u for q,u in zip(cf,T))/2.; cf,x2=nnls2(y,v2,T); X2[s]=x2; P[s]=(e,y,np.sqrt(v2),sum(q*u for q,u in zip(cf,T)),cf)
    if 'b12' in P:
        Nb=P['b12'][4][0]*opt['_n12']/opt['_prot']/FR; X2['N']=((Nb/opt['N']-1)/.05)**2 if opt.get('N') else 0.; opt['_Nb']=Nb
    if bar in ANCH.index and opt.get('u_mu',1): L=ANCH[bar]*(.975/Q1 if opt.get('birks',1.) else 1)*(mu if opt.get('map',0) else 1.); m=mv(L,k,c); X2['mu']=((MU.mpv[bar]/m-1)**2/((MU.mpv_err[bar]/MU.mpv[bar])**2+.03**2))
    X2['gs']=((gs-1)/.02)**2; X2['b']=((b-.05)/.05)**2; tot=sum(X2.values()); return (tot,X2,P) if full else tot
FR=np.exp(-40/29.14)-np.exp(-78/29.14)
def fit(bar,runs=None,opt={},d=None):
    gsim(); opt['_n12']=sim('b12_[0-9]')[1]; r=np.ones(len(run),bool) if runs is None else np.isin(run,runs); opt['_prot']=D['meta'][r,1].sum()
    t,mu=setup(bar,opt); d=d or data(bar,runs); best=None; k0=K0[bar]
    for f,c0,a0 in((1.,.01,.3),(1.15,.05,.25),(.92,.01,.38)):
        s0=np.array([k0*f,c0,a0,.05,1.]+([.08] if opt.get('noise') else [])); q=len(s0); S=np.vstack([s0]+[s0+np.eye(q)[i]*[.08*k0,.03,.05,.03,.02,.08][i] for i in range(q)]); r=minimize(chi,s0,args=(t,d,mu,bar,opt),method='Nelder-Mead',options=dict(maxiter=350,xatol=1e-3,fatol=.2,initial_simplex=S)); best=r if best is None or r.fun<best.fun else best
    best=minimize(chi,best.x,args=(t,d,mu,bar,opt),method='Nelder-Mead',options=dict(maxiter=250,xatol=1e-3,fatol=.1)); tot,X2,P=chi(best.x,t,d,mu,bar,opt,True); return best.x,tot,X2,P,d
if __name__=='__main__':
    sel=sys.argv[1] if len(sys.argv)>1 else 'all'; opt={a.split('=')[0]:float(a.split('=')[1]) for a in sys.argv[2:] if '=' in a}; tag=(POSE+'_')+sel+''.join('_'+a.replace('=','') for a in sys.argv[2:]); ur=np.unique(run); rr=None if sel=='all' else ur[ur%2==(0 if sel=='even' else 1)]; tag+=os.environ.get('TAG',''); R=[]
    for b in os.environ.get('ONLY',','.join(BARS)).split(','):
        t0=time.time(); p,tot,X2,P,d=fit(b,rr,opt); r=dict(bar=b,Nb=opt.get('_Nb',np.nan),fcapt=(P['b12'][4][1]*d['b12'][3].sum()/d['b12'][1].sum() if 'b12' in P and len(P['b12'][4])>1 else 0),k=p[0],c=p[1],a=p[2],b=p[3],g_src=p[4],n=p[5] if len(p)>5 else 0.,chi2=tot,**{'x_'+s:v/(max(len(d[s][1])-1,1) if s in d else 1) for s,v in X2.items()},**{f'mV{E}':mv(E,p[0],p[1])/E for E in(.5,1,2,3.5,5,8)},edge_mV=EP[b],edge_MeV=inv(EP[b],p[0],p[1])); R.append(r); np.savez(H+f'red/pull_{tag}_{b}.npz',**{f'{s}_{i}':v for s,q in P.items() for i,v in enumerate(q)}); print(b,{q:round(float(w),3) for q,w in list(r.items())[1:]},f'{time.time()-t0:.0f}s',flush=True)
    pd.DataFrame(R).to_csv(H+f'joint_{tag}.csv',index=False)
