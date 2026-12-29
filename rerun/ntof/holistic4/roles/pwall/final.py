"""final.py -- the outside share from P(wall) with the +-40 ns window and spec's response (resp_2_K), and what extra carbon (12B in light guides, behind the plastics, in holders) would have to do. -> final.csv, extra.csv, classes2.csv, fitbands.csv"""
import os,re; src=open('spec2.py').read(); exec(src.split("if __name__")[0].split("raw=pd.concat")[0])
RS=pd.read_csv('nr/resp.csv').set_index('bar'); gL=np.linspace(0,60,12001); SHIFT=1.
def ff(L,p): return np.where(L<p.L0,p.k*L,p.k*(p.L0+(L-p.L0)/(1+p.c*np.maximum(L-p.L0,0))))
def sm(E,b,r): p=RS.loc[b]; return ff(SC._pearson(np.asarray(E,float)*SC.LE,r.normal(size=len(E)),p.a,p.b),p)
def iE(m,b): return np.interp(m,ff(gL,RS.loc[b]),gL)/SC.LE
X='sim/'; TG.update(guide=['guide'],behind=['behind'],holder=['holder']); Q={}; XC=[]
OPP={'A':'C','C':'A','B':'D','D':'B'}
for c,tt in TG.items():
    N=0;D_=[]
    for t in tt:
        if os.path.exists(W+t+'_skim.csv'): N+=pd.read_csv(W+t+'_skim.csv').events[0]; D_.append(pd.read_parquet(W+t+'_arms.parquet'))
        elif os.path.exists(X+t+'_n.txt'): N+=int(open(X+t+'_n.txt').read()); D_.append(pd.read_parquet(X+t+'_arms.parquet'))
    if not N: print('missing',c); continue
    d=pd.concat([q.assign(event=q.event+n_*10**7) for n_,q in enumerate(D_)]); H=np.zeros((4,2,len(BE)-1)); hw=np.zeros(4); own=opp=0
    for rep in range(4):
        F={}
        for a,l in L.items():
            x=d[d.arm==a]; i='ABCD'.index(l); r=np.random.default_rng([3,rep]); p=np.stack([sm(x[k].to_numpy(float),f'{l}{j+1}',r) for j,k in enumerate(('pL','pR'))],1); E=np.stack([iE(p[:,j],f'{l}{j+1}') for j in(0,1)],1).max(1); g=np.stack([SC.smear_wall_mV(x[f'g{j}'].to_numpy(float),f'{l}{j+1}',r)/SC.edge(f'W{l}{j+1}') for j in range(4)],1).max(1); pe=(p/[SC.edge(l+'1'),SC.edge(l+'2')]).max(1)
            h=(g>1)&(pe>1); hw[i]+=h.sum()/N/4; H[i,0]+=np.histogram(E[g>1],BE)[0]/N/4; H[i,1]+=np.histogram(E[g<=1],BE)[0]/N/4; F[l]=pd.DataFrame(dict(ev=x.event.to_numpy(),h=h,lo=(g>.9)&(pe>.9))); own+=h.sum()
        for a,b in('AC','BD'): m=F[a].merge(F[b],on='ev'); opp+=((m.h_x&m.lo_y)|(m.h_y&m.lo_x)).sum()
    Q[c]=(hw,H); XC.append(dict(cls=c,N=N,hw_per100=100*hw.sum(),n39_per100=100*H[:,:,:5].sum(),P=H[:,0,:5].sum()/H[:,:,:5].sum(),n39_per_hw=H[:,:,:5].sum()/hw.sum(),hard7_share=H[:,1,4].sum()/H[:,1,:5].sum(),opp_pct=100*opp/max(own,1)))
XC=pd.DataFrame(XC); XC.to_csv('classes2.csv',index=False); print(XC.round(3).to_string())
PQ=5092.1; fl=np.exp(-42/29.14)-np.exp(-79/29.14); Y=np.load('late_net.npy')/PQ/fl; e=np.sqrt(np.load('late_raw.npy'))/PQ/fl; BN=['3-3.6','3.6-4.4','4.4-5.5','5.5-7','7-9','9-14']
def mix(comp,which): return sum(v*Q[c][which] for c,v in comp.items())/sum(comp.values())
def fit(comp=CG,wc=(.0072,.0571),f=1.,extra=None,inner=None,nb=5,bars=slice(None),y=Y,sys=.05):
    I,Ih=mix(comp,1),mix(comp,0)
    def mod(p):
        cap=p[:4]; hc=(cap*Q['caps'][0]).sum(); ex=p[5] if extra else 0.; hx=ex*Q[extra][0].sum() if extra else 0.
        if inner is None: hi=p[4]*Ih.sum(); 
        else: hi=inner/(1-inner-sum(wc))*(hc+hx)
        inn=hi/Ih.sum(); tot=(hc+hi+hx)/(1-sum(wc)); M=cap[:,None,None]*Q['caps'][1]+inn*I+wc[0]*tot/Q['wall'][0].sum()*Q['wall'][1]+wc[1]*tot/Q['chamber'][0].sum()*Q['chamber'][1]+(ex*Q[extra][1] if extra else 0.)
        return np.stack([M[:,0]*f,M[:,1]+(1-f)*M[:,0]],1),hi/tot,hx/tot
    def res(p): M=mod(p)[0]; return (((y-M)/np.hypot(e,sys*M))[bars][:,:,:nb]).ravel()
    p0=np.r_[np.full(4,700.),300.]; p0=np.r_[p0,30.] if extra else p0; r=least_squares(res,p0,x_scale=np.abs(p0)); M,s,sx=mod(r.x); return r,M,s,sx
def Ponly(P,**k):   # share from the total P alone, bisection on inner
    lo,hi=0.,.5
    for _ in range(40):
        m=(lo+hi)/2; r=k.copy(); f=r.pop('f',1.); wc=r.pop('wc',(.0072,.0571)); comp=r.pop('comp',CG); v=lambda q,w:np.array([q[1][:,0,:5].sum(),q[1][:,1,:5].sum()])/w
        I=v((0,mix(comp,1)),mix(comp,0).sum()); C=v(Q['caps'],Q['caps'][0].sum()); T=(1-m-sum(wc))*C+m*I+wc[0]*v(Q['wall'],Q['wall'][0].sum())+wc[1]*v(Q['chamber'],Q['chamber'][0].sum()); p=T[0]*f/T.sum()
        if p>P: lo=m
        else: hi=m
    return m
if __name__=='__main__':
    R=[]; PB=.630
    for nm,k in dict(base={},wall976=dict(f=.976),wall960=dict(f=.96),wall992=dict(f=.992),plastic=dict(comp=dict(plastic=1.)),wc_even=dict(wc=(.0336,.0085)),wc_none=dict(wc=(0,0))).items():
        r,M,s,_=fit(**k); R.append(dict(case=nm,chi2=2*r.cost,ndf=r.fun.size-5,inner_fit=s,inner_P=Ponly(PB,**k),inner_P_lo=Ponly(PB+.012,**k),inner_P_hi=Ponly(PB-.013,**k),inner_oldP=Ponly(.582,**k),inner_r3P=Ponly(.573,**k),wc=sum(k.get('wc',(.0643,))),caps_mean=r.x[:4].mean(),arms=r.x[:4].round(0).tolist()))
        if nm=='wall976':
            pd.DataFrame([dict(arm=a,wall=w,band=BN[b],data=Y[i,j,b],err=e[i,j,b],model=M[i,j,b],cap=r.x[i]*Q['caps'][1][i,0 if j==0 else 1,b]) for i,a in enumerate('ABCD') for j,w in enumerate(('yes','no')) for b in range(6)]).to_csv('fitbands.csv',index=False); print('data/model wall\n',(Y/M)[:,0].round(2),'\nno wall\n',(Y/M)[:,1].round(2)); Mb=M
    r,M,s,_=fit(f=.976,bars=[0]); print('arm A only (response safe): inner',s)
    R=pd.DataFrame(R); R['total']=R.inner_P+R.wc; R.to_csv('final.csv',index=False); print(R.round(3).to_string()); Z=[]
    for x in('guide','behind','holder'):
        if x not in Q: continue
        for inn in(.093,.101,.110):
            r,M,s,sx=fit(f=.976,extra=x,inner=inn); Z.append(dict(extra=x,inner_fixed=inn,decays=r.x[-1],kgC=r.x[-1]/8.6,share_hw=sx,chi2=2*r.cost,no_extra=2*fit(f=.976,inner=inn)[0].cost))
    print(pd.DataFrame(Z).round(3).to_string()); pd.DataFrame(Z).to_csv('extra.csv',index=False)
    r=fit(f=.976)[0]; In=r.x[4]; print('decays per kg C in the counters',In/36.17)
