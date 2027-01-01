"""cmp.py -- partners of the missing hard pulses against measured cascades, per target. explained part: own mix of the ROOM1231 capture points (library), 28Al-scaled aluminium; late 12B taken out with its own partners (run 224570, 40-79 ms). -> missing.csv, hyp.csv, cmp.json"""
import sys,json; from model import *; pd.set_option('display.width',250)
SYS=float(os.environ.get('SYS','.10')); NB=300; rng=np.random.default_rng(11)
iP=lambda a,b:slice(list(EB).index(a),list(EB).index(b)); iW=lambda a,b:slice(NP+list(WB).index(a),NP+list(WB).index(b))
V={'P nb .5-1':(0,iP(.5,1.)),'P nb 1-2.5':(0,iP(1.,2.5)),'P nb >2.5':(0,iP(2.5,12.)),'P op .5-1':(1,iP(.5,1.)),'P op >1':(1,iP(1.,12.)),'W nb .3-.8':(0,iW(.3,.8)),'W nb >.8':(0,iW(.8,6.)),'W op .3-.8':(1,iW(.3,.8)),'W op >.8':(1,iW(.8,6.))}
SUM={'plastics nb >.5':['P nb .5-1','P nb 1-2.5','P nb >2.5'],'plastics op >.5':['P op .5-1','P op >1'],'walls nb >.3':['W nb .3-.8','W nb >.8'],'walls op >.3':['W op .3-.8','W op >.8'],'all':list(V)}
v9=lambda x:np.stack([x[...,r,k].sum(-1) for r,k in V.values()],-1)          # [..,rel,NK] -> [..,9]
M9=np.array([[n in s for n in V] for s in SUM.values()],float)
def data(rs,win=slice(0,4)):
    A=0;N=0;Q=0
    for r in rs: z=np.load(f'data_{r}.npz'); A=A+z['A'][win].sum((0,1,2)); N+=z['N'][win].sum(); Q+=float(z['Q'])
    on,of=v9(A[...,0]),v9(A[...,1]); OF=480/18; return N,Q,(on-of)/N,(on+of/OF)**.5/N
DAT=dict(none=1,B4C=1); RUNS=dict(none=[224345],B4C=[224450],**{'3He':[224457,224570]}); B12F=dict(none=.154,B4C=.314,**{'3He':.9}); ex=lambda a,b:np.exp(-a/29.14)-np.exp(-b/29.14)
NE=dict(none=(274-118,.15),B4C=(400-223,.15),**{'3He':(1211-823,.15)})      # explained hard pulses, 28Al-scaled (gamma10: not explained 43+-11 / 56+-10 / 68+-6 %), errors below
NF=dict(none=(.43,.11),B4C=(.56,.10),**{'3He':(.68,.06)})
if __name__=='__main__':
    NL,QL,sL,eL=data([224570],slice(4,5)); m=Model('3he'); cl=m.pt.cl.to_numpy(); Z=m.pt.Z.to_numpy(); real=~np.isin(cl,['shell']); AL={'none':.85,'B4C':.8,'3He':.77}
    n,B,S=m.mix(Z.astype(object),real); z=Z[real]; c=cl[real]; print('library: explained hard pulses per 7e12 by class, no H',{k:round(n[c==k].sum(),1) for k in('cap','near','mid','h1','h2')},'total %.1f, Al %.1f'%(n.sum(),n[z==13].sum())); w=np.where(z==13,.77,1.); sE,bE=shares(w*n,w[:,None,None]*(B+S),NB); sE,bE=v9(sE),v9(bE); R=[];H=[];J={}
    mn=Model('none') if os.path.exists('resp_none.npz') else None
    for p in RUNS:
        N,Q,s,e=data(RUNS[p]); nb=B12F[p]*NL/QL*ex(1.01,20)/ex(40,79); nt=N/Q; f=nb/nt; nc=nt-nb; s1=(s-f*sL)/(1-f); e1=np.hypot(e,f*eL)/(1-f); fm,ef=NF[p]
        if p=='none' and mn is not None: q=mn.pt; n_,B_,S_=mn.mix(q.Z.to_numpy().astype(object),np.ones(len(q),bool),None); wt=(q.rw/80/np.maximum(n_,np.quantile(n_[n_>0],.05))).to_numpy(); se,be=shares(wt*n_,wt[:,None,None]*(B_+S_),NB); se,be=v9(se),v9(be)
        else: se,be=sE,bE
        F=np.clip(rng.normal(fm,ef,NB),.1,.95); ss=s1+e1*rng.normal(size=(NB,9)); bb=be*(1+SYS*rng.normal(size=(NB,1))); MM=(ss-(1-F)[:,None]*bb)/F[:,None]; sm=(s1-(1-fm)*se)/fm; C=np.cov(MM.T); J[p]=dict(tags=nc,b12=nb,sm=sm.tolist(),C=C.tolist(),sd=s1.tolist(),ed=e1.tolist(),se=se.tolist(),ese=be.std(0).tolist())
        for nm,x,X in(('data',s1,None),('explained',se,be),('MISSING',sm,MM)): R.append(dict(target=p,part=nm,**{k:'%.2f+-%.2f'%(100*a,100*b) for k,a,b in zip(list(V)+list(SUM),list(x)+list(M9@x),list(e1)+list(((M9@(e1**2))**.5)) if X is None else list(X.std(0))+list((X@M9.T).std(0)))}))
    R=pd.DataFrame(R); R.to_csv('missing.csv',index=False); print(R.T.to_string())
    HY=[(f'photon {E} MeV',('1',E+.1)) for E in(4,5,6,7,8)]+[(lev.SY[z],z) for z in(6,7,11,13,14,16,17,19,20,22,24,25,26,28,29)]
    for c_ in('near','mid','shell','h1','h2'):
        sel=cl==c_
        for nm,z_ in HY:
            n,B,S=m.mix(z_,sel); x,b=shares(n,B+S,NB); x,b=v9(x),v9(b); o=dict(src=nm,place=c_,hard_per_1e3=1e3*n.sum()/m.w[sel].sum(),**{k:100*v for k,v in zip(SUM,M9@x)},e_all=100*(b@M9[-1]).std(),self_all=100*v9(S.sum(0)/n.sum()).sum())
            for p in J:
                d=np.array(J[p]['sm'])-x; C=np.array(J[p]['C'])+np.cov(b.T)+SYS**2*np.outer(x,x); o['chi2 '+p]=d@np.linalg.solve(C,d)
            H.append(o)
    H=pd.DataFrame(H); H.to_csv('hyp.csv',index=False); json.dump(J,open('cmp.json','w')); print(H.round(2).to_string())
