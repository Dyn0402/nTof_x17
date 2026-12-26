"""hmm.py -- hidden state of B's cathode for every bunch.
State: age a = equivalent seconds since a full recharge at high leakage (grid in u = ln(1+a/20)).  Between bunches a grows by k(I)*dt; it can jump back.  Emissions per bunch: gated-track yes/no for every coinc_B trigger (ms>=15)
and the x-view fitted speed w of wall-confirmed tracks (ms>=15, |x|<150).  An HV dip > 3 V forces a jump.  y view, plastics, B-D lines are not used.
Curves v(a), s(a), f(a), k(I) are learned by EM on EVEN runs only.  Output cache/state.parquet: per bunch posterior without the bunch's own data (mean v, sd), plus with it."""
import numpy as np,pandas as pd,sys,json
import ctypes
X0=13.; L=239.1
NU=46; U=np.linspace(0,np.log(1+1500/20),NU); A=20*(np.exp(U)-1); IB=np.array([-.5,.05,.3,.7,1.2,1.8,2.5,3.2,6])
P0=dict(k=[.17,.3,.5,.6,.75,.85,.95,1.1],v=list(np.interp(A,[0,8,17,37,52,67,83,105,135,165,208,268,330,1500],[32.2,30.8,28,23.3,19.8,17.2,15,12.6,10.8,9.1,7.8,6.5,5.6,4])),
        s=list(np.interp(A,[0,50,100,200,1500],[2.6,2.0,1.8,1.6,1.6])),f=list(np.interp(A,[0,20,60,120,240,1500],[.78,.77,.75,.60,.30,.05])),h=1/900.,out=.12)
LIB=ctypes.CDLL('cache/fb.so'); LIB.fb.restype=ctypes.c_double
def fb(le,da,jp,pj,U):
    """forward-backward (fb.c): le log-emission (n,NU), da age step, jp jump probability, pj jump-target distribution -> predicted, filtered, backward, log-likelihood"""
    n,m=le.shape; o=[np.zeros((n,m)) for _ in range(3)]; idx=np.zeros((n,m),'i4'); fr=np.zeros((n,m)); c=lambda x:np.ascontiguousarray(x).ctypes.data_as(ctypes.c_void_p)
    le=np.ascontiguousarray(le,'f8'); da=np.ascontiguousarray(da,'f8'); jp=np.ascontiguousarray(jp,'f8'); pj=np.ascontiguousarray(pj,'f8')
    ll=LIB.fb(n,m,c(le),c(da),c(jp),c(pj),c(U),c(o[0]),c(o[1]),c(o[2]),c(idx),c(fr)); return o[0],o[1],o[2],ll
def load(run):
    if isinstance(run,tuple): return BG[run],EG.get(run,EV[:0]),TG.get(run,TR[:0])
    if run in CR: return CR[run]
    b=BU[BU.run==run]; CR[run]=(b,EV[EV.run==run],TR[TR.run==run]); return CR[run]
CR={}
def prep():
    global EV,TR,ST,HT,CI,BU,BG,EG,TG
    BU=pd.read_parquet('cache/burst.parquet').sort_values('t').drop_duplicates('t'); BG={k:g for k,g in BU.groupby(['run','sub'])}
    EV=pd.read_parquet('cache/ev.parquet',columns=['run','sub','bunch','ms','coinc_B','has']); EV=EV[EV.coinc_B&(EV.ms>=15)]; EV['sub']=EV['sub'].astype(str); EG={k:g for k,g in EV.groupby(['run','sub'])}
    TR=pd.read_parquet('cache/b.parquet',columns=['run','sub','cos','bunch','ms','x_local','y_local','x_w','y_w','wall_B','x_p0_err']); TR=TR[~TR.cos&(TR.ms>=15)&TR.wall_B&(TR.x_local.abs()<150)]; TG={k:g for k,g in TR.groupby(['run','sub'])}
    S=pd.read_csv('sparks.csv'); ST=np.sort(S[S.dip>3].t.to_numpy()); H=pd.read_parquet('cache/hv.parquet',columns=['t','B_r_imon']).sort_values('t'); HT=H.t.to_numpy(); CI=np.r_[0,np.cumsum(H.B_r_imon.fillna(2.13).clip(0,20)-2.13)]
def run1(run,P,want=False):
    b,E,D=load(run); n=len(b)
    if n<20: return None
    key=pd.Series(np.arange(n),index=pd.MultiIndex.from_arrays([b['sub'],b.bunch])); f=np.clip(np.array(P['f']),1e-3,.98); v=np.array(P['v']); s=np.array(P['s']); le=np.zeros((n,NU))
    e=key.reindex(pd.MultiIndex.from_arrays([E['sub'],E.bunch])).to_numpy(); ok=~np.isnan(e); nt=np.bincount(e[ok].astype(int),minlength=n); nh=np.bincount(e[ok].astype(int),weights=E.has.to_numpy()[ok],minlength=n)
    le+=.5*(nh[:,None]*np.log(f)+(nt-nh)[:,None]*np.log(1-f))   # weight 0.5: the track fraction also depends on time since flash and on the trigger mix
    i=key.reindex(pd.MultiIndex.from_arrays([D['sub'],D.bunch])).to_numpy(); ok=~np.isnan(i); i=i[ok].astype(int); u=(D.x_local.to_numpy(float)[ok]-X0)/L; w=D.x_w.to_numpy(float)[ok]*1000
    r=(w[:,None]-v*u[:,None])/s; pt=(1-P['out'])*np.exp(-.5*r*r)/(s*2.507)+P['out']/60.; lt=np.log(pt); np.add.at(le,i,lt)
    t=b.t.to_numpy(); dt=np.r_[0,np.diff(t)]; a0=np.searchsorted(HT,t); I=np.zeros(n); g=a0[1:]-a0[:-1]; I[1:]=np.where(g>0,(CI[a0[1:]]-CI[a0[:-1]])/np.maximum(g,1),np.nan)
    w5=np.searchsorted(HT,t-60); I=(CI[a0]-CI[w5])/np.maximum(a0-w5,1); ib=np.clip(np.searchsorted(IB,I)-1,0,len(IB)-2); da=np.array(P['k'])[ib]*dt
    nd=np.searchsorted(ST-.5,t)-np.r_[0,np.searchsorted(ST-.5,t)[:-1]]; nd[0]=0; jp=1-np.exp(-P['h']*dt); jp=np.where(nd>0,.97,jp)
    pj=np.exp(-A/12.)+.004; pj/=pj.sum(); pr,al,be,ll=fb(le,da,jp,pj,U)
    g=al*be; g/=g.sum(1,keepdims=True); z=pr*be; z/=z.sum(1,keepdims=True)
    return dict(b=b,g=g,z=z,ll=ll,i=i,u=u,w=w,lt=lt,nt=nt,nh=nh,ib=ib,dt=dt,nd=nd,t=t,I=I,pr=pr,jp=jp,D=D[ok])
def em(P,runs,it=6):
    from scipy.ndimage import gaussian_filter1d as gf
    for q in range(it):
        M=np.arange(0,40.01,.25); H=np.zeros((NU,len(M))); N=np.zeros(NU); NHh=np.zeros(NU); ll=0; SS=np.zeros(NU); SN=np.zeros(NU); v=np.array(P['v']); s=np.array(P['s']); acc=[]
        for r in runs:
            R=run1(r,P)
            if R is None: continue
            ll+=R['ll']; N+=(R['g']*R['nt'][:,None]).sum(0); NHh+=(R['g']*R['nh'][:,None]).sum(0); gg=R['z'][R['i']]   # track weights without the own bunch
            acc.append((gg,R['u'],R['w']))
        G=np.concatenate([a[0] for a in acc]); u=np.concatenate([a[1] for a in acc]); w=np.concatenate([a[2] for a in acc]); vn=[];sn=[]
        for j in range(NU):
            g=G[:,max(j-1,0):j+2].sum(1); k=g>.02; g=g[k];x=u[k];y=w[k]; a=v[j]; b=s[j]
            for _ in range(8):
                rr=y-a*x; wt=g*(1-P['out'])*np.exp(-.5*(rr/b)**2)/(b*2.507); wt=wt/(wt+P['out']/60)*g; wt=np.where(abs(rr)<3*b,wt,0); a=(wt*x*y).sum()/(wt*x*x).sum(); b=max((((wt*(y-a*x)**2).sum()/wt.sum())**.5)*1.02,.6)
            vn.append(a); sn.append(b)
        vn=gf(np.array(vn),1); vn=np.minimum.accumulate(vn); P=dict(P,v=list(vn),s=list(gf(np.array(sn),1)),f=list(gf(np.clip(NHh/np.maximum(N,1),.005,.9),1))); print(q,'ll',round(ll,1),'v',np.round(vn[::5],1),'f',np.round(P['f'][::5],3),flush=True)
    return P
def scan_k(P,runs,cols=range(8)):
    base={r:R for r in runs if (R:=run1(r,P))}; med={r:np.bincount(R['ib'],minlength=8).argmax() for r,R in base.items()}; k=list(P['k'])
    for c in cols:
        rr=[r for r in base if med[r]==c]
        if not rr: continue
        best=None
        for m in (.6,.75,.88,1,1.14,1.33,1.6):
            q=dict(P,k=[x*m if i==c else x for i,x in enumerate(P['k'])]); l=sum(run1(r,q)['ll'] for r in rr); best=max(best,(l,m)) if best else (l,m)
        k[c]=P['k'][c]*best[1]; print('k bin',c,'runs',rr,'x',best[1],'->',round(k[c],3),flush=True)
    s=1/k[6]; return dict(P,k=k)
if __name__=='__main__':
    prep(); K=[k for k in BG if k[0] not in (79,81)]; ev=[k for k in K if k[0]%2==0 and int(k[1][-4:])%2==0]; print('tuning on',len(ev),'even sub-runs of even runs; of',len(K))
    P=em(P0,ev,3); P=scan_k(P,ev); P=em(P,ev,3); P=scan_k(P,ev); P=em(P,ev,3); json.dump(P,open('hmm_params.json','w'))
