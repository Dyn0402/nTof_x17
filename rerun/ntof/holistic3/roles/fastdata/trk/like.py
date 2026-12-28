"""like.py -- height (y) and horizontal place (x) of the source from single tracks: for each track at strip position v the tan is s (src - v)/L + Gauss(sig), fraction f, else flat in tan. Normalised over the allowed range .1<|tan|<1 at given v, so occupancy and dead strips cannot pull. Scan of src from -330 to 150 mm.
Test: 3He run_79 subsamples of the same size (also shifted by hand). Edge strips (|v|>172) left out. -> like.csv, scan_*.npy"""
from cross import *
from scipy.special import erf
from scipy.optimize import minimize
LO,HI=.10,1.0; GR=np.arange(-330,151,5.); TS=dict(y=0,x=0)
def dat(d,vw):
    s=sel(d,vw); v=s[f'{vw}_local'].to_numpy(); t=s[f'tan{vw}'].to_numpy(); m=np.isfinite(v)&(np.abs(v)<172)&(np.abs(t)>LO)&(np.abs(t)<HI); return v[m],t[m]
def nll(p,v,t,src):
    f=1/(1+np.exp(-p[0])); sig=np.exp(p[1]); s=p[2]; mu=-(src-v)*s/L; G_=lambda a,b:.5*(erf((b-mu)/sig/2**.5)-erf((a-mu)/sig/2**.5)); Z=G_(-HI,-LO)+G_(LO,HI)+1e-6
    pb=np.exp(-.5*((t-mu)/sig)**2)/sig/2.5066/np.maximum(Z,.02); w=f*np.minimum(1,Z/.3); return -np.log(w*pb+(1-w)/(2*(HI-LO))).sum()+.5*((s-SC)/.06)**2+.5*((p[1]-np.log(SG))/.25)**2
def scan(v,t,gr=GR):
    o=[]; p=np.array([0.,np.log(SG),SC])
    for g in gr: r=minimize(nll,p,args=(v,t,g),method='Nelder-Mead',options=dict(maxiter=120,xatol=.01,fatol=.02)); o.append(r.fun); p=np.array([np.clip(r.x[0],-3,3),r.x[1],r.x[2]])
    return np.array(o)
def summ(o,gr=GR):
    P=np.exp(-(o-o.min())); P/=P.sum(); c=np.cumsum(P); return gr[o.argmin()],*[np.interp(q,c,gr) for q in(.025,.16,.5,.84,.975)]
SC,SG=.92,.18
def signcheck(d,vw):  # sign so that t = -(src-v) s/L ... found from the control
    v,t=dat(d,vw); return np.polyfit(v,t,1)[0]
if __name__=='__main__':
    R=[]; rng=np.random.default_rng(8)
    for arm in 'AC':
        c=prep(pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f'/media/ucla/work/ntof_pass2/stage2/run_79/stat090_0000/{arm}/*_{arm}.parquet'))]),arm); fs=[f for f in glob.glob(f'outg/*_{arm}.parquet')]; b=prep(pd.concat([pd.read_parquet(f) for f in fs]),arm) if fs else None; tr=TR[f'mx17_{arm}']; g2=lambda a,vw:(tr.local_to_global(np.array([0.]),np.array([a]),np.array([0.]))[0][1] if vw=='y' else tr.local_to_global(np.array([a]),np.array([0.]),np.array([0.]))[0][0])
        for vw in 'yx':
            v,t=dat(c,vw); print(arm,vw,'control slope dt/dv*L',signcheck(c,vw)*L); N=len(dat(b,vw)[0]) if fs else 150; 
            for sh in(0,0,0,-70,-70,-200) if vw=='y' else(0,0,0,0):
                i=rng.choice(len(v),min(N,len(v)),replace=False) if sh==0 else rng.choice(np.where(np.abs(v+sh)<172)[0],N,replace=False); q=summ(scan(v[i]+sh,t[i])); R.append(dict(arm=arm,view=vw,sample=f'3He shift {sh}',n=N,best=g2(q[0],vw),med=g2(q[3],vw),lo=g2(q[2],vw),hi=g2(q[4],vw),lo95=g2(q[1],vw),hi95=g2(q[5],vw)))
            if fs: v,t=dat(b,vw); o=scan(v,t); np.save(f'scan_{arm}{vw}.npy',np.stack([[g2(x,vw) for x in GR],o])); q=summ(o); R.append(dict(arm=arm,view=vw,sample='B4C',n=len(v),best=g2(q[0],vw),med=g2(q[3],vw),lo=g2(q[2],vw),hi=g2(q[4],vw),lo95=g2(q[1],vw),hi95=g2(q[5],vw)))
    R=pd.DataFrame(R); R.to_csv('like.csv',index=False); print(R.round(1).to_string())
