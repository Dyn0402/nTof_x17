"""ana.py -- per run and per bunch: PKUP and SILI (6Li(n,t)) against PulseIntensity. -> per_run.csv, bunch.parquet
SILI: alpha and triton peaks found per detector and run; an event counts if 0.75 alpha peak < amp < 1.25 triton peak. Neutron energy with L = 18.9 m."""
import numpy as np,pandas as pd,glob,re,sys
from concurrent.futures import ProcessPoolExecutor
c=299792458.;L=18.9;MN=939.565e6
def tE(E): g=1+E/MN; b=np.sqrt(1-1/g**2); return L/(b*c)*1e9
W=dict(th=(.0105,.1),ep=(.1,1.),ev=(1.,100.),kev=(100.,1e4)); TW={k:(tE(b),tE(a)) for k,(a,b) in W.items()}
def one(f):
    r=int(re.search(r's_(\d+)',f)[1]); z=np.load(f); a=z['a'].astype(float);d=z['d'];b=z['b']; PI=z['P_PulseIntensity'].astype(float); bn=z['P_BunchNumber']
    u,ix=np.unique(bn,return_index=True); tf=z['P_tof'][ix]; ok=np.isin(b,u); a,d,b=a[ok],d[ok],b[ok]; j=np.searchsorted(u,b)
    T=z['t'][ok].astype(float); t0=np.median(z['P_tof'][PI>1e12]) if 'P_tof' in z.files else 0
    pk=[]; G=np.zeros(len(a),bool); fa=[]
    T=T-FL+L/c*1e9
    for k in range(1,5):
        m=(d==k)&(T>1e6)&(a>4000); h,e=np.histogram(a[m],bins=np.arange(4000,30001,100)); x=(e[1:]+e[:-1])/2; h=np.convolve(h,np.ones(3)/3,'same'); p2=x[np.argmax(h)]; lo=(x<.85*p2)&(x>.55*p2)
        if h.max()<20: pk.append((np.nan,np.nan)); continue
        p1=x[lo][np.argmax(h[lo])]
        if h[lo].max()<.2*h.max(): p1=p2/1.47
        pk.append((p1,p2)); q=(d==k)&(a>.75*p1)&(a<1.25*p2); G|=q; fa.append((q&(a<(p1+p2)/2)).sum()/max(q.sum(),1))
    n=len(u); R=pd.DataFrame(dict(run=r,b=u,PI=PI[ix],ps=z['P_psTime'][ix],cls=z['P_PSpulse'][ix],amp=z['P_amp'][ix],area=z['P_area'][ix],fw=z['P_fwhm'][ix]))
    for w,(lo,hi) in TW.items():
        q=G&(T>lo)&(T<hi)
        for k in range(1,5): R[f'{w}{k}']=np.bincount(j[q&(d==k)],minlength=n)
    H=np.array([np.histogram(np.log10(T[G&(d==k)]),bins=np.arange(3.5,7.301,.02))[0] for k in range(1,5)])
    return r,int(np.median(z['P_date'])),pk,fa,z['fs'],R,H
FL=11685.
if __name__=='__main__':
    fs=sorted(glob.glob('red/s_*.npz')); rows=[];B=[];HH={}
    with ProcessPoolExecutor(3) as ex:
        for r,dt,pk,fa,ff,R,H in ex.map(one,fs):
            B.append(R); HH[str(r)]=H; m=R.PI>1e12; P=R.PI[m].sum()/7e12; d=dict(run=r,date=dt,n=int(m.sum()),nzero=int((R.PI<=1e11).sum()),nneg=int((R.PI<0).sum()),nomP=P,ded=float((R.PI[m]>6e12).mean()),fsP=ff[0],fsS=ff[1])
            for k,(p1,p2) in enumerate(pk): d[f'al{k+1}']=p1; d[f'tr{k+1}']=p2
            for k,x in enumerate(fa): d[f'fa{k+1}']=x
            for w in W:
                s=0
                for k in range(1,5): d[f'{w}{k}']=R[f'{w}{k}'][m].sum()/P; s+=R[f'{w}{k}'][m].sum()
                d[w]=s/P; d['e_'+w]=s**.5/P
            for c0,q in(('par',m&(R.PI<6e12)),('ded',m&(R.PI>6e12))):
                if q.sum()>30:
                    x=(R.area/R.PI*1e12)[q]; d['pk_'+c0]=x.median(); d['pkr_'+c0]=1.4826*(x-x.median()).abs().median()/x.median(); x=(R.amp/R.PI*1e12)[q]; d['pa_'+c0]=x.median(); d['PI_'+c0]=R.PI[q].median()/1e12
                    for w in('th','ev'): y=sum(R[f'{w}{k}'][q].sum() for k in range(1,5)); d[f'{w}_{c0}']=y/(R.PI[q].sum()/7e12); d[f'e{w}_{c0}']=y**.5/(R.PI[q].sum()/7e12)
            rows.append(d)
    D=pd.DataFrame(rows).sort_values('run'); D.to_csv('per_run.csv',index=False); pd.concat(B).to_parquet('bunch.parquet'); np.savez('tofh.npz',**HH)
    pd.set_option('display.width',250); print({k:(round(a),round(b)) for k,(a,b) in TW.items()}); print(D[['run','date','n','nzero','nneg','nomP','ded','al1','tr1','tr2','tr3','tr4','fa1','th','ep','ev','kev','e_ev','pk_par','pk_ded','pkr_par','pkr_ded']].round(3).to_string())
