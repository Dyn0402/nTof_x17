"""recov.py -- recovery time of each channel, T_c x g_b (channel x pulse), from the state in every trigger 1.5-40 ms after the flash.
P(works at t) = eps + (1-2 eps) L( ln(t / (T_c g_b)) / S ), logistic L, S fitted per view; maximum likelihood on a grid, alternating channels and pulses; mean ln g_b of pulses fixed by 5e12 protons afterwards.
-> recov_ch.parquet (key, feu, ch, lnT, err), recov_pulse.parquet (key, feu, bunch, I, lng, err, n)"""
import numpy as np,pandas as pd,sys,time
from statelib import *
G=np.linspace(np.log(.8),np.log(45),162); EPS=.01
def lg(x): return EPS+(1-2*EPS)/(1+np.exp(-np.clip(x,-40,40)))
def grid(lt,off,Y,S):
    """max over G of the log likelihood of columns of Y (n x m); model ln t - off - G"""
    P=lg((lt[:,None]-off[:,None]-G[None])/S); a=np.log(P).astype(np.float32); b=np.log(1-P).astype(np.float32); LL=a.T@Y+b.T@(1-Y); return LL
def peak(LL):
    k=LL.argmax(0); m=np.arange(LL.shape[1]); k2=np.clip(k,1,len(G)-2); y0,y1,y2=LL[k2-1,m],LL[k2,m],LL[k2+1,m]; c=y0-2*y1+y2; d=np.where(c<0,.5*(y0-y2)/np.where(c<0,c,-1),0); h=G[1]-G[0]; return G[k2]+np.clip(d,-1,1)*h, h/np.sqrt(np.maximum(-c,1e-3)), LL.max(0)
def fit(z,name='W',it=4,cls='ded'):
    m=np.flatnonzero(z['ok']&(z['ms']>1.5)&(z['ms']<40)&((z['I']>=600)==(cls=='ded'))); lt=np.log(z['ms'][m]).astype(np.float32); Y=z[name][m].astype(np.float32); live=~z['dead']; bu,bi=np.unique(z['bunch'][m],return_inverse=True); g=np.zeros(len(bu)); S=.12; I=np.array([z['I'][m][bi==i][0] for i in range(len(bu))]); g=0.*I
    for k in range(it):
        T,eT,_=peak(grid(lt,g[bi],Y,S)); tot=0; eg=np.zeros(len(bu)); D=lt[:,None]; 
        use=live&(T>np.log(1.8))&(T<np.log(35)); u3=np.flatnonzero(use)[::3]; Tu=T[u3].astype(np.float32); Yu=Y[:,u3]
        # pulses: data of one pulse, unknown g
        gg=np.linspace(-1.2,1.2,97,dtype=np.float32)
        for i in range(len(bu)):
            q=bi==i; x=(lt[q][:,None]-Tu[None]); L=np.array([ (lambda P,y: (y*np.log(P)+(1-y)*np.log(1-P)).sum())(lg((x-v)/S),Yu[q]) for v in gg]); j=np.clip(L.argmax(),1,95); c=L[j-1]-2*L[j]+L[j+1]; g[i]=gg[j]+(.5*(L[j-1]-L[j+1])/c if c<0 else 0)*(gg[1]-gg[0]); eg[i]=(gg[1]-gg[0])/np.sqrt(max(-c,1e-3))
        g-=np.median(g); X=lt[:,None]-Tu[None]-g[bi][:,None]; Ls=[(s,(Yu*np.log(lg(X/s))+(1-Yu)*np.log(1-lg(X/s))).sum()) for s in np.geomspace(.02,.4,14)]; S=max(Ls,key=lambda v:v[1])[0]
    T,eT,_=peak(grid(lt,g[bi],Y,S)); return dict(T=T,eT=eT,live=live,bunch=bu,I=I,g=g,eg=eg,n=np.bincount(bi),S=S,frac_bad=float((np.abs(Yu-(X>0))[np.abs(X)>.3]).mean()))
if __name__=='__main__':
    from multiprocessing import Pool
    def job(a):
        k,f=a; z=load(lite=True,f=f'state/{k}_{f}.npz'); return k,f,{c:fit(z,cls=c) for c in ('ded','par') if ((z['I']>=600)==(c=='ded'))[z['ok']].sum()>300}
    todo=[(k,f) for k in keys() for f in (3,4,7,8,1,2) if os.path.exists(f'state/{k}_{f}.npz')]; A=[];B=[]
    with Pool(2) as p:
        for k,f,R in p.imap_unordered(job,todo):
            for c,r in R.items():
                A.append(pd.DataFrame(dict(key=k,feu=f,cls=c,ch=np.arange(512),lnT=r['T'],err=r['eT'],live=r['live'],S=r['S']))); B.append(pd.DataFrame(dict(key=k,feu=f,cls=c,bunch=r['bunch'],I=r['I'],lng=r['g'],err=r['eg'],n=r['n']))); print(k,f,c,'S',round(r['S'],3),'far wrong',round(r['frac_bad'],4),'pulses',len(r['bunch']),'T10/50/90',np.exp(np.percentile(r['T'][r['live']],[10,50,90])).round(1),'sd g',r['g'].std().round(3),flush=True)
    pd.concat(A).to_parquet('recov_ch.parquet'); pd.concat(B).to_parquet('recov_pulse.parquet')
