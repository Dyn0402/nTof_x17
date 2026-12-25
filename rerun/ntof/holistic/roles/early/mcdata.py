"""mcdata.py -- absolute plastic singles per nominal pulse, 1.0-20.3 ms, sum of 8 bars: data (12B and constant part removed with 32-79 ms) against Geant4 (1 meV-2 eV, bound H, no hall) for 3He, no target, B4C -> mcdata.csv, simvol.csv"""
from times import *; import pandas as pd
rng=np.random.default_rng(1); EB=np.array([.35,.5,.75,1,1.25,1.5,1.75,2,2.25,2.5,3,3.5,4,5,6,7,8.]); smear=lambda x:x*(1+.06*rng.standard_normal(x.shape)/np.sqrt(np.maximum(x,.05)))
def sim(tag,n):
    d=pd.concat([pd.read_csv(f,header=None,names=['arm','g0','g1','g2','g3','p0','p1','E','t','vol','proc','first']) for f in sorted(glob.glob(D+f'sim/{tag}_*_nsingles.csv'))],ignore_index=True); d.loc[:,['g0','g1','g2','g3','p0','p1']]=smear(d[['g0','g1','g2','g3','p0','p1']].to_numpy()); d['w']=5.33e6/n; return d
SIM=dict(s3he=9e6,snone=5e6,sb4c=3e6); MC={k:sim(k,n) for k,n in SIM.items()}
if __name__=='__main__':
    X={c:load(r) for c,r in G.items() if c in('none','B4C','3He','3He prod')}; g=gains(X,X['3He prod'],list(MV),MV)
    P,H,Q,TE,AE=X['3He prod']; i,j,l,m_=[np.searchsorted(TE,x) for x in(.99,19.9,31.9,63.)]; t0,t1,t2,t3=TE[[i,j,l,m_]]; print('windows',t0,t1,t2,t3); sc=(np.exp(-t0/29.14)-np.exp(-t1/29.14))/(np.exp(-t2/29.14)-np.exp(-t3/29.14))
    late=sum(np.diff(cum(H[k][:,l:m_].sum((0,1)),AE/MV[k],EB)) for k in MV)/Q.sum()*sc; F=dict(none=.154,B4C=.314,**{'3He':.9,'3He prod':1}); O={'MeV':EB[:-1]}
    for c,(P,H,Q,TE,AE) in X.items():
        O[c]=sum(np.diff(cum(H[k][:,i:j].sum((0,1)),AE/(MV[k]*g[c,k][1]*float(os.environ.get('SC',1))),EB)) for k in MV)/Q.sum()-F[c]*late
    for k,d in MC.items():
        q=d[(d.t>=t0)&(d.t<t1)]; h=sum(np.histogram(q[b],EB)[0] for b in('p0','p1')); O[k]=h*d.w[0]; O['e_'+k]=h**.5*d.w[0]
    O=pd.DataFrame(O); O['r3He']=O['3He']/O.s3he; O['e_r']=O.r3He*O.e_s3he/O.s3he; O['rnone']=O.none/O.snone; O['rB4C']=O.B4C/O.sb4c; O.to_csv(D+'mcdata.csv',index=False); pd.set_option('display.width',250); print(O.round(2).to_string())
    f=lambda c,a,b:O[(O.MeV>=a)&(O.MeV<b)][c].sum()
    for lab,a,b in(('1-1.75 MeV',1,1.75),('3-7',3,7)): print(lab,{c:round(f(c,a,b),1) for c in('3He','s3he','none','snone','B4C','sb4c')})
    d=MC['s3he']; q=d[(d.t>=t0)&(d.t<t1)]; pm=q[['p0','p1']].max(axis=1); V=q.vol.str.replace(r'^Mech_(.*)_\d+',r'Mech_\1',regex=True).str.replace(r'^PCB.*','PCB',regex=True); w=d.w[0]
    T=pd.DataFrame(dict(H=((pm>1)&(pm<1.75)).groupby(V).sum()*w,hard=((pm>3)&(pm<7)).groupby(V).sum()*w)); gm=q[['g0','g1','g2','g3']].max(axis=1); a=q.arm.to_numpy(); from importlib import import_module
    tr=(gm>.3)&(pm>float(os.environ.get('PT','2.4'))); T['trig']=tr.groupby(V).sum()*w; T.sort_values('hard',ascending=False).round(1).to_csv(D+'simvol.csv'); print(T.sort_values('hard',ascending=False).round(1).head(16).to_string()); print('sum',T.sum().round(1).to_dict())
