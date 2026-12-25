"""Energy-time plane from the emulated triggers of the full n_TOF trees (trg2, runs >= 224583), no DREAM.  12B template = data >= 40 ms minus cosmics, scaled in time by exp(-t/29.14).  Remainder = captures.  Spectra per 7e12 p."""
from lib import *
import os,sys
R=pd.read_csv('b12_response.csv').set_index(['arm','bar']); f=R.f.unstack().to_numpy(); q=R.c.unstack().to_numpy(); TAU=29.14
def cal(d):
    a=d.arm.to_numpy(); G=d[[f'g{i}' for i in range(4)]].to_numpy() if 'g0' in d else None
    if G is not None:
        d['Wm']=(G.max(1)/W[a]).astype('f4'); d['hw']=(G.max(1)>=WT[a])&(d[['p1','p2']].to_numpy()>=PT[a][:,None]).any(1); x=d[['p1','p2']].to_numpy()/K[a]
        d['ng']=(G/W[a][:,None]>=.285).sum(1)
    else: x=d[['P1','P2']].to_numpy()
    e=x/np.maximum(f[a]-q[a]*x,.2); d['P']=e.max(1); d['bar']=e.argmax(1)+1; return d
def load(lo=224583,hi=224720,ctl=0):
    O=[];B=[]
    for F in sorted(glob.glob('trg2/22????.parquet')):
        r=int(F[-14:-8]); 
        if not lo<=r<=hi: continue
        b=pd.read_parquet(F.replace('.parquet','_b.parquet'))
        if b.q.mean()<1e12: continue
        d=pd.read_parquet(F); d=d[(d.ctl==ctl)]; d=cal(d); O.append(d[d.hw&(d.P>=3.3)&(d.Wm>=.32)]); B.append(b)
    return pd.concat(O,ignore_index=True),pd.concat(B,ignore_index=True)
def cosm():
    c=data(OFF); c['Wm']=c[['E0','E1','E2','E3']].max(axis=1); c['ng']=(c[['E0','E1','E2','E3']]>=.285).sum(axis=1); c=cal(c); return c[c.hw&(c.P>=3.3)&(c.Wm>=.32)],len(pulses(OFF))*80.  # ms
if __name__=='__main__':
    D,B=load(); NP=B.q.sum()/7e12; nb=len(B); c,Tc=cosm(); print('runs',B.groupby('run').size().to_dict(),'nominal pulses',NP); e=np.r_[np.arange(3.3,7.1,.4),7.3,7.7,8.2,9,10,11,13.4,16,25]; TB=[1.5,3,5,8,12,16,20,25,40,79]
    for a in range(4):
        x=D[D.arm==a]; kc=np.histogram(c.P[c.arm==a],e)[0]/Tc; L=np.histogram(x.P[x.t>=40],e)[0]-kc*39*nb; I40=TAU*(np.exp(-40/TAU)-np.exp(-79/TAU)); print(ARM[a],'12B triggers/pulse (P>3.3, all t) %.1f'%(L.sum()/I40*TAU/NP)); print('   E',e.round(1))
        for lo,hi in zip(TB[:-1],TB[1:]):
            h=np.histogram(x.P[(x.t>=lo)&(x.t<hi)],e)[0]; b12=L*TAU*(np.exp(-lo/TAU)-np.exp(-hi/TAU))/I40; cs=kc*(hi-lo)*nb; r=h-b12-cs; er=np.sqrt(h+cs); 
            print(f'  {lo}-{hi} ms per pulse',(r/NP).round(3),'>7.7: %.3f+-%.3f'%(r[e[:-1]>=7.69].sum()/NP,np.sqrt((er[e[:-1]>=7.69]**2).sum())/NP),'>8.2 %.3f%% of capt'%(100*r[e[:-1]>=8.19].sum()/r.sum()),'>13.4: %.4f+-%.4f'%(r[-2:].sum()/NP,np.sqrt((er[-2:]**2).sum())/NP))
