"""spec2.py -- end point of the late electrons (>= 40 ms), all bars together, wide scan 6-18 MeV; scale of each bar free within +-3 % (escale's error, sources + captures + muons). Q < 13.37: reweighted allowed shape; Q > 13.37: beta energy T stretched to T Q/Q0 and the extra energy added to the deposit ('stretch'), compared with reweighting below Q0. -> spec2.csv, spec2_scan.npz"""
from spec12b import *
Tk=S.ke.to_numpy(); Pp=S.P.to_numpy(); bar=S.arm.to_numpy()*2+S.bar.to_numpy()-1; gb=[bar==b for b in bi]; plg=[]
for b in bi: plg.append(PL.P.to_numpy()[(PL.bar.to_numpy()-1)==b%2])
def mod(b,s,Q,how,fp=.14):
    m=gb[b]
    if how=='rew': h=np.histogram(Pp[m]*s,EE,weights=np.where(Tk[m]<Q,(Q-Tk[m])**2/np.maximum(Q0-Tk[m],.02)**2,0))[0]
    else: h=np.histogram(np.maximum(Pp[m]+Tk[m]*(Q/Q0-1),0)*s,EE)[0].astype(float)
    g=np.histogram(plg[b]*s,EE)[0].astype(float); return h/h[ie].sum()*(1-fp)+g/g[ie].sum()*fp
def scan(how,QG,ps=.03,sys=.02,fp=.14,ie_=ie,Y=None):
    ss=np.arange(.88,1.1201,.01); T=np.zeros((8,len(QG))); SB=T.copy()
    for b in bi:
        y=(NET if Y is None else Y)[b][ie_]; v=VAR[b][ie_]+(sys*y)**2
        for i,Q in enumerate(QG):
            c=[]
            for s in ss: m=mod(b,s,Q,how,fp)[ie_]; N=(y*m/v).sum()/(m*m/v).sum(); c.append(((y-N*m)**2/v).sum()+((s-1)/ps)**2)
            T[b,i]=min(c); SB[b,i]=ss[int(np.argmin(c))]
    return T,SB
def best(Q,c,n):
    i=int(np.clip(c.argmin(),2,len(Q)-3)); p=np.polyfit(Q[i-2:i+3],c[i-2:i+3],2); return -p[1]/2/p[0],p[0]**-.5*max(1,(c.min()/n)**.5),c.min()
if __name__=='__main__':
    lo=np.arange(6.,13.51,.5); hi=np.arange(11.,18.01,.5); n=len(ie)*8-9; rows=[]
    R1,S1=scan('rew',lo); R2,S2=scan('str',hi); a,b_=R1.sum(0),R2.sum(0); print('reweight',dict(zip(lo,a.round(0)))); print('stretch ',dict(zip(hi,b_.round(0))))
    rows.append(('stretch, all bars, scale +-3 %',)+best(hi,b_,n)); 
    for ps in(.001,.02,.05): rows.append((f'stretch, scale +-{ps*100:g} %',)+best(hi,scan('str',hi,ps=ps)[0].sum(0),n))
    for fp in(0.,.25): rows.append((f'stretch, plastic-born share {fp}',)+best(hi,scan('str',hi,fp=fp)[0].sum(0),n))
    j6=np.arange(6,12); rows.append(('stretch, 7-12 MeV only',)+best(hi,scan('str',hi,ie_=np.arange(5,12))[0].sum(0),7*8-9))
    keep=[0,1,3,4,5]; print('per bar, stretch',[tuple(np.round(best(hi,R2[b],10),2)) for b in bi],'scales at 13.5',S2[:,5].round(2))
    D_=pd.DataFrame(rows,columns=['fit','Q','err','chi2']); D_['ndf']=n; D_.to_csv('spec2.csv',index=False); print(D_.round(2).to_string())
    hb=(EE[:-1]>=8.5)&(EE[1:]<=13); print('events 8.5-13 MeV above cosmics',NET[:,hb].sum().round(0),'+-',VAR[:,hb].sum()**.5,' 7.5-8.5:',NET[:,(EE[:-1]>=7.5)&(EE[1:]<=8.5)].sum().round(0))
    np.savez('spec2_scan.npz',lo=lo,hi=hi,R1=R1,R2=R2,S2=S2,NET=NET,VAR=VAR,M=np.array([mod(b,S2[b,5],Q0,'str') for b in bi]),M10=np.array([mod(b,S1[b,9],10.42,'rew') for b in bi]),EE=EE)
