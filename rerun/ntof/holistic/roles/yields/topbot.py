"""topbot.py -- height of the wall hit, ln(top/bottom), and group shares of emulated triggers by time since flash (pulses of role trigger)"""
from lib import *; import pandas as pd
fs=[f for f in sorted(glob.glob(D+'../trigger/pulses/*.parquet')) if 'bunches' not in f][:16]; R=[]
for f in fs:
    d=pd.read_parquet(f); d=d[d.t_ns>2e6]
    for a in range(4):
        W=d[d.det==a]; S=d[(d.det==a+4)&(d.mV>=PT[a])]; kw=W.bunch.values*1e9+W.t_ns.values; o=np.argsort(kw); kw=kw[o]; dn=W.detn.values[o]; mv=W.mV.values[o]
        ks=np.sort(S.bunch.values*1e9+S.t_ns.values); 
        for g in range(4):
            i1=dn==2*g+1; i2=dn==2*g+2; k1,m1,k2,m2=kw[i1],mv[i1],kw[i2],mv[i2]
            j=np.clip(np.searchsorted(k2,k1),1,len(k2)-1); j=np.where(abs(k2[j]-k1)<abs(k2[j-1]-k1),j,j-1); ok=(abs(k2[j]-k1)<30)&(m1+m2[j]>=WT[a]); x,l,s=k1[ok],np.log(m1/m2[j])[ok],(m1+m2[j])[ok]
            c=np.array([22,17,20,18])[a]*0+DT[a] if 'DT' in globals() else 33.
            q=np.clip(np.searchsorted(ks,x+c-40),0,len(ks)-1); z=np.abs(ks[q]-x-c)<40; R.append(pd.DataFrame(dict(a=a,g=g,t=(x[z]%1e9)/1e6,l=(-l if a==3 else l)[z],s=s[z])))
R=pd.concat(R); R.to_parquet(D+'topbot.parquet'); TW=[(2,3),(3,5),(5,8),(8,12),(12,16),(16,22),(25,40),(40,79)]
for a in range(4):
    for lo,hi in TW:
        q=R[(R.a==a)&(R.t>=lo)&(R.t<hi)]; m0=[R[(R.a==a)&(R.g==g)&(R.t>=40)].l.median() for g in range(4)]; y=q.l-np.array(m0)[q.g.values]; p=np.percentile(y,[16,50,84]); print(ARM[a],lo,hi,len(q),'median ln(top/bot) rel. late %.3f+-%.3f half-width %.3f'%(p[1],1.25*(p[2]-p[0])/2/len(q)**.5,(p[2]-p[0])/2),'group share',np.round(np.bincount(q.g,minlength=4)/len(q),3),'share>1.6x median(late) %.3f'%(q.s>1.6*R[(R.a==a)&(R.t>=40)].s.median()).mean())
