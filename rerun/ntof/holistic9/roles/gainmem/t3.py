from model import *
from functools import lru_cache
from math import exp
E2=pd.read_parquet('env2.parquet'); E['He']=E2.He; C=['P','Tm2','He']
P=pd.read_parquet('pulses.parquet').unix_ts.values
r=pd.read_parquet('r.parquet',columns=['arm','smp','u','r']); B={'A':(-.0065,.01,.03),'C':(-.0065,.02,.018),'D':(-.006,.0,.035)}
for a in 'ACD':
    k=(r.arm==a).values; b=B[a]; r.loc[k,'r']-=sum(c*np.interp(r.u.values[k],U,E[n].values) for c,n in zip(b,C))
g=np.diff(P); print('12B electrons around pauses (env corrected): level in the last 2 h before, then after the restart 0-10, 10-30 min, .5-1, 1-2, 2-4, 4-8 h; muons first and last hour')
for j in np.where((g>1.3*3600)&(P[:-1]>1.78513e9))[0]:
    s,e=P[j],P[j+1]; print(pd.to_datetime(s+7200,unit='s').strftime('%d %b %H:%M'),f'{(e-s)/3600:.1f} h')
    for a in 'ACD':
        o=r[(r.arm==a)&(r.smp=='on')]; f=r[(r.arm==a)&(r.smp=='off')]; m=lambda d,x,y:(lambda z:'%+.3f(%.0f)'%(z.median(),560/np.sqrt(len(z))) if len(z)>40 else '  --  ')(d.r[(d.u>=x)&(d.u<y)])
        print('  ',a,m(o,s-7200,s+5),'|',*[m(o,e+x*3600-5,e+y*3600) for x,y in((0,.167),(.167,.5),(.5,1),(1,2),(2,4),(4,8))],'| mu',m(f,s,s+3600),m(f,max(s,e-3600),e))
@lru_cache(None)
def sat(k,T,dt=1/60.):
    q=0.; I=E.I.values.tolist(); o=np.empty(len(I))
    for i in range(len(I)):
        R=k*I[i]+1/T; qs=k*I[i]/R; q=qs+(q-qs)*exp(-R*dt); o[i]=q
    return o
print('saturating model, common amplitude for on and off, own offsets')
I=E.I.values; out={}
for a in 'ACD':
    A,Bq=get('off',a),get('on',a); q=pd.concat([A,Bq]); XA,XB=X(A,C,[],a),X(Bq,C,[],a); M=np.zeros((len(q),5)); M[:len(A),0]=1;M[len(A):,1]=1; M[:,2:]=np.r_[XA[:,1:],XB[:,1:]]; best=[]; n=len(A)
    ref=fit(q,M,False)[1]
    for k in (.03,.1,.2,.4,.7,1,1.5,2.5,4,7,12):
        for T in (1,2,3,4,6,8,12,16,24,40):
            s=np.interp(q.u,U,sat(k,T)); c,x,_=fit(q,np.c_[M,-s],False); c2,x2,_=fit(q,np.c_[M,-s*(np.arange(len(q))<n),-s*(np.arange(len(q))>=n)],False); best.append((x,k,T,c[-1],x2,c2[-2],c2[-1],c))
    best.sort(key=lambda z:z[0]); print(a,'no dose',round(ref),'best',[tuple(np.round(b[:7],3)) for b in best[:3]],'env',np.round(best[0][7],4)); b=min(best,key=lambda z:z[4]); print('   free on/off:',tuple(np.round(b[:7],3)))
    out[a]=best[0]
