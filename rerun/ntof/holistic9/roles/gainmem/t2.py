from model import *
import json
E2=pd.read_parquet('env2.parquet'); E['He']=E2.He
C=['P','Tm2','He']; rng=np.random.default_rng(2)
def bfit(q,M,nb=150):
    c,x,n=fit(q,M,False); bl=(q.u//21600).astype(int).values; ub=np.unique(bl); w=1/q.e.values; bs=[]
    for _ in range(nb):
        cnt=pd.Series(rng.choice(ub,len(ub))).value_counts(); ww=w*np.sqrt(pd.Series(bl).map(cnt).fillna(0).values); bs.append(np.linalg.lstsq(M*ww[:,None],q.r.values*ww,rcond=None)[0])
    return c,x,np.array(bs).std(0)
print('1) tau scan with 6 h-block errors, one filter; total amplitude for mean beam 1.8e12/s... ')
for smp in('off','on'):
    for a in 'ACD':
        q=get(smp,a); s=[]
        for k in TA: c,x,_=fit(q,X(q,C,[k],a),False); s.append(x)
        s=np.array(s); f=s.min()/len(q); ok=[t for t,z in zip(TA,s) if z<s.min()+4*max(f,1)]; k=TA[int(s.argmin())]
        c,x,e=bfit(q,X(q,C,[k],a)); print(smp,a,'tau best',k,'2 sigma',ok[0],'-',ok[-1],f'chi2 {x:.0f}/{len(q)} A {c[-1]:.3f}+-{e[-1]:.3f} P {c[1]:.4f}+-{e[1]:.4f} Tm {c[2]:.3f}+-{e[2]:.3f} He {c[3]:.3f}+-{e[3]:.3f}')
print('2) same shape both: M = f*D(.5h)+(1-f)*D(T); amplitude off, on')
for a in 'ACD':
    best=[]
    for f in (0,.2,.35,.5,.65):
        for T in (2,3,4,6,8,12):
            tot=0; am=[]
            for smp in('off','on'):
                q=get(smp,a); d=f*D[.5]+(1-f)*D[T]; M=np.c_[X(q,C,[],a),-np.interp(q.u,U,d)]; c,x,_=fit(q,M,False); tot+=x; am.append(c[-1])
            best.append((tot,f,T,am))
    best.sort(key=lambda z:z[0]); tot,f,T,am=best[0]; d=f*D[.5]+(1-f)*D[T]; o=[]
    for smp in('off','on'):
        q=get(smp,a); c,x,e=bfit(q,np.c_[X(q,C,[],a),-np.interp(q.u,U,d)]); o.append(f'{smp} {c[-1]:.3f}+-{e[-1]:.3f}')
    print(a,'best f',f,'T',T,'chi2',round(tot),o,'next',[(round(b[0]),b[1],b[2]) for b in best[1:4]])
print('3) by quantile, shape f=.35,T=4'); d=.35*D[.5]+.65*D[4]
for smp in('off','on'):
    for a in 'ACD':
        q=get(smp,a); o=[]
        for c_ in ('0.16','0.25','0.5','0.75','0.84'):
            z=q.copy(); z['r']=z[c_]; c,x,e=bfit(z,np.c_[X(z,C,[],a),-np.interp(z.u,U,d)],80); o.append('%.3f+-%.3f'%(c[-1],e[-1]))
        print(smp,a,o)
print('4) rivals in beam-off: add 24 h harmonics, and hours since HV on')
hv=np.array([1785151610-0]) 
for a in 'ACD':
    q=get('off',a); M0=X(q,C,[],a); dd=-np.interp(q.u,U,d); w=2*np.pi*((q.u+7200)%86400)/86400; h=np.c_[np.sin(w),np.cos(w)]
    st=q.u.values-7200*0; HV=np.array(pd.to_datetime(['2026-07-27 11:28','2026-07-27 14:23','2026-07-28 13:09','2026-07-30 11:49','2026-08-04 09:24','2026-08-06 14:51','2026-08-09 19:55']).values.astype('datetime64[s]').astype(float))-7200
    i=np.searchsorted(HV,q.u.values)-1; th=np.where(i>=0,(q.u.values-HV[np.clip(i,0,None)])/3600,99); f=lambda M:round(fit(q,M,False)[1])
    hvb=min((f(np.c_[M0,np.exp(-th/k)]),k) for k in (.5,1,2,4,8)); print(a,'env',f(M0),'+24h',f(np.c_[M0,h]),'+HV ramp',hvb,'+dose',f(np.c_[M0,dd]),'dose+24h',f(np.c_[M0,dd,h]),'dose+HV',min(f(np.c_[M0,dd,np.exp(-th/k)]) for k in(.5,1,2,4,8)),' placebo: pulses shifted by 24..120 h', [f(np.c_[M0,-np.interp(q.u-s*3600,U,d)]) for s in(-72,-48,-24,24,48,72)])
