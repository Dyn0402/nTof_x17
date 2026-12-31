exec(open('t4.py').read().split("if __name__")[0]); O=json.load(open('fit.json'))
q=pd.read_parquet('../scout9/tr.parquet',columns=['run','arm','t_wall','p0_x','p0_y','p0_z','d_x','d_y','d_z','t_since_flash_ns','intensity_e10']); q['arm']=q.arm.astype(str); q['run']=q.run.astype(str)
import sys
if len(sys.argv)>1: q=q[~q.run.isin(['run_79','run_81'])]
q=q[(q.t_since_flash_ns>26e6)&q.arm.isin(list('ACD'))]; q['u']=q.t_wall-7200; ac=q.arm!='D'; zs,xs=-9.5,-14.8
q['v']=np.where(ac,q.p0_x-q.d_x/q.d_z*(q.p0_z-zs),q.p0_z-q.d_z/q.d_x*(q.p0_x-xs)); q['y']=np.where(ac,q.p0_y-q.d_y/q.d_z*(q.p0_z-zs),q.p0_y-q.d_y/q.d_x*(q.p0_x-xs)); q=q[(q.y+34).abs()<80]; q['w']=np.where(q.arm!='D',q.p0_x,q.p0_z)
out={}; tests=0
def summ(g):
    m,n,s=g.mean(),g.size(),g.std(); e=s/np.sqrt(n); return m,e,n
def exc(m,e):
    w=1/e**2; mu=(m*w).sum()/w.sum(); c=((m-mu)**2*w).sum(); f=lambda t:(((m-(m/(e**2+t*t)).sum()/(1/(e**2+t*t)).sum())**2/(e**2+t*t)).sum()-(len(m)-1)); 
    lo,hi=0,3.
    if f(0)<=0: s=0.
    else:
        for _ in range(50): md=(lo+hi)/2; lo,hi=(md,hi) if f(md)>0 else (lo,md)
        s=lo
    nd=len(m)-1; up=None
    from scipy.stats import chi2 as X2
    g=lambda t:(((m-(m/(e**2+t*t)).sum()/(1/(e**2+t*t)).sum())**2/(e**2+t*t)).sum()); t=np.linspace(0,1.5,1501); v=np.array([g(z) for z in t]); up=t[np.argmax(v<X2.ppf(.05,nd))]
    return mu,c,nd,s,up
for a in 'ACD':
    d=q[q.arm==a].copy(); c=d.v.median()
    for _ in range(4): c=d.v[(d.v-c).abs()<40].mean()
    d=d[(d.v-c).abs()<40]; cell=(d.w//10); b0=d.v-cell.map(d.v.groupby(cell).mean())   # removes changes of acceptance over the chamber
    d['r']=b0; o=O[a]; d['M']=np.interp(d.u,U,-o['c'][-1]*S(o['k'],o['T'])); res={}
    for nm,key in (('run',d.run),('6 h',(d.u//21600)),('24 h',(d.u//86400))):
        for est in ('v','r'):
            m,e,n=summ(d[est].groupby(key)); k=n>1500; mu,c2,nd,s,up=exc(m[k],e[k]); print(a,nm,'plain mean' if est=='v' else 'within 10 mm columns',f'chi2 {c2:.0f}/{nd} excess {s:.3f} mm, < {up:.3f} (95 %)'); res[nm+' '+est]=[c2,nd,s,up]
    D,p=d[d.intensity_e10>600],d[d.intensity_e10<600]; dp=[(D[x].mean()-p[x].mean(),np.hypot(D[x].std()/len(D)**.5,p[x].std()/len(p)**.5)) for x in 'vr']; h=((d.u+7200)%86400)//3600; dy=(h>=8)&(h<20); dn=[(d[x][dy].mean()-d[x][~dy].mean(),np.hypot(d[x][dy].std()/dy.sum()**.5,d[x][~dy].std()/(~dy).sum()**.5)) for x in 'vr']
    sl=np.polyfit(d.M-d.M.mean(),d.r,1,cov=True); tr=np.polyfit((d.u-d.u.mean())/86400,d.r,1,cov=True); print(a,'centre %.2f'%c,'ded-par',np.round(dp,3).tolist(),'day-night',np.round(dn,3).tolist(),'d r/d lnG %.2f+-%.2f mm'%(sl[0][0],sl[1][0,0]**.5),'trend %.4f+-%.4f mm/day'%(tr[0][0],tr[1][0,0]**.5))
    m,e,n=summ(d.r.groupby(d.run)); t=d.u.groupby(d.run).mean(); out[a]=dict(res=res,centre=c,ded=dp,day=dn,slope=[sl[0][0],sl[1][0,0]**.5],trend=[tr[0][0],tr[1][0,0]**.5],run=m.index.tolist(),t=t.tolist(),m=m.tolist(),e=e.tolist(),n=n.tolist(),M=d.M.groupby(d.run).mean().tolist())
A,Cc=out['A'],out['C']; ma=pd.Series(A['m'],A['run']);mc=pd.Series(Cc['m'],Cc['run']); k=pd.Series(A['n'],A['run'])>8000; print('corr of run means A,C',ma[k].corr(mc[k]),'n',k.sum(),'rms of (A+C)/2',((ma+mc)/2)[k].std(),'(A-C)/2',((ma-mc)/2)[k].std(),'stat',np.sqrt((pd.Series(A['e'],A['run'])[k]**2+pd.Series(Cc['e'],Cc['run'])[k]**2).mean())/2)
json.dump(out,open('spot.json','w'),default=float)
