"""core2.py -- (d) where the extra width comes from. (1) single-chamber resolution on s from beam-off muons seen in A and C (sA-sC); (2) the same after the maps; (3) finer maps, simulation's own map; (4) sigma against |tan x|, charge, chi2, position, run block."""
import numpy as np,pandas as pd; from core import *; from base import miss
R=[]
def rob(x): x=np.asarray(x)[np.isfinite(x)]; return (np.quantile(x,.84)-np.quantile(x,.16))/2
o={a:pd.read_parquet(f'cache/off_trk_{a}.parquet') for a in 'AC'}
J=o['A'].merge(o['C'],on=['tag','ev'],suffixes=('A','C')); 
# capsule axis projections of the two halves of one muon; collinear in position to 60 mm
k=(-239.6-J.p0_zA)/J.d_zA; J['mx']=J.p0_xA+k*J.d_xA-J.p0_xC; J['my']=J.p0_yA+k*J.d_yA-J.p0_yC; J['dax']=J.d_xA/J.d_zA-J.d_xC/J.d_zC; J['day']=J.d_yA/J.d_zA-J.d_yC/J.d_zC
# better: compare each chamber's direction with the line through the two entry points (lever 480 mm)
q=J[(J.mx.abs()<80)&(J.my.abs()<80)]; tl=(q.p0_xA-q.p0_xC)/(q.p0_zA-q.p0_zC); tly=(q.p0_yA-q.p0_yC)/(q.p0_zA-q.p0_zC)
rA,rC=q.d_xA/q.d_zA-tl,q.d_xC/q.d_zC-tl; print('beam-off muons',len(q),'A dir - AC line: s68 %.1f mrad median %.1f | C: %.1f median %.1f | y: %.1f, %.1f'%(1e3*rob(rA),1e3*rA.median(),1e3*rob(rC),1e3*rC.median(),1e3*rob(q.d_yA/q.d_zA-tly),1e3*rob(q.d_yC/q.d_zC-tly)),'-> s error A %.1f C %.1f mm'%(240*rob(rA),240*rob(rC)))
for lo,hi in ((0,.1),(.1,.2),(.2,.35),(.35,.5)):
    m=(tl.abs()>=lo)&(tl.abs()<hi); print('   |tan x|',lo,hi,m.sum(),'A %.1f C %.1f mrad'%(1e3*rob(rA[m]),1e3*rob(rC[m])))
q=q.assign(rA=rA,rC=rC); 
for a in 'AC':
    c=((q['x_local'+a]+200)//50).astype(int)*10+((q['y_local'+a]+200)//100).astype(int); t=q.groupby(c)['r'+a].agg(['median','size']); t=t[t['size']>60]; w=t['size']; mm=np.average(t['median'],weights=w); print(a,'muon map 50x100 mm: rms of medians %.1f mrad (stat %.1f)'%(1e3*np.sqrt(np.average((t['median']-mm)**2,weights=w)),1e3*np.sqrt(np.average((1.25*rob(q['r'+a])/np.sqrt(w))**2,weights=w))))
q.to_parquet('cache/muAC.parquet')
for a in 'ACD':
    d=data(a); z=Z[Z.a=='ABCD'.index(a)].copy(); d=d[d.x_local.abs().lt(190)&d.y_local.abs().lt(190)]
    # simulation in the same local coordinates
    base=d.sample(50000,random_state=1); gx='p0_x' if a in 'AC' else 'p0_z'; c=np.polyfit(base[gx],base.x_local,1); z['x_local']=np.polyval(c,z[gx]); c=np.polyfit(base.p0_y,base.y_local,1); z['y_local']=np.polyval(c,z.p0_y)
    for w in (50,25,12):
        cell=lambda q:((q.x_local+200)//w).astype(int)*100+((q.y_local+200)//w).astype(int)
        d['h']=(d.run//2)%2; d['c']=cell(d); z['c']=cell(z); k=d.s.abs()<50; g=d[k].groupby(['h','c']).s.agg(['median','size']); g=g[g['size']>=25]; zs=z[z.s.abs()<50].groupby('c').s.agg(['median','size']); zs=zs[zs['size']>=25]['median']
        d['m1']=pd.MultiIndex.from_arrays([1-d.h,d.c]).map(g['median']); d['m0']=pd.MultiIndex.from_arrays([d.h,d.c]).map(g['median']); d['mz']=d.c.map(zs); e=d.dropna(subset=['m1','m0','mz']); cv=np.cov(e.m1-e.mz,e.m0-e.mz)[0,1]
        r=fit(e.s-(e.m1-e.mz),z.s); print(a,w,'mm cells: true map rms (halves covariance, sim map removed) %.1f mm, sim map rms %.1f'%(np.sqrt(cv),e.mz.std()),'-> sigma %.1f bg %.4f chi2 %.1f'%(r[0],r[2],r[3])); R.append(dict(arm=a,what=f'map {w} mm',rms_map=np.sqrt(cv),sigma=r[0],bg=r[2]))
    d['m']=(d.m1-d.mz); d=d.dropna(subset=['m']); d['sc']=d.s-d.m; d['tx']=d.tanx.abs(); d['ty']=d.tany.abs(); d['lq']=np.log(d.q_total/np.sqrt(1+d.tanx**2+d.tany**2)); d['rx']=d.x_local.abs()
    for v,n in (('tx','|tan x|'),('lq','ln charge'),('rx','|x|'),('run','run')):
        b=np.quantile(d[v],[0,.2,.4,.6,.8,1]); l=[]
        for i in range(5):
            q=d[(d[v]>=b[i])&(d[v]<=b[i+1])]; zz=z if v in('lq','run') else z[(z['tx'].abs() if v=='tx' else z.x_local.abs()).between(b[i],b[i+1])]; r=fit(q.sc,zz.s); l.append((round(float(b[i]),2),round(r[0],1),round(r[2],3)))
        print('   ',a,n,l); R.append(dict(arm=a,what=n,sigma=str(l)))
    d[['tag','event_id','sc','m']].to_parquet(f'cache/sc_{a}.parquet')
pd.DataFrame(R).to_csv('core2.csv',index=False)
