"""cmp1.py -- off-capsule tracks: data (data1.csv) against the photon-gun Geant4 (simtracks.parquet) by time and chamber; shape of time; distributions -> table1.csv, dist.csv"""
import sys,numpy as np,pandas as pd; ME='/media/ucla/work/ntof_pass2/holistic10/offcap10/'; F=sys.argv[1] if len(sys.argv)>1 else 'simtracks.parquet'
S=pd.read_parquet(ME+F); S=S[S.arm.isin([2,3])]; D=pd.read_csv(ME+'data1.csv'); O=[]; T=((3,5),(5,8),(8,10),(10,13),(13,16),(16,20),(3,16)); TL=dict(A=.043,C=.067)
def dat(a,sel,lo,hi):
    v=e=0.
    for l,h in zip(*[D.lo.unique()]*2) if 0 else [(x.lo,x.hi) for x in D.drop_duplicates('lo').itertuples()]:
        if l<lo or h>hi: continue
        q=D[(D.arm==a)&(D.sel==sel)&(D.lo==l)]; c=q[q.cls=='par'] if l<8 else q; w=1/c.err**2; v+=(c.cap*w).sum()/w.sum()*(h-l); e+=(h-l)**2/w.sum()
    return v,e**.5
for a,i in(('A',2),('C',3)):
    for lo,hi in T:
        r=dict(arm=a,lo=lo,hi=hi); on,eon=dat(a,'on',lo,hi); of,eo=dat(a,'off',lo,hi); r|=dict(on=on,off_all=of,tail=TL[a]*on,off=of-TL[a]*on,eoff=eo)
        for s,m in(('on',~S.off),('off',S.off)): k=S[m&(S.arm==i)&S.t.between(lo,hi)]; r['g4_'+s]=k.wt.sum(); r['e4_'+s]=np.sqrt((k.groupby('pt').wt.sum()**2).sum())
        r['g4_off_caps']=S.wt[S.off&(S.arm==i)&S.t.between(lo,hi)&S.cap].sum(); O.append(r)
O=pd.DataFrame(O); s=O.groupby(['lo','hi'],sort=False).agg({c:('sum' if c[0]!='e' else (lambda v:(v**2).sum()**.5)) for c in O.columns[3:]}).reset_index().assign(arm='A+C'); O=pd.concat([O,s]); O['ratio']=O.off/O.g4_off; O['stat']=O.ratio*np.hypot(O.eoff/O.off,O.e4_off/O.g4_off); O['ratio_on']=O.on/O.g4_on; O['stat_on']=O.ratio_on*O.e4_on/O.g4_on; O.to_csv(ME+'table1.csv',index=False); pd.set_option('display.width',220); print(O.round(3).to_string())
for a in('A','C','A+C'):
    q=O[(O.arm==a)&(O.hi-O.lo<10)&(O.hi<=16)]; w=1/q.stat**2; m=(q.ratio*w).sum()/w.sum(); print(a,'mean',m.round(3),'chi2',(w*(q.ratio-m)**2).sum().round(1),len(q)-1)
q=pd.read_parquet(ME+'sample.parquet',filters=[('late','=',0)]); R=[]; Q=dict(x=('x_local','X',np.arange(-200,201,40)),tx=('tanx','TX',np.arange(-.5,.51,.1)),y=('y_local','Y',np.arange(-200,201,40)),ty=('tany','TY',np.arange(-.5,.51,.1)),px=('px','px',np.r_[-320,-240,-160,-100,-40,40,100,160,240,320]),plastic=None)
for a,i in(('A',2),('C',3)):
    d=q[(q.arm==a)&q.off]; s=S[(S.arm==i)&S.off&S.t.between(4,14)]
    for k,v in Q.items():
        if v is None: continue
        h=np.histogram(d[v[0]],v[2],weights=d.W)[0]; eh=np.histogram(d[v[0]],v[2],weights=d.W**2)[0]**.5; g=np.histogram(s[v[1]],v[2],weights=s.wt)[0]; eg=np.histogram(s[v[1]],v[2],weights=s.wt**2)[0]**.5; h,eh,g,eg=h/h.sum(),eh/h.sum(),g/g.sum(),eg/g.sum(); r=h/np.maximum(g,1e-9); print(a,k,'data',h.round(3),'\n      G4 ',g.round(3),'\n   ratio ',r.round(2),'\n     err ',(r*np.hypot(eh/h,eg/np.maximum(g,1e-9))).round(2)); R+=[dict(arm=a,var=k,lo=v[2][j],hi=v[2][j+1],data=h[j],edata=eh[j],g4=g[j],eg4=eg[j]) for j in range(len(h))]
pd.DataFrame(R).to_csv(ME+'dist.csv',index=False)
