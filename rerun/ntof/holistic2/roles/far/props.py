"""props.py -- (b) the late tracks that miss the capsule axis by > 60 mm: rates, cosmics, properties, runs, origin image in 3-D. -> props.csv, image.npz"""
import numpy as np,pandas as pd,csv
from scipy.optimize import curve_fit
L=pd.read_csv('live.csv'); e=np.r_[L.lo,74.]; T=L.live_s.to_numpy(); m=(e[1:]+e[:-1])/2; K={'A':(38.55,42.87),'C':(71.22,68.25),'D':(45.64,58.01)}; OWN={'A':.74,'C':.78,'D':.77}; TC=300.6*633
reg={r['tag']:r for r in csv.DictReader(open('/home/dylan/PycharmProjects/nTof_x17/rerun/ntof/ntof_registry.csv'))}; cref=pd.read_parquet('cache/cosref.parquet'); O=[]; IM={}
for a in 'ACD':
    d=pd.read_parquet(f'cache/base_{a}.parquet'); d=d[d.ms<74]; d['P']=d.pmv/np.array(K[a])[d.pb.clip(0,1)]; o=pd.read_parquet(f'cache/off_trk_{a}.parquet'); lo=27 if a=='D' else 25; f=d.s.abs()>60; near=d.s.abs()<30
    for own in (False,True):
        q=d[d.own] if own else d; w=OWN[a] if own else 1.
        for l,h in ((lo,74),(lo,40),(40,74)):
            t=T[(e[:-1]>=l-2)&(e[1:]<=h)].sum(); g=q[(q.ms>l)&(q.ms<h)]; nc=len(o)/TC*t*w; r=dict(arm=a,own=own,ms=f'{l}-{h}',n=len(g),cos=nc)
            for x in (40,60,100): k=(g.s.abs()>x).sum(); c=(o.s.abs()>x).sum()/TC*t*w; r[f'f{x}']=(k-c)/(len(g)-nc); r[f'e{x}']=np.hypot(k**.5,.08*c)/(len(g)-nc); r[f'c{x}']=c/k
            O.append(r)
    q=d[d.own&(d.ms>lo)]; F,N=q[f.reindex(q.index)],q[near.reindex(q.index)]
    ch=lambda z:z.q_total/np.sqrt(1+z.tanx**2+z.tany**2)
    print(a,'plastic MeV q25/50/75 far',F.P.quantile([.25,.5,.75]).round(2).tolist(),'near',N.P.quantile([.25,.5,.75]).round(2).tolist(),'| wall mV far',F.wmv.quantile([.25,.5,.75]).round(0).tolist(),'near',N.wmv.quantile([.25,.5,.75]).round(0).tolist(),'| charge/path far/near %.3f'%(ch(F).median()/ch(N).median()),'| cosmics in far %.3f'%((o.s.abs()>60).sum()/TC*T.sum()*OWN[a]/len(F)))
    cc=cref[cref['s_'+a].notna()&(cref['s_'+a].abs()>60)&(cref['p'+a]>100)&(cref['w'+a]>25)]; print('   cosmic far own: plastic q',cc['P'+a].quantile([.25,.5,.75]).round(2).tolist(),'share P>9:',(cc['P'+a]>9).mean().round(3),'data far P>9: %.4f near %.4f'%((F.P>9).mean(),(N.P>9).mean()))
    # lifetime: far minus cosmics per live second, >= 35 ms
    for nm,z in (('far',q[f.reindex(q.index)]),('far single',q[f.reindex(q.index)&(q.owmv<8)]),('near',N)):
        c=((o.s.abs()>60).sum() if nm!='near' else (o.s.abs()<30).sum())/TC*OWN[a]; h=np.histogram(z.ms,e)[0]; u=m>34; y=h/T-c; er=np.sqrt(h/T**2+(.08*c)**2); p,cv=curve_fit(lambda t,A,tau:A*np.exp(-t/tau),m[u],y[u],p0=(y[0]*2,29),sigma=er[u],absolute_sigma=True); print('   lifetime',nm,'%.1f+-%.1f ms'%(p[1],cv[1,1]**.5))
    # runs
    z=q[q.ms>40]; g=z.groupby('run').agg(n=('s',lambda s:(s.abs()<30).sum()),f=('s',lambda s:(s.abs()>60).sum())); g=g[g.n>3000]; R=g.f.sum()/g.n.sum(); chi=(((g.f/g.n-R)/np.sqrt(g.f/g.n**2+R**2/g.n))**2).sum(); print('   far/near per run %.4f, chi2 %.1f/%d, min %.4f max %.4f'%(R,chi,len(g)-1,(g.f/g.n).min(),(g.f/g.n).max()),'targets',set(reg[t]['title'][:40] if False else '' for t in []))
    # image: crossing with the plane of the axis: s and yc; and closest approach height
    H,_,_=np.histogram2d(F.s,F.yc,[np.arange(-300,301,20)]*2); Hc,_,_=np.histogram2d(o.s,o.yc,[np.arange(-300,301,20)]*2); IM[a]=H; IM[a+'c']=Hc/TC*T.sum()*OWN[a]; print('   far yc median %.0f s68 %.0f, cosmics %.0f %.0f'%(F.yc.median(),(F.yc.quantile(.84)-F.yc.quantile(.16))/2,o.yc[o.s.abs()>60].median(),(o.yc[o.s.abs()>60].quantile(.84)-o.yc[o.s.abs()>60].quantile(.16))/2),'left/right',(F.s<0).mean().round(3))
O=pd.DataFrame(O); print(O.round(4).to_string()); O.to_csv('props.csv',index=False); np.savez('image.npz',**IM)
