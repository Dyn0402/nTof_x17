"""cosm2.py -- absolute check of the cosmic normalisation with a class only cosmics reach: own-arm triggers with plastic amplitude far above the 12B end point (13.4 MeV).
Beam-on: DREAM triggers (match/flags3), 40-74 ms, per live second.  Beam-off: emulated triggers of the full trees 224678-687 (calo/trg, 35,355 windows of 80 ms), same mV cuts.  Second: gated tracks per such trigger."""
import numpy as np,pandas as pd,glob,os
WT=np.array([29.,36.9,40.,41.]); PT=np.array([119.6,141.8,159.6,136.6]); K=np.array([[38.55,42.87],[75.,57.],[71.22,68.25],[45.64,58.01]]); L=pd.read_csv('live.csv'); e=np.r_[L.lo,74.]; T=L.live_s.to_numpy()
if not os.path.exists('cache/hiP.parquet'):
    O=[]
    for f in sorted(glob.glob('../../holistic/match/flags3/run_*.parquet')):
        n=os.path.basename(f); r=int(n.split('_')[1]); 
        if r<84: continue
        d=pd.read_parquet(f,columns=['eventId','t_ns']+[f'{k}_{a}' for a in 'ABCD' for k in('wmv','tw','pmv','tp','pb')]); d=d[d.t_ns>25e6]
        for i,a in enumerate('ABCD'): q=d[(d[f'pmv_{a}']>9*K[i].min())&(d[f'wmv_{a}']>WT[i])&((d[f'tp_{a}']-d[f'tw_{a}']).abs()<8)]; O.append(pd.DataFrame(dict(run=r,sub=n[:-8].split('_',2)[2],event_id=q.eventId,arm=i,ms=q.t_ns/1e6,P=q[f'pmv_{a}']/K[i][q[f'pb_{a}'].clip(0,1)],w=q[f'wmv_{a}'])))
    pd.concat(O).to_parquet('cache/hiP.parquet')
H=pd.read_parquet('cache/hiP.parquet'); O=pd.concat([pd.read_parquet(f'../../holistic/calo/trg/{r}.parquet') for r in range(224678,224688)]); O=O[O.ctl==0]; g=np.stack([np.where((O[f'w{2*i+1}']>0)&(O[f'w{2*i+2}']>0),O[f'w{2*i+1}']+O[f'w{2*i+2}'],0) for i in range(4)],1); a=O.arm.to_numpy(int); O['w']=g.max(1); pp=O[['p1','p2']].to_numpy(); O['P']=(pp/K[a]).max(1); O=O[O.w>WT[a]]; TO=35355*.0785; print('beam-off window coverage t min/max',O.t.min(),O.t.max())
u=e[:-1]>=40; Tb=T[u].sum(); R=[]
for i,A in enumerate('ABCD'):
    for lo,hi in ((14,18),(18,25),(25,60),(14,60)):
        b=H[(H.arm==i)&(H.P>lo)&(H.P<hi)]; h=np.histogram(b.ms,e)[0]; o=((O.arm==i)&(O.P>lo)&(O.P<hi)).sum(); R.append(dict(arm=A,P=f'{lo}-{hi}',on=h[u].sum()/Tb,e=h[u].sum()**.5/Tb,off=o/TO,eoff=o**.5/TO,ratio=h[u].sum()/Tb/(o/TO),er=h[u].sum()/Tb/(o/TO)*np.hypot(h[u].sum()**-.5,max(o,1)**-.5)))
R=pd.DataFrame(R); print(R.round(4).to_string()); z=R[R.P=='14-60']; w=1/z.er**2; print('mean ratio %.3f +- %.3f'%((z.ratio*w).sum()/w.sum(),w.sum()**-.5)); R.to_csv('cosm2.csv',index=False)
