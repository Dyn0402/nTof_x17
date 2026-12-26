"""kink.py -- DATA-DRIVEN scattering tail.  Particles that cross A and C in time (both walls, |dw-14.22 -+2.22| < 2.5 ns, one track per chamber): direction in the exit chamber against the line joining the two gap entries (lever ~480 mm).
Same upstream material (window, cathode, gas) as a capsule electron.  Lines that pass > 40 mm from the capsule axis, so the capsule itself does not scatter them.  Miss at the axis = 240 mm x kink.  -> kink.csv, cache/cross.parquet"""
import numpy as np,pandas as pd
c=['run','tag','event_id','ms','s','yc','p0_x','p0_y','p0_z','d_x','d_y','d_z','own','oown','wmv','pmv','tw','tp','pb','wg','q_total','tanx','tany','x_local','y_local','ntof_run','bunch','tag']; c=list(dict.fromkeys(c))
A,C=[pd.read_parquet(f'cache/base_{a}.parquet',columns=c) for a in 'AC']; J=A.merge(C,on=['tag','event_id'],suffixes=('A','C')); J['T']=J.twA-J.twC-14.22; J['cross']=(J.wmvA>20)&(J.wmvC>25)&((J['T'].abs()-2.22).abs()<2.5)
J['tl']=(J.p0_xA-J.p0_xC)/(J.p0_zA-J.p0_zC); J['tly']=(J.p0_yA-J.p0_yC)/(J.p0_zA-J.p0_zC)
for a in 'AC': J['k'+a]=J['d_x'+a]/J['d_z'+a]-J.tl; J['ky'+a]=J['d_y'+a]/J['d_z'+a]-J.tly
J['sl']=J.p0_xA+J.tl*(-5.7-J.p0_zA)+12.2; J['yl']=J.p0_yA+J.tly*(-5.7-J.p0_zA); J.to_parquet('cache/cross.parquet')
print('two-chamber events',len(J),'crossing',J.cross.sum(),'both walls no time cut',((J.wmvA>20)&(J.wmvC>25)).sum()); R=[]
off=(J.sl.abs()>40)
for a,o,sg in (('A','C',1),('C','A',-1)):   # exit A: C first => T=tA-tC > 0
    q=J[J.cross&(J['T']*sg>0.6)&J['own'+a]]; 
    for nm,k in (('line misses capsule',off),('line through capsule',J.sl.abs()<20)):
        z=q[k.reindex(q.index)]; kk=z['k'+a]; n=len(z); r=dict(exit=a,cls=nm,n=n,s68_mrad=1e3*(kk.quantile(.84)-kk.quantile(.16))/2)
        for x in (40,60,100): f=(kk.abs()*240>x).mean(); r[f'f{x}']=f; r[f'e{x}']=(f*(1-f)/max(n,1))**.5
        z2=z[z['pmv'+o]<30]; r['f60_silent_entry']=(z2['k'+a].abs()*240>60).mean(); r['n_silent']=len(z2); 
        e=q[k.reindex(q.index)]; r['entry_s68']=1e3*(e['k'+o].quantile(.84)-e['k'+o].quantile(.16))/2; r['entry_f60']=(e['k'+o].abs()*240>60).mean(); R.append(r)
R=pd.DataFrame(R); print(R.round(4).to_string()); R.to_csv('kink.csv',index=False)
z=J[J.cross&off]; print('time peaks of crossers (T)',np.histogram(z['T'],np.arange(-6,6.1,1))[0])
