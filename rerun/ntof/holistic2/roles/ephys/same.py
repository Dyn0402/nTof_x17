"""same.py -- item 3, same chamber: second tracks of events with a track in time in an arm with its own trigger, per slice. prompt |t_arr| < 120 ns, randoms 0.8 x (150-450 ns late) of the same slice. Classes: all; capsule pair (both dca < 30 mm, lines closer than 20 mm, vertex < 30 mm from the axis). Halves: even / odd sub-run number (run numbers are nine tenths even). -> same.csv"""
from lib import *; from sept26_prelim_analysis.det_a_intra import _dca,VERTEX_R_MM,VERTEX_DCA_MM; print('vertex cuts',VERTEX_R_MM,VERTEX_DCA_MM)
AX=np.array([-.082,1.,.097]); AX/=np.linalg.norm(AX); CAP=np.array([-12.2,-35.,-5.7]); SL=[(1.05,3),(3,5),(5,8),(8,12),(12,25),(25,74)]
d=tracks(['run','subrun','tag','event_id','arm','cls','ms','point_like','corner_fake','trig_this_arm','dca_source_mm','t_arr_ns','x_t0','y_t0','x_local','y_local','p0_x','p0_y','p0_z','d_x','d_y','d_z','q_total','angle_calibrated']); d=d[d.arm.isin(['A','C'])&~d.point_like&~d.corner_fake&b(d.angle_calibrated)&b(d.trig_this_arm)]
d['k']=d.run+d.subrun.astype(str)+d.tag+d.event_id.astype(str)+d.arm; d['at']=d.t_arr_ns.abs(); d=d.sort_values(['k','at']); d['r']=d.groupby('k').cumcount(); one=d[(d.r==0)&(d['at']<120)]; two=d[d.r>=1].merge(one,on='k',suffixes=('2','1'))
v=lambda p,s:two[[f'{p}_{x}{s}' for x in 'xyz']].to_numpy(float); V,dc=_dca(v('p0','1'),v('d','1'),v('p0','2'),v('d','2')); w=V-CAP; two['vr']=np.linalg.norm(w-(w@AX)[:,None]*AX,axis=1); two['doca']=dc; two['sep']=np.hypot(two.x_local1-two.x_local2,two.y_local1-two.y_local2)
D1,D2=v('d','1'),v('d','2'); two['open']=np.degrees(np.arccos(np.clip((D1*D2).sum(1)/np.linalg.norm(D1,axis=1)/np.linalg.norm(D2,axis=1),-1,1)))
two['cap']=(two.dca_source_mm1<30)&(two.dca_source_mm2<30)&(two.vr<VERTEX_R_MM)&(two.doca<VERTEX_DCA_MM); two.drop(columns=['k']).to_parquet('cache/same_pairs.parquet'); par=lambda q:q.str[-1:].astype(int)%2; R=[]
for a in 'AC':
    for lo,hi in SL:
        for c in ('ded','par','both'):
            for h in ('all','even','odd'):
                f=lambda q,s='':q[(q['arm'+s]==a)&(q['ms'+s]>=lo)&(q['ms'+s]<hi)&((q['cls'+s]==c)|(c=='both'))&((h=='all')|(par(q['subrun'+s].astype(str))==(0 if h=='even' else 1)))]; o=f(one); t=f(two,'1'); n1=len(o)
                for nm,m in (('all',np.ones(len(t),bool)),('capsule pair',t.cap.to_numpy())):
                    z=t[m]; p=(z.t_arr_ns2.abs()<120).sum(); l=z.t_arr_ns2.between(150,450).sum(); far=(z.t_arr_ns2>450).sum(); R.append(dict(arm=a,lo=lo,hi=hi,cls=c,half=h,kind=nm,events=n1,prompt=p,random=.8*l,late=l,beyond450=far,net=p-.8*l,e=np.sqrt(p+.64*l),frac_pct=100*(p-.8*l)/n1,e_frac=100*np.sqrt(p+.64*l)/n1))
R=pd.DataFrame(R); R.to_csv('same.csv',index=False); print(R[(R.half=='all')].round(3).drop(columns=['half','e']).to_string())
x=two[(two.ms1<12)]; print({a:np.histogram(x.t_arr_ns2[x.arm1==a],np.arange(-300,700,50))[0].tolist() for a in 'AC'}); x=two[(two.ms1>25)]; print({a:np.histogram(x.t_arr_ns2[x.arm1==a],np.arange(-300,700,50))[0].tolist() for a in 'AC'})
