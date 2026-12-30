"""med.py -- chamber x (mm, capsule plane) of: late 12B tracks and captures in the data, captures and 12B in Geant4, and where they were born -> med.csv"""
import sys,os; sys.argv=sys.argv[:1]; exec(open('capx.py').read().split("d=pd.read_parquet('trk")[0].replace("ME=os.getcwd()+'/'","ME='/media/ucla/work/ntof_pass2/holistic6/ref6b/'"))
ev=lambda p:pd.concat([pd.read_parquet(f,columns=['x','y','z']) for f in p]); import glob
o=pd.read_parquet('trk.parquet',columns=['tag','event_id','arm','x_local','tanx','ms','trig_this_arm','point_like','q_total']); o=o[o.trig_this_arm&~o.point_like&o.ms.between(40,74)]
for f,p in (('simtrk.parquet','cappts.parquet'),('simb12.parquet',None)):
    b=pd.read_parquet(f)
    for a in 'AC':
        g=o[o.arm==a].sort_values('q_total',ascending=False).drop_duplicates(['tag','event_id']); s=-1 if a=='A' else 1
        c,_,e=HT.simh(f,a,8); u=c.x.to_numpy(); u=u; print(f,a,'median crossing %.2f'%med(u),'electron origin mean x %.2f'%e.ox.mean(),'n',len(e),'| data late local px %.2f'%np.median((g.x_local-ZM*g.tanx)))
