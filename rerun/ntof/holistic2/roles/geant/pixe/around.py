"""around.py -- is the lower energy of the X-ray points with --pixe full only bookkeeping?  All charge of the drift-gas steps within 1.5 mm of the conversion point (arms A, C; > 5 mm from every crossing track), against the energy summed over the photon's own electrons."""
import glob,numpy as np,pandas as pd
I='../sim/pixetest/'
O=[]
for m in('k','full'):
    a=[];b=[]
    for f in sorted(glob.glob(I+m+'_0*_steps.parquet')):
        s=pd.read_parquet(f); x=pd.read_parquet(f.replace('steps','xray')); x=x[(x.op=='phot')&(x.arm>=2)&(x.e_keV>=1.5)]; t=pd.read_parquet(f.replace('steps','tracks')); t=t[t.full]; q=x.reset_index(drop=True).reset_index().merge(t[['event','arm','u','v','w','tu','tv']],on=['event','arm'],suffixes=('','_t')); r=np.hypot(q.u-q.u_t-q.tu*(q.w-q.w_t),q.v-q.v_t-q.tv*(q.w-q.w_t)); ok=r.groupby(q['index']).min()>5; x=x.reset_index(drop=True).loc[ok[ok].index]
        s=s[s.event.isin(x.event)]; z=x.reset_index().merge(s,on=['event','arm'],suffixes=('','_s')); z=z[(z.u-z.u_s)**2+(z.v-z.v_s)**2+(z.w-z.w_s)**2<2.25]; g=z.groupby('index').edep.sum()/1e3; x=x.join(g.rename('near')).dropna(); a+=list(x.e_keV); b+=list(x.near)
    a,b=np.array(a),np.array(b)
    for n,v in(('own electrons',a),('all within 1.5 mm',b)): print(m,n,len(v),'median Ar (2-3.6) %.2f'%np.median(v[(v>2)&(v<3.6)]),'2.7-3.3: %.3f'%((v>2.7)&(v<3.3)).mean(),'Cr-Fe-Ni 5.2-7.7: %.3f'%((v>5.2)&(v<7.7)).mean(),'Cu 7.8-9.2: %.3f'%((v>7.8)&(v<9.2)).mean(),'+- %.3f'%(.25/len(v))**.5 if len(v) else '')
    O.append(pd.DataFrame(dict(mode=m,own=a,near=b)))
pd.concat(O).to_csv('around.csv',index=False,float_format='%.3f')
