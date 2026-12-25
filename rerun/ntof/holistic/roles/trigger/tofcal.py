"""tofcal.py -- calibration of the direction test: particles that fire wall+plastic of two opposite arms (A-C, B-D). The arm hit first is entered INWARD (plastic, then wall), the other OUTWARD.
Same offsets as tofdir.py (late tracked single-arm triggers = outward). Expect inward - outward = -2 d/c. Then inward fraction of the early trackless = shift / (inward shift)."""
import glob,os,numpy as np,pandas as pd
WT=np.array([26.,35.,38.,37.]); PT=np.array([112.,136.,151.,130.]); O=[]
for f in sorted(glob.glob('mt/run_*.parquet')):
    n=os.path.basename(f); g='../match/flags3/'+n
    if int(n.split('_')[1])<84 or not os.path.exists(g): continue
    d=pd.read_parquet(f,columns=['eventId','t','fire','trk']).merge(pd.read_parquet(g,columns=['eventId']+[c+'_'+a for a in 'ABCD' for c in('wmv','pmv','tw','tp','wg','pb')]),on='eventId'); d=d[d.t>14]; F=d.fire.to_numpy().astype(int); T=d.trk.to_numpy().astype(int); x=np.full((len(d),4),np.nan); w0=np.full((len(d),4),np.nan)
    for i,a in enumerate('ABCD'):
        c=(d['wg_'+a].fillna(0)*2+d['pb_'+a].fillna(0)).to_numpy().astype(int)%8; dt=(d['tp_'+a]-d['tw_'+a]).to_numpy(); s=(F==(1<<i))&((T>>i)&1==1); 
        of=np.array([np.nanmedian(dt[s&(c==z)]) if (s&(c==z)).sum()>20 else np.nan for z in range(8)]); x[:,i]=dt-of[c]; w0[:,i]=d['tw_'+a]
    for i,j in((0,2),(1,3)):
        m=(F&(1<<i)>0)&(F&(1<<j)>0); O.append(pd.DataFrame(dict(pair='AC' if i==0 else 'BD',f=n,t=d.t[m],dw=w0[m,i]-w0[m,j],xi=x[m,i],xj=x[m,j])))
O=pd.concat(O); O['dw']-=O.groupby('pair').dw.transform('median'); O.to_parquet('tofcal.parquet')
for p,q in O.groupby('pair'):
    q=q[q.t>25]; q=q[(abs(q.dw)<9)&(abs(q.xi)<8)&(abs(q.xj)<8)]; print(p,len(q),'t_wall difference histogram',np.histogram(q.dw,np.arange(-9,9.1,1))[0])
    e=q[q.dw<-1.5]; l=q[q.dw>1.5]     # e: first arm hit first -> first arm inward, second outward
    for nm,arm,inn,out in ((p[0],'xi',e,l),(p[1],'xj',l,e)): print('  arm',nm,'inward %.2f+-%.2f'%(inn[arm].mean(),inn[arm].std()/len(inn)**.5),'outward %.2f+-%.2f'%(out[arm].mean(),out[arm].std()/len(out)**.5),len(inn),len(out))
