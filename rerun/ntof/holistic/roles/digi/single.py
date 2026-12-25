"""single.py -- single-track efficiency of A and C with late (25-76 ms) through-going electrons (beam-off sub-runs have no re-timed scintillator flags): one track in the other chamber, line extrapolated through the probe chamber, probe wall group and bar fired where the line points (as tracks/tagprobe2.py); hit = gated track within R mm.  Efficiency against position: is the loss local?"""
import glob,re,numpy as np,pandas as pd,pyarrow.dataset as ds
H='/media/ucla/work/ntof_pass2/holistic/'; f=ds.field; C=['run','subrun','tag','arm','event_id','p0_x','p0_y','p0_z','d_x','d_y','d_z','x_local','y_local']
T=ds.dataset(H+'pairs/cache/trk.parquet').to_table(columns=C,filter=(~f('cosmic'))&(f('t_since_flash_ns')>25e6)&(f('t_since_flash_ns')<76e6)&(f('dca_source_mm')>40)&f('gated')&f('angle_calibrated')&f('arm').isin(['A','C'])).to_pandas(); print('late far tracks',T.arm.value_counts().to_dict()); D=[]
T2=ds.dataset(H+'pairs/cache/trk.parquet').to_table(columns=C,filter=(~f('cosmic'))&(f('t_since_flash_ns')>25e6)&(f('t_since_flash_ns')<76e6)&f('gated')&f('arm').isin(['A','C'])).to_pandas(); G2=dict(list(T2.groupby(['run','subrun']))); G=dict(list(T.groupby(['run','subrun']))); fs=glob.glob(H+'match/flags3/run_*.parquet'); print(len(fs),'files')
for p in fs:
    r,s=re.match(r'(run_\d+)_(stat\w+)',p.split('/')[-1][:-8]).groups(); t=G.get((r,s))
    if t is None: continue
    g=pd.read_parquet(p,columns=['eventId']+[f'{c}_{a}' for a in 'AC' for c in('wmv','wg','pmv','pb')]).rename(columns={'eventId':'event_id'})
    for a,b,z in (('A','C',-239.1),('C','A',239.6)):
        q=t[t.arm==a]; q=q[~q.duplicated(['tag','event_id'],keep=False)]; 
        for nm,zz in (('m',z),('w',np.sign(z)*332),('p',np.sign(z)*422.5)):
            k=(zz-q.p0_z)/q.d_z; q=q.assign(**{nm+'x':q.p0_x+k*q.d_x,nm+'y':q.p0_y+k*q.d_y})
        q=q[(q.mx.abs()<150)&(q.my.abs()<140)&(q.px.abs()<180)&(q.py.abs()<130)&((q.d_x/q.d_z).abs()<.45)&((q.d_y/q.d_z).abs()<.45)].merge(g,on='event_id'); q=q[(q['wmv_'+b]>20)&(q['pmv_'+b]>100)]
        t2=G2[(r,s)]; o=t2[t2.arm==b][['tag','event_id','p0_x','p0_y','p0_z','d_x','d_y','d_z']]; k=(z-o.p0_z)/o.d_z; o=o.assign(hx=o.p0_x+k*o.d_x,hy=o.p0_y+k*o.d_y)[['tag','event_id','hx','hy']]; q=q.merge(o,on=['tag','event_id'],how='left'); q['dr']=np.hypot(q.hx-q.mx,q.hy-q.my); q=q.sort_values('dr').drop_duplicates(['tag','event_id']); D.append(q.assign(probe=b,wg=q['wg_'+b],pb=q['pb_'+b]).assign(tnx=lambda v:v.d_x/v.d_z,tny=lambda v:v.d_y/v.d_z)[['probe','run','subrun','tag','event_id','mx','my','wx','px','wg','pb','dr','tnx','tny','x_local','y_local']])
D=pd.concat(D,ignore_index=True); D['match']=False; D.to_parquet(H+'digi/single.parquet',index=False); O=[]
for b in 'AC':
    d=D[D.probe==b]; h=d[d.dr<70]; c=h.groupby('wg').wx.median(); e=h.groupby('pb').wx.median(); m=((d.wx-d.wg.map(c)).abs()<60)&(np.sign(d.px)==np.sign(d.pb.map(e))); print(b,'groups',c.round(0).to_dict(),'bars',e.round(0).to_dict())
    for R in (30,70): x=d[m].dr<R; print('  matched n %d eff(<%d mm) %.3f +- %.3f; unmatched %.3f'%(len(x),R,x.mean(),(x.mean()*(1-x.mean())/len(x))**.5,(d[~m].dr<R).mean()))
    D.loc[d.index[m] if D.index.is_unique else d[m].index,'match']=True; d=d[m]; k=d.assign(h=d.dr<70,ix=pd.cut(d.mx,[-150,-100,-50,0,50,100,150]),iy=pd.cut(d.my,[-140,-70,0,70,140])).groupby(['iy','ix'],observed=True).h.agg(['mean','size']); P=k['mean'].unstack(); n=k['size'].unstack(); print(P.round(2).to_string()); f0=(d.dr<70).mean(); print('   chi2 of a flat efficiency %.0f / %d'%((((P-f0)**2)*n/(f0*(1-f0))).sum().sum(),P.size-1))
    O.append(dict(arm=b,n=len(d),eff=f0,err=(f0*(1-f0)/len(d))**.5))
D.to_parquet(H+'digi/single.parquet',index=False); pd.DataFrame(O).to_csv(H+'digi/single.csv',index=False)
