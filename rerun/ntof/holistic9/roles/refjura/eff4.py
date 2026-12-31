import pandas as pd,numpy as np
from scipy.optimize import brentq
d=pd.read_parquet('beam.parquet'); d['tx']=d.d_x/d.d_z; d['ty']=d.d_y/d.d_z; d['tag']=d.tag.astype(str)
r=pd.read_parquet('tpb.parquet'); r=r[~((r.x0.abs()<20)&(r.y0.abs()<45))]; rng=np.random.default_rng(1)
# 1 dilution by the kink: loss L of the probe for |t_probe|<w that the tag and probe curve allows
for v in('ty','tx'):
    for p in 'AC':
        q=r[(r.probe==p)&(r[v].abs()<.3)]; b=d[(d.arm==p)&d.gated][['tag','event_id','p0_x','p0_y','tx','ty']]; j=q[q.g][['tag','event_id','xp','yp','tx','ty']].merge(b,on=['tag','event_id'],suffixes=('','_p')); j=j[((j.p0_x+(16.35 if p=='A' else -17.3)-j.xp).abs()<50)&((j.p0_y-j.yp).abs()<50)]; k=(j[v+'_p']-j[v]).to_numpy(); k=k[np.abs(k)<.4]
        for w in(.13,.05):
            tr=q[v].to_numpy(); f=np.mean([np.abs(tr+rng.choice(k,len(tr)))<w for _ in range(20)],0)     # chance that the probe slope is flat
            A=np.c_[np.ones(len(f)),-f]; y=q.g.to_numpy(float); c,_,_,_=np.linalg.lstsq(A,y,rcond=None); e=np.sqrt(np.diag(np.linalg.inv(A.T@A))*c[0]*(1-c[0])); print(v,'probe',p,'|slope|<%.2f: loss %.3f +- %.3f of the efficiency (kink 68%% %.0f mrad)'%(w,c[1]/c[0],e[1]/c[0],1e3*np.quantile(np.abs(k),.68)))
# 2 dip at zero slope in the slope distribution of single own-trigger tracks, 20-76 ms, electrons of the capsule and others
g=d[d.gated&(d.t_since_flash_ns>20e6)]; hb=np.arange(-.3,.301,.02); c=(hb[1:]+hb[:-1])/2
for v,pos in(('ty','y'),('tx','x')):
    for p in 'AC':
        q=g[(g.arm==p)&g['coinc_'+p]]; h=np.histogram(q[v],hb)[0]
        for w in(.13,.05):
            o=np.abs(c)>w; P=np.polyfit(c[o],h[o],4,w=1/np.sqrt(h[o])); f=np.polyval(P,c); res=np.sqrt(np.mean((h[o]/f[o]-1)**2)); print('slope distribution',v,p,'n',len(q),'|slope|<%.2f seen/smooth %.3f, rms outside %.3f'%(w,h[~o].sum()/f[~o].sum(),res))
