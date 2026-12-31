"""final.py -- final table: old raw / old scaled (rounds 7-9) / old scaled + Geant4 fix / new / data, per 7e12 protons, 1.008-20 ms. MC = target run + beam-edge source with lead (B4C uses the edge without target).
data: counts of holistic3/room/base_data*.csv (raw) and holistic8/soft/obs.npz (12B taken out); 28Al of holistic9/refsoft. -> final10.csv"""
import numpy as np,pandas as pd
H='/media/ucla/work/ntof_pass2/'; T=pd.read_csv('table10.csv').set_index(['set','version','quantity']); T=T[~T.index.duplicated()]; F=pd.read_csv('fix112.csv').set_index(['set','q']).ratio; F=F.rename(index={'hard 1-4 ms':'hard 1-3.6 ms'}) if False else F
obs=np.load(H+'holistic8/soft/obs.npz',allow_pickle=True); L=[str(x) for x in obs['LAB']]; TE=[1.008,1.6,2.5,3.6,5,7,9,11,14,20]; W3={'1-4':(0,3),'4-7':(3,5),'7-20':(5,9)}
six=['A1','A2','B2','C1','C2','D1']; B={k:pd.read_csv(H+f'holistic3/room/base_data{s}.csv').set_index(['per','bar']) for k,s in(('c',''),('lo','_0.95_1'),('hi','_1.05_1'))}
def base(k,p): d=B[k].loc[p]; x=d.loc[six]; return np.array([d.soft.sum(),d.hard.sum(),x.s3.sum(),x.p3.sum(),x.trig.sum()])
def g(s,v,q):
    try: r=T.loc[(s,v,q)]; return np.array([r.value,r.err])
    except KeyError: return np.array([np.nan,np.nan])
SC=3.2/5      # refsoft: 2.5 % common and 2 % per period, against +-5 % of the files
R=[]
for s in('none','B4C','3He'):
    e='E_3He' if s=='3He' else 'E_none'; c,lo,hi=[base(k,s) for k in('c','lo','hi')]; sc=abs(hi-lo)/2/c*SC; d=obs['d_'+s]; hd=d[:,[L.index('P3-5'),L.index('P5-7')]].sum(1); sf=d[:,L.index('P1-1.75')]; b12=(c[1]-hd.sum())*6/8
    D={'hard 3-7':(hd.sum(),c[1]**.5*.1,sc[1]),'soft 1-1.75':(sf.sum(),1.,sc[0]),'triggers, 6 bars':(c[4]-.574*b12*c[4]/c[3],.3,sc[1]),'wall share P':((c[3]-.574*b12)/(c[2]-b12),.002,abs(hi[3]/hi[2]-lo[3]/lo[2])/2/(c[3]/c[2])*SC)}
    for k,(i,j) in W3.items(): D[f'hard {k} ms']=(hd[i:j].sum(),.5,sc[1]); D[f'soft {k} ms']=(sf[i:j].sum(),.5,sc[0])
    if s=='3He': D['Al28 plastics']=(357.,15.,.03); D['Al28 walls']=(600.,50.,.03)
    for q in('hard 3-7','hard 1-4 ms','hard 4-7 ms','hard 7-20 ms','hard Al','soft 1-1.75','Al28 plastics','Al28 walls','triggers, 6 bars','wall share P','track share of triggers'):
        f=F.get((s,q),1.); fe=F.get((e,q),1.); o,os,n=g(s,'old raw',q),g(s,'old scaled',q),g(s,'new raw',q); eo,en=g(e,'old raw',q),g(e,'new raw',q)
        if 'share' in q:
            v=dict(old_raw=o,old_scaled=os,old_fixed=os*f,new=n)
            if q=='wall share P':
                h,hE=g(s,'new raw','hard 3-7'),g(e,'new raw','hard 3-7'); a=hE[0]/(h[0]+hE[0]); v['new']=np.array([n[0]*(1-a)+en[0]*a,((n[1]*(1-a))**2+(en[1]*a)**2)**.5]); h,hE=g(s,'old raw','hard 3-7'),g(e,'old raw','hard 3-7'); a=hE[0]/(h[0]+hE[0]); v['old_scaled']=np.array([os[0]*(1-a)+eo[0]*a,((os[1]*(1-a))**2+(eo[1]*a)**2)**.5]); v['old_raw']=v['old_scaled']; v['old_fixed']=v['old_scaled']*f
        else: ad=lambda x,y,p=1.,r=1.:np.array([x[0]*p+y[0]*r,np.hypot(x[1]*p,y[1]*r)]); v=dict(old_raw=ad(o,eo),old_scaled=ad(os,eo),old_fixed=ad(os,eo,f,fe),new=ad(n,en))
        r=dict(target=s,quantity=q,**{k:x[0] for k,x in v.items()},new_err=v['new'][1],new_target=n[0],new_edge=en[0],geant4_fix=v['old_fixed'][0]/v['old_scaled'][0],inputs=v['new'][0]/v['old_fixed'][0])
        if q in D: x,st,rel=D[q]; r|=dict(data=x,data_old=x/v['old_scaled'][0],data_new=x/v['new'][0],stat=x/v['new'][0]*np.hypot(v['new'][1]/v['new'][0],st/x),scale=x/v['new'][0]*rel)
        if q.startswith('hard') and q in D: r|=dict(missing=x-v['new'][0],missing_share=1-v['new'][0]/x,missing_share_old=1-v['old_scaled'][0]/x)
        R.append(r)
R=pd.DataFrame(R); R.to_csv('final10.csv',index=False); pd.set_option('display.width',250); pd.set_option('display.max_columns',30); print(R.round(3).to_string(index=False))
