"""conv3.py -- trigger/pulses/*.parquet (every pulse of 160 bunches per sub-run) -> trg3/<name>.parquet: emulated trigger candidates with liquid.  Same windows as reduce_trg.py; ctl=1 is the wall +3 us later."""
import numpy as np,pandas as pd,glob,os
os.makedirs('trg3',exist_ok=True); WT=[29.,36.9,40.,41.]; PT=[119.6,141.8,159.6,136.6]
def near(key,amp,x,c,h):
    lo=np.searchsorted(key,x+c-h); hi=np.searchsorted(key,x+c+h); m=np.zeros(len(x),'f4')
    for n in range(4): k=lo+n<hi; m[k]=np.maximum(m[k],amp[(lo+n)[k]])
    return m
for f in sorted(x for x in glob.glob('../trigger/pulses/*.parquet') if 'bunches' not in x):
    o='trg3/'+os.path.basename(f)
    if os.path.exists(o): continue
    b=pd.read_parquet(f.replace('.parquet','.bunches.parquet')); d=pd.read_parquet(f); d=d[d.t_ns>=9.5e5]; k=d.bunch.to_numpy('f8')*1e8+d.t_ns.to_numpy('f8'); i=np.argsort(k); k=k[i]; det=d.det.to_numpy()[i]; dn=d.detn.to_numpy()[i]; mv=d.mV.to_numpy('f4')[i]; O=[]
    for a in range(4):
        s=(det==4+a)&(mv>=.9*PT[a]); x=k[s]; x=x[np.r_[True,np.diff(x)>100]]; ch=[(k[(det==a)&(dn==c)],mv[(det==a)&(dn==c)]) for c in range(1,9)]; off=[]
        for kk,aa in ch:
            j=np.clip(np.searchsorted(kk,x-200),0,len(kk)-3); q=np.concatenate([kk[j+n]-x for n in range(3)]); q=q[abs(q)<200]; h,e=np.histogram(q,np.arange(-200,201,10)); c0=e[h.argmax()]+5; off.append(np.median(q[abs(q-c0)<20]))
        l=(det==8+a); 
        for ctl,sh in((0,0.),(1,3000.)):
            w=np.stack([near(kk,aa,x+sh,c,40.) for (kk,aa),c in zip(ch,off)],1); g=np.where((w[:,::2]>0)&(w[:,1::2]>0),w[:,::2]+w[:,1::2],0); z=g.max(1)>=.9*WT[a]; y=x[z]; r=pd.DataFrame(g[z],columns=['g0','g1','g2','g3']).astype('f4')
            for c in(1,2): m=(det==4+a)&(dn==c); r[f'p{c}']=near(k[m],mv[m],y,40.,60.)
            r['l']=near(k[l],mv[l],y,0.,80.); r['bunch']=(y//1e8).astype('i4'); r['key']=y%1e8; r['t']=(r.key/1e6).astype('f4'); r['arm']=np.int8(a); r['ctl']=np.int8(ctl); O.append(r)
    D=pd.concat(O,ignore_index=True); D['run']=int(f.split('_')[-1][:-8]); D.to_parquet(o,index=False); b.assign(q=b.intensity_e10*1e10,run=D.run.iloc[0])[['run','bunch','q','has_beam']].to_parquet(o.replace('.parquet','_b.parquet'),index=False); print(o,len(b),len(D),np.round(off,0),flush=True)
