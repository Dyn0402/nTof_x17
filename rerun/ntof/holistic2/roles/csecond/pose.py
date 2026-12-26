"""pose.py -- true second-electron fraction of tracked own-arm 12B triggers (final edges, both electrons >= 20 mm and |tan| < 0.5) at the drawn and at the measured capsule pose, arm by arm -> pose.csv"""
import sys; sys.path[:0]=['/media/ucla/work/ntof_pass2/holistic/pairs/r2']; import q3; from q3 import *
C=['event','arm','track','file','w_min','w_max','u0','v0','w0','px0','py0','pz0','ke0','wall_bar_eV','plas_bar_eV','plas_eV','wall_eV']; out=[]; KEEP={}
for nm,d in (('drawn','parts_b12'),('measured','parts_pose_b12_moved')):
    fs=sorted((W/'g4lib2'/d).glob('*.parquet')); L=[]
    for f in fs: t=pd.read_parquet(f,columns=C); t=t[(t.arm>=2)&(t.plas_bar_eV>1.5e6)&(t.wall_bar_eV>.2e6)|(t.arm>=2)&False]; t['file']=f.stem; L.append(t)
    q=prep(pd.concat(L,ignore_index=True)); 
    for ch in 'AC':
        for sel,ar in (('own arm',(A4[ch],)),('arms A+C pooled',(2,3))):
            f=strata(q[q.arm.isin(ar)],ch); n=len(f); k=(f.kind=='pair').sum(); r=(f.kind=='near').sum(); out.append(dict(pose=nm,chamber=ch,sel=sel,files=len(fs),tracked=n,pairs=k,pair_pct=100*k/n,err=100*k**.5/n,near_pct=100*r/n))
X=pd.DataFrame(out); print(X.round(3).to_string()); X.to_csv('/media/ucla/work/ntof_pass2/holistic2/csecond/pose.csv',index=False)
