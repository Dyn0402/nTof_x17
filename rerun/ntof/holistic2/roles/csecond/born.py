"""born.py -- where the second electrons of the tracked own-arm 12B triggers are born (posed library), and hence how much a heavier capsule wrap could add -> born.csv"""
import sys; sys.path[:0]=['/media/ucla/work/ntof_pass2/holistic/pairs/r2']; import q3; from q3 import *; O='/media/ucla/work/ntof_pass2/holistic2/csecond/'
C=['event','arm','track','file','w_min','w_max','u0','v0','w0','px0','py0','pz0','ke0','wall_bar_eV','plas_bar_eV','plas_eV','wall_eV','op','ov','par_op','particle']; L=[]
for f in sorted((W/'g4lib2/parts_pose_b12_moved').glob('*.parquet')): t=pd.read_parquet(f,columns=C); t=t[(t.arm>=2)&(t.plas_bar_eV>1.5e6)&(t.wall_bar_eV>.2e6)]; t['file']=f.stem; L.append(t)
q=prep(pd.concat(L,ignore_index=True)); out=[]
for ch in 'AC':
    s=q[q.arm==A4[ch]]; f=strata(s,ch); n=len(f); p=f[f.kind=='pair'].index; t=s.set_index(['file','event','arm']); t=t.loc[t.index.isin(p)&t.ins]; t=t[~((t.op=='Radioactivation'))].reset_index().sort_values('ke0',ascending=False).drop_duplicates(['file','event','arm']); print(ch,'pairs',len(p),'with a non-beta electron',len(t)); v=t.groupby(['ov','op']).size().sort_values(ascending=False); print((100*v/len(p)).round(1).head(12).to_string()); out.append((100*t.ov.astype(str).value_counts()/len(p)).rename(ch))
pd.concat(out,axis=1).round(2).to_csv(O+'born.csv')
