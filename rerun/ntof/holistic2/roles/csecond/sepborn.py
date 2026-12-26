"""sepborn.py -- true separation at the mesh of the pairs, by the volume where the second electron is born (posed library), and the shape of data / simulation when the wrap-born or the chamber-born part is scaled -> sepborn.csv"""
import sys; sys.path[:0]=['/media/ucla/work/ntof_pass2/holistic/pairs/r2']; import q3; from q3 import *; O='/media/ucla/work/ntof_pass2/holistic2/csecond/'; BE=np.array([0,24,40,60,80,120,180,400.])
C=['event','arm','track','file','w_min','w_max','u0','v0','w0','px0','py0','pz0','ke0','wall_bar_eV','plas_bar_eV','plas_eV','wall_eV','op','ov']; L=[]
for f in sorted((W/'g4lib2/parts_pose_b12_moved').glob('*.parquet')): t=pd.read_parquet(f,columns=C); t=t[(t.arm>=2)&(t.plas_bar_eV>1.5e6)&(t.wall_bar_eV>.2e6)]; t['file']=f.stem; L.append(t)
q=prep(pd.concat(L,ignore_index=True)); q['ov']=q.ov.astype(str); q['op']=q.op.astype(str); P=pd.read_csv(O+'pairprop_sm.csv'); P=P[P['var']=='sep']; A=pd.read_csv(O+'accept.csv'); out=[]
def group(v): return 'wrap' if v=='He3Cap_CFRP' else 'capsule Al, gas' if v.startswith('He3') else 'air' if v=='World' else 'chamber'
for ch in 'AC':
    s=q[q.arm==A4[ch]]; f=strata(s,ch); p=f[f.kind=='pair'].index; t=s.set_index(['file','event','arm']); t=t.loc[t.index.isin(p)&t.ins].reset_index(); t['beta']=t.op=='Radioactivation'; t=t.sort_values(['beta','ke0'],ascending=False); k=['file','event','arm']; a=t.drop_duplicates(k); b=t[t.duplicated(k)].drop_duplicates(k); j=a.merge(b,on=k,suffixes=('1','2')); j['s']=np.maximum(abs(j.um1-j.um2),abs(j.vm1-j.vm2)); j['g']=j.ov2.map(group); H_={}
    for g,z in j.groupby('g'): h=np.histogram(z.s,BE)[0]; H_[g]=h; print(ch,f'{g:16s} n {len(z):4d} share {100*len(z)/len(j):.0f} %  median separation {z.s.median():.0f} mm',(h/h.sum()).round(2)); out.append(dict(arm=ch,group=g,n=len(z),share=len(z)/len(j),median=z.s.median(),**{f'<{e:g}':v for e,v in zip(BE[1:],h/h.sum())}))
    d=P[P.arm==ch]; tot=sum(H_.values())
    from scipy.optimize import nnls
    r=d.data.to_numpy(); ex=d.expected.to_numpy(); e=np.hypot(d.data_err,d.expected_err).to_numpy(); fr={g:ex*H_[g]/tot for g in H_}      # expected (reconstructed) counts of each class = expected x class share in the bin
    for nm,cols in (('one common factor',[ex]),('wrap free, rest fixed ratio',[fr['wrap'],ex-fr['wrap']]),('chamber free, rest fixed ratio',[fr['chamber'],ex-fr['chamber']]),('air free',[fr['air'],ex-fr['air']])):
        M=np.stack(cols,1)/e[:,None]; c,rn=nnls(M,r/e); cov=np.linalg.inv(M.T@M); print('   ',ch,nm,'factors',c.round(2),'±',np.sqrt(np.diag(cov)).round(2),'chi2 %.1f/%d'%(rn**2,len(r)-len(cols)))
pd.DataFrame(out).to_csv(O+'sepborn.csv',index=False)
