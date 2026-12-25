"""tofdir.py -- t_plastic - t_wall (match/flags3, ~1 ns) of single-arm triggers with and without a track, early (8-14 ms) and late (28-60 ms). Mean differences are taken inside cells of (sub-run, wall group, plastic bar, wall amplitude, plastic amplitude) -> no time walk, no channel offset. -> tofdir.csv"""
import glob,os,numpy as np,pandas as pd
WT=np.array([26.,35.,38.,37.]); PT=np.array([112.,136.,151.,130.]); TB=((3,5),(5,8),(8,11),(11,14),(14,18),(18,25),(28,40),(40,74)); A={}
fs=[f for f in sorted(glob.glob('mt/run_*.parquet')) if int(f.split('run_')[1].split('_')[0])>=84]
for f in fs:
    n=os.path.basename(f); g='../match/flags3/'+n
    if not os.path.exists(g): continue
    d=pd.read_parquet(f,columns=['eventId','t','fire','trk','trkq']).merge(pd.read_parquet(g,columns=['eventId']+[c+'_'+a for a in 'ABCD' for c in('wmv','pmv','tw','tp','wg','pb')]),on='eventId')
    for i,a in enumerate('ABCD'):
        m=(d.fire==(1<<i))&(d['wmv_'+a]>=WT[i])&(d['pmv_'+a]>=PT[i]); q=d[m]; dt=(q['tp_'+a]-q['tw_'+a]).to_numpy(); s=((q.trk.to_numpy().astype(int)>>i)&1); w=np.digitize(q['wmv_'+a]/WT[i],[1.15,1.35,1.6,2,2.6,3.5,5]); p=np.digitize(q['pmv_'+a]/PT[i],[1.15,1.35,1.6,2,2.6]); j=np.full(len(q),-1)
        for k,(x,y) in enumerate(TB): j[(q.t>=x)&(q.t<y)]=k
        # run-wise offset: subtract the median of late tracked triggers per (group, bar)
        c=q['wg_'+a].to_numpy().astype(int)*2+q['pb_'+a].to_numpy().astype(int); of=np.array([np.median(dt[(c==z)&(j>=5)&np.isfinite(dt)]) if ((c==z)&(j>=5)).sum()>20 else np.nan for z in range(8)]); x=dt-of[np.clip(c,0,7)]; ok=np.isfinite(x)&(abs(x)<12)&(j>=0)
        idx=np.ravel_multi_index((j[ok],s[ok],c[ok]%8,w[ok],p[ok]),(8,2,8,8,6)); H=A.setdefault(a,np.zeros((3,8*2*8*8*6))); H[0]+=np.bincount(idx,minlength=H.shape[1]); H[1]+=np.bincount(idx,x[ok],minlength=H.shape[1]); H[2]+=np.bincount(idx,x[ok]**2,minlength=H.shape[1])
np.savez('tofdir.npz',**A); R=[]
def cmp(H,s1,j1,s0,j0):
    n1,x1,y1=[H[k].reshape(8,2,-1)[j1,s1].sum(0) for k in range(3)]; n0,x0,y0=[H[k].reshape(8,2,-1)[j0,s0].sum(0) for k in range(3)]; ok=(n1>=10)&(n0>=10); m1,m0=x1[ok]/n1[ok],x0[ok]/n0[ok]; v1,v0=y1[ok]/n1[ok]-m1**2,y0[ok]/n0[ok]-m0**2; w=1/(v1/n1[ok]+v0/n0[ok]); return ((m1-m0)*w).sum()/w.sum(),w.sum()**-.5
for a in 'ABCD':
    H=A[a]
    for l,s in (('trackless',0),('tracked',1)):
        for j,(x,y) in enumerate(TB):
            if a=='D' and s and x<14: continue
            r=cmp(H,s,[j],1,[6,7]); R.append((a,l,x,y,r[0],r[1]))
R=pd.DataFrame(R,columns='arm what lo hi shift_ns err'.split()); R.to_csv('tofdir.csv',index=False); R['s']=R.shift_ns.map('{:+.3f}'.format)+' '+R.err.map('({:.3f})'.format); print(R.pivot_table(index=['arm','what'],columns='lo',values='s',aggfunc='first').to_string())
