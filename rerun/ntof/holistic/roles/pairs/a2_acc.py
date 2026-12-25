"""a2_acc.py -- own derivation of the constant ('own') and rate-proportional ('accidental') second-track fraction at >= 25 ms: classes of bunch activity x time bins; f = a + k R_live.
R_live = tracked rate of that chamber per live ms (dead time 0.22 ms after each trigger).  Cosmics subtracted with the beam-off tracked rate per live second and the beam-off pair fraction."""
from lib import *; import glob,re,warnings; warnings.filterwarnings('ignore')
E=np.array([12,14,16,20,25,30,35,40,50,60,74.]); cut=np.array([-1,4,8,11,14,17,20,24,99]); K=len(cut)-1
d=load(['bunch'],arms='ABCD',lo=12); d['key']=d.run.astype(str)+'|'+d.subrun.astype(str)
G={k:g for k,g in d.groupby('key')[['event_id','arm','ev','ms']]}
LV=np.zeros((K,len(E)-1)); NT=LV.copy(); N1={a:LV.copy() for a in 'ABCD'}; N2={a:LV.copy() for a in 'ABCD'}; lost=0
for f in sorted(glob.glob('/media/ucla/work/ntof_pass2/ana/trigtime/trigtime_run_*.parquet')):
    m=re.search(r'trigtime_(run_\d+)_(.*)\.parquet',f); key=m[1]+'|'+m[2]
    if m[1] in PRE or key not in G: continue
    q=pd.read_parquet(f,columns=['eventId','bunch','t_dream_ns']).dropna(); q=q[q.bunch>0]; q['ms']=q.t_dream_ns/1e6; q=q.sort_values(['bunch','ms'])
    late=(q.ms>25); q['c']=np.digitize(late.groupby(q.bunch).transform('sum')-late,cut+.5)-1       # other late triggers of the bunch: no self-bias
    nx=q.groupby('bunch').ms.shift(-1).fillna(74.9).to_numpy(); s=q.ms.to_numpy()+.22; en=np.minimum(nx,74.9); ok=en>s
    for c in range(K):
        j=ok&(q.c==c).to_numpy(); LV[c]+=np.diff([(np.minimum(en[j],x)-np.minimum(s[j],x)).sum() for x in E]); NT[c]+=np.histogram(q.ms[(q.c==c)],E)[0]
    mp=q.drop_duplicates('eventId').set_index('eventId').c; g=G[key]
    for a in 'ABCD':
        e=g[g.arm==a].groupby('ev').agg(id=('event_id','first'),ms=('ms','first'),n=('ms','size')); c=mp.reindex(e.id).to_numpy(); lost+=np.isnan(c).sum()
        for k in range(K): w=c==k; N1[a][k]+=np.histogram(e.ms[w],E)[0]; N2[a][k]+=np.histogram(e.ms[w&(e.n>=2)],E)[0]
print('live s per class',LV.sum(1)/1e3,'unmatched',lost); np.savez('cache/acc.npz',LV=LV,NT=NT,E=E,**{'n1'+a:N1[a] for a in N1},**{'n2'+a:N2[a] for a in N2})
print('trigger rate Hz\n',(NT/LV*1e3).round(0))
