"""ends.py -- the two ends of each wall group: median ln(end1/end2) and its width (3He run 224457, 2-12 ms, singles 40-150 mV) and in run_100/118/88 (production); and the wall k above / below 0.6 MeV (12B) as a saturation test. -> ends.csv"""
from wsum import *; import warnings; warnings.filterwarnings('ignore')
R=[]
def add(tag,d):
    for g,s in sums(d).items():
        t=s[0]+s[1]; m=(t>40)&(t<150); r=np.log(s[0][m]/s[1][m]); lo=np.log(s[0]/s[1])[(t>40)&(t<70)]; hi=np.log(s[0]/s[1])[(t>120)&(t<250)]; q=np.percentile(r,[16,50,84]); R.append(dict(run=tag,grp=g,med=q[1],width=(q[2]-q[0])/2,med_hi_minus_lo=np.median(hi)-np.median(lo)))
add('224457',pd.read_parquet(H+'red/wall_224457.parquet'))
for r in('run_88_stat090_0004','run_118_stat090_0004','run_135_stat090_0001','run_141_stat090_0001','run_145_stat090_0001'):
    f=glob.glob(O+f'scint/pulses/{r[:7]}_*.parquet')
    if f: add(r[:7],pd.read_parquet(sorted(f)[0],columns=['fam','arm','ch','bunch','tof','t','amp'],filters=[('fam','==',0),('t','>',2.),('t','<',12.)]))
R=pd.DataFrame(R); R.to_csv(H+'ends.csv',index=False); print(R.pivot(index='grp',columns='run',values='med').round(2).to_string()); print(R.groupby('grp')[['width','med_hi_minus_lo']].mean().round(3).T.to_string())
