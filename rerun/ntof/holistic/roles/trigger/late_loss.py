"""late_loss.py -- are the late misses whole holes?  Longest trigger-free interval between live strong candidates, per bunch; last recorded trigger per bunch over the whole campaign."""
import glob,os,sys,numpy as np,pandas as pd
from busy import load,H0
from livetime import nbuf
O=[]
for n in ['run_135_stat090_0000_224664','run_118_stat090_0010_224645','run_86_stat090_0004_224584','run_130_stat090_0002_224660']:
    fs=glob.glob(f'cand/{n}.parquet') or glob.glob('cand/'+'_'.join(n.split('_')[:2])+'_*.parquet')[:1]; n=os.path.basename(fs[0])[:-8]
    k,D,a=load(n,1.15); b=k//1e9; t=(k%1e9)/1e6; m=t>25; j=np.searchsorted(D,k-500)-1; fr=(k-D[j])/1e3>300; r=pd.DataFrame(dict(b=b,t=t,a=a))[m&fr]
    g=r.groupby('b').agg(n=('a','size'),miss=('a',lambda s:(~s).sum())); bad=g[g.miss>=3]; print(n,'bunches',len(g),'miss total',g.miss.sum(),'in bunches with >=3 misses:',bad.miss.sum(),len(bad)); 
    for q in bad.index[:4]:
        x=r[r.b==q]; print('  ',int(q),'missed at',x.t[~x.a].round(1).tolist()[:12],'recorded at',x.t[x.a].round(1).tolist()[-8:], 'last DREAM',round(((D[D//1e9==q]%1e9)/1e6).max(),2))
# campaign: last trigger time per bunch, expected ~ exponential gap at 0.2-0.4 kHz -> last trigger later than 60 ms practically always
P=[]
for f in sorted(glob.glob(H0+'match/slimev/*_events.parquet')):
    e=pd.read_parquet(f,columns=['bunch','t_pred_ns','is_flash','eventId']); B=pd.read_parquet(f[:-15]+'_bunches.parquet'); B=B[(B.has_beam>0)&(B.intensity_e10>50)&(B.fitted>0)]; e=e[e.bunch.isin(B.bunch)]; x=e.groupby('bunch').agg(last=('t_pred_ns','max'),n=('t_pred_ns','size'),e0=('eventId','min'),e1=('eventId','max')); x['last']/=1e6; x['f']=os.path.basename(f)[:-15]; x['ppp']=B.set_index('bunch').intensity_e10; P.append(x.reset_index())
P=pd.concat(P); P.to_parquet('lastTrig.parquet'); P['run']=P.f.str.extract(r'run_(\d+)').astype(int); P['trunc']=P['last']<55; print('bunches',len(P),'last < 55 ms: %.3f %%'%(100*P.trunc.mean()),'par %.2f ded %.2f'%(100*P.trunc[P.ppp<600].mean(),100*P.trunc[P.ppp>=600].mean())); print(np.histogram(P['last'],[0,2,5,10,15,20,25,30,35,40,45,50,55,60,65,70,76])); print((100*P.groupby('run').trunc.mean()).round(2).to_dict())
