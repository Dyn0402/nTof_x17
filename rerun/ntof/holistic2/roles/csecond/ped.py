"""ped.py -- pedestal and noise of wft.io.FeuReader (first 300 events of the file) against 300 events later than 25 ms, chambers A and C (run_145, run_116, run_156 tags) -> ped.csv"""
import os,sys; run,sub,tag=sys.argv[1:4]; os.environ['CSBASE']='/media/ucla/work/ntof_pass2/overlay_runs/' if run=='run_145' else '/media/ucla/work/ntof_pass2/holistic2/csecond/runs/'; sys.path.insert(0,'.')
from dgc2 import *; from wft import io as wio; import uproot
f=pd.read_parquet(P+f'/holistic/match/flags3/{run}_{sub}.parquet',columns=['eventId','t_ns']).drop_duplicates('eventId').set_index('eventId').t_ns/1e6; R=[]
for a,F in (('A',(3,4)),('C',(7,8))):
    for p,fe in zip('xy',F):
        r=wio.FeuReader(os.environ['CSBASE']+f'{run}/{sub}/decoded_root/Mx17_{sub}_datrun_{tag}_{fe:02d}.root'); t=f.reindex(r.event_ids).to_numpy(); i=np.where(t>25)[0][:300]; am=r.tree.arrays(['amplitude'],entry_stop=int(i[-1])+1,library='np')['amplitude']; S=np.stack([am[k].reshape(-1,512) for k in i if len(am[k])==512*r.n_sample]).astype(np.float32); ped=np.median(S,axis=(0,1)); s=S-ped; s-=np.repeat(np.median(s.reshape(len(s),r.n_sample,8,64),3),64,2); n=1.4826*np.median(abs(s),axis=(0,1)); k=n>2; q=(n/r.noise)[k]; d=(r.ped-ped)[k]
        print(run,a,p,'first 300 events: median t %.1f ms, share < 8 ms %.2f'%(np.nanmedian(t[:300]),np.nanmean(t[:300]<8)),'| noise late/first median %.3f, 90%% %.3f, >1.3: %d ch'%(np.median(q),np.quantile(q,.9),(q>1.3).sum()),'| ped shift 68%% %.1f max %.0f ADC, |d|>1 sigma: %d ch'%(np.percentile(abs(d),68),abs(d).max(),(abs(d)>n[k]).sum()),'noise med %.1f'%np.median(n[k])); R+=[dict(run=run,arm=a,plane=p,ch=c,noise_first=r.noise[c],noise_late=n[c],ped_shift=r.ped[c]-ped[c]) for c in range(512)]
g=f'ped_{run}.csv'; pd.DataFrame(R).to_csv(O+g,index=False)
