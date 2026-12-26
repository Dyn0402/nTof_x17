"""a3.py -- is a channel either blocked or alive?  Per-channel noise ratio to its own late value; recovery time per channel; map against position."""
import numpy as np, pandas as pd, matplotlib.pyplot as plt
C='/media/ucla/work/ntof_pass1/ana/ringing/cache/'
def state(run,feu):
    z=np.load(f'{C}{run}_000_feu{feu}.npz'); A=z['A'].astype(np.float32); ms=z['ms']
    d=np.diff(A,2,axis=1); wn=d.std(1)/np.sqrt(6); ref=np.median(wn[ms>35],0); return A,ms,wn,ref,z['ev']
if __name__=='__main__':
    fig,ax=plt.subplots(2,3,figsize=(15,9)); t50s={}
    for i,(feu,p) in enumerate(((1,'x'),(2,'y'))):
        for run in ('run_145_stat090_0000','run_104_stat090_0003','run_139_stat090_0003'):
            A,ms,wn,ref,ev=state(run,feu); r=wn/np.maximum(ref,3)
            ok=ref>6
            print(run,p,'late noise of channels (second difference) percentiles',np.percentile(ref,[5,25,50,75,95]).round(1),'n<6:',(~ok).sum())
            for lo,hi in ((5,8),(8,12),(12,16),(16,20),(20,25),(30,80)):
                q=r[(ms>=lo)&(ms<hi)][:,ok]; print(f'  {lo}-{hi}: ratio <.25 {np.mean(q<.25):.3f}  .25-.6 {np.mean((q>=.25)&(q<.6)):.3f}  >.6 {np.mean(q>=.6):.3f}')
            T=np.array([2,4,6,8,10,12,14,16,18,20,22,24,26,30]); al=np.array([(r[(ms>=a)&(ms<b)]>.5).mean(0) for a,b in zip(T[:-1],T[1:])]) # frac alive
            t=np.full(512,np.nan); tc=(T[1:]+T[:-1])/2
            for c in range(512):
                if ok[c]:
                    k=np.flatnonzero(al[:,c]>.5); t[c]=tc[k[0]] if len(k) else 99
            mix=np.mean((al[:,ok]>.1)&(al[:,ok]<.9),1); t50s[run,p]=t
            print('  t50 percentiles',np.nanpercentile(t,[5,25,50,75,95]),' share of channels neither >90% nor <10% alive per bin',mix.round(2))
        k=[t50s[r,p] for r in ('run_145_stat090_0000','run_104_stat090_0003','run_139_stat090_0003')]
        print(p,'corr of t50 between runs',np.corrcoef(np.nan_to_num(k,nan=0))[0].round(3))
        A,ms,wn,ref,ev=state('run_145_stat090_0000',feu); o=np.argsort(ms); r=(wn/np.maximum(ref,3))[o]
        ax[i,0].imshow(r[(ms[o]>1)&(ms[o]<32)].T,aspect='auto',vmin=0,vmax=1.2,origin='lower',cmap='viridis',interpolation='nearest'); ax[i,0].set(xlabel='event, sorted by time since flash (1-32 ms)',ylabel=f'D {p} channel',title='noise / its late value')
        h=[r[(ms[o]>=a)&(ms[o]<b)][:,ref>6].ravel() for a,b in ((8,12),(12,16),(16,20),(30,80))]
        for q,l in zip(h,('8-12 ms','12-16','16-20','30-80')): ax[i,1].hist(q,np.linspace(0,2,81),density=True,histtype='step',label=l)
        ax[i,1].set_yscale('log'); ax[i,1].legend(); ax[i,1].set_xlabel('noise / its late value')
        ax[i,2].plot(k[0],'.',label='run 145'); ax[i,2].plot(k[1],'x',ms=3,label='run 104'); ax[i,2].set_ylim(0,32); ax[i,2].set(xlabel='channel',ylabel='recovery time [ms]'); ax[i,2].legend()
    np.savez('t50.npz',**{f'{r}_{p}':v for (r,p),v in t50s.items()})
    fig.tight_layout(); fig.savefig('fig_a3_state.png',dpi=90)
