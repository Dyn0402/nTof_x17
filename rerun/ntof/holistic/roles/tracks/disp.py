import sys,numpy as np,pandas as pd,matplotlib.pyplot as plt; from types import SimpleNamespace
sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17'); from wft import io as wio; from common import beam_july_paths as bp
import os
MAP=os.environ['MAPCSV']; F=dict(A=(3,4),C=(7,8),D=(1,2)); pos={}
for a,f in F.items():
    m=wio.strip_position_map(SimpleNamespace(run_config_path='/media/ucla/work/ntof_pass2/overlay_runs/run_145/run_config.json',MAP_CSV_PATH=MAP,DET_NAME=f'mx17_{a}',MX17_FEU_X=f[0],MX17_FEU_Y=f[1])); pos[a]=(199.29-m[f[0]],m[f[1]]-199.29)
ev=pd.read_csv('wf/events.csv'); 
def page(sel,out,nc=5):
    n=len(sel); nr=int(np.ceil(n/nc)); f,ax=plt.subplots(2*nr,nc,figsize=(3.1*nc,4.6*nr),squeeze=False)
    for i,(_,e) in enumerate(sel.iterrows()):
        T=pd.read_parquet(f'cache/trk_{e.arm}.parquet',columns=['ev','ms','x_local','y_local','tanx','tany','q_total','chi2dof_x','chi2dof_y'],filters=[('tag','==',e.tag),('ev','==',e.ev)])
        for k,p in enumerate('xy'):
            z=np.load(f'wf/{e.arm}{p}_{e.tag}.npz'); j=np.where(z['eid']==e.ev)[0]; b=ax[2*(i//nc)+k,i%nc]
            if not len(j): b.set_title('incomplete'); continue
            W=z['W'][j[0]].astype(float); ps=pos[e.arm][k]; o=np.argsort(np.where(np.isfinite(ps),ps,1e9)); o=o[np.isfinite(ps[o])]
            b.imshow(W[o].T,aspect='auto',origin='lower',extent=[ps[o].min(),ps[o].max(),0,W.shape[1]*60],vmin=0,vmax=500,cmap='magma_r')
            for _,t in T.iterrows(): b.axvline(t[p+'_local'],color='c',lw=.6)
            c=T[p+'_local'].iloc[0] if len(T) else 0; b.set_xlim(c-35,c+35); b.tick_params(labelsize=6)
            b.set_title(f"{e.cls} {e.arm}{p} ev {e.ev}"+(f"  {T.ms.iloc[0]:.0f} ms q {T.q_total.iloc[0]:.0f}\ntan {T['tan'+p].iloc[0]:.2f} chi2 {T['chi2dof_'+p].iloc[0]:.1f}" if len(T) else ''),fontsize=7)
    f.tight_layout(); f.savefig(out,dpi=75); plt.close(f)
page(ev[ev.cls.str.startswith('anom')&(ev.arm=='A')],'fig_disp_A.png'); page(ev[ev.cls.str.startswith('anom')&(ev.arm=='C')],'fig_disp_C.png',4); page(ev[ev.arm=='D'],'fig_disp_D.png'); page(ev[ev.cls=='spike_w0'],'fig_disp_spike.png',3)
