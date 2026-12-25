"""fetchwf.py TAG:ARMS [...] -- decoded files of the anomalous / special events of one acquisition -> wf/<arm><plane>_<tag>.npz, file removed after."""
import sys,os,subprocess,numpy as np,pandas as pd
sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17'); from wft import io as wio
F=dict(A=(3,4),B=(5,6),C=(7,8),D=(1,2)); reg=pd.read_csv('/home/dylan/PycharmProjects/nTof_x17/rerun/ntof/ntof_registry.csv',low_memory=False).drop_duplicates('tag').set_index('tag'); ev=pd.read_csv('wf/events.csv')
for j in sys.argv[1:]:
    t,arms=j.split(':'); q=reg.loc[t]; 
    for a in arms:
        w=set(ev[(ev.tag==t)&(ev.arm==a)].ev.astype(int))
        for p,f in zip('xy',F[a]):
            fn=f'Mx17_{q.subrun}_datrun_{t}_{f:02d}.root'; lo='tmp/'+fn
            r=subprocess.run([os.path.expanduser('~/.venvs/xrd/bin/python'),'/home/dylan/PycharmProjects/nTof_x17/ntof_gamma_flash/eosget.py',f'{q.eos_dir}/decoded_root/{fn}',os.path.abspath(lo)],capture_output=True,text=True)
            if not os.path.exists(lo): print('FAIL',fn,r.stdout,r.stderr); continue
            R=wio.FeuReader(lo); E=[(e,W.astype(np.float16)) for e,_,W in R.iter_events(w)]; np.savez_compressed(f'wf/{a}{p}_{t}.npz',eid=[e for e,_ in E],W=np.array([x for _,x in E]),noise=R.noise); os.remove(lo); print(fn,len(E),'of',len(w),flush=True)
