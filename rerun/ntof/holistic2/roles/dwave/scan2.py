"""scan.py RUN SUB TAG [N] -- per event and view: live mask, >5 sigma channels (peak or 3-sample sum) after live_cm; clusters; saved slim"""
import sys,numpy as np,pandas as pd,time
import live_cm; live_cm.install()
from wft import io as wio
from rerun.ntof.ringing.char_all import wf_file,trigtime
run,sub,tag=sys.argv[1:4]; N=int(sys.argv[4]) if len(sys.argv)>4 else None
t=time.time(); tt=trigtime(run,sub).t_pred_ns/1e6
ARM=__import__('os').environ.get('ARM','D')
for feu,p in {'D':((1,'x'),(2,'y')),'A':((3,'x'),(4,'y')),'C':((7,'x'),(8,'y'))}[ARM]:
    r=wio.FeuReader(str(wf_file(run,sub,tag,feu))); ev=[];bl=[];pk=[];mn=[];tp=[];qs=[]
    w=None if N is None else set(r.event_ids[:N].tolist())
    for e,f,W in r.iter_events(w):
        ev.append(e); bl.append(np.packbits(r.blocked[e])); Z=W/r.noise[:,None]; pk.append(Z.max(1)); mn.append(Z.min(1)); tp.append(W.argmax(1)); qs.append(W.max(1))
    ev=np.array(ev); np.savez(f'scan{ARM if ARM!='D' else ''}_{run}_{sub}_{tag}_{p}.npz',ev=ev,ms=tt.reindex(ev).to_numpy(),blocked=np.array(bl),pk=np.array(pk,np.float16),mn=np.array(mn,np.float16),tp=np.array(tp,np.int8),q=np.array(qs,np.float16),noise=r.noise,beta=r.ref.beta,never=r.ref.never,ped=r.ref.ped)
    print(p,len(ev),r.ref.nfull,round(time.time()-t,1),'s')
