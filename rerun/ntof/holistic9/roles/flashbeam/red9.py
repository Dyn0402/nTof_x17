"""red9.py -- primary electrons per chamber and 8.5e12 protons from the split runs (B1 beam n > 5 MeV, B0 other beam, F outside field, S slow n), x 0.86 to the measured flux (S has its own absolute flux).
Error: every phase-space record is one independent sample. Arms in simulation order D B A C -> printed A B C D."""
import json,os,sys,numpy as np,uproot
W='/media/ucla/work/ntof_pass2/holistic9/flashbeam/out/'; IX=[2,1,3,0]
def part(tag):
    r=uproot.open(W+tag+'_t0.root'); run=r['FlashRun'].arrays(library='np'); a,b,n=int(run['ps_first'][0]),int(run['ps_last'][0]),int(run['nEvents'][0])
    e=r['FlashEvt'].arrays(['drift','ps_rec','ps_w'],library='np'); q=e['drift'][:,IX]*(e['ps_w']*(b-a)/n*.5/26.)[:,None]*(1. if tag.endswith('_S') else .86)/1e6
    R=np.zeros((b-a,4)); np.add.at(R,e['ps_rec']-a,q); return R.sum(0),R.T@R     # sum, covariance over records
def tot(*tags):
    s=np.zeros(4); C=np.zeros((4,4))
    for t in tags: x,c=part(t); s+=x; C+=c
    return s,C
def line(n,s,C): m=s.mean(); print(f'{n:22s} mean {m:6.2f}+-{np.sqrt(C.sum())/4:.2f} | A B C D',*[f'{x:6.2f}+-{np.sqrt(c):.2f}' for x,c in zip(s,np.diag(C))]); return m,np.sqrt(C.sum())/4
if __name__=='__main__':
    have={f[:-8] for f in os.listdir(W) if f.endswith('_t0.root') and os.path.getsize(W+f)>1000}
    for t in sorted(have):
        if t.startswith('tst'): continue
        try: line(t,*part(t))
        except Exception as x: print(t,'not finished')
