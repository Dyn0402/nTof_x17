"""fluct_cl.py -- as fluct_sim.py, with the records of the outside field that come from ONE beam neutron taken together (hall event number). No target. Bootstrap over beam neutrons."""
import numpy as np,uproot,os
P='/media/ucla/work/nTof_x17/gamma_flash/'; W='/media/ucla/work/ntof_pass2/holistic9/flashbeam/out/'; IX=[2,1,3,0]
key=lambda l:' '.join(l.split()[:9])
E=np.load(P+'out/hall_g4/station_phase_space_ours_shielding.npy',mmap_mode='r')['event'][np.load(P+'g4/hall_ps/order.npy')]
D={}
for i,l in enumerate(open(P+'g4/hall_ps/station_ps.txt')):
    if i: D.setdefault(key(l),int(E[i-1]))
F=[key(l) for l in open(os.path.expanduser('~/.claude/jobs/22d6414e/tmp/flashbeam/F.txt')) if l[0]!='#']; ev=np.array([D.get(k,-1) for k in F]); print('records of F',len(F),'matched',(ev>=0).mean(),'beam neutrons',len(np.unique(ev)),'records per neutron, mean',len(ev)/len(np.unique(ev)))
def load(t):
    r=uproot.open(W+t+'_t0.root'); run=r['FlashRun'].arrays(library='np'); a,b,n=int(run['ps_first'][0]),int(run['ps_last'][0]),int(run['nEvents'][0]); e=r['FlashEvt'].arrays(['drift','ps_w','ps_rec'],library='np'); return e['drift'][:,IX]/26.,e['ps_w']*.5*.86,e['ps_rec']-a,b-a,n/(b-a)
rng=np.random.default_rng(1); S=[];V=[];VC=[]; tot=0
for t in('none_new_F','none_new_B1','none_new_N.1','none_new_G.1'):
    q,w,rec,N,L=load(t); wr=np.zeros(N); wr[rec]=w; m=np.zeros((N,4)); np.add.at(m,rec,q/L); m2=np.zeros((N,4)); np.add.at(m2,rec,q*q/L)
    if t.endswith('F'):
        u,g=np.unique(ev,return_inverse=True); W_=np.zeros(len(u)); W_[g]=np.maximum(W_[g],0); np.maximum.at(W_,g,wr); M=np.zeros((len(u),4)); np.add.at(M,g,m); MM=np.zeros((len(u),4)); np.add.at(MM,g,m*m); s=W_[:,None]*M; c=W_[:,None]*(M*M-MM); v=np.zeros((len(u),4)); np.add.at(v,g,wr[:,None]*m2)
        print('weights equal inside one neutron:',np.mean(wr[wr>0]/W_[g][wr>0]))
    else: s=wr[:,None]*m; v=wr[:,None]*m2; c=0*v
    b=[]
    for _ in range(100): k=rng.poisson(1,len(s))[:,None]; b.append(((k*s).sum(0),(k*v).sum(0),(k*c).sum(0)))
    S.append((s.sum(0),v.sum(0),c.sum(0),np.array(b)))
s=sum(x[0] for x in S);v=sum(x[1] for x in S);c=sum(x[2] for x in S);B=sum(x[3] for x in S)
rv=lambda s,v,c:(v+c)/s**2
print('charge e6',(s/1e6).round(2)); print('rel. variance, independent',(v/s**2).round(4),'+ same beam neutron',(c/s**2).round(4),'total',rv(s,v,c).round(4),'+-',rv(B[:,0],B[:,1],B[:,2]).std(0).round(4)); R=rv(s,v,c); print('mean of the chambers %.4f +- %.4f'%(R.mean(),rv(B[:,0],B[:,1],B[:,2]).mean(1).std()),'rms %',(100*R**.5).round(1))
np.savez('fluct_sim.npz',s=s,v=v,c=c,B=B)
