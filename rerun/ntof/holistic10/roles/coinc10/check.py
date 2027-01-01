"""check.py -- M1: partner shares of complete cascades run directly against the library method; M2: 12B run against the late 12B of run 224570 (40-79 ms) -> check.csv"""
import glob,re; from cmpa import *; from resp import pulses,selfpairs,kbins; import uproot
B='/home/dylan/.claude-alexandra/jobs/8c4d8ffe/tmp/coinc10/run/'; O=[]; r=np.random.default_rng(8)
def direct(pat,per,nr=6):
    F=[f for f in sorted(glob.glob(B+pat+'_clu.root')) if 'Run Summary' in open(f.replace('_clu.root','.log')).read()]; T=0; Y=np.zeros((2,NK)); Y2=0
    for f in F:
        x=uproot.open(f)['clu'].arrays(['ev','arm','t','p','g'],library='np')
        for _ in range(nr): p,g=pulses(x,per,r); t_,t,c,k=selfpairs(x,p,g,None); T+=len(t_); rel=(np.array([OPPS[a] for a in x['arm'][t]])==x['arm'][c]).astype(int); np.add.at(Y,(rel,k),1)
    return T/nr,v9(Y)/max(T,1),(v9(Y)/nr)**.5/max(T/nr,1),len(F)
if __name__=='__main__':
    m=Model('3he'); cl=m.pt.cl.to_numpy()
    for z in(17,26):
        N,s,e,nf=direct(f'd{z}_near_[1-9]','pre')
        if not nf: continue
        n,A,S=m.mix(z,cl=='near'); x,b=shares(n,A+S,NB); x=v9(x); b=v9(b).std(0); a,ea=M9@s,(M9@e**2)**.5; c,ec=M9@x,(M9@b**2)**.5; print(lev.SY[z],'direct tags',round(N)); 
        for k,u,v,y,w in zip(SUM,a,ea,c,ec): print(f'  {k:16s} direct {100*u:.2f}+-{100*v:.2f}  library {100*y:.2f}+-{100*w:.2f}'); O.append(dict(test='M1 '+lev.SY[z],q=k,direct=100*u,e=100*v,other=100*y,e2=100*w))
    N,s,e,nf=direct('b12_[1-9]','prod')
    if nf:
        NL,QL,sL,eL=data([224570],slice(4,5)); print('12B runs',nf,'tags',N,'data tags',NL)
        for k,u,v,y,w in zip(SUM,M9@s,(M9@e**2)**.5,M9@sL,(M9@eL**2)**.5): print(f'  {k:16s} Geant4 {100*u:.2f}+-{100*v:.2f}  data {100*y:.2f}+-{100*w:.2f}  data/Geant4 {y/u:.2f}+-{y/u*np.hypot(v/u,w/y):.2f}'); O.append(dict(test='M2 12B',q=k,direct=100*u,e=100*v,other=100*y,e2=100*w))
    pd.DataFrame(O).to_csv('check.csv',index=False)
