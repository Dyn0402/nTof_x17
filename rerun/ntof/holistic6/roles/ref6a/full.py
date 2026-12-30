"""full.py -- R6: full Geant4 runs (3.9e6 decays, single electrons that make their second one in air, window, chamber included) against the turned sample, rings to 350 mm. Per 1e6 decays, no efficiencies."""
import sys,os; HOME6=os.getcwd(); sys.path.insert(0,'../neigh'); os.chdir('../neigh'); sys.argv=['x','spec']; import nb4 as M; from nb4 import *; import inspect; N6=os.getcwd(); os.chdir(HOME6); s=inspect.getsource(M.smear).replace("(vax<150)","(vax<350)"); exec(s,M.__dict__); smear=M.smear
B=[0,20,60,100,150,200,250,350]; full=[X3+x for x in ('B2_1','pubd_1','meas_1','meas_2','drawn_1','drawn_2','A2_1')]+S.runs('b12_*')+sorted(f[:-6] for f in glob.glob(N6+'/sim/n12_*_n.txt'))
for nm,bs in (('full',full),('turned',sorted(f[:-6] for f in glob.glob(N6+'/sim/r2_*_n.txt')))):
    D_,N=readw(bs); j=twoarm(D_); j=j[~((j.arm1+j.arm2==1)|(j.arm1+j.arm2==5))].reset_index(drop=True); m=smear(j,'AC',40); w=j.h.to_numpy()[m.k]/40; wd=((j.arm1==0)|(j.arm2==0)).to_numpy()[m.k]
    for lab,q in (('all',np.ones(len(m),bool)),('with D',wd),('no D',~wd)):
        r=[]
        for a,b in zip(B[:-1],B[1:]): c=q&((m.vax>=a)&(m.vax<b)).to_numpy(); e=np.sqrt((pd.Series(w[c]).groupby(m.k.to_numpy()[c]).sum()**2).sum()); r.append('%d-%d: %.2f +- %.2f'%(a,b,w[c].sum()*1e6/N,e*1e6/N))
        print(nm,lab,'%.1e'%N,' | '.join(r))
    if nm=='full': c=(m.vax>100).to_numpy(); q=j.iloc[np.unique(m.k[c])]; print(q[['run1' if 'run1' in q else 'run','arm1','arm2','ke1','ke2','particle1','particle2','op1','op2']+[x for x in ('gx1','gz1','gx2','gz2')]].round(2).head(40).to_string())
