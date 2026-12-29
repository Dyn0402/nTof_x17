"""t3: beam-flux monitor from the 478 keV photons of the B4C disc against time: data / Geant4 in 0.2-0.30 MeV, none subtracted in data; dedicated check of the file flux shape."""
import sys,os; os.chdir('/media/ucla/work/ntof_pass2/holistic4/hard'); sys.path.insert(0,'.'); from lib import *
np.set_printoptions(linewidth=220,precision=3,suppress=True)
T=np.array([.7,1.01,1.3,1.7,2.2,2.8,3.6,4.6,5.5,6.5,8,9.5,11,13,15,17.5,19.95]); E=[.22,.30,.5,.8]; bb=[b for b in BARS if b!='D2']
D,V=cube('B4C',T,E,sub=False,bars_=bb); N,_=cube('none',T,E,sub=False,bars_=bb); L,_=cube('prod',T,E,sub=False,bars_=bb)
D_=H3+'room/eos/b4n/'; J=ana.jobs([H3+'room/condor/b4n.sub']); n=defaultdict(int); M=np.zeros((len(bb),len(T)-1,3)); V2=M.copy(); rng=np.random.default_rng(2); mn=9
for t,j in J.items(): n[j['lo']]+=j['n']
for t,j in J.items():
    a=uproot.open(D_+t+'_clu.root')['clu'].arrays(['p','arm','t','kind'],library='np'); w=ana.npulse(j['lo'],j['hi'])/n[j['lo']]; mn=min(mn,a['p'][a['p']>0].min())
    for i,b in enumerate(bb):
        q=(a['arm']=='DBAC'.index(b[0]))&(a['p'][:,int(b[1])-1]>1e-3); e=smear(a['p'][q,int(b[1])-1],rng.normal(size=q.sum()),P.a[b],P.b[b]); h=np.histogram2d(a['t'][q]/1e6,e,(T,E))[0]; M[i]+=w*h; V2[i]+=w*w*h
print('min p in clusters',mn); X=D-N
for k in range(3): print(E[k:k+2],'\n data',X[:,:,k].sum(0),'\n share none',(N/D)[:,:,k].mean(0),'\n G4',M[:,:,k].sum(0),'\n data/G4',X[:,:,k].sum(0)/M[:,:,k].sum(0),'\n err',V2[:,:,k].sum(0)**.5/M[:,:,k].sum(0))
r=X[:,:,0]/M[:,:,0]
for i,b in enumerate(bb): print(b,r[i])
