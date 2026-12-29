"""t1.py [open] -- task 1. Prediction for A-C pairs with vertex < 20 mm: (a) 1-8 ms, (b) 8-26 ms pairs that fail exactly one of: |vy| < 45 mm (45-90 taken), doca < 20 mm (20-40 taken). Model as pairs2/model3 + fu_ring3: crossing shape normalised to the side band 30-60 mm, 150-180 deg of the SAME slice (with all cuts), 12B and Al terms with shares of captrk/rates.csv, displaced-time and beam-off pairs. Without `open` no data count of the signal ring at 129-164.5 deg is printed. -> t1_pred.csv, t1_open.csv"""
import sys,os; HERE=os.getcwd(); P2='/media/ucla/work/ntof_pass2/holistic4/pairs2'; sys.path.insert(0,P2); os.chdir(P2); OPEN='open' in sys.argv; sys.argv=[sys.argv[0]]
import simlib,model3 as M3; from model3 import *; import lib; from scipy.stats import poisson
src=open('simlib.py').read().replace("pd.DataFrame(dict(open=","pd.DataFrame(dict(vax=vax.astype('f4'),vy=v[:,1].astype('f4'),doca=doca.astype('f4'),open="); ns={}; exec(src,ns); sm=ns['smear']; M3.smear=sm
R=M3.build(); J=R['X']; ac=J[~J.nbr].reset_index(drop=True); m=sm(ac,KIND,S0,names='AC'); eff={a:min(EFFD[a]/(.82*R['share'][a]),1.) for a in 'ABCD'}; T2={(k,x):M3.twoe(R[k][0],R[k][1],R[k][2],x,y,rep=2 if k=='al' else 40) for k in ('b12','al') for x,y in ('AC','CA')}
beam=lib.load(); o=pd.read_parquet('cache/pairs_off.parquet'); o=o[o.pair=='AC']; os.chdir(HERE+'/early'); lib.TW=[(1,3),(3,5),(5,8)]; ear=lib.load(); os.chdir(HERE); ear['w']=np.where((ear.ms>=1)&(ear.ms<8),0,-1)
r=pd.read_csv(P2+'/../captrk/rates.csv'); r=r[(r.half=='all')&(r.sel=='all')&(r.lo>=3)&(r.hi<=8)]; sh={(a,'cap'):(r[r.arm==a].n*r[r.arm==a].cap/r[r.arm==a].rate).sum()/r[r.arm==a].n.sum() for a in 'AC'}; sh.update({(a,'b'):(r[r.arm==a].n*r[r.arm==a].b/r[r.arm==a].rate).sum()/r[r.arm==a].n.sum() for a in 'AC'}); print('shares 3-8 ms',sh)
N1=pd.concat([pd.read_csv(f) for f in glob.glob('early/cache/n/*.csv')]); N1=N1[N1.trg==N1.arm.map(dict(A=0,B=1,C=2,D=3))]; K1=N1[N1.w>=1].groupby('arm').n.sum(); print('tracked own triggers 1-3 ms',N1[N1.w==0].groupby('arm').n.sum().to_dict(),'3-8 ms',K1.to_dict())
LF=pd.read_csv('/media/ucla/work/ntof_pass2/holistic4/captrk/eff_early.csv'); lv=LF[(LF.lo<8)].groupby('lo').live.mean(); live1=float(lv.sum())*.001*LIVE[0]/(.004*.2494)/1.; print('live seconds 3-8 ms %.0f'%live1)      # LIVE[0]: 4 ms wide slice at live share .2494
E2=LF[(LF.lo>=5)&(LF.lo<8)].groupby('arm').eff.mean().to_dict(); C0=(129.1,164.5); C1=(164.5,180.)
S=dict(std=lambda z:(z.doca<20)&(z.vy.abs()<45),vy=lambda z:(z.doca<20)&z.vy.abs().between(45,90),doca=lambda z:z.doca.between(20,40)&(z.vy.abs()<45)); sbm=lambda z:S['std'](z)&z.vax.between(30,60)&(z.open>150)
def terms(d,f12,shb,shc,K,ee,f):
    inn=d[d.inn].drop_duplicates(['run','sub','pid']); off=d[d.off]; wj=(ac.wt*spec(ac.T1.to_numpy(),f12)).to_numpy()[m.k]*m.w.to_numpy(); bg=lambda c:c(off).sum()*16/450+c(o).sum()*f
    def two(c): return sum(({'b12':shb,'al':shc}[k])[x]*K[x]*eff['C' if x=='A' else 'A']*ee['C' if x=='A' else 'A']*z.w[c(z)].sum() for (k,x),z in T2.items())
    n=sbm(inn).sum(); X=n-bg(sbm)-two(sbm); den=wj[sbm(m).to_numpy()].sum(); return inn,bg,two,X/den,np.sqrt(n)/max(X,1e-9),wj,n
O=[]
def add(name,t,cut,ring,lab):
    inn,bg,two,x,ex,wj,n=t
    for an,(a,b) in (('region',C0),('above',C1)):
        c=lambda z:S[cut](z)&(z.vax>=ring[0])&(z.vax<ring[1])&(z.open>a)&(z.open<=b); k=c(m).to_numpy(); cr=x*wj[k].sum(); esim=x*np.sqrt((np.bincount(m.k[k],wj[k])**2).sum()); e=bg(c)+two(c)+cr; O.append(dict(sample=name,cut=lab,ring='%d-%d'%ring,angle=an,sideband=n,bg=bg(c),two_e=two(c),crossing=cr,exp=e,err=np.sqrt((cr*ex)**2+(.1*cr)**2+esim**2+(.5*two(c))**2),seen=int(c(inn).sum()) if (OPEN or ring[0]>=20 or (an=='above')) else -1))
A=ear[(ear.pair=='AC')&(ear.ms>=3)&(ear.ms<8)]; f12=(sh['A','b']+sh['C','b'])/sum(sh.values()); t=terms(A,f12,{a:sh[a,'b'] for a in 'AC'},{a:sh[a,'cap'] for a in 'AC'},K1,E2,live1/BOFF)
for rg in ((0,20),(20,60)): add('3-8 ms',t,'std',rg,'all')
A=ear[(ear.pair=='AC')&(ear.ms<3)]; print('1-3 ms: in-time pairs at 20-200 mm',A[A.inn&A.base&(A.vax>20)&(A.vax<200)].drop_duplicates(['run','sub','pid']).shape[0])
Q={}
for s,nm in ((0,'8-12 ms'),(1,'12-26 ms'),(2,'26-76 ms')):
    d=beam[(beam.pair=='AC')&(beam.w==s)]; EEs={'A':EE('C',s),'C':EE('A',s)}; t=terms(d,F12[s],{a:SHB[a,s] for a in 'AC'},{a:SHC[a,s] for a in 'AC'},{a:K[a,s] for a in 'AC'},EEs,LIVE[s]/BOFF)
    for c in ('vy','doca'):
        for rg in ((0,20),(20,60)): add(nm,t,c,rg,dict(vy='|vy| 45-90 only',doca='doca 20-40 only')[c])
O=pd.DataFrame(O); pd.set_option('display.width',220); print(O.round(2).to_string()); O.to_csv('t1_open.csv' if OPEN else 't1_pred.csv',index=False)
