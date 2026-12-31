"""grazing cut applied to the Geant4 expectation; then sideband estimate of chance in the data"""
import sys,os; HOME=os.getcwd(); N6='/media/ucla/work/ntof_pass2/holistic6/neigh'; sys.path.insert(0,N6); os.chdir(N6); sys.argv=['x','spec']; import nb4 as M; from nb4 import *; import inspect; os.chdir(HOME); sys.path.insert(0,HOME)
NRM=np.array([224.,-224.,224.,-224.])
def gz(P1,D1,P2,D2,a1,a2):
    r=np.arange(len(P1)); mids=[]
    for P,D,a in ((P1,D1,a1),(P2,D2,a2)): n=np.where(a>=2,2,0); mids.append(P+((NRM[a]-P[r,n])/D[r,n])[:,None]*D)
    pp=lambda P,D,Q:np.linalg.norm((Q-P)-((Q-P)*D).sum(1)[:,None]*D,axis=1); sl=lambda D,a:np.abs(D[r,np.where(a>=2,0,2)]/D[r,np.where(a>=2,2,0)])
    m2,m1=pp(P1,D1,mids[1]),pp(P2,D2,mids[0]); s2,s1=sl(D1,a2),sl(D2,a1); return ((m2<40)&(s2>1.2))|((m1<40)&(s1>1.2))
M.GZ=gz; M.DX=lambda P,D:(lambda n:np.abs(((P-S.CAP)*n).sum(1))/np.linalg.norm(n,axis=1))(np.cross(D,S.AX)); g=M.__dict__; s=inspect.getsource(M.smear).replace("m=ok&(doca<20)&(np.abs(v[:,1])<45)&(vax<150)","m=ok&(doca<20)&(np.abs(v[:,1])<45)&(vax<350)").replace("doca=doca[m]))","doca=doca[m],c1=DX(X[0],X[1])[m],gr=GZ(X[0],X[1],X[2],X[3],j.arm1.to_numpy()[k],j.arm2.to_numpy()[k])[m]))"); assert 'GZ' in s and '350' in s; exec(s,g)
q=inspect.getsource(M.model).replace("HERE+'/sim","'"+N6+"/sim"); exec(q,g); R=g['model'](); RG=((0,20),(20,60),(60,150),(150,350))
for a,b in RG: k=(R.vax>=a)&(R.vax<b); print('capsule',a,b,'%.1f, passing the grazing cut %.2f'%(R.w[k].sum(),R.w[k&R.gr].sum()))
s=pd.read_parquet('../bigangle/cx.parquet'); s=s[(s.m1<.5)&(s.m2<.5)]; print('counters rows',len(s)); rg=np.random.default_rng(3); rep=10; s=pd.concat([s]*rep); V=[]
for i in '12': P=s[[f'g{x}{i}' for x in 'xyz']].to_numpy(float); D=s[[f'p{x}{i}' for x in 'xyz']].to_numpy(float); D/=np.linalg.norm(D,axis=1)[:,None]; D+=rg.normal(0,.02,D.shape); D/=np.linalg.norm(D,axis=1)[:,None]; V+=[P,D]
# orient outward, as the data
for q_ in (0,2): V[q_+1]*=np.where((V[q_]*V[q_+1])[:,[0,2]].sum(1)<0,-1,1)[:,None]
do,vv,c=S.lines(*V); v=vv-S.CAP; vax=np.linalg.norm(v-(v@S.AX)[:,None]*S.AX,axis=1); gr=gz(*V,s.arm1.to_numpy(),s.arm2.to_numpy()); ok=(do<20)&(np.abs(v[:,1])<45); n=s.n.to_numpy()/rep
for a,b in RG: k=ok&(vax>=a)&(vax<b); print('counters',a,b,'%.2f, passing the grazing cut %.2f'%(n[k].sum(),n[k&gr].sum()))

cc=M.DX(V[0],V[1]); import a1; w=pd.read_parquet('mine.parquet'); D=[w[[f'{c}_{x}1' for x in 'xyz']].to_numpy(float) for c in ('p0','d')]; w['c1']=M.DX(*D); w=w[(w.doca<20)&((w.Vy+35).abs()<45)]; print('own trigger line distance from the axis: ring, class, data, capsule, counters')
C=((0,20),(20,45),(45,999))
for a,b in RG:
    for lo,hi in C: k=(w.vax>=a)&(w.vax<b)&(w.c1>=lo)&(w.c1<hi); r=(R.vax>=a)&(R.vax<b)&(R.c1>=lo)&(R.c1<hi); q=ok&(vax>=a)&(vax<b)&(cc>=lo)&(cc<hi); print(a,b,lo,hi,int(k.sum()),'%.1f %.1f'%(R.w[r].sum(),n[q].sum()))
k=ok&(vax>=150)&(vax<350); u=pd.Series(n[k]).groupby(s.id.to_numpy()[k].astype(str)+s.cls.to_numpy()[k]+s.src.to_numpy()[k]).sum(); u2=pd.Series(n[k&~gr]).groupby(s.id.to_numpy()[k&~gr].astype(str)+s.cls.to_numpy()[k&~gr]).sum(); print('counters 150-350 MC error %.2f, without grazing %.2f +- %.2f'%((u**2).sum()**.5,u2.sum(),(u2**2).sum()**.5))
