"""grazing cut applied to the Geant4 expectation; then sideband estimate of chance in the data"""
import sys,os; HOME=os.getcwd(); N6='/media/ucla/work/ntof_pass2/holistic6/neigh'; sys.path.insert(0,N6); os.chdir(N6); sys.argv=['x','spec']; import nb4 as M; from nb4 import *; import inspect; os.chdir(HOME); sys.path.insert(0,HOME)
NRM=np.array([224.,-224.,224.,-224.])
def gz(P1,D1,P2,D2,a1,a2):
    r=np.arange(len(P1)); mids=[]
    for P,D,a in ((P1,D1,a1),(P2,D2,a2)): n=np.where(a>=2,2,0); mids.append(P+((NRM[a]-P[r,n])/D[r,n])[:,None]*D)
    pp=lambda P,D,Q:np.linalg.norm((Q-P)-((Q-P)*D).sum(1)[:,None]*D,axis=1); sl=lambda D,a:np.abs(D[r,np.where(a>=2,0,2)]/D[r,np.where(a>=2,2,0)])
    m2,m1=pp(P1,D1,mids[1]),pp(P2,D2,mids[0]); s2,s1=sl(D1,a2),sl(D2,a1); return ((m2<40)&(s2>1.2))|((m1<40)&(s1>1.2))
M.GZ=gz; g=M.__dict__; s=inspect.getsource(M.smear).replace("m=ok&(doca<20)&(np.abs(v[:,1])<45)&(vax<150)","m=ok&(doca<20)&(np.abs(v[:,1])<45)&(vax<350)").replace("doca=doca[m]))","doca=doca[m],gr=GZ(X[0],X[1],X[2],X[3],j.arm1.to_numpy()[k],j.arm2.to_numpy()[k])[m]))"); assert 'GZ' in s and '350' in s; exec(s,g)
q=inspect.getsource(M.model).replace("HERE+'/sim","'"+N6+"/sim"); exec(q,g); R=g['model'](); RG=((0,20),(20,60),(60,150),(150,350))
for a,b in RG: k=(R.vax>=a)&(R.vax<b); print('capsule',a,b,'%.1f, passing the grazing cut %.2f'%(R.w[k].sum(),R.w[k&R.gr].sum()))
s=pd.read_parquet('../bigangle/cx.parquet'); s=s[(s.m1<.5)&(s.m2<.5)]; print('counters rows',len(s)); rg=np.random.default_rng(3); rep=10; s=pd.concat([s]*rep); V=[]
for i in '12': P=s[[f'g{x}{i}' for x in 'xyz']].to_numpy(float); D=s[[f'p{x}{i}' for x in 'xyz']].to_numpy(float); D/=np.linalg.norm(D,axis=1)[:,None]; D+=rg.normal(0,.02,D.shape); D/=np.linalg.norm(D,axis=1)[:,None]; V+=[P,D]
# orient outward, as the data
for q_ in (0,2): V[q_+1]*=np.where((V[q_]*V[q_+1])[:,[0,2]].sum(1)<0,-1,1)[:,None]
do,vv,c=S.lines(*V); v=vv-S.CAP; vax=np.linalg.norm(v-(v@S.AX)[:,None]*S.AX,axis=1); gr=gz(*V,s.arm1.to_numpy(),s.arm2.to_numpy()); ok=(do<20)&(np.abs(v[:,1])<45); n=s.n.to_numpy()/rep
for a,b in RG: k=ok&(vax>=a)&(vax<b); print('counters',a,b,'%.2f, passing the grazing cut %.2f'%(n[k].sum(),n[k&gr].sum()))
from a2 import *
w=pd.read_parquet('mine.parquet')
def hx(P1,D1,P2,D2):  # horizontal crossing: distance to axis, height difference, mean height
    a,b,c_,d=P1[:,[0,2]],D1[:,[0,2]],P2[:,[0,2]],D2[:,[0,2]]; den=b[:,0]*d[:,1]-b[:,1]*d[:,0]; u=c_-a; s=(u[:,0]*d[:,1]-u[:,1]*d[:,0])/den; X=a+s[:,None]*b; t=((X-c_)*d).sum(1)/(d*d).sum(1); y1=P1[:,1]+s*D1[:,1]; y2=P2[:,1]+t*D2[:,1]; return np.hypot(X[:,0]+12.2,X[:,1]+5.7),y2-y1,(y1+y2)/2
def cls(d,h=None):
    h=d if h is None else h; o=add(d,h); r,dy,ym=hx(vec(d,'p0',1),vec(d,'d',1),vec(h,'p0',2),vec(h,'d',2)); H=(((o.hm2<40)&(o.sl2>1.2))|((o.hm1<40)&(o.sl1>1.2))).to_numpy(); return (r>=150)&(r<350)&(np.abs(ym+35)<45),dy,H
B=np.r_[-300,-200,-100:101:20,200,300]; k,dy,H=cls(w); print('bins',B.tolist()); print('data place matches in plan',np.histogram(dy[k&H],B)[0].tolist()); print('data does not match',np.histogram(dy[k&~H],B)[0].tolist())
A1=np.zeros(len(B)-1);A2=A1.copy()
for lab,g_ in w.groupby('lab'):
    for _ in range(200): h=g_.iloc[rng.permutation(len(g_))]; k,dy,H=cls(g_,h); A1+=np.histogram(dy[k&H],B)[0]/200; A2+=np.histogram(dy[k&~H],B)[0]/200
print('mixed, matches',A1.round(1).tolist()); print('mixed, not',A2.round(1).tolist())
