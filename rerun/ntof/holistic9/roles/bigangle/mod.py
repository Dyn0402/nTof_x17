"""mod.py -- neigh's model (nb4, own geometry per pair) without cuts on doca, height and vertex -> mod_all.parquet; keeps place and slope of the second track. arg xs=<rad> extra error on soft tracks: gas term factor"""
import sys,os; HOME=os.getcwd(); N6='/media/ucla/work/ntof_pass2/holistic6/neigh'; sys.path.insert(0,N6); os.chdir(N6); ARG=sys.argv[1:]; sys.argv=['x','spec']; import nb4 as M; from nb4 import *; import inspect; os.chdir(HOME)
def DC(P,D): n=np.cross(D,S.AX); n/=np.linalg.norm(n,axis=1)[:,None]; return ((P-S.CAP)*n).sum(1)
M.DC=DC
def PLC(z,i):
    a=z['arm'+i].to_numpy(); G=z[[f'g{c}{i}' for c in 'xyz']].to_numpy(float); P=z[[f'p{c}{i}' for c in 'xyz']].to_numpy(float); n=np.where(np.isin(a,(2,3)),2,0); r=np.arange(len(z)); NR=np.array([239.1,-239.1,239.6,-239.6])[a]; Q=G+((NR-G[r,n])/P[r,n])[:,None]*P; C=np.array([-12.2,-35.,-5.7]); h=np.abs(NR-C[n]); return (Q[r,2-n]-C[2-n])/h,(Q[:,1]-C[1])/h
M.PLC=PLC; g=M.__dict__; s=inspect.getsource(M.smear); assert "m=ok&(doca<20)&(np.abs(v[:,1])<45)&(vax<150)" in s
s=s.replace("m=ok&(doca<20)&(np.abs(v[:,1])<45)&(vax<150)","m=ok&(doca<300)").replace("doca=doca[m]))","doca=doca[m],c1=DC(X[0],X[1])[m],c2=DC(X[2],X[3])[m]))"); exec(s,g)
q=inspect.getsource(M.model).replace("HERE+'/sim","'"+N6+"/sim").replace("m.assign(w=r*f,pair=p","m.assign(w=r*f,t=x,pair=p,o=y,vz=z.gy2.to_numpy()[m.k],ke1=z.ke1.to_numpy()[m.k],px_=PLC(z,'2')[0][m.k],py_=PLC(z,'2')[1][m.k]"); exec(q,g); R=g['model'](); R['vax']=R.vax.astype('float32'); R.to_parquet('mod_all.parquet'); print(len(R),R.w.sum()); b=(R.doca<20)&(R.vy.abs()<45); print('check',[round(R.w[b&(R.vax>=x)&(R.vax<y)].sum(),1) for x,y in ((0,20),(20,60),(60,100),(100,150))])
