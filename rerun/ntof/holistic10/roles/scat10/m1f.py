"""Model of neighbour pairs, own geometry per pair, no cut on line distance/height/vertex beyond 350 mm; keeps c1,c2, height misses and origin of the second electron -> mod_f.parquet"""
import sys,os,glob,inspect; HOME=os.getcwd(); N6='/media/ucla/work/ntof_pass2/holistic6/neigh'; sys.path.insert(0,N6); os.chdir(N6); sys.argv=['x','spec']; import nb4 as M; from nb4 import *; os.chdir(HOME)
def DC(P,D):
    n=np.cross(D,S.AX); n/=np.linalg.norm(n,axis=1)[:,None]; return ((P-S.CAP)*n).sum(1)
def HC(P,D): # height at closest approach to the axis, relative to capsule
    a=P-S.CAP; b=(D@S.AX); s=((a@S.AX)*b-(a*D).sum(1))/np.maximum(1-b*b,1e-6); return a[:,1]+s*D[:,1]

def CH(z,k):
    P=z[['gx2','gy2','gz2']].to_numpy(float); D=z[['px2','py2','pz2']].to_numpy(float); a=z.arm2.to_numpy(); n=np.where(a>=2,2,0); r=np.arange(len(z)); D=D/np.abs(D[r,n])[:,None]; D*=np.sign((D*P)[r,n])[:,None]; Q=P+15*D-S.CAP; d=np.abs(Q[r,n]); return dict(su=(Q[r,2-n]/d)[k],sv=(Q[:,1]/d)[k])
def TM(D,a): n=np.where(a>=2,2,0); r=np.arange(len(D)); q=np.abs(D[r,n]); return D[r,2-n]/q,D[:,1]/q
M.TM=TM; M.CH=CH; M.DC=DC;M.HC=HC; g=M.__dict__
s=inspect.getsource(M.smear).replace("m=ok&(doca<20)&(np.abs(v[:,1])<45)&(vax<150)","m=ok").replace("doca=doca[m]))","doca=doca[m],c1=DC(X[0],X[1])[m],c2=DC(X[2],X[3])[m],tmu=TM(X[3],j.arm2.to_numpy()[k])[0][m],tmv=TM(X[3],j.arm2.to_numpy()[k])[1][m],h1=HC(X[0],X[1])[m],h2=HC(X[2],X[3])[m]))"); assert 'c2=DC' in s; exec(s,g)
q=inspect.getsource(M.model).replace('r2_*','f13_*').replace("HERE+'/sim","'"+HOME+"/full").replace("m.assign(w=r*f,pair=p","m.assign(w=r*f,t=x,pair=p,j2=z.track2.to_numpy()[m.k],rid=z.id.to_numpy()[m.k],a2=z.arm2.to_numpy()[m.k],op2=z.op2.to_numpy()[m.k],pl2=z.plas2.to_numpy()[m.k],own2=z.own_w2.to_numpy()[m.k],t2u=z.tu2.to_numpy()[m.k],t2v=z.tv2.to_numpy()[m.k],**CH(z,m.k)"); assert 'j2=' in q; exec(q,g); R=g['model']()
R['w']=R.w.astype('float32'); new=sorted(f[:-6] for f in glob.glob(HOME+'/full/f13_*_n.txt')); O=[]
u=R[R.kind=='b12'][['rid','a2','j2']].drop_duplicates(); r=u.rid//10**8
for i,b in enumerate(new):
    z=u[r==i]; t=pd.read_parquet(b+'_tracks.parquet',columns=['event','arm','track','ox','oy','oz','ov','op','parent']); t['rid']=i*10**8+t.event; O.append(z.merge(t.drop(columns=['event','op']).rename(columns=dict(arm='a2',track='j2')),on=['rid','a2','j2'],how='left').drop_duplicates(['rid','a2','j2']))
R=R.merge(pd.concat(O),on=['rid','a2','j2'],how='left'); print(len(R),R.w.sum(),new[:2],len(new)); R.to_parquet('mod_f.parquet')
