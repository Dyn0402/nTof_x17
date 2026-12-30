"""cls.py -- which line misses the capsule axis. Expectation rebuilt from neigh's functions (own geometry per pair), keeping the smeared lines. -> cls_mod.parquet"""
import sys,os; HOME6=os.getcwd(); sys.path.insert(0,'../neigh'); os.chdir('../neigh'); sys.argv=['x','spec']; import nb4 as M; from nb4 import *; import inspect; os.chdir(HOME6)
s=inspect.getsource(M.smear).replace("doca=doca[m]))","doca=doca[m],Vx=V[m,0],Vz=V[m,2],c1=DC(X[0],X[1])[m],c2=DC(X[2],X[3])[m]))").replace("(vax<150)","(vax<350)")
def DC(P,D):
    n=np.cross(D,S.AX); n/=np.linalg.norm(n,axis=1)[:,None]; return ((P-S.CAP)*n).sum(1)
M.DC=DC; g=M.__dict__; exec(s,g); sys.stdout.reconfigure(line_buffering=True); src=inspect.getsource(M.model)
src=src.replace("HERE+'/sim","'../neigh/sim").replace("m.assign(w=r*f,pair=p","m.assign(w=r*f,t=x,pair=p"); exec(src,g)
if __name__=='__main__':
    os.chdir('../neigh'); R=g['model'](); os.chdir(HOME6); R.to_parquet('cls_mod.parquet'); print(R.groupby(pd.cut(R.vax,[0,20,60,100,150,200,250,350])).w.sum())
