"""tbins.py -- is the low-energy excess of A and D a capture tail? 12B-equivalent rate per arm in time slices of 25-74 ms, low plastic band (edge to 1.25 x edge) and high (> 1.8 x edge), cosmics subtracted. -> tbins.csv"""
from cells import *; import glob
H='/media/ucla/work/ntof_pass2/holistic/scint/'; T=[12,16,20,25,30,35,40,50,62,74]; A=np.zeros((9,4,3,2)); 
C=pd.read_parquet('cos.parquet'); 
def fill(d,t,par):
    a=d.arm.to_numpy(); p=(d[['p1','p2']].to_numpy()/TP[a]).max(1); g=(d[['s0','s1','s2','s3']].to_numpy()/TW[a]).max(1); H=np.zeros((9,4,3,2)); k=(p>=1)&(g>=1)&(t>=T[0])&(t<T[-1]); b=np.digitize(p,[1.25,1.8]); np.add.at(H,(np.digitize(t[k],T)-1,a[k],b[k],par[k]),1); return H
for f in sorted(glob.glob(H+'cand2/*.parquet')):
    c=pd.read_parquet(f,columns=['s0','s1','s2','s3','p1','p2','arm','t','run']); c=c[(c.t>12)&(c.t<74)]; A+=fill(c,c.t.to_numpy(),(c.run%2).to_numpy())
X_=fill(C,np.full(len(C),13.),np.zeros(len(C),int))[0,:,:,0]/X['cos_live_ms']; rows=[]
for i in range(9):
    w=T[i+1]-T[i]; tf=np.exp(-T[i]/29.14)-np.exp(-T[i+1]/29.14); n=A[i].sum(-1); Y=(n-X_*X['bunches']*w)/Q/tf; e=np.sqrt(n+X_*X['bunches']*w)/Q/tf
    print(f'{T[i]}-{T[i+1]} low',Y[:,0].round(2),'mid',Y[:,1].round(2),'high',Y[:,2].round(2),'+-',e[:,0].round(2)); rows+= [dict(t0=T[i],t1=T[i+1],arm=ARM[a],band=b,Y=Y[a,b],err=e[a,b]) for a in range(4) for b in range(3)]
pd.DataFrame(rows).to_csv('tbins.csv',index=False)
S0=sim(EP,EW)[0]; print(S.wx.describe(),S[S.g0>.4].groupby('A').wx.describe(),S[S.g3>.4].groupby('A').wx.describe())
