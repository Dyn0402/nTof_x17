"""per event: primary path on a 0.5 mm depth grid (float32), exit slope, max single deflection, energy loss, and deposits in 14 depth bins (sum q, sum q*(x - x_primary))"""
import numpy as np,sys,os
O=os.path.dirname(os.path.abspath(__file__)); tag=sys.argv[1]; b=np.memmap(f'{O}/out/{tag}.bin',np.uint8,'r').tobytes()
zg=np.linspace(0,30,61); ed=np.linspace(0,30,15); off=0; X=[];E=[];Q=[];C=[];Q1=[]
while off<len(b):
    n,st=np.frombuffer(b,np.int32,2,off); h=np.frombuffer(b,np.float32,6,off+8); p=np.frombuffer(b,np.float32,3*n,off+32).reshape(n,3).astype(float); off+=32+12*n
    nd=np.frombuffer(b,np.int32,1,off)[0]; d=np.frombuffer(b,np.float32,3*nd,off+4).reshape(nd,3).astype(float); off+=4+12*nd
    z=p[:,2]; mono=np.all(np.diff(z)>=0)
    if st!=1 or not mono: E.append((st,np.nan,h[2],h[0]-h[1],np.nan)); X.append(np.full(61,np.nan)); Q.append(np.zeros(14));C.append(np.zeros(14)); continue
    k=np.r_[True,np.diff(z)>0]; X.append(np.interp(zg,z[k],p[k,0])); E.append((st,h[3]/h[5],h[2],h[0]-h[1],d[:,2].sum()))
    i=np.clip(np.digitize(d[:,1],ed)-1,0,13); dx=d[:,0]-np.interp(d[:,1],z[k],p[k,0]); Q.append(np.bincount(i,d[:,2],14)); C.append(np.bincount(i,d[:,2]*dx,14))
np.savez_compressed(f'{O}/out/{tag}.npz',X=np.array(X,np.float32),E=np.array(E),Q=np.array(Q,np.float32),C=np.array(C,np.float32)); print(tag,len(X))
