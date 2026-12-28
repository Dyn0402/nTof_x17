import sys,json,os; sys.path.insert(0,'model'); os.environ.setdefault('EAR2_PHOTOS','ph')
import numpy as np, photo
P={q['photo']:q for q in json.load(open('poses.json'))}
def cam(n): return photo.Cam(P[n],photo.small(n).size)
def hit(C,uv,ax,v): d=C.ray(*uv); i='xyz'.index(ax); return C.c+d*(v-C.c[i])/d[i]
def tri(L):
    A=np.zeros((3,3));b=np.zeros(3)
    for C,uv in L: d=C.ray(*uv); M=np.eye(3)-np.outer(d,d); A+=M; b+=M@C.c
    X=np.linalg.solve(A,b); return X,[float(np.hypot(*(C(X)[0][0]-uv))) for C,uv in L]
