"""Own structure from motion on the five photos of 22 July: SIFT matches, bundle adjustment with one f, k1, k2 (all the same phone lens; f per photo free within a prior)."""
import cv2,numpy as np,glob,itertools,json,sys
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
Z='/media/ucla/work/ntof_pass2/holistic3/photos/2026-12-26_zip/'
N=['081055216','081056955','081059546','081100684','081103294']
W,HH=3000,4000; F0=2790.
im=[cv2.imread(glob.glob(Z+f'*20260722_{n}*')[0],0) for n in N]
S=cv2.SIFT_create(nfeatures=40000,contrastThreshold=0.015)
cl=cv2.createCLAHE(3,(16,16))
kd=[S.detectAndCompute(cl.apply(i),None) for i in im]
K=np.array([[F0,0,W/2],[0,F0,HH/2],[0,0,1]])
par={}
def find(a):
    while par.get(a,a)!=a: a=par[a]
    return a
bf=cv2.BFMatcher()
rel={}
for a,b in itertools.combinations(range(5),2):
    m=bf.knnMatch(kd[a][1],kd[b][1],k=2); g=[x for x,y in m if x.distance<0.75*y.distance]
    mb={}
    for x in bf.match(kd[b][1],kd[a][1]): mb[x.queryIdx]=x.trainIdx
    g=[x for x in g if mb.get(x.trainIdx)==x.queryIdx]
    if len(g)<20: print(N[a],N[b],len(g)); continue
    p=np.array([kd[a][0][x.queryIdx].pt for x in g]);q=np.array([kd[b][0][x.trainIdx].pt for x in g])
    E,ms=cv2.findEssentialMat(p,q,K,cv2.RANSAC,0.9999,4.0,maxIters=20000); ms=ms.ravel()>0
    n,R,t,_=cv2.recoverPose(E,p[ms],q[ms],K)
    print(N[a],N[b],len(g),ms.sum(),'front',n); rel[a,b]=(R,t,ms.sum())
    if ms.sum()<25: continue
    for x,o in zip(g,ms):
        if o:
            u,v=find((a,x.queryIdx)),find((b,x.trainIdx))
            if u!=v: par[u]=v
tr={}
for a in range(5):
    for i in range(len(kd[a][0])):
        if (a,i) in par or any(False for _ in ()): tr.setdefault(find((a,i)),[]).append((a,i))
roots=set(find(k) for k in par)
for r in roots: tr.setdefault(r,[]); 
for r in roots:
    if r not in tr[r]: tr[r].append(r)
T=[t for t in tr.values() if len(t)>=2 and len({a for a,_ in t})==len(t)]
print('tracks',len(T),[sum(len(t)==k for t in T) for k in (2,3,4,5)])
json.dump([[(a,*map(float,kd[a][0][i].pt)) for a,i in t] for t in T],open('tracks.json','w'))
