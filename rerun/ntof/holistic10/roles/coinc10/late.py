"""late.py -- partners at 40-79 ms split in time (run 224570): falling (12B) and constant (cosmic) part of tags and partners -> late.json"""
import json; from coin import *; z=np.load(B+'w_224570.npz'); nb=len(z['bunches']); pl,wa,li,Q=load(224570); o=np.load('off_224570.npz'); E4=[40,46,52,58,65,72,79.]; n=np.zeros(6); y=np.zeros((6,4)); es=[]
for i in range(8):
    k,t,E=pl[i]; m=(E>3)&(E<7)&(t>40); n+=np.histogram(t[m],E4)[0]
    for src,L,ofs,th,c in((pl,range(8),o['off'],.5,0),(wa,sorted(wa),o['ow'],.3,2)):
        for j in L:
            aj=j//2 if c==0 else j//4
            if aj==i//2: continue
            p,q=near(src[j][0],k[m],ofs[i,j]-9,ofs[i,j]+9); g=src[j][2][q]>th; y[:,c+int(OPP[i//2]==aj)]+=np.histogram(t[m][p[g]],E4)[0]; es+=src[j][2][q[g]].tolist() if c==0 else []
X=np.array([29.14*(np.exp(-a/29.14)-np.exp(-b/29.14)) for a,b in zip(E4[:-1],E4[1:])]); dt=np.diff(E4); A=np.c_[X,dt]
def fit(v): w=1/np.maximum(v,1); C=np.linalg.inv((A.T*w)@A); return C@(A.T*w)@v,np.sqrt(np.diag(C))
R=dict(bunches=nb,Q=Q); 
for nm,v in [('tags',n)]+[(a,y[:,i]) for i,a in enumerate(('P nb','P op','W nb','W op'))]: x,e=fit(v); R[nm]=dict(b12=x[0],eb=e[0],const=x[1],ec=e[1]); print(nm,v.tolist(),'12B amplitude %.1f+-%.1f per ms at 0, constant %.2f+-%.2f per ms'%(x[0],e[0],x[1],e[1]),'rate const %.1f Hz'%(1e3*x[1]/nb))
print('12B partner share %',{a:(round(100*R[a]['b12']/R['tags']['b12'],2),round(100*R[a]['eb']/R['tags']['b12'],2)) for a in('P nb','P op','W nb','W op')},'bunches',nb,'partner energies',np.histogram(es,[.5,1,2,3,5,8,12,20])[0]); json.dump(R,open('late.json','w'))
