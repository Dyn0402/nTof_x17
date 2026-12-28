import sys; AR=list(sys.argv); import ortho; from ortho import *; sys.argv=AR
from scipy.optimize import least_squares as LS
def back(i,y,p): # ortho coords -> pixel
    return proj(c[i:i+1],f[i:i+1],k,np.array([[p[0],y,p[1]]]))[0][0]
# clicked corners (x,z on the y=220 sheet of each photo) -> pixels
Pt={'Ar':{0:(218.8,206.3),1:(211.3,200.6),2:(216.9,201.9),3:(218.5,208.8)},'Dt':{0:(217.1,-239.4),1:(216.9,-232.5),3:(225,-225.3)},
    'Cr':{1:(247.8,-239.4),2:(244.1,-234.4),3:(256.3,-232.5)}}
def run(tag):
    b=np.load(f'ba_{tag}.npz'); 
    global c,f,k; px={}
    for n,d in Pt.items(): px[n]=[(i,*back(i,220,p)) for i,p in d.items()]
    only={n:back(3,220,p) for n,p in {'Al':(-229.4,220.6),'Bt':(-243.8,-243.1),'Bb':(-229.8,215.0),'Db':(225.3,233.1),'Dt':(225,-225.3),'Ar':(218.5,208.8),'Cr':(256.3,-232.5)}.items()}
    c,f,k=b['c'],b['f'],b['k']; X=b['X']
    T3={n:tri(c,f,k,o) for n,o in px.items()}
    for n in T3:
        r=[np.linalg.norm(proj(c[i:i+1],f[i:i+1],k,T3[n][None])[0][0]-[u,v]) for i,u,v in px[n]]; print(tag,n,T3[n].round(1),'res px',np.round(r,1))
    # plane from sift points on the frame tops
    m=(np.maximum(abs(X[:,0]),abs(X[:,2]))>212)&(np.maximum(abs(X[:,0]),abs(X[:,2]))<246)&(abs(X[:,1]-215)<40); Q=X[m]
    best=(0,None); rng=np.random.default_rng(0)
    for _ in range(4000):
        q=Q[rng.choice(len(Q),3,False)]; nn=np.cross(q[1]-q[0],q[2]-q[0]); L=np.linalg.norm(nn)
        if L<1e4: continue
        nn/=L; 
        if abs(nn[1])<.95: continue
        d=abs((Q-q[0])@nn)<0.8
        if d.sum()>best[0]: best=(d.sum(),d)
    q=Q[best[1]]; q0=q.mean(0); nn=np.linalg.svd(q-q0)[2][2]; nn*=np.sign(nn[1]); print(tag,'plane pts',best[0],'of',len(Q),'normal',nn.round(4),'y0',(q0@nn/nn[1]).round(1),'spread x',np.ptp(q[:,0]).round(),'z',np.ptp(q[:,2]).round())
    def hit(i,u):
        x=(np.array(u)-[W/2,HH/2])/f[i]; y=x.copy()
        for _ in range(8): r2=(y**2).sum(); y=x/(1+k[0]*r2+k[1]*r2**2)
        d=np.r_[y,1]@Ro.from_rotvec(c[i,:3]).as_matrix(); return c[i,3:]+d*(((q0-c[i,3:])@nn)/(d@nn))
    H={n:hit(3,u) for n,u in only.items()}
    L=lambda a,b:np.linalg.norm(H[a]-H[b])
    print(tag,'photo4 on plane: A',L('Al','Ar').round(1),'B(z)',L('Bt','Bb').round(1),'D',L('Dt','Db').round(1),'| triangulated corners on plane dev',{n:float(((T3[n]-q0)@nn).round(1)) for n in T3})
    print(tag,'angle D-A',np.degrees(np.arccos((H['Dt']-H['Db'])@(H['Al']-H['Ar'])/L('Dt','Db')/L('Al','Ar'))).round(2))
    return nn,q0,H,(c,f,k,X)
if __name__=='__main__':
    c0,f0,k0=c,f,k
    for t in sys.argv[1:] or ('tight',):
        c,f,k=c0,f0,k0; run(t)
