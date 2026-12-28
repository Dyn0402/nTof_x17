"""Tube (1/8 inch = 3.18 mm) next to the capsule: width by the same edge finder, depth from the published coil path projected in our cameras (nearest point)."""
from capfit import *
P=[p for p in json.load(open('/home/dylan/PycharmProjects/nTof_x17/ear2_room/changes/r2_he3.json'))['add'] if p['id']=='h3_coil'][0]; Q=np.array(P['pts'])[60:]
c,pp,f,k=load('skip'); im={}
for i in range(4):
    u,z=proj(np.repeat(c[i:i+1],len(Q),0),np.repeat(pp[i:i+1],len(Q),0),f,k,Q); I=cv2.imread(glob.glob(f'../photos/2026-12-26_zip/*20260722_{N[i]}*')[0]).astype(float); G=[gaussian_filter(I[...,q],1.) for q in range(3)]
    out=[]
    for j in range(1,len(Q)-1):
        t=u[j+1]-u[j-1]; t/=np.linalg.norm(t); n=np.array([-t[1],t[0]]); w=np.arange(-45,45.05,.1); s=u[j]+w[:,None]*n
        if (s<5).any() or (s[:,0]>2990).any() or (s[:,1]>3990).any(): continue
        v=np.array([map_coordinates(g,[s[:,1],s[:,0]],order=1) for g in G]).mean(0); 
        # brightest ridge of ~13 px
        W=3.18*f/z[j]; kk=np.ones(int(W*10))/int(W*10); ring=np.convolve(v,kk,'same')-.5*(np.interp(w-W,w,v)+np.interp(w+W,w,v)); m=ring.argmax()
        if ring[m]<35: continue
        g=np.gradient(v,.1); L=slice(max(0,m-int(W*8)),m-int(W*2)); R=slice(m+int(W*2),m+int(W*8)); l=w[L][g[L].argmax()]; r=w[R][g[R].argmin()]; out.append(((r-l)*z[j]/f,Q[j,1],z[j],ring[m]))
    o=np.array(out); print(N[i],len(o),'median OD',np.median(o[:,0]).round(2),'mean',o[:,0].mean().round(2),'sd',o[:,0].std().round(2),'lowest part y<120',np.median(o[o[:,1]<140,0]).round(2) if (o[:,1]<140).any() else None)
