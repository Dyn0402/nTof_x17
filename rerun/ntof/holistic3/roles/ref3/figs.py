from capfit import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
c,pp,f,k=cam=load('skip'); A=edges(); x,r,y,t,D,a=fit(cam,A); u=np.array([x[2],1,x[3]]); u/=np.linalg.norm(u); P0=np.array([x[0],-35,x[1]]); fig,ax=plt.subplots(1,4,figsize=(14,4.6))
for i,q in enumerate(ax):
    im=cv2.imread(glob.glob(f'../photos/2026-12-26_zip/*20260722_{N[i]}*')[0])[...,::-1]; (x0,y0)=E[i][0]; q.imshow(np.clip(255*(im/200.)**.6,0,255).astype(np.uint8)); q.set_xlim(x0-15,x0+175); q.set_ylim(y0+190,y0-15); q.set_xticks([]); q.set_yticks([])
    yy=np.linspace(-58,-18,40); S=P0+((yy+35)/u[1])[:,None]*u; view=S-c[i,3:]; n=np.cross(view,u); n/=np.linalg.norm(n,axis=1)[:,None]
    for R,col,l in ((np.interp(yy,(-52,-42,-32,-22),x[4:]),'cyan','fit, mean 25.2 mm'),(np.full(40,11.5),'red','23.0 mm (drawing)')):
        for s in (-1,1): p=proj(np.repeat(c[i:i+1],40,0),np.repeat(pp[i:i+1],40,0),f,k,S+s*R[:,None]*n)[0]; q.plot(p[:,0],p[:,1],color=col,lw=1.2,label=l if s>0 else None)
    m=a==i; q.plot(A[m,2],A[m,3],'w.',ms=2); q.set_title(f'22 July, {N[i]}',fontsize=9)
ax[0].legend(fontsize=7,loc='lower left'); plt.tight_layout(); plt.savefig('fig_capsule_od.png',dpi=130)
