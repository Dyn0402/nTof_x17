"""Pose + capsule together: poses of A and B, f, principal points (prior 25 px), k, axis, profile. Screws sigma 2 px, edges sigma 1.5 px (one per ~2 px of outline, weight 0.4), nose and neck tips common points."""
import numpy as np,pose,prof,json,sys
from scipy.optimize import least_squares
from vol import kn,Va,Vc,ana
Ed={n:prof.edges(n) for n in 'AB'}; D={n:pose.pts(n) for n in 'AB'}; X0,_,_,_=(lambda P,f,R,c:(P,f,R,c))(*pose.solve()); F0=pose.solve()[1]; v=np.load('vol.npz')['x']
def go(spp=25.,sk=.02,sf=.012,pitch=1.,drop=None,rng=None,use='AB',wE=.4):
    S={n:(D[n][0]*[pitch,pitch,1]+[220*(1-pitch)]*2+[0] if 0 else np.c_[220+(D[n][0][:,:2]-220)*pitch,D[n][0][:,2]],D[n][1]+(rng.normal(0,2,D[n][1].shape) if rng else 0)) for n in 'AB'}
    keep={n:np.array([not(drop and q[0] in drop) for q in pose.CL[n]]) for n in 'AB'}
    if rng: keep={n:keep[n]&(rng.random(len(keep[n]))>.12) for n in 'AB'}; off={n:rng.normal(0,.5) for n in 'AB'}; F=rng.normal(3145,38)
    else: off={'A':0,'B':0}; F=3145
    def un(x): return {'A':x[:6],'B':x[6:12]},x[12]*1000,x[13],{'A':x[14:16]*100,'B':x[16:18]*100},x[18:]
    def geo(P,f,k,pp,y,n):
        e=Ed[n]; uv=e[:,1:3]-pp[n]; uv=uv+np.c_[np.where(e[:,0]==0,-1,1)*off[n],np.zeros(len(e))]; d=pose.ray(P[n],f,uv,k); o=P[n][3:6]; u=np.array([y[2],-1,y[3]]); u/=np.linalg.norm(u); p=np.array([y[0],y[4],y[1]])
        m=np.cross(d,u); m/=np.linalg.norm(m,axis=1)[:,None]; w=p-o; Dd=(m*w).sum(1); dd=d@w; uu=w@u; du=d@u; s=(du*dd-uu)/(1-du**2); t=(dd-du*uu)/(1-du**2); return Dd,s,t
    def fun(x):
        P,f,k,pp,y=un(x); r=[]; u=np.array([y[2],-1,y[3]]); u/=np.linalg.norm(u); p=np.array([y[0],y[4],y[1]])
        for n in 'AB':
            r.append(((pose.pr(P[n],f,S[n][0],k)+pp[n]-S[n][1])/2)[keep[n]].ravel())
            if n in use:
                Dd,s,t=geo(P,f,k,pp,y,n); r.append(wE*(abs(Dd)-np.interp(s,kn,y[6:]))*f/t/1.5)
                q=pose.pr(P[n],f,np.array([p+u*y[5],p]),k)+pp[n]-np.array([prof.E[n][2],prof.E[n][3]]); r.append(q[:,1]/2)
        r.append(np.r_[(f-F)/(F*sf),k/sk,x[14:18]*100/spp,.3*np.diff(y[6:],2)]); return np.concatenate(r)
    x0=np.r_[X0['A'],X0['B'],F0/1000,0,0,0,0,0,v]; sc=np.r_[([.02]*3+[10]*3)*2,.02,.02,[.1]*4,5,5,.05,.05,5,5,[1]*len(kn)]
    q=least_squares(fun,x0,loss='soft_l1',x_scale=sc,max_nfev=150); P,f,k,pp,y=un(q.x); g={n:geo(P,f,k,pp,y,n) for n in 'AB'}
    rs={n:np.sqrt((((pose.pr(P[n],f,S[n][0],k)+pp[n]-S[n][1])[keep[n]])**2).mean()) for n in 'AB'}; re={n:np.sqrt((((abs(g[n][0])-np.interp(g[n][1],kn,y[6:]))*f/g[n][2])**2).mean()) for n in 'AB'}
    return q,y,g,rs,re,f,k,pp
def show(l,o):
    q,y,g,rs,re,f,k,pp=o; a=ana(y); print('%-16s cost %.0f f %.0f k %.3f pp %s screws %.1f %.1f edges %.1f %.1f | L %.1f belly %.1f waist %.1f shoulder %.1f barrel %.2f neck %.1f V %.1f'%(l,q.cost,f,k,np.r_[pp['A'],pp['B']].round(0),*rs.values(),*re.values(),*[a[z] for z in('L','belly','waist','shoulder','barrel','neck','V')]),flush=True); return a
if __name__=='__main__':
    b=go(); a=show('base',b); np.savez('joint.npz',x=b[1],kn=kn,**{f'{n}{i}':b[2][n][i] for n in 'AB' for i in (0,1)},SA=Ed['A'][:,0],SB=Ed['B'][:,0])
    for n in 'AB':
        Dd,s,t=b[2][n]; z=Ed[n][:,0]; h=[(lambda i:np.interp(kn,s[i][np.argsort(s[i])],abs(Dd[i])[np.argsort(s[i])]))(z==j) for j in (0,1)]; print('  own OD photo',n,dict(zip(kn.astype(int).tolist(),(h[0]+h[1]).round(1).tolist())))
    print('  fit OD',(2*b[1][6:]).round(1).tolist())
    show('pp fixed',go(spp=1)); show('pp loose',go(spp=60)); show('k fixed',go(sk=.001)); show('k loose',go(sk=.05)); show('no bottom',go(drop='b')); show('no left',go(drop='l')); show('pitch 54.8',go(pitch=54.8/55)); show('edge weight 0.15',go(wE=.15)); show('f loose',go(sf=.05))
    rng=np.random.default_rng(2); T=[]
    for i in range(30): o=go(rng=rng); T.append(ana(o[1]))
    T=[t for t in T if 88<t['L']<108]; print('boot',len(T),{k:(round(np.mean([t[k] for t in T]),2),round(np.std([t[k] for t in T]),2)) for k in a})
    json.dump(dict(base=a,sd={k:float(np.std([t[k] for t in T])) for k in a}),open('joint.json','w'),default=float)
