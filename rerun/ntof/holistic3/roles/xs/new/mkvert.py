"""mkvert.py <tag> <case> [n] -- 12B points for Geant4 drawn from prof12's fibre map (beam, attenuation, tilt), world coordinates at the adopted pose (x -14.78, y -35, z -9.51, slopes -0.0489, 0.1594) -> v_<tag>.csv and profile_<tag>.txt (outer surface, local z r)"""
import sys; from prof12 import *; from final12 import shape
CASES=dict(A2=(shape(1.,'thick'),1.,.6),B2=(shape(PUBL,'thick'),PUBL,.5),drawn=(outer('drawn'),1.,.6),a=(case_ab(),1.,.6),b=(case_ab(25.4,'may'),1.,.6),pubd=((yA,np.where(rA>0,rA*PUBL+1.2,0)),PUBL,.5))
def points(case,n,rng,off=(10.9,7.),ax=-.0489,az=.1594,dL=.175,dy=.5):
    (so,ro),l,wl=CASES[case]; nn=(1+ax*ax+az*az)**.5; D0=[dens(19.475+dL+q,off,1.,0.) for q in(-.05,.05)]; T=np.ones_like(GX); I=[];W=[];ys=np.arange(-52,68,dy)
    for j,y in enumerate(ys):
        s=(ax*GX+y+az*GZ)/nn; r=np.sqrt(np.maximum(GX**2+y*y+GZ**2-s*s,0)); R=np.interp(s,so,ro,left=-9,right=-9); ra=l*np.interp(s,yA,rA,left=-9,right=-9); ra=np.where(s>51,1.6,ra); al=(r<ra)&(s<=51); m=(r>=ra)&(r<R); q=np.clip((y+50)/100,0,1); f=((1-q)*D0[0]+q*D0[1])*m*T; k=np.flatnonzero(f>0); I.append(np.c_[np.full(len(k),j),k]); W.append(f.ravel()[k]); he=(r<ra-wl)&(s<21); T=T*np.exp(-dy/10*(m*.0862+(al&~he)*.0753+he*.0075))
    I=np.concatenate(I);W=np.concatenate(W);P=np.zeros((0,3)); S=np.zeros(0)
    while len(P)<n:
        c=I[rng.choice(len(W),n,p=W/W.sum())]; x=GX.ravel()[c[:,1]]+.4*(rng.random(n)-.5); z=GZ.ravel()[c[:,1]]+.4*(rng.random(n)-.5); y=ys[c[:,0]]+dy*(rng.random(n)-.5); s=(ax*x+y+az*z)/nn; r=np.sqrt(np.maximum(x*x+y*y+z*z-s*s,0)); ok=(r>l*np.interp(s,yA,rA,left=0,right=0)+.02)&(r<np.interp(s,so,ro,left=0,right=0)-.02); P=np.r_[P,np.c_[x,y,z][ok]]; S=np.r_[S,s[ok]]
    return P[:n],S[:n]
if __name__=='__main__':
    t,c=sys.argv[1:3]; n=int(sys.argv[3]) if len(sys.argv)>3 else 200000; P,S=points(c,n,np.random.default_rng(12)); so,ro=CASES[c][0]
    np.savetxt(f'profile_{t}.txt',np.c_[so,ro],fmt='%.4f'); P=P+[-14.78,-35,-9.51]
    open(f'v_{t}.csv','w').write('volume,x_mm,y_mm,z_mm\n'+''.join(f'He3Cap_CFRP,{a:.3f},{b:.3f},{d:.3f}\n' for a,b,d in P)); print(t,'mean',P.mean(0).round(2),'rms',P.std(0).round(2),'parts',(np.bincount(np.digitize(S,(-20,20,35)))/n).round(3))
