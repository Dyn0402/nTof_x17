"""single.py [closure] -- capsule pose from single 12B tracks relative to the capsule of the simulation (method on BOARD). -> single3.csv, single3_bins.csv
Per arm: horizontal view h (x for A C, z for D B) and height y. c = crossing with the plane through the source, perpendicular to the arm. In a bin of mesh position p: c_data ~ sim(c - d) (1-f) + flat f. d(p) = d0 + s (p - p0)/D: s = shift of the source towards the chamber (a scale error of the angles does the same)."""
import sys,os,glob; HERE=os.getcwd(); P2='/media/ucla/work/ntof_pass2/holistic4/pairs2'; sys.path.insert(0,P2); os.chdir(P2)
import numpy as np,pandas as pd,simlib; from pairs import orient; os.chdir(HERE)
CX,CZ=-11.2,-4.4; R=239.6; ID=dict(D=0,B=1,A=2,C=3); rng=np.random.default_rng(3); CL='closure' in sys.argv
def cross(P,T,a):   # P mesh positions (x,y,z), T = tangents (dh/dn, dy/dn) with n the coordinate along the arm's axis
    i=2 if a in 'AC' else 0; h=P[:,0] if a in 'AC' else P[:,2]; n=(CZ if a in 'AC' else CX)-P[:,i]; return h,h+T[:,0]*n,P[:,1],P[:,1]+T[:,1]*n
def simarm(S,a,rep,s=0.):
    q=S[(S.arm==ID[a])&S.tr&S.trk]; q=q.iloc[np.tile(np.arange(len(q)),rep)]; i=2 if a in 'AC' else 0; P=q[['gx','gy','gz']].to_numpy(float); V=q[['px','py','pz']].to_numpy(float); T=np.stack([V[:,0 if i==2 else 2]/V[:,i],V[:,1]/V[:,i]],1); m=np.sign(P[:,i])*R-P[:,i]; P=P.copy(); P[:,0 if i==2 else 2]+=T[:,0]*m; P[:,1]+=T[:,1]*m; P[:,i]+=m; T=T+simlib.err(T,a,rng,'cos',s); k=np.abs(T).max(1)<.5; return cross(P[k],T[k],a)
def dat(off=False):
    d=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(P2+'/cache/sel/*.parquet'))],ignore_index=True); d=d[(d.cosmic if off else (~d.cosmic&(d.ms>=26)&(d.trig_arm==d.arm.map(dict(A=0,B=1,C=2,D=3)))))]; d=d[np.isfinite(d.d_z)|((d.arm=='B')&np.isfinite(d.b_tanx))]; return orient(d.reset_index(drop=True).copy())
def datarm(d,a):
    q=d[d.arm==a]; P=q[['p0_x','p0_y','p0_z']].to_numpy(float); V=q[['d_x','d_y','d_z']].to_numpy(float); i=2 if a in 'AC' else 0; return cross(P,np.stack([V[:,0 if i==2 else 2]/V[:,i],V[:,1]/V[:,i]],1),a)
G=np.arange(-30,30.1,1.); H=90.; ED=np.arange(-H-32,H+32.1,2.)
def fitbin(c,cs,c0,co=None):
    """shift d and error: binned likelihood of the data crossings within +-H of c0"""
    h=np.histogram(cs-c0,ED)[0].astype(float); g=np.exp(-.5*(np.arange(-3,4)*2/4.)**2); h=np.convolve(h,g/g.sum(),'same'); x=(ED[1:]+ED[:-1])/2; n=np.histogram(c-c0,np.arange(-H,H+.1,4.))[0]; xb=np.arange(-H,H-.1,4.)+2; L=[]
    if co is not None: cb=np.histogram(co-c0,np.arange(-H,H+.1,4.))[0].astype(float); cb=np.convolve(cb,g/g.sum(),'same')+.01; cb/=cb.sum()
    for d in G:
        t=np.interp(xb-d,x,h); t=t/t.sum(); L.append(min(-(n*np.log((1-f-q)*t+f/len(t)+(q*cb if co is not None else 0)+1e-9)).sum() for f in np.arange(0,.61,.05) for q in (np.arange(0,.91-f,.05) if co is not None else (0.,))))
    L=np.array(L); j=int(np.clip(np.argmin(L),3,len(G)-4)); p=np.polyfit(G[j-3:j+4],L[j-3:j+4],2); return -p[1]/2/p[0],(1/2/p[0])**.5 if p[0]>0 else 99.
def run(D0,S0,label,B=None,CO0=None):
    out=[]
    for v,(ip,ic,io,w0) in dict(horiz=(0,1,3,None),height=(2,3,1,20.)).items():
        D,S,CO=D0,S0,CO0
        if w0:
            m0=np.median(S[io][np.abs(S[io]+(12 if io==1 else 30))<60]); f=lambda Z,lo,hi:tuple(q[(np.abs(Z[io]-m0)>=lo)&(np.abs(Z[io]-m0)<hi)] for q in Z); CO=f(D,50,100); D=f(D,0,w0); S=f(S,0,w0)
        c0=np.median(S[ic][np.abs(S[ic]-(-12 if v=='horiz' else -30))<60]); r=[]
        for lo in np.arange(-180,180,40.):
            k=(D[ip]>=lo)&(D[ip]<lo+40); m=(S[ip]>=lo)&(S[ip]<lo+40)
            if k.sum()<60 or m.sum()<200: continue
            d,e=fitbin(D[ic][k],S[ic][m],c0,None if CO is None else CO[ic][(CO[ip]>=lo-20)&(CO[ip]<lo+60)]); r.append((lo+20,d,e,k.sum()))
        r=np.array(r).reshape(-1,4); r=r[r[:,2]<30]
        if len(r)<3: continue
        r[:,2]=np.hypot(r[:,2],.5); w=1/r[:,2]**2; X=(r[:,0]-c0)/R; m=(w*r[:,1]).sum()/w.sum(); A=np.stack([np.ones(len(r)),X],1); C=np.linalg.inv(A.T@(A*w[:,None])); p=C@(A.T@(w*r[:,1])); chi=(w*(r[:,1]-A@p)**2).sum(); out.append(dict(sample=label,view=v,n=int(r[:,3].sum()),mean=m,e_mean=w.sum()**-.5,d0=p[0],e_d0=C[0,0]**.5,slope=p[1],e_slope=C[1,1]**.5,chi2=chi,ndf=len(r)-2)); 
        if B is not None: B+=[dict(sample=label,view=v,p=a,d=b,e=c,n=q) for a,b,c,q in r]
    return out
if __name__=='__main__':
    S,_=simlib.read([HERE+'/dig/'+t for t in ('d1','s1','s2') if os.path.exists(HERE+f'/dig/{t}_n.txt')]); O=[];B=[]; d=dat(); do=dat(True); print('beam-off tracks',do.groupby('arm').size().to_dict()); od=d.run.astype(str).str.extract(r'(\d+)')[0].astype(int)%2; print('simulated singles',{a:int(((S.arm==ID[a])&S.tr&S.trk).sum()) for a in 'ABCD'})
    for a in 'ACDB':
        s=simarm(S,a,8); co=datarm(do,a)
        if CL:    # half the sample as data, moved by (6,-5), against the other half
            E1,E2=S[S.event%2==0],S[S.event%2==1]; t=simarm(E1,a,1); t=(t[0]+6,t[1]+6,t[2]-5,t[3]-5); O+=run(t,simarm(E2,a,8),f'{a} closure +6/-5'); continue
        O+=run(datarm(d,a),s,a,B,co)
        for l,k in (('even',od==0),('odd',od==1),('>=40 ms',d.ms>=40)): O+=run(datarm(d[k],a),s,f'{a} {l}',None,co)
        O+=run(datarm(d,a),simarm(S,a,8,.02),f'{a} err+20 mrad',None,co)
    O=pd.DataFrame(O); O.to_csv('single_closure.csv' if CL else 'single3.csv',index=False); pd.DataFrame(B).to_csv('single3_bins.csv',index=False) if B else 0; pd.set_option('display.width',200); print(O.round(2).to_string())
