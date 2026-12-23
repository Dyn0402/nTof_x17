"""Matched calibration: A and C treated as D (40 mm cells, D's mask, D's line positions count), then beta/sig; plus D split by region."""
import tilt2 as t, numpy as np, pandas as pd
rng=np.random.default_rng(5)
z=np.load('tmap_D.npz'); mask=z['N']>0; lD=t.lines('D'); xD,yD=np.asarray(lD['x']),np.asarray(lD['y'])
def density_match(l):
    b=np.arange(-160,161,40); H=np.histogram2d(xD,yD,(b,b))[0]; x,y=np.asarray(l['x']),np.asarray(l['y']); ok=(abs(x)<160)&(abs(y)<160)&(abs(l['jx'])<.5)&(abs(l['jy'])<.5); ix=np.flatnonzero(ok); i,j=np.digitize(x[ix],b)-1,np.digitize(y[ix],b)-1; out=[]
    for a in range(8):
        for c in range(8):
            q=ix[(i==a)&(j==c)]; n=int(H[a,c]); out.append(rng.choice(q,min(n,len(q)),False))
    k=np.concatenate(out); return {q:np.asarray(v)[k] for q,v in l.items()}
for arm in 'AC':
    t.STEP[arm]=40; c,N,L=t.tmap(arm); N=N*mask; N=N*(z['N'].sum()/N.sum()); l=t.lines(arm)
    for s in (30,45):
        f=t.smooth(c,N,L,s); R=[]
        for k in range(12):
            m=density_match(l); r=[t.fit(m,p,f,B=2) for p in 'xy']; R.append([r[0][0],r[1][0],r[0][2],r[1][2]])
        R=np.array(R); print(arm,'as D, smooth',s,'sig x,y',R[:,:2].mean(0).round(2),'sd',R[:,:2].std(0).round(2),' beta x,y',R[:,2:].mean(0).round(1),'sd',R[:,2:].std(0).round(1),flush=True)
c,N,L=z['c'],z['N'],z['L']; print('D lnT map, y down from top (ns)'); print(pd.DataFrame(np.where(N>0,np.exp(L),np.nan).T[::-1],index=c[::-1],columns=c).round(0).to_string())
for s in (30,45):
    f=t.smooth(c,N,L,s)
    for nm,q in (('x<0',xD<0),('x>0',xD>0),('y<0',yD<0),('y>0',yD>0)):
        m={k:np.asarray(v)[q] for k,v in lD.items()}; r=[t.fit(m,p,f,B=20) for p in 'xy']; print('D',s,nm,' '.join(f'{p}: sig {a[0]:+.2f}±{a[1]:.2f} beta {a[2]:+.1f}±{a[3]:.1f} n{a[4]}' for p,a in zip('xy',r)))
