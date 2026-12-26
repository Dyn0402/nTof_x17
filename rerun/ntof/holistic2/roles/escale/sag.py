"""sag.py -- relative scale of the 2.2 MeV step region of the plastic singles, against (1) time since the flash and (2) run period (before / after the 28 July source calibration), from the data alone: the scale s that maps the spectrum onto the reference (12-20 ms; runs of 29 July - 6 Aug), free norm. Fit window 1.3-3.0 MeV. -> sag.csv"""
from stage1 import *; TB=D['TB']; S=np.linspace(.85,1.15,121); R=[]; print(sorted(set(run)))
def rel(y,ref,k0):
    c=np.arange(1000)+.5; w=max(int(k0/20),1); m=(c>1.3*k0)&(c<3.*k0); n=int(m.sum()//w*w); i0=np.where(m)[0][0]; b=lambda v:v[i0:i0+n].reshape(-1,w).sum(1); Y=b(y); sm=np.convolve(ref,np.ones(5)/5,'same'); x=[]
    for s in S:
        T=b(np.interp(c/s,c,sm)/s); f=(Y*T/np.maximum(Y,1)).sum()/(T*T/np.maximum(Y,1)).sum(); v=Y+f*f*T+(.01*Y)**2+1; x.append(((Y-f*T)**2/v).sum())
    x=np.array(x); i=int(np.clip(x.argmin(),4,len(S)-5)); p=np.polyfit(S[i-4:i+5],x[i-4:i+5],2); return -p[1]/2/p[0],np.sqrt(max(x.min()/(len(Y)-2),1)/p[0]),x.min()/(len(Y)-2)
for i,b in enumerate(BARS):
    h=X[:,i].sum(0).astype(float); r=dict(bar=b)
    for t in range(len(TB)-1): q=rel(h[t],h[4],K0[b]); r[f't{TB[t]:g}-{TB[t+1]:g}'],r[f'e{t}']=q[0],q[1]
    h=X[:,i,1:4].sum(1).astype(float); late=run>=111; 
    for n,m in(('early',run<100),('mid',(run>=100)&(run<130)),('end',run>=130)): r[n]=rel(h[m].sum(0),h.sum(0),K0[b])[0]
    R.append(r)
R=pd.DataFrame(R); R.to_csv(H+'sag.csv',index=False); pd.set_option('display.width',250); print(R.round(3).to_string())
