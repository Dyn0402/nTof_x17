from model import *; import sys,json
SXB=np.round(np.arange(-.5,.51,.1),2); EB=np.array([0,2,4,6,8,10,12,15,20,26.]); d1,d2=.01,.005; SX,SY=np.meshgrid(np.arange(-.495,.5,d1),np.arange(.0025,.5,d2),indexing='ij'); ELV=np.degrees(np.arctan(SY/np.hypot(1,SX)))
Mp=np.load('maps.npz'); g=np.arange(-240,241,10.); XX,YY=np.meshgrid(g,g,indexing='ij')
def e(p,x,y):
    i=np.floor((x-{'A':-16.35,'C':17.3}[p]+200)/20).astype(int); j=np.floor((y+200)/20).astype(int); k=(i>=0)&(i<20)&(j>=0)&(j<20); return np.where(k,Mp[p][i.clip(0,19),j.clip(0,19)],0.)
def acc(sel=None,f=e):
    o=np.zeros((2,)+SX.shape)
    for s in(0,1):
        for i in range(SX.shape[0]):
            for j in range(0,SX.shape[1],2):
                a=SX[i,0]; b=(SY[0,j]+d2/2)*(1-2*s); w=f('A',XX+D/2*a,YY+D/2*b)*f('C',XX-D/2*a,YY-D/2*b); o[s,i,j:j+2]=(w if sel is None else w*sel(XX,YY)).sum()/(1+a*a+b*b)**2
    return o
def pred(F,p,A,rot=1.1,mir=''):
    dh,f=p[0],abs(p[1]); o=[]
    for s in(0,1):
        sg=1-2*s; t=SY-sg*dh/D; az=np.degrees(np.arctan2(sg,SX*sg)); az={'':az,'EW':-az,'UD':az+180,'NS':180-az}[mir]; el=np.degrees(np.arctan(t/np.hypot(1,SX))); o.append(np.histogram2d(SX.ravel(),ELV.ravel(),[SXB,EB],weights=((look(F,(az+rot)%360,el)+f)*A[s]).ravel())[0])
    return o
def dev(E,W,q):
    n=E+W; k=n>0
    with np.errstate(all='ignore'): s=np.where(W>0,W*np.log(W/n/q),0)+np.where(E>0,E*np.log(E/n/(1-q)),0)
    return 2*s[k].sum()
def fit(F,E,W,A,rot=1.1,mir='',odd=None,x0=(0.,1.)):
    def fn(p):
        a,b=pred(F,p,A,p[2] if rot is None else rot,mir); r=b/a
        if odd is not None: r=r*np.exp(odd(p[-odd.n:]))
        q=np.clip(r/(1+r),1e-6,1-1e-6); return dev(E,W,q)
    x=list(x0)+([1.1] if rot is None else [])+([0.]*odd.n if odd is not None else []); S=np.vstack([x]+[np.array(x)+np.eye(len(x))[i]*([1.,.5]+([8.] if rot is None else [])+([.3]*odd.n if odd is not None else []))[i] for i in range(len(x))])
    return minimize(fn,x,method='Nelder-Mead',options=dict(initial_simplex=S,xatol=.01,fatol=.02,maxiter=250*len(x)))
def cnt(m): return [np.histogram2d(q.sx,q.el,[SXB,EB])[0] for q in(m[m.sy>0],m[m.sy<0])]
def soil(): # jura's near soil (swisstopo) is the only input that I take over; None = no soil
    j=np.load('../jura/sky.npz'); return j['near']
