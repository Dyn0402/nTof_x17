"""width2.py -- task 2 with the cosmics (beam-off pairs x live time) and the displaced-time pairs subtracted: cosmics are very straight and take 5 times more of the late sample. Share of kinks 15.5-50.9 deg and s68 (from the subtracted cumulative) of |kink per view|, early against late; and the crossing model where it is populated (vertex < 60 mm). -> width2.csv"""
import sys,os; HERE=os.getcwd(); P2='/media/ucla/work/ntof_pass2/holistic4/pairs2'; sys.path.insert(0,P2); os.chdir(P2)
import simlib; from model3 import *; from lib import load
from scipy.stats import norm,chi2 as C2
src=open('simlib.py').read().replace("pd.DataFrame(dict(open=","pd.DataFrame(dict(vax=np.where(b,vax,999.).astype('f4'),open="); ns={}; exec(src,ns); sm=ns['smear']
J=crossing(); J=J[((J.arm1==2)&(J.arm2==3))|((J.arm1==3)&(J.arm2==2))].reset_index(drop=True); m=sm(J,KIND,S0); W=[(J.wt*spec(J.T1.to_numpy(),F12[s])).to_numpy()[m.k]*m.w.to_numpy() for s in range(3)]
d=load(); d=d[(d.pair=='AC')&(d.w>=0)&d.base]; o=pd.read_parquet('cache/pairs_off.parquet'); o=o[(o.pair=='AC')&(o.doca<20)&(o.vy.abs()<45)]; os.chdir(HERE); inn=d[d.inn].drop_duplicates(['run','sub','pid']); off=d[d.off]
for q in (inn,off,o): q['kink']=180-q.open; q['kx']=q.d_x2/q.d_z2-q.d_x1/q.d_z1; q['ky']=q.d_y2/q.d_z2-q.d_y1/q.d_z1
def wset(z,w): return z,np.full(len(z),w)
S={'8-12':(0,),'12-26':(1,),'8-26':(0,1),'26-76':(2,)}; KB=np.r_[0,2,4,6,8,10,12,15.5,20,26,34,50.9]; O=[]; HH={}
def bl(z): return z.run.astype(str)+z['sub'].astype(str)
for a,b in [(20,200),(0,20),(20,30),(30,45),(45,60),(20,60),(60,100),(100,150),(150,200)]:
    r=dict(ring=f'{a}-{b}')
    for n,sl in S.items():
        c=lambda z:z[(z.vax>=a)&(z.vax<b)&(z.kink<50.9)]; x=c(inn[inn.w.isin(sl)]); y=c(off[off.w.isin(sl)]); z=c(o); f=sum(LIVE[s] for s in sl)/BOFF; X=pd.concat([x,y,z]); w=np.r_[np.ones(len(x)),-np.full(len(y),16/450),-np.full(len(z),f)]
        h=np.histogram(X.kink,KB,weights=w)[0]; v=np.histogram(X.kink,KB,weights=w**2)[0]; HH[a,b,n]=(h,v); T=h[7:].sum(); N=h.sum(); A=N-T; vT,vA=v[7:].sum(),v[:7].sum(); r[n+'_n']=len(x); r[n+'_cos']=f*len(z); r[n+'_share']=T/N; r[n+'_e']=np.sqrt(A*A*vT+T*T*vA)/N**2
        for k in ('kx','ky'):
            q=np.abs(X[k].to_numpy()); i=np.argsort(q); cu=np.cumsum(w[i]); r[f'{n}_{k}68']=1e3*q[i][np.searchsorted(cu,.68*cu[-1])]
            rg=np.random.default_rng(2); B=[]
            for _ in range(200): p=rg.poisson(1,len(q))[i]*w[i]; cu=np.cumsum(p); B.append(q[i][min(np.searchsorted(cu,.68*cu[-1]),len(q)-1)])
            r[f'{n}_{k}68e']=1e3*np.std(B)
        if b<=60:
            k=((m.vax>=a)&(m.vax<b)&(m.open>129.1)).to_numpy(); t=k&(m.open<164.5).to_numpy(); ww=sum(W[s]*(inn.w==s).sum()/1. for s in sl) if len(sl)>1 else W[sl[0]]; r[n+'_mc']=ww[t].sum()/ww[k].sum()
    h1,v1=HH[a,b,'8-26']; h2,v2=HH[a,b,'26-76']; n1,n2=h1.sum(),h2.sum(); p=(h1+h2)/(n1+n2); D=h1/n1-h2/n2; V=v1/n1**2+v2/n2**2; ok=V>0; ch=(D[ok]**2/V[ok]).sum(); r['chi2']=ch; r['ndf']=ok.sum()-1; r['p_shape']=C2.sf(ch,ok.sum()-1); s=(r['8-26_share']-r['26-76_share'])/np.hypot(r['8-26_e'],r['26-76_e']); r['z_share']=s; r['p_share']=2*norm.sf(abs(s)); O.append(r)
O=pd.DataFrame(O); O.to_csv('width2.csv',index=False); pd.set_option('display.width',230); print(O.round(3).T.to_string())
