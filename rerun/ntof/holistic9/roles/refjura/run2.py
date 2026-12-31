from fit import *
from scipy.special import expit
m=pd.read_parquet('lines.parquet'); E,W=cnt(m); A=np.load('acc.npy'); N=soil(); mk=lambda X,so=1:smear(flux(X+N*so)); R=mk(sky['X']); O=mk(0*sky['X']); FL={h:mk(flatX(h)) for h in(5,6,6.5,7,7.5,8)}
def ratio(F,p=(0.,1.),rot=1.1): a,b=pred(F,p,A,rot); return np.log(b/a)
# A. profile with one free factor per elevation row (9) and per sx column (10): log-linear ML, base = model
def free(E,W,base,row=True,col=False):
    n=E+W; X=[]
    if row: X+=[np.eye(9)[None,j].repeat(10,0) for j in range(9)]
    if col: X+=[np.eye(10)[:,i][:,None].repeat(9,1) for i in range(10)]
    X=np.array([x.ravel() for x in X]).T; b=np.zeros(X.shape[1])
    for _ in range(40):
        q=expit(base.ravel()+X@b); w=n.ravel()*q*(1-q)+1e-9; g=X.T@(W.ravel()-n.ravel()*q)-1e-6*b; b+=np.linalg.solve((X.T*w)@X+1e-6*np.eye(len(b)),g)
    return dev(E,W,expit(base+(X@b).reshape(10,9)))
fr=fit(R,E,W,A).x; f7=min((fit(F,E,W,A) for F in FL.values()),key=lambda q:q.fun); print('best flat %.1f'%f7.fun,f7.x)
print('A direction only (9 free factors per height): real %.1f  constant %.1f  flat7+soil %.1f | plus 10 per azimuth column: real %.1f constant %.1f'%(free(E,W,ratio(R,fr)),free(E,W,0*E),free(E,W,ratio(FL[7],f7.x)),free(E,W,ratio(R,fr),1,1),free(E,W,0*E,1,1)))
print('  circle, 9 free factors:',{x:round(free(E,W,ratio(R,fr,x))) for x in range(-180,180,20)})
# B. odd smooth patterns on top of flat / open: r *= exp(sum c_k P_k)
sxc=(SXB[1:]+SXB[:-1])/2*2; elc=(EB[1:]+EB[:-1])/2
class odd:
    def __init__(s,T): s.T=np.array(T); s.n=len(T)
    def __call__(s,c): return np.tensordot(np.array(c),s.T,1)
one=np.ones((10,9)); X1=sxc[:,None]*one; Y1=elc[None,:]/20*one
for nm,T in(('sx, sx*el',[X1,X1*Y1]),('sx,sx*el,sx2,el',[X1,X1*Y1,X1**2,Y1])):
    for lab,F in(('open',O),('flat7',FL[7]),('real',R)): q=fit(F,E,W,A,odd=odd(T)); print('B',lab,'+ odd pattern',nm,'chi2 %.1f'%q.fun,q.x.round(2),flush=True)
# C. harmonic skyline: h(az)=h0+a*(az-272)/25
best={}
for h in(5.5,6.2,6.9):
    for a in(0,1,2,3):
        X=np.zeros_like(sky['X']); z=np.arange(360); hh=h+a*np.clip((z-272)/25,-1.4,1.4); w=z>=180; X[w]=np.where(sky['el'][None]<hh[w][:,None],1e8,0); X[~w]=np.where(sky['el'][None]<2,1e8,0); best[h,a]=round(fit(mk(X),E,W,A).fun,1)
print('C tilted skyline (h0,slope per 25 deg):',best, 'real one:',round(np.polyfit((np.arange(246,299)-272)/25,sky['sky'][246:299],1)[0],2),round(sky['sky'][246:299].mean(),2),flush=True)
# D. toys of flat - real
rng=np.random.default_rng(3); 
def dl(E,W): r=fit(R,E,W,A).fun; return min(fit(FL[h],E,W,A).fun for h in(6,7,8))-r
n=E+W; a,b=pred(FL[7],fit(FL[7],E,W,A).x,A); qf=b/(a+b); a,b=pred(R,fr,A); qr=b/(a+b); 
tf=[(lambda w:dl(n-w,w))(rng.binomial(n.astype(int),qf)) for _ in range(150)]; tr=[(lambda w:dl(n-w,w))(rng.binomial(n.astype(int),qr)) for _ in range(100)]
ob=dl(E,W); print('D observed',round(ob,1),'toys flat true: mean %.1f sd %.1f max %.1f | real true: mean %.1f sd %.1f'%(np.mean(tf),np.std(tf),max(tf),np.mean(tr),np.std(tr)),'sigma from flat %.1f'%((ob-np.mean(tf))/np.std(tf)),flush=True)
# E. halves
L=m.p0_z_a-m.p0_z_c; m['xm']=m.p0_x_a-m.sx*m.p0_z_a; m['ym']=m.p0_y_a-m.sy*m.p0_z_a; t=pd.to_numeric(m.tag.str[:6]+m.tag.str[7:9]+m.tag.str[10:12]); f=t.rank(pct=True)
H=[('early half',f<=.5,None),('late half',f>.5,None),('upper',m.ym>0,lambda x,y:y>0),('lower',m.ym<=0,lambda x,y:y<=0),('x left',m.xm>0,lambda x,y:x>0),('x right',m.xm<=0,lambda x,y:x<=0),('r<30mrad',m.r<.03,None),('r 30-90',m.r>=.03,None),('run_149',m.run=='run_149',None),('not 149',m.run!='run_149',None)]
for nm,k,s in H:
    e_,w_=cnt(m[k]); a_=A if s is None else acc(s); q=fit(R,e_,w_,a_,rot=None); r=fit(R,e_,w_,a_); fl=min(fit(FL[h],e_,w_,a_).fun for h in(6,7,8)); x0=q.x[2]; g=[fit(R,e_,w_,a_,rot=x).fun for x in(x0-5,x0+5)]; er=5/np.sqrt(max(np.mean(g)-q.fun,.1)); print('E',nm,int(k.sum()),'real %.1f flat %.1f | azimuth %.1f +- %.1f dh %.2f floor %.2f'%(r.fun,fl,x0,er,q.x[0],abs(q.x[1])),flush=True)
# F. constant west/east factor falling with height (geomagnetic): free
G=np.exp(-elc/8)[None,:]*one; q=fit(R,E,W,A,odd=odd([G])); print('F real + W/E factor k*exp(-el/8): chi2 %.1f'%q.fun,q.x.round(2)); 
for k in(.1,.2): 
    ob_=odd([G]); r=minimize(lambda p:(lambda ab:dev(E,W,(lambda r:r/(1+r))(ab[1]/ab[0]*np.exp(k*G))))(pred(R,p,A)),[0.,1.],method='Nelder-Mead'); print('  fixed k',k,'%.1f'%r.fun,r.x.round(2))
