"""wall2.py -- (7),(8): angle of B against the wall-group edges, own estimator.
For tracks near an edge between two groups: P(outer group) = Phi((x + D t - e)/s).  The fitted D is an effective distance; noise of t pulls it down.  A and C with extra Gauss noise on t, chosen to give the spread of B about the capsule direction, say which D to expect: ratio B/A' = angle scale.
Also pointing by time since the recharge (slope against x, offset, spread)."""
import pandas as pd,numpy as np; from scipy.optimize import minimize; from scipy.special import log_ndtr
pd.set_option('display.width',230); W=pd.read_parquet('cache/wall.parquet'); W=W[(W.ty.abs()<.5)&(W.tx.abs()<.5)&(W.y_local.abs()<150)]; bal=np.log(W.x_q_sum/W.y_q_sum).abs(); W=W[(W.arm!='B')|W.b_clean.fillna(False).astype(bool)]
w=W[[f'w{i}' for i in range(4)]].fillna(0).to_numpy(); o=np.sort(w,1); W=W.assign(g=w.argmax(1),one=(o[:,3]>15)&(o[:,2]<.25*o[:,3])); L=239.3
s68=lambda r:(np.quantile(r,.84)-np.quantile(r,.16))/2
def pf(d):
    x=d.x_local.to_numpy(float); t=d.tx.to_numpy(float); k=np.abs(x)<130; x,t=x[k],t[k]; a,b=np.polyfit(x,t,1)
    for _ in range(15): r=t-a*x-b; k=abs(r-np.median(r))<2.*s68(r); a,b=np.polyfit(x[k],t[k],1)
    r=t-a*x-b; return a*L,1.25*s68(r)/np.std(x)/len(x)**.5,-b/a,s68(r)
# group order and edges per arm, from pointing-independent projection
ED={}
for a in 'ABC':
    d=W[(W.arm==a)&W.one&((W.arm!='B')|(W.b_v_state>14))]; p=d.x_local+92*d.tx; m=p.groupby(d.g).median().sort_values(); ED[a]=m.index.to_list(); print(a,'group order',m.round(0).to_dict())
def edge(d,order,j,D0=92.):
    lo,hi=order[j],order[j+1]; q=d[d.one&d.g.isin([lo,hi])]; x=q.x_local.to_numpy(float); t=q.tx.to_numpy(float); y=np.where(q.g==hi,1.,-1.); p=x+D0*t; e0=(np.median(p[y>0])+np.median(p[y<0]))/2
    for _ in range(2): k=abs(p-e0)<45; X,T,Y=x[k],t[k],y[k]; f=lambda v:-np.logaddexp(log_ndtr(Y*(X+v[0]*T-v[1])/np.exp(v[2]))+np.log(.97),np.log(.015)).sum(); o_=minimize(f,[D0,e0,np.log(8)],method='Nelder-Mead',options=dict(maxiter=2000,xatol=1e-2,fatol=1e-2)); e0=o_.x[1]
    h=np.zeros((3,3)); st=np.array([1.,.3,.03]); 
    for i in range(3):
        for l in range(3): u=np.zeros(3);v=np.zeros(3);u[i]=st[i];v[l]=st[l]; h[i,l]=(f(o_.x+u+v)-f(o_.x+u-v)-f(o_.x-u+v)+f(o_.x-u-v))/4/st[i]/st[l]
    c=np.linalg.pinv(h); return o_.x[0],c[0,0]**.5,o_.x[1],c[1,1]**.5,np.exp(o_.x[2]),k.sum()
def comb(d,a):
    r=[edge(d,ED[a],j) for j in range(3)]; r=np.array(r); w_=1/r[:,1]**2; return (r[:,0]*w_).sum()/w_.sum(),w_.sum()**-.5,np.average(r[:,4],weights=r[:,5]),r[:,2],r[:,3],int(r[:,5].sum())
rng=np.random.default_rng(3); REF={}
for a in 'AC':
    d=W[(W.arm==a)&(W.t_since_flash_ns>26e6)]; d=d.sample(min(len(d),120000),random_state=1); b0=pf(d)[3]
    for extra in (0,.05,.06,.07,.08,.1,.13): z=d.assign(tx=d.tx+rng.normal(0,extra,len(d))); q=pf(z); c=comb(z,a); REF[(a,extra)]=(q[3],c[0],c[1],c[2]); print(a,'extra',extra,'spread %.4f pointing slope %.3f | D %.1f +- %.1f mm, edge width %.1f, n %d'%(q[3],q[0],c[0],c[1],c[2],c[5]))
def ref(sp): return np.mean([np.interp(sp,*zip(*sorted((v[0],v[1]) for k,v in REF.items() if k[0]==a))) for a in 'AC'])
B=W[(W.arm=='B')&(W.t_since_flash_ns>26e6)]; R=[]
def row(lab,d):
    if len(d)<1500: 
        if len(d)>150: q=pf(d); R.append(dict(sample=lab,n=len(d),slope=q[0],e=q[1],x0=q[2],spread=q[3])); return
        return
    q=pf(d); c=comb(d,'B'); R.append(dict(sample=lab,n=len(d),slope=q[0],e=q[1],x0=q[2],spread=q[3],D=c[0],eD=c[1],Dref=ref(q[3]),scale=c[0]/ref(q[3]),e_scale=c[1]/ref(q[3]),width=c[2],edge0=c[3][0],edge1=c[3][1],edge2=c[3][2],ee=c[4].max()))
for c in ('I','II','III','IV'): row('class '+c,B[B.b_quality==c])
for c in ('I','II','III'): row(f'class {c} odd runs',B[(B.b_quality==c)&(B.run%2==1)])
G=B[B.b_quality.isin(['I','II','III'])]; e=[0,2,5,10,20,40,80,160,320,640,1e5]
for l,h in zip(e[:-1],e[1:]): row(f'I-III, {l:g}-{h:g} s after recharge',G[(G.b_since_recharge_s>=l)&(G.b_since_recharge_s<h)])
row('I-III, no recharge known',G[G.b_since_recharge_s.isna()])
for l,h in ((0,.3),(.3,.6),(.6,1),(1,1.5),(1.5,3),(3,20)): row(f'I-III, v_sd {l}-{h}',G[(G.b_v_sd>=l)&(G.b_v_sd<h)])
for l,h in ((26,35),(35,50),(50,76)): row(f'I-III, {l}-{h} ms',G[G.t_since_flash_ns.between(l*1e6,h*1e6)])
R=pd.DataFrame(R); print(R.round(3).to_string()); R.to_csv('b_wall.csv',index=False)
# plastic bar edge
print('plastic edge'); 
for a,d in [('A',W[(W.arm=='A')&(W.t_since_flash_ns>26e6)]),('C',W[(W.arm=='C')&(W.t_since_flash_ns>26e6)])]+[('B '+c,B[B.b_quality==c]) for c in ('I','II','III','IV')]:
    p1,p2=d.p1.fillna(0),d.p2.fillna(0); one=(np.maximum(p1,p2)>60)&(np.minimum(p1,p2)<15); k=d[one].assign(b=(p2>p1)[one]); 
    for v in ('x_local','y_local'): c=np.corrcoef(k[v],k.b)[0,1]; print(a,v,'corr with bar',round(c,2),len(k),end=' | ')
    print()
