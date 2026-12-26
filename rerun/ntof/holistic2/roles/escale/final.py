"""final.py -- the delivered calibration: central curve per bar (12B at the pose (10,4.5), no light map) = mean of the even-run fits with and without the 2.2 MeV step (they differ by 1-8 %; neither is preferred), errors from the fit variants (incl. the other 12B pose), the even/odd scale and the half difference. Walls: mean of four samples. -> tables/plastic.csv, tables/wall.csv, tables/edges.csv"""
from ll import *; from scipy.optimize import curve_fit
rd=lambda t,p=POSE:pd.read_csv(H+f'joint_{p}_{t}.csv').set_index('bar'); E1,E2=rd('even'),rd('even_u_h0'); V=[rd('all_'+q) for q in('birks0','kC0','kC0.05','map1','map2','u_mu0','hb1','capt0')]; A=rd('all'); V.append(rd('all','q6')); OT=pd.read_csv(H+'oddtest.csv').set_index('bar'); G=np.array([.5,1,1.5,2,2.5,3,3.5,4,5,6,8.]); R=[]
b12=sim('b12_[0-9]')[0]; ge=np.concatenate([bars(sim(q)[0],emin=1.) for q in('h_plas','h_liq')]); hd=bars(sim('hard_board','hard_near')[0],emin=1.)
el=bars(b12,emin=1.); rat={n:np.median((light(x,1.,.012)/x[:,0])[(x[:,0]>1.5)&(x[:,0]<4)]) for n,x in(('e',el),('g',np.concatenate([ge,hd])))}; print('light per MeV deposited, 12B electrons and gammas:',rat)
Ed=[]
for b in BARS:
    m1,m2=mv(G,E1.k[b],E1.c[b]),mv(G,E2.k[b],E2.c[b]); m=(m1+m2)/2; (k,c),_=curve_fit(mv,G,m,p0=(E1.k[b],E1.c[b])); half=np.abs(m1-m2)/2/m; var=np.sqrt(np.mean([(mv(G,v.k[b],v.c[b])/mv(G,A.k[b],A.c[b])-1)**2 for v in V],0)); eo=np.hypot(abs(OT.h_scale[b]-1),abs(OT.b12_scale[b]-1))/np.sqrt(2); low=abs(1-(E1.g_src[b]+E2.g_src[b])/2)*np.interp(G,[1.5,3.],[1.,0.]); er=np.sqrt(half**2+var**2+eo**2+low**2+.01**2)   # low: the sources ask for a lower scale than the beam samples
    a,bb=(E1.a[b]+E2.a[b])/2,(E1.b[b]+E2.b[b])/2; r=dict(bar=b,k=k,c=c,a=a,b=bb,**{f'mV_{e:g}':v for e,v in zip(G,m)},**{f'err_{e:g}':v for e,v in zip(G,er)}); R.append(r)
    L0=inv(EP[b],k,c); s=np.interp(L0,G,er)*(1+c*L0); z=np.random.default_rng(1).normal(size=4000); Lg=np.arange(.3,7,.02); eff=np.array([(smear(np.full(4000,l),z,a,bb)>L0).mean() for l in Lg]); f=lambda q:np.interp(q,np.maximum.accumulate(eff),Lg)
    SP=ET[ET.kind=='plastic'].set_index('ch').edge_MeV
    x=L0/rat['g']; eg=(x+np.sqrt(x*x+2*x*.511))/2; Ed.append(dict(ch=b,edge_mV=EP[b],edge_MeV_e=L0/rat['e'],err=s*L0,rel=s,edge_MeV_gamma_deposit=x,min_gamma_MeV=eg,e10=f(.1),e90=f(.9),scint=SP[b]))
pd.DataFrame(R).to_csv(H+'tables/plastic.csv',index=False)
F=pd.read_csv(H+'wall_fit2.csv').set_index('grp'); W=[]
for g,r in F.iterrows():
    v=np.array([r.k478*r['prod/3He'],r.kg_prod,r.k12B,r.kmu]); v=v[np.isfinite(v)]; k=v.mean(); e=np.hypot(v.std(ddof=1)/np.sqrt(len(v)),.02*k); LAM=dict(A=550.,B=800.,C=900.,D=900.)[g[0]]; W.append(dict(grp=g,k=k,err=e,rms=v.std(ddof=1),n=len(v),a=r.a,b=.05,lam_mm=LAM,k478=r.k478*r['prod/3He'],kg=r.kg_prod,k12B=r.k12B,kmu=r.kmu)); Ed.append(dict(ch='W'+g,edge_mV=EW[g],edge_MeV_e=EW[g]/k,err=EW[g]/k*e/k,rel=e/k,edge_MeV_gamma_deposit=EW[g]/k,scint=ET[ET.kind=='wall'].set_index('ch').edge_MeV[g]))
pd.DataFrame(W).to_csv(H+'tables/wall.csv',index=False); Ed=pd.DataFrame(Ed); Ed.to_csv(H+'tables/edges.csv',index=False); pd.set_option('display.width',250); print(pd.DataFrame(R)[['bar','k','c','a','b','mV_1','mV_3.5','mV_8','err_1','err_2','err_3.5','err_8']].round(3).to_string()); print(pd.DataFrame(W).round(3).to_string()); print(Ed.round(3).to_string())
