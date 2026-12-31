from t1 import *; import subprocess,sys as _s
def gen(f,smp='r2'):
    s=open('m1.py').read().replace("mod.parquet",f"scan_{smp}_{f}.parquet").replace("exec(s,g)","s=s.replace('g=GAS*(e+.511)','g=(GAS if q==0 else GAS*%s)*(e+.511)'); assert 'q==0' in s; exec(s,g)"%f,1)
    if smp!='r2': s=s.replace('sim/r2_*_n.txt','sim/u2_*_n.txt').replace("q=inspect.getsource(M.model)","q=inspect.getsource(M.model).replace('r2_*','u2_*')")
    open(f'_g_{smp}_{f}.py','w').write(s); return subprocess.Popen([_s.executable,f'_g_{smp}_{f}.py'],stdout=subprocess.DEVNULL)
F=[1.,1.25,1.5,1.75,2.,2.5,3.]
if 'gen' in _s.argv:
    for sm in ('r2','u2'):
        for i in range(0,len(F),4): p=[gen(f,sm) for f in F[i:i+4]]; [print(x.wait()) for x in p]
from scipy.stats import poisson
w=data(); w['vy']=w.Vy+35; w=w[~w.gr].copy(); w['a2l']=w.arm2; s=cx(); BC=[0,15,30,45,60,80,110,300]; BH=[0,20,45,80,300]
sel=lambda q:(q.c1.abs()<20)&(q.h1.abs()<60)
H=lambda q,W,l:np.histogram2d(q.c2.abs()[sel(q)&(q.a2l==l)],(q.h2-q.h1).abs()[sel(q)&(q.a2l==l)],(BC,BH),weights=W[sel(q)&(q.a2l==l)])[0]
z=lambda q,a,b:(q.doca<20)&(q.vy.abs()<45)&(q.vax>=a)&(q.vax<b); RG=((0,20),(20,60),(60,100),(100,150))
print('data rings',[int(z(w,a,b).sum()) for a,b in RG])
for sm in ('r2','u2'):
    for f in F:
        m=pd.read_parquet(f'scan_{sm}_{f}.parquet'); m['a2l']=np.where(m.t==m.pair.str[0],m.pair.str[1],m.pair.str[0]); o={};L1=L0=0
        for l in 'ACDB':
            d,a,b=H(w,w.dl*0+1,l),H(m,m.w,l),H(s,s.w,l); a=np.maximum(a,.02); g=np.linspace(.3,3,271); ll=[poisson.logpmf(d,x*a+b).sum() for x in g]; o[l]=(round(g[np.argmax(ll)],2),round(max(ll),1)); 
        tot=sum(o[l][1] for l in 'ACD'); n={l:o[l][0] for l in o}; r1=[round(m.w[z(m,a,b)].sum(),1) for a,b in RG]; r2=[round((m.w*m.a2l.map(n))[z(m,a,b)].sum()+s.w[z(s,a,b)].sum(),1) for a,b in RG]
        print(sm,'f',f,'norm',n,'lnL ACD %.1f'%tot,{l:o[l][1] for l in o},'rings raw',r1,'fitted',r2)
