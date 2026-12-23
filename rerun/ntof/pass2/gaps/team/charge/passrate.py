"""what drives D's single-cluster pass rate, and does the cut bias T_box? data in 50 mm cells + simulation"""
from cc import *
rng=np.random.default_rng(0)
for arm in 'ACD':
    z=np.load(f'out/pool_{arm}.npz'); x=199.29-z['x_cen']; y=z['y_cen']-199.29
    for p in 'xy':
        n,c=z[p+'_nsig'],z[p+'_ncl']; t=np.abs(z[p+'_tan_pass']); ok=(n>=5)&(c==1); S=z[p+'_S']; sat=z[p+'_sat'].astype(bool)
        print(f'{arm}{p} pass by |tan| .05-.15 .15-.3 .3-.6:',[f'{ok[(t>=a)&(t<b)].mean():.2f}' for a,b in ((.05,.15),(.15,.3),(.3,.6))],' by x(50mm):',[f'{ok[(x>=a)&(x<a+50)].mean():.2f}' if ((x>=a)&(x<a+50)).sum()>50 else '--' for a in range(-200,200,50)],' ncl>1 by x:',[f'{(c[(x>=a)&(x<a+50)]>1).mean():.2f}' if ((x>=a)&(x<a+50)).sum()>50 else '--' for a in range(-200,200,50)])
        # per cell difference T(rejected class) - T(pass)
        for nm,r in (('nsig<5',(n<5)&(c==1)),('ncl>1',(n>=5)&(c>1))):
            d=[];w=[]
            for a in range(-200,200,50):
                for b in range(-200,200,50):
                    m=(x>=a)&(x<a+50)&(y>=b)&(y<b+50)&~sat; i,k=np.flatnonzero(m&ok),np.flatnonzero(m&r)
                    if len(k)<60 or len(i)<60: continue
                    k=rng.choice(k,min(len(k),1500),False); i=rng.choice(i,min(len(i),1500),False); Tk,Ti=box(S[k],arm)[1],box(S[i],arm)[1]
                    if 550<Tk<1300 and 550<Ti<1300: d.append((Tk-Ti)/Ti); w.append(len(k))
            if d: d=np.array(d); print(f'   T({nm})/T(pass)-1 over {len(d)} cells: mean {np.average(d,weights=w)*100:.1f} % +- {d.std()/len(d)**.5*100:.1f}, class fraction {r.mean():.2f}',flush=True)
z=np.load('out/s_g29v30.npz')
for p in 'xy':
    n,c=z[p+'_nsig'],z[p+'_ncl']
    for nm,m in (('pass',(n>=5)&(c==1)),('any cluster',n>=3),('nsig<5',(n<5)&(n>=3)&(c==1)),('ncl>1',(n>=5)&(c>1))): print('SIM29.4',p,nm,m.sum(),round(box(z[p+'_S'][m],'D')[1]))
