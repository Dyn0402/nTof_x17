"""pcoin.py -- P(own-arm wall >= edge | plastic single of energy E), 2-20 ms, 12B removed from both, against gamma sources -> pcoin.csv; optional SC2 = common energy-scale factor of the simulation"""
from topo import *
from gana import one,VOL,AR
import sys
EB=np.array([3.6,4.4,5.2,6.4]); F={'none':.154,'B4C':.314,'3He':.90,'Pb a':.72,'Pb b':.875,'3He prod':1.}; ex=lambda a,b:np.exp(-a/29.14)-np.exp(-b/29.14); WM=dict(A=29/85.,B=37/122.,C=40/120.,D=40/125.); s=float(os.environ.get('SC2',1)); O=[]
def parts(c,a,lo,hi):
    P,H,Q,TE,AE=X[c]; i,j=np.searchsorted(TE,[lo,hi]); lo,hi=TE[i],TE[j]; n=np.zeros((2,3))
    r=[]
    for sh in(0,60,-60): q,e,w,m,_=trig(P,c,a,sh); t=np.asarray(q['t']); r.append(np.histogram(e[(t>=lo)&(t<hi)],EB)[0])
    sg=sum(np.diff(cum(H[f'PSS{ARM[a]}{b}'][:,i:j].sum((0,1)),AE/(MV[f'PSS{ARM[a]}{b}']*g[c,f'PSS{ARM[a]}{b}'][1]),EB)) for b in(1,2))
    return (r[0]-(r[1]+r[2])/2)/Q.sum(),r[0]**.5/Q.sum(),sg/Q.sum(),lo,hi
for a in range(4):
    lt,_,ls,l0,l1=parts('3He prod',a,31.9,63.)
    print(ARM[a],'late (12B) P',(lt/ls).round(3))
    for c in F:
        if g[c,f'PSS{ARM[a]}1'][1]>1.3 or g[c,f'PSS{ARM[a]}2'][1]>1.3: continue
        n,e,sg,t0,t1=parts(c,a,1.9,19.9); f=F[c]*ex(t0,t1)/ex(l0,l1); N=n-f*lt; S1=sg-f*ls; O.append(dict(src='data '+c,arm=ARM[a],**{f'P{i}':N[i]/S1[i] for i in range(3)},**{f'e{i}':e[i]/S1[i] for i in range(3)}))
for f in sorted(glob.glob(D+'sim/[cgh]*_nsingles.csv')):
    t=os.path.basename(f)[:-13]
    if t[:3]=='g22' or not os.path.exists(f.replace('_nsingles.csv','_n.txt')): continue
    d,n=one(t,VOL[t.split('_')[1]] if t[0]=='c' and t!='c_front_steel' else ('TestLayer' if t[0]=='c' else None)); Gm=d[['g0','g1','g2','g3']].max(axis=1).to_numpy(); arm=d.arm.to_numpy(int)
    for a in range(4):
        k=arm==AR.index(ARM[a]); N=np.zeros(3); S1=np.zeros(3)
        for b in('p0','p1'): x=d[b].to_numpy()[k]*s; S1+=np.histogram(x,EB)[0]; N+=np.histogram(x[Gm[k]>WM[ARM[a]]],EB)[0]
        O.append(dict(src=t,arm=ARM[a],**{f'P{i}':N[i]/max(S1[i],1) for i in range(3)},**{f'e{i}':(N[i]+1)**.5/max(S1[i],1) for i in range(3)}))
O=pd.DataFrame(O); O.to_csv(D+'pcoin.csv',index=False)
for i in range(3): print(EB[i],EB[i+1]); print(pd.concat([O.pivot_table(index='src',columns='arm',values=f'P{i}'),O.pivot_table(index='src',columns='arm',values=f'e{i}').add_prefix('e')],axis=1).round(3).to_string())
