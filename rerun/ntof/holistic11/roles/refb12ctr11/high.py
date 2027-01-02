"""high.py -- test T1a: pulses without own-wall pulse above the capture end point. Plain counts, no time-shape fit. -> high.csv"""
import numpy as np,pandas as pd,json
P='../b12ctr11/run/'; T=29.14; ex=lambda a,b:np.exp(-a/T)-np.exp(-b/T)
S=dict(none=[224345,224347,224349,224353],B4C=[224452,224453],pre=[224457],prod=[224570,224600],cos=list(range(224678,224687)))
def ld(k): J=[json.load(open(P+f'q_{r}.json')) for r in S[k]]; return pd.concat([pd.read_parquet(P+f'q_{r}.parquet',columns=['t','E','bar','gE']) for r in S[k]]),sum(j['Q'] for j in J),sum(j['nb'] for j in J)
D={k:ld(k) for k in S}; C,_,nc=D['cos']; C=C[(C.t>5)&(C.t<79.9)]; Lc=nc*.0749   # s
def n(d,t0,t1,lo,hi,g,bars,cls): m=(d.t>t0)&(d.t<t1)&(d.E*g>lo)&(d.E*g<hi)&d.bar.isin(bars); m&=(d.gE<=.15) if cls=='no' else (d.gE>.15); return m.sum()
def rate(k,t0,t1,lo,hi,g=1.,bars=range(8),cls='no'):
    d,Q,nb=D[k]; a=n(d,t0,t1,lo,hi,g,bars,cls); c=n(C,0,99,lo,hi,1.,bars,cls); f=nb*(t1-t0)*1e-3/Lc; return (a-c*f)/Q,np.sqrt(a+c*f*f)/Q,a,c*f
O=[]
six=[0,1,3,4,5,6]
for lo,hi in((9,13.4),(10,13.4),(11,13.4),(11.5,13.4)):
    for bn,bars in(('all',range(8)),('six',six)):
        for cls in('no',):
            p,ep,ap,cp=rate('prod',42,79,lo,hi,1.,bars,cls); B=p/ex(42,79); eB=ep/ex(42,79)
            for k in('none','B4C','pre','prod'):
                for g in((.97,1.,1.03)):
                    for t0,t1 in((4,19.9),(4,8),(8,12),(12,19.9)):
                        r,e,a,c=rate(k,t0,t1,lo,hi,g,bars,cls); x=r/B/ex(t0,t1); O.append(dict(band=f'{lo}-{hi}',bars=bn,set=k,g=g,win=f'{t0}-{t1}',n=a,cos=c,x=x,e=e/B/ex(t0,t1),eB=x*eB/B))
O=pd.DataFrame(O); O.to_csv('high.csv',index=False); pd.set_option('display.width',200)
for b in O.band.unique(): z=O[(O.band==b)&(O.bars=='six')]; z=z.assign(v=z.x.round(2).astype(str)+'+-'+np.hypot(z.e,z.eB).round(2).astype(str)); print(b); print(z.pivot(index=['set','g'],columns='win',values='v').to_string())
z=O[(O.bars=='six')&(O.g==1)&(O.win=='4-19.9')]; print(z.round(3).to_string())
# spectrum no wall 9-20 MeV of each set early and late, per pulse x 1000, cosmics removed
eb=np.arange(8,16.1,.5); print('E ',eb[:-1])
for k,t0,t1 in(('none',4,19.9),('B4C',4,19.9),('pre',4,19.9),('prod',4,19.9),('prod',42,79)): print(k,t0,np.array([1e3*rate(k,t0,t1,a,b,1.,six)[0]/ex(t0,t1) for a,b in zip(eb[:-1],eb[1:])]).round(0))
