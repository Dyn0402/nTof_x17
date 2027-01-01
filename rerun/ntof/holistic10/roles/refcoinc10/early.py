"""early.py -- early partners (1.01-20 ms): cosmic and 12B-type part as share of partners and per bunch; missing part recomputed; bound from hard partners (> 2 MeV) ; channel pair test -> early.json"""
from lib10 import *; import json; cj=json.load(open('cos.json')); rng=np.random.default_rng(3); rc=np.array(cj['part'])/cj['live']
# late reference: 26-79 ms, 224570 + 224600
Nl=0;Yl=np.zeros(5);nb=0;El=np.zeros(5)
def cnt(r,lo,hi):
    z=np.load(f'run/x_{r}.npz'); t=z['t']; m=(t>=lo)&(t<hi); on=np.abs(z['x'])<W; of=(np.abs(z['x'])>70)&(np.abs(z['x'])<310); q=m[z['i']]; y=[];e=[]
    for s in [z['k']==k for k in range(4)]+[(z['k']==0)&(z['Ep']>2)]: a=(q&on&s).sum(); b=F*(q&of&s).sum(); y.append(a-b); e.append(a+F*b)
    return m.sum(),np.array(y),np.array(e)
def cosm(r,nbun,ms):
    c=np.r_[rc,0]*nbun*ms*1e-3; c[4]=c[0]*.77; return c         # .77 of the cosmic neighbour plastics are above 2 MeV (cos.py)
J={r:json.load(open(f'beam_{r}.json')) for r in(224345,224457,224570,224600)}
for r in(224570,224600): n,y,e=cnt(r,26,79); Nl+=n-cj['tags']/cj['live']*J[r]['nL']*.053; Yl+=y-cosm(r,J[r]['nL'],53.); El+=e; nb+=J[r]['nL']
X=(np.exp(-1.01/29.14)-np.exp(-20/29.14))/(np.exp(-26/29.14)-np.exp(-79/29.14)); sl=Yl/Nl; print('late per 100 tags',np.round(100*sl,2),'sum %.2f'%(100*sl[:4].sum()),'extrapolation factor',round(X,3)); O={}
for nm,R,fm,ef,ex,eex in(('3He',(224457,224570,224600),.68,.06,np.array([.37,.21,.46,.21]),.10),('none',(224345,),.43,.11,np.array([.30,.09,.33,.22]),.11)):
    N=0;Y=np.zeros(5);V=np.zeros(5);B=0;C=np.zeros(5)
    for r in R: n,y,e=cnt(r,1.01,20); N+=n; Y+=y; V+=e; B+=J[r]['nE']; C+=cosm(r,J[r]['nE'],19.)
    s12=1 if nm=='3He' else .154/.9*(1817/1900)/(1409/1500); b=B*X/nb*s12; n12=Nl*b; y12=Yl*b; Nc=cj['tags']/cj['live']*B*.019; n_=N-n12-Nc; s=(Y-C-y12)/n_; e=np.sqrt(V)/n_; raw=Y/N
    a=s[:4].sum(); ea=np.hypot(np.sqrt(V[:4].sum())/n_,0); f=np.clip(rng.normal(fm,ef,4000),.1,.95); m=(a+ea*rng.normal(size=4000)-(1-f)*(ex.sum()+eex*rng.normal(size=4000))/100)/f
    print(nm,'tags',N,'bunches %.0f'%B,'raw share %.2f'%(100*raw[:4].sum()),'| cosmic: %.2f %% of partners, %.3f per bunch | 12B-type: tags %.1f %%, partners %.1f %%, %.2f per bunch of %.1f'%(100*C[:4].sum()/Y[:4].sum(),C[:4].sum()/B,100*n12/N,100*y12[:4].sum()/Y[:4].sum(),y12[:4].sum()/B,Y[:4].sum()/B),'| capture part',np.round(100*s,2),'sum %.2f+-%.2f'%(100*a,100*ea),'MISSING %.2f +- %.2f'%(100*np.median(m),100*m.std()),' per group',np.round(100*(s[:4]-(1-fm)*ex/100)/fm,2))
    # bound: all neighbour plastics > 2 MeV that remain are electrons of the late kind
    extra=s[4]/sl[4]; lt=extra*sl[:4].sum(); s2=(a-lt)/(1-extra); m2=(s2-(1-fm)*ex.sum()/100)/fm; print('   bound: hard neighbour partners left %.3f+-%.3f per 100; if all are crossing electrons: %.1f %% of the tags, %.2f partners per 100; missing part then %.2f'%(100*s[4],100*e[4],100*extra,100*lt,100*m2)); O[nm]=dict(share=100*a,e=100*ea,missing=100*float(np.median(m)),em=100*float(m.std()),bound_missing=100*m2,frac12B=100*n12/N,partners12B=100*y12[:4].sum()/Y[:4].sum(),cosmic=100*C[:4].sum()/Y[:4].sum())
json.dump(O,open('early.json','w'))
# channel pairs, 3He early: each against the mean of its mirror class (same relative arm step, tag bar 1/2, partner number)
M=np.zeros((8,24));A=M.copy();n=np.zeros(8)
for r in(224457,224570,224600):
    z=np.load(f'run/x_{r}.npz'); m=(z['t']<20); on=(np.abs(z['x'])<W)&m[z['i']]; of=(np.abs(z['x'])>70)&(np.abs(z['x'])<310)&m[z['i']]; np.add.at(M,(z['ct'][z['i'][on]],z['cp'][on]),1); np.add.at(A,(z['ct'][z['i'][of]],z['cp'][of]),F); n+=np.bincount(z['ct'][m],minlength=8)
S=(M-A)/n[:,None]; eS=np.sqrt(M+F*A)/n[:,None]; P=[]
for a in range(8):
    for c in range(24):
        if ARM(c)==a//2: continue
        cls=[]; 
        for h in range(4):
            a2=(a+2*h)%8; c2=(c+2*h)%8 if c<8 else 8+(c-8+4*h)%16; cls.append((a2,c2))
        v=np.array([S[q] for q in cls]); w=np.array([eS[q] for q in cls]); mu=v.mean(); P.append((( S[a,c]-mu)/np.hypot(eS[a,c],.15*mu),S[a,c]/mu,CH[a],CH[c],100*S[a,c],100*eS[a,c]))
P.sort(key=lambda q:-abs(q[0])); print('largest single channel pairs against the three rotated pairs (15 % geometry):'); [print('  %s-%s share %.3f+-%.3f ratio %.2f pull %.1f'%(q[2],q[3],q[4],q[5],q[1],q[0])) for q in P[:6]]; print('pulls rms',np.std([q[0] for q in P]),len(P))
