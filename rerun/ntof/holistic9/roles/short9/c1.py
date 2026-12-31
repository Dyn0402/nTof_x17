"""c1.py -- position (height) and coincidences of the short part, 28Al part and the constant level"""
from lib import *
z=np.load('pul.npz'); P=z['P']; win=P[:,0].astype(int); g=P[:,1].astype(int); E=P[:,2]; lr=P[:,3]; bar=P[:,4]; op=P[:,5]; oth=P[:,6:10]; eo=P[:,10:14]; N=len(run)
med=np.array([np.median(lr[(g==k)&(E>.3)]) for k in range(16)]); mad=np.array([np.subtract(*np.percentile(lr[(g==k)&(E>.3)],[84,16]))/2 for k in range(16)]); print('median ln(top/bottom)',med.round(2),'half width',mad.round(2)); u=lr-med[g]
HLF=[HL['Li'],8.4,HL['Al'],HL['m18'],HL['Mn']]; X=np.stack([idx(h) for h in HLF],1)[OK]; G=run[OK]
def Q(m): return np.bincount(win[m],minlength=N).astype(float)[OK]
def F(m,lab):
    y=Q(m); p,e,d,_=fit(y,X,G); c=y.mean()/LIVE; print(f'  {lab:34s} level {c:7.2f}/s | short {p[1]:6.1f}+-{e[1]:4.1f} | 28Al {p[2]:6.1f}+-{e[2]:4.1f} | 18 min {p[3]:6.1f}+-{e[3]:4.1f}'); return p,e,c
s3=(E>.3)&(E<2); R={}
print('ALL'); A0=F(s3,'walls .3-2')
print('HEIGHT, ln(top/bottom) - median of the group')
for a,b in((-9,-.6),(-.6,-.3),(-.3,0),(0,.3),(.3,.6),(.6,9)): F(s3&(u>=a)&(u<b),f'u {a}..{b}')
print('mean u by moment'); 
for lab,m in(('E .3-.7',(E>.3)&(E<.7)),('E .7-2',(E>.7)&(E<2)),('E .5-1.2',(E>.5)&(E<1.2))):
    a=F(m&(u<0),lab+' lower half'); b=F(m&(u>=0),lab+' upper half')
    for i,n in((1,'short'),(2,'28Al')): r=b[0][i]/a[0][i]; print(f'      {n} upper/lower {r:.2f}+-{r*np.hypot(a[1][i]/a[0][i],b[1][i]/b[0][i]):.2f}')
print('GROUPS (over arms), 1..4'); [F(s3&(g%4==k),f'group {k+1}') for k in range(4)]
print('ARMS'); [F(s3&(g//4==k),'arm '+'ABCD'[k]) for k in range(4)]
print('COINCIDENCES 60 ns')
F(s3&(bar>.3),'bar same arm >.3'); F(s3&(bar>.7),'bar same arm >.7'); F(s3&(op>.3),'bar opposite arm >.3'); F(s3&(oth[:,0]>0),'other group same arm'); F(s3&(oth[:,2]>0)&(eo[:,2]>.2),'opposite arm wall'); F(s3&((oth[:,1]>0)|(oth[:,3]>0)),'neighbour arm wall')
for lab,k in(('opposite',(2,)),('neighbour',(1,3))):
    m=np.zeros(len(E),bool)
    for q in k: m|=(eo[:,q]>.2)&(eo[:,q]<.55)
    F((E>.2)&(E<.55)&m,'both .2-.55, '+lab)
