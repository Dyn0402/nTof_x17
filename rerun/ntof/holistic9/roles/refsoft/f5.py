from lib import *
G=run; y=Yw(.3,2); yb=Yb(1,3); base=[idx(HL['Li']),idx(HL['Al']),idx(HL['m18']),idx(HL['Mn'])]
def f(y,c,s=OK,G=G): return fit(y[s],np.stack(c,1)[s],G[s] if G is not None else None)
for nm,yy in(('walls .3-2',y),('bars 1-3',yb)):
    for g,gl in((run,'run'),(None,'1c')):
        d0=f(yy,base,G=g)[2]; o=[]
        for T in(2,3,4,5,6.35,7.13,8,9,11,13.8,18,24.6,35,50):
            p,e,d,_=f(yy,[idx(T)]+base,G=g); o.append((T,p[0].round(),e[0].round(),round(d0-d,1),p[2].round()))
        print(nm,gl,'T1/2, amount, err, gain in dev, 28Al',*o,sep='\n   ')
print('drop runs:')
for r in(224636,224627,224658,224622,224651,224654,224563,224603): 
    s=OK&(run!=r); p,e,_,_=f(y,[idx(8.8)]+base,s); a=f(y,[idx(8.8),idx(HL['Al'],'ded'),idx(HL['Al'],'par'),base[0],base[2],base[3]],s); print(r,p[[0,2]].round(),e[[0,2]].round(),'Al ded/par',a[0][1:3].round(),a[1][1:3].round())
print('shifted lists (walls, per run, true components kept, extra short from pulses shifted by x s):')
b2=[idx(8.8)]+base
for x in(-200,-100,-60,-30,30,60,100,200):
    TT=LT+x
    import lib; q=idx(8.8,(TT,LQ),True); p,e,d,_=f(y,[q]+b2); print(x,p[0].round(),e[0].round())
print('arms walls .3-2 short, 28Al:'); 
for a in range(4): p,e,_,_=f(Yw(.3,2,slice(4*a,4*a+4)),b2); print('ABCD'[a],p[[0,2]].round(),e[[0,2]].round())
P=[f(Yw(.3,2,slice(g,g+1)),b2) for g in range(16)]; v=np.array([p[0][0] for p in P]); e=np.array([p[1][0] for p in P]); m=(v/e**2).sum()/(1/e**2).sum(); print('groups short',v.round(),e.round(),'chi2 equal',(((v-m)/e)**2).sum().round(1)); va=np.array([p[0][2] for p in P]); print('groups 28Al',va.round(),'prop: chi2',min((((v-k*va)/e)**2).sum() for k in np.linspace(.1,.5,81)).round(1))
print('spectra walls: E, short, 28Al, 18min, late level')
for a,c in((.2,.3),(.3,.4),(.4,.5),(.5,.6),(.6,.8),(.8,1),(1,1.2),(1.2,1.5),(1.5,2),(2,3),(3,4)): p,e,_,_=f(Yw(a,c),b2); print(a,c,'%.0f+-%.0f  %.0f+-%.0f  %.0f+-%.0f'%(p[0],e[0],p[2],e[2],p[3],e[3]), 'late %.2f'%Yw(a,c)[OK&(run>=224680)&(run<=224687)].mean(),'8Li %.0f+-%.0f'%(p[1],e[1]))
print('bars')
for a,c in((.5,.75),(.75,1),(1,1.4),(1.4,2),(2,3),(3,5),(5,9)): p,e,_,_=f(Yb(a,c),b2); print(a,c,'%.0f+-%.0f  %.0f+-%.0f  %.0f+-%.0f'%(p[0],e[0],p[2],e[2],p[3],e[3]),'8Li %.0f+-%.0f'%(p[1],e[1]))
