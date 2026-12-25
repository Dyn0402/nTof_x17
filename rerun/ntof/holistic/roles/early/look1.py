from lib import *; np.set_printoptions(linewidth=230,suppress=True,precision=2)
X={c:load(G[c]) for c in('none','3He','3He prod')}
for c,(P,H,Q,TE,AE) in X.items():
    print('==',c,'Q',Q,len(P)); 
    for k in('PSSA1','PSSA2','PSSC1','PSSC2','WALA3','WALC3'):
        h=H[k]; print(k,'low/high class per proton by octave, amp>10:',end=' ')
        i=np.searchsorted(AE,10); y=h[:,:,i:].sum(2); y=y[:,:60].reshape(2,10,6).sum(2)/Q[:,None]; print((y[1]/y[0]).round(2)); print('   rate/pulse',y.sum(0).round(0)/2)
print('octave starts',TE[:60:6].round(3))
for k in('PSSA1','PSSA2','PSSC1','PSSC2'):
    print(k); 
    for c,(P,H,Q,TE,AE) in X.items():
        i,j=np.searchsorted(TE,[3.9,12]); s=H[k][:,i:j].sum((0,1))/Q.sum(); print(f'{c:9s}',np.add.reduceat(s,range(0,66,3)).round(1))
print(AE[::3].round(0))
