from fit import *
j=J['3He']; C=np.array(j['C']); print('bins',list(V)); print('missing',(100*np.array(j['sm'])).round(3)); print('err    ',(100*np.diag(C)**.5).round(3)); print('explained',(100*np.array(j['se'])).round(3),(100*np.array(j['ese'])).round(3))
for k in(('Cl','near'),('S','near'),('K','near'),('Ti','near'),('Ca','near'),('Fe','near'),('Cu','near'),('Cu','shell'),('Fe','shell')): x,c,v=C_[k]; print(k,(100*x).round(3),(100*np.diag(c)**.5).round(3))
print('independent 15 % bin error added:')
for k in C_:
    x,c,v=C_[k]; d=np.array(j['sm'])-x; c2=d@np.linalg.solve(C+c+SYS**2*np.outer(x,x)+np.diag((.15*x)**2),d)
    if k[1]=='near' or c2<16.9: print(k,'%.1f'%c2,end=' ; ')
print('\nall targets, 15 % per bin')
for k in(('Cl','near'),('S','near'),('K','near'),('Al','near'),('Fe','near'),('Cu','near'),('Cl','shell'),('Fe','shell'),('Cu','shell')):
    x,c,v=C_[k]; print(k,{p:round(float((d:=np.array(J[p]['sm'])-x)@np.linalg.solve(np.array(J[p]['C'])+c+SYS**2*np.outer(x,x)+np.diag((.15*x)**2),d)),1) for p in J})
