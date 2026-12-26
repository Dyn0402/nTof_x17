import numpy as np
z=np.load('mu_pairs.npz'); P=z['P']; print(len(P)); e=np.array([30,60,100,150,250,400,600,1000,1500,2200,3000,4000,6000,10000,20000,30000,50000.])
print('edges',e.astype(int))
for lab,s in(('PSS',P[:,0]<8),('LIQ',P[:,0]>=8)):
    for a1,a2 in((60,60),(60,100),(100,100),(100,150),(150,150),(100,200),(200,200),(60,300),(20,200)):
        q=s&(P[:,3]>=a1)&(P[:,4]>=a2); h=np.histogram(P[q,2],e)[0]; print(lab,a1,a2,h, 'per us',(h/np.diff(e)*1e3).round(1))
