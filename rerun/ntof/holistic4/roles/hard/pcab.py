from lib import *; import json
S=np.zeros(3);L=[]
for s in('npn','nph','b4n'):
    x=dict(np.load(H3+f'ref3/room2/full_{s}.npz',allow_pickle=True)); C=json.load(open(H3+f'ref3/room2/cap_{s}.json')); mat={k.split('|')[2]:k.split('|')[3] for k in C}
    c=np.array(['cable' in mat.get(n,'').lower() for n in x['names']]); q=(x['e']>3)&(x['e']<8)&c[x['nm']]&(x['kind']==1); w=x['w'][q]; g=x['gm'][q]>.3; print(s,'hard from cable mixture',w.sum().round(1),'P %.3f+-%.3f'%((w*g).sum()/w.sum(),((w*g)**2).sum()**.5/w.sum()),{REGn:round(float(w[x['reg'][q]==i].sum()),1) for i,REGn in enumerate(['target','chamber','wall','plastic','liquid','frame','floor','hall'])})
