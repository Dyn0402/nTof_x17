"""field.py -- captures by element against a hand estimate: captures / (atoms x thermal cross section) = 2200 m/s fluence that a part sees. Parts of different elements at the same distance must see the same fluence if the cross sections, densities and masses of the model are consistent. Hydrogen in the plastic bars gives the scale. -> field.csv"""
import json,numpy as np,pandas as pd; S={1:.3326,13:.231,26:2.56,29:3.78,28:4.49,24:3.05}; A={1:1.008,13:26.98,26:55.85,29:63.55}; MAT={'Al':(13,1.),'Fe':(26,1.),'SS':(26,.70),'Cu':(29,1.)}; O=[]
for t,p,j in (('none','none','npn'),('B4C','B4C','b4n'),('3He','3He','nph')):
    I=pd.read_csv(f'../metal/inv_{p}.csv').set_index('id'); C=json.load(open(f'../../holistic3/ref3/room2/cap_{j}.json')); D={}
    for k,v in C.items(): r,z,n,m=k.split('|'); D[n,int(z)]=D.get((n,int(z)),0)+v; D['R',r,int(z)]=D.get(('R',r,int(z)),0)+v
    H=D['R','plastic',1]/(8*20*30*2.0*1.032*.0847*.6022/1.008*S[1]); 
    for i,r in I.iterrows():
        if r.mat not in MAT or r.kg<=0: continue
        z,f=MAT[r.mat]; c=D.get((i,z),0)
        O.append(dict(per=t,part=i,mat=r.mat,Z=z,kg=r.kg,d=r.d_mean,cap=c,F=c/(r.kg*1e3*f*.6022/A[z]*S[z]),Fplast=H))
O=pd.DataFrame(O); O.to_csv('field.csv',index=False)
for t,g in O.groupby('per',sort=False):
    print(t,'fluence seen by H in the plastic bars %.0f /cm2'%g.Fplast.iloc[0])
    for a,b in ((300,600),(600,1000),(1000,1500),(1500,2000),(2000,3000)):
        q=g[g.d.between(a,b)&(g.kg<40)]; print('  %d-%d mm'%(a,b),{m:'F %.0f /cm2 (%.1f kg, %.0f captures)'%((lambda u:u.cap.sum()/(u.cap/u.F).where(u.F>0,0).sum())(q[(q.mat==m)&(q.F>0)]),q[q.mat==m].kg.sum(),q[q.mat==m].cap.sum()) for m in ('Al','Fe','SS','Cu') if (q.mat==m).any()})
