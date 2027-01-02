"""mix.py -- accidental two-arm pairs: pointing electrons (true line smeared 20 mrad) of the simulation mixed between arms. Fraction with lines closer than 20 mm and vertex in the box (round-5 box), and its opening angles. -> mix.csv"""
from occlib import *
g,d,N=load('h'); e=g[(g.pdg.abs()==11)&((g.a2-g.b2).abs()>20)&(g.t>1)&(g.t<1000)].copy(); rng=np.random.default_rng(5); P,D,L=line(e); M=P+D*(L/2)[:,None]; D=D+rng.normal(size=D.shape)*.02; D/=np.linalg.norm(D,axis=1)[:,None]; M=M+rng.normal(size=M.shape)*.5
a,h=dca_axis(M,D); q=(a<20)&(np.abs(h)<45); M,D,arm,w=M[q],D[q],e.arm.to_numpy()[q],e.W.to_numpy()[q]; n=len(w); print('pointing electrons',n,'of',len(e))
i=rng.choice(n,400000,p=w/w.sum()); j=rng.choice(n,400000,p=w/w.sum()); k=arm[i]!=arm[j]; i,j=i[k],j[k]
P1,D1,P2,D2=M[i],D[i],M[j],D[j]; W=P1-P2; b=(D1*D2).sum(1); dd=(D1*W).sum(1); ee=(D2*W).sum(1); den=np.maximum(1-b*b,1e-9); s=(b*ee-dd)/den; t=(ee-b*dd)/den; Q1,Q2=P1+s[:,None]*D1,P2+t[:,None]*D2; V=(Q1+Q2)/2-C0; vx=np.linalg.norm(V-(V@CA)[:,None]*CA,axis=1)
ok=(np.linalg.norm(Q1-Q2,axis=1)<20)&(np.abs(V[:,1])<45)&(vx<20); s1=np.where((D1*(P1-C0)).sum(1)>0,1,-1); s2=np.where((D2*(P2-C0)).sum(1)>0,1,-1); th=np.degrees(np.arccos(np.clip(b*s1*s2,-1,1)))
R=dict(n_tracks=n,f_vertex=ok.mean(),f_vertex_100_140=(ok&(th>100)&(th<140)).mean(),f_vertex_above109=(ok&(th>109)).mean()); pd.DataFrame([R]).to_csv('../mix.csv',index=False); print(R)
