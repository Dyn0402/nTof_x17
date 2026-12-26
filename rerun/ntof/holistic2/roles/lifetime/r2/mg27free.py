"""mg27free.py -- free half-life of the 27Mg component in the pause of 6 August, slow part 114 min or free, 28Al fixed -> mg27free.csv"""
from pause2 import *
D=cut('6 Aug'); lin=lambda d,hs:(lambda A,y:((y-A@np.linalg.lstsq(A,y,rcond=None)[0])**2).sum())(np.c_[np.ones(len(d[0])),*[2**(-(d[0]-60)/h) for h in hs]]/d[2][:,None],d[1]/d[2])
G=np.geomspace(4,30,45); R=[]
for lab,sl in(('slow 114 min',[114.]),('slow 107',[107.]),('slow 122',[122.]),('slow 155 (56Mn)',[154.7]),('slow free',list(np.geomspace(80,200,14)))):
  for pre in([2.245],[]):
    c=np.array([min(sum(lin(d,pre+[g,s]) for d in D) for s in sl) for g in G]); i=c.argmin(); k=G[c<c[i]+1]; print(lab,'28Al fixed' if pre else 'no 28Al',f'{G[i]:.1f} ({k[0]:.1f}-{k[-1]:.1f}) min chi2 {c[i]:.0f}; at 9.44 {np.interp(9.435,G,c):.0f}'); R.append(dict(slow=lab,al28=bool(pre),half=G[i],lo=k[0],hi=k[-1],chi2=c[i]))
print('without 27Mg',sum(lin(d,[2.245,114.]) for d in D)); pd.DataFrame(R).to_csv('mg27free.csv',index=False)
