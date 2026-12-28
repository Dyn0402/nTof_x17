from place2 import *; import io
sel=[c for c in CO if c[0] in('chamber','wall','plastic','liquid','frame','floor','hall','set-up (chamber..frame)','all not H')]
print('chi2 (factor); columns: all | without none | without B4C | without 3He | bin error 5 % | no-lead edge x0.37')
for n,c in sel:
    o=[]
    for kw in(dict(),dict(targets=['B4C','3He']),dict(targets=['none','3He']),dict(targets=['none','B4C']),dict(u=.05),dict(edge=.37)):
        k=dict(u=.10,edge=1.); k.update(kw); r=run('b',c,n,quiet=True,**k); o.append(f'{r[0]:4.0f} (x{1+r[1][0]:.1f})')
    print(n.ljust(26),' | '.join(o))
# excess in the differences, edge cancels between none and B4C, hard = 3-8 MeV
h=lambda A:A[:,:,2:].sum(); s=lambda A:A[:,:,0].sum()
for nm,q in(('soft',s),('hard',h)):
    e={p:q(D[p])-sum(q(T[p,r,k,0]+T[p,r,k,1]) for r,k in AL) for p in per3}; print(nm,'data - G4 - edge',{p:round(float(v)) for p,v in e.items()},'errors (7 % data scale-like, MC)',{p:round(float(((.07*q(D[p]))**2+sum(q(V[p,r,k,0]+V[p,r,k,1]) for r,k in AL))**.5)) for p in per3})
