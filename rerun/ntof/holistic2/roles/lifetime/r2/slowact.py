"""slowact.py -- slow activity in the two beam pauses (windows and bands of ref_life): two known nuclides together, free slow half-life, arms; build-up indices of each nuclide from the pulse list -> slowact.csv"""
from pause2 import *; import glob
D={n:cut(n) for n in SET}; T.update({'65Ni':151.,'64Cu':762.,'187W':1440.})
def lin(d,hs): a,r,e=d; A=np.c_[np.ones(len(a)),*[2**(-(a-60)/h) for h in hs]]/e[:,None]; C=np.linalg.pinv(A.T@A); p=C@A.T@(r/e); return p,np.sqrt(np.diag(C)),((r/e-A@p)**2).sum()
nd=sum(len(d[0]) for n in D for d in D[n])
def chi(hs): return sum(lin(d,([2.245,9.44] if n=='6 Aug' else [])+hs)[2] for n in D for d in D[n])
base={k:chi([T[k]]) for k in('41Ar','56Mn','38Cl','116mIn')}; print('one slow nuclide, chi2',{k:round(v,1) for k,v in base.items()},'points',nd)
# same amplitude ratio in the bands for the pair: common admixture
H=np.geomspace(60,300,49); c=np.array([chi([h]) for h in H]); i=c.argmin(); k=H[c<c[i]+1]; print(f'free half-life {H[i]:.0f} ({k[0]:.0f}-{k[-1]:.0f}), 2 sigma {H[c<c[i]+4][[0,-1]].round()}; chi2 {c[i]:.1f}')
rows=[]
for X in('41Ar','38Cl','116mIn','128I','11C'):
    # walls and plastics summed to four bands, both pauses, 56Mn + X
    out=[]
    for i,b in enumerate(B):
        w=0; s=0
        for n in D: p,u,_=lin(D[n][i],([2.245,9.44] if n=='6 Aug' else [])+[T['56Mn'],T[X]]); w+=1/u[-1]**2; s+=p[-1]/u[-1]**2
        out.append((s/w,w**-.5))
    o=np.array(out); print(f'56Mn + {X}: chi2 {chi([T["56Mn"],T[X]]):.1f} ({2*9} more parameters); {X} at 60 min: walls {o[:5,0].sum():.1f}+-{(o[:5,1]**2).sum()**.5:.1f}, plastics {o[5:,0].sum():.1f}+-{(o[5:,1]**2).sum()**.5:.1f} Hz'); rows.append(dict(X=X,chi2=chi([T['56Mn'],T[X]]),walls=o[:5,0].sum(),ew=(o[:5,1]**2).sum()**.5,pl=o[5:,0].sum(),ep=(o[5:,1]**2).sum()**.5))
pd.DataFrame(rows).to_csv('slowact.csv',index=False)
# build-up: all recorded pulses, decays per atom made per pulse, at 60 min after the last pulse
t=[];q=[]
for f in glob.glob('../sing/pulses_*.npz'): z=np.load(f); k=z['t']>1e6; t.append(z['t'][k]); q.append(z['q'][k])
t=np.concatenate(t); q=np.concatenate(q); 
for n in SET:
    last=np.load(f'../sing/pulses_{SET[n][1]}.npz')['t'].max(); k=t<=last+1; gaps=np.sort(t[k]); g=np.diff(gaps); print(n,'recorded pulses in the last 24 h: %.0f nominal; gaps > 30 min in it: %s'%(q[k&(t>last-86400)].sum(),[(round((last-gaps[i])/3600,1),round(g[i]/3600,1)) for i in np.flatnonzero((g>1800)&(gaps[:-1]>last-86400))]))
    for X in('27Mg','41Ar','56Mn'): ta=T[X]*60/np.log(2); I=(q[k]*np.exp(-(last+3600-t[k])/ta)).sum(); print('   ',X,f'index at 60 min {I:.0f} nominal pulses; {I/ta:.4f} decays/s per atom made per pulse')
