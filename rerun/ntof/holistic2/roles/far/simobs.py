"""simobs.py <src,...> -- observables per decay from role geant's 12B samples (geant/sim/**/<stem>_{events,arms,tracks}.parquet), all four arms, same cuts as the data.
Own trigger: wall group and plastic bar above scint's edges (MeV, per bar; bar 1 = Geant4 L).  Track: full crossing, |tan| < 0.5 after smearing (kinksim.smear); miss s to the measured axis; direction from the sign of the radial momentum.  -> cache/simobs.csv (counts per volume, arm and run half of the jobs)"""
import sys,glob,os,numpy as np,pandas as pd; from base import miss
from kinksim import smear
S={0:3,1:1,2:0,3:2}; WE=np.array([[.318,.293,.294,.331],[.322,.279,.280,.283],[.344,.308,.304,.33],[.30,.32,.31,.52]]); PE=np.array([[3.053,2.919],[1.649,2.411],[2.074,2.440],[2.768,2.143]]); g=np.random.default_rng(4); L='ABCD'
def S2(m,w): m=np.asarray(m,bool); return (float(w[m].sum()),float((w[m]**2).sum()))
def run(stem,ndec,flat=True,sel=None):
    ev=pd.read_parquet(stem+'_events.parquet',columns=['event','src','vol','birth_arm','y'])
    if sel is not None: ev=ev[ev.vol.map(sel)]
    a=pd.read_parquet(stem+'_arms.parquet',columns=['event','arm','g0','g1','g2','g3','pL','pR','liq']); t=pd.read_parquet(stem+'_tracks.parquet'); t=t[t.full&t.event.isin(ev.event)]; a=a[a.event.isin(ev.event)]
    a['a']=a.arm.map(S); G=a[['g0','g1','g2','g3']].to_numpy(float); G=np.clip(G+g.normal(size=G.shape)*.11*np.sqrt(G*.47),0,None); p=a[['pL','pR']].to_numpy(float); p=np.clip(p+g.normal(size=p.shape)*.12*np.sqrt(p*3.455),0,None); a['w']=G.max(1); a['p']=p.max(1); a['own']=(G>WE[a.a]).any(1)&(p>PE[a.a]).any(1)
    W=a.pivot_table(index='event',columns='a',values=['w','p','own'],fill_value=0.).reindex(columns=pd.MultiIndex.from_product([['w','p','own'],range(4)]),fill_value=0.); ba=ev.set_index('event').birth_arm.map({**S,-1:-1}).reindex(W.index).to_numpy(); O={}; B0=.0050 if flat and ev.src.iloc[0]!='caps' else 0.; we=np.exp(-B0*(ev.set_index('event').y.reindex(W.index).to_numpy())); norm=1.
    for i in range(4): O[f'own_{L[i]}']=S2(W['own'][i]>0,we)
    for i,j,nm in((0,2,'AC'),(1,3,'BD')):
        for x,y in((i,j),(j,i)):   # x entry, y exit
            w=(W['w'][x]>.24)&(W['w'][y]>.24)&(ba==x); tx,ty=W['own'][x]>0,W['own'][y]>0; b=(W['p'][x]>.65)&(W['p'][y]>.65); k=L[x]+L[y]; O['both_'+k]=S2(w&(tx|ty)&b,we); O['exit_'+k]=S2(w&ty&(W['p'][x]<=.65)&~(w&(tx|ty)&b),we); O['entry_'+k]=S2(w&tx&(W['p'][y]<=.65),we)
    t=t.rename(columns=dict(gx='p0_x',gy='p0_y',gz='p0_z',px='d_x',py='d_y',pz='d_z')); t['a']=t.arm.map(S)
    for i in (0,2,3):
        q=t[(t.a==i)].copy(); 
        if not len(q): continue
        q=q.sort_values('ke',ascending=False); ax,tr=('d_z','d_x') if i!=3 else ('d_x','d_z'); r=smear(L[i],len(q)); ry=smear(L[i],len(q)); sg={0:1,2:-1,3:1}[i]; q['out']=(q[ax]*sg)>0; q[tr]=q[tr]+r*q[ax]; q['d_y']=q.d_y+ry*q[ax]; q=q[((q[tr]/q[ax]).abs()<.5)&((q.d_y/q[ax]).abs()<.5)]; q=miss(q,L[i]); q=q.drop_duplicates('event'); w=W.reindex(q.event); own=(w['own'][i]>0).to_numpy(); wt=pd.Series(we,W.index).reindex(q.event).to_numpy(); opp={0:2,2:0,3:1}[i]; ow=(w['w'][opp]>.1).to_numpy(); s=q.s.abs().to_numpy(); out=q.out.to_numpy()
        for nm,k in(('trk',s>=0),('n30',s<30),('f60',(s>60)&(s<=100)),('f100',s>100)):
            for d,m in(('in',~out),('out',out)): O[f'{nm}_{d}_{L[i]}']=S2(own&k&m,wt); O[f'{nm}S_{d}_{L[i]}']=S2(own&k&m&~ow,wt)
        h=own&(s<200); O[f'hist_{L[i]}']=np.histogram(q.s[own],np.arange(-300,301,20),weights=wt[own])[0].tolist(); O[f'ke_{L[i]}']=float(q.ke[own].sum())
    O['src']=ev['src'].iloc[0] if ev['src'].nunique()==1 else 'mixed'; O['ndec']=ndec; O['stem']=os.path.basename(stem); return O
