"""ana: hard (3-7) and soft (1-1.75 MeV) plastic pulses per 7e12 protons from the runs of single captures; per element and region. smearing and energy scale as refroom10/m4.py"""
import sys,glob,os,numpy as np,pandas as pd,uproot
from ntof_calorimetry import scint_cal as sc
R='/home/dylan/.claude-alexandra/jobs/8c4d8ffe/tmp/gamma10/run/'; G='DBAC'; NR=8; PER={'3he':'pre','b4c':'pre','none':'none'}
L_=pd.read_csv('/media/ucla/work/ntof_pass2/holistic10/refroom10/lu114.csv')
def tb(c):
    L=np.ones((120,24)); w=L_.pivot(index='Z',columns='lo',values=c).ffill(axis=1).clip(.1,8).fillna(1.)
    for z in w.index: L[z]=w.loc[z].to_numpy()
    return L
LT=dict(O=tb('w2'),G=tb('w3'),S=tb('w3'))      # the two disputed tables, each for the version it was made for
RW={}
def rw(tg):
    if tg not in RW: import src; o=src.points(tg)[0]; m=src.points2(tg); assert (o.x==m.x).all(); RW[tg]=(m.W/o.W.where(o.W>0,1.)).to_numpy()
    return RW[tg]
def load(tg,s,halo=False):
    """runs with seed < 10: made with the first normalisation, reweighted here to volume x element"""
    O=[]; fs=[f for f in sorted(glob.glob(R+f'b_{tg}_{s}_*_clu.root')) if (int(f.split('_')[-2])>=50)==halo and 'Run Summary' in open(f.replace('_clu.root','.log')).read()]; n=len(fs); r=np.random.default_rng(3); ne=0
    for i,f in enumerate(fs):
        sd=f.split('_')[-2]; x=uproot.open(f)['clu'].arrays(['ev','p','arm'],library='np'); q=np.load(R+f'src_{tg}_{s}_{sd}.npz'); q=dict(q); ne+=len(q['w'])
        if int(sd)<3: q['w']=q['w']*rw(tg)[q['pt']]
        for a in range(4):
            for b in(0,1):
                k=np.flatnonzero((x['arm']==a)&(x['p'][:,b]>.5)); e=x['p'][k,b].astype(float); nm=G[a]+str(b+1)
                for _ in range(NR):
                    E=sc.plastic_MeV(sc.smear_mV(e,nm,r,period=PER[tg]),nm,period=PER[tg])[0]; m=(E>1)&(E<7)&((E<1.75)|(E>3)); ev=x['ev'][k][m]; lt=LT[s][q['Z'][ev],np.minimum((e[m]*2).astype(int),23)] if s in LT else np.ones(m.sum())
                    O.append(pd.DataFrame(dict(id=ev+i*10**8,p2=q['pt'][ev],hard=E[m]>3,w=q['w'][ev]/n/NR,l=lt,Z=q['Z'][ev],reg=q['reg'][ev],pt=q['pt'][ev],t=q['t'][ev]/1e6)))
    return pd.concat(O),ne
def tab(d,by):
    g=d.groupby(by+['p2']).w.sum()          # a capture point can be used many times: errors per point
    return pd.DataFrame(dict(v=g.groupby(level=by).sum(),e=(g**2).groupby(level=by).sum()**.5,n=g.groupby(level=by).size()))
if __name__=='__main__':
    for tg in('3he','none','b4c'):
        S={}
        for s in 'GSOMEN':
            if not glob.glob(R+f'b_{tg}_{s}_*_clu.root'): continue
            try: d,ne=load(tg,s)
            except ValueError: continue
            S[s]=d; h=d[d.hard]; so=d[~d.hard]; f=lambda q:'%.1f +- %.1f'%(q.w.sum(),(q.groupby('p2').w.sum()**2).sum()**.5); print(tg,s,'events',ne,'hard',f(h),'(n %d)'%h.id.nunique(),'hard not H',f(h[h.Z!=1]),'soft',f(so),'soft not H',f(so[so.Z!=1]),'| with its table: hard',f(h.assign(w=h.w*h.l)),'soft',f(so.assign(w=so.w*so.l)),flush=True)
        if len(S)>1:
            U={s:d[d.hard] for s,d in S.items()}; U|={s+'t':U[s].assign(w=U[s].w*U[s].l) for s in 'GO' if s in U}; T=pd.concat({s:tab(d,['Z']) for s,d in U.items()},axis=1); T.columns=[f'{a}_{b}' for a,b in T.columns]; print(T.sort_values('G_v' if 'G_v' in T else T.columns[0],ascending=False).head(14).round(2).to_string()); T.to_csv(f'el_{tg}.csv')
