"""mu1.py -- beam-off plastic pulses from the raw trees (224678-84), per bar, with and without a wall pulse, and with the opposite arm's plastic. No simulation. Scale = gamma lines only (Cs, Y, H of stage1.csv). -> mu_ev.parquet, mu1.csv"""
import glob,os,numpy as np,pandas as pd,uproot
from ntof_calorimetry import scint_cal as S
MV=.0306; O=[]; nb=0
if not os.path.exists('mu_ev.parquet'):
    for F in sorted(glob.glob('/media/dylan/data/x17/beam_july/ntof_data/run*.parts/*.root')):
        u=uproot.open(F); T={}; B=set()
        for a in 'ABCD':
            for d in('WAL','PSS'):
                x=u[d+a].arrays(['BunchNumber','detn','tof','amp'],library='np'); B|=set(np.unique(x['BunchNumber'])); k=x['BunchNumber'].astype(float)*1e9+x['tof']; o=np.argsort(k)
                for n in np.unique(x['detn']): m=x['detn'][o]==n; T[d+a,int(n)]=(k[o][m],x['amp'][o][m]*MV)
        nb+=len(B)
        def near(key,x,w):
            if key not in T: return np.zeros(len(x))
            ks,mv=T[key]; lo=np.searchsorted(ks,x-w); hi=np.searchsorted(ks,x+w); o=np.zeros(len(x))
            for z in range(4): ok=lo+z<hi; j=np.minimum(lo+z,len(ks)-1); m=ok&(mv[j]>o); o[m]=mv[j][m]
            return o
        for a in 'ABCD':
            for b in(1,2):
                ks,mv=T['PSS'+a,b]; s=mv>60; ks,mv=ks[s],mv[s]; w=np.stack([(lambda p,q:np.where((p>0)&(q>0),p+q,0)/S.edge(f'W{a}{g+1}'))(near(('WAL'+a,2*g+1),ks,50),near(('WAL'+a,2*g+2),ks,50)) for g in range(4)],1).max(1); o_=dict(A='C',C='A',B='D',D='B')[a]
                O.append(pd.DataFrame(dict(bar=a+str(b),mv=mv,w=w,other=near(('PSS'+a,3-b),ks,50),opp=np.maximum(near(('PSS'+o_,1),ks,60),near(('PSS'+o_,2),ks,60)),run=int(F.split('/run')[1][:6]))))
    pd.concat(O).to_parquet('mu_ev.parquet'); print('windows',nb)
D=pd.read_parquet('mu_ev.parquet'); st=pd.read_csv('/media/ucla/work/ntof_pass2/holistic2/escale/stage1.csv'); st=st[st['sample'].isin(['Cs 0.48','Y 0.70','Y 1.61','H 1.99'])]; kg=st.groupby('bar').k.mean(); kH=st[st['sample']=='H 1.99'].set_index('bar').k; print('gamma scale',kg.round(1).to_dict(),'H/sources',(kH/st[st['sample']!='H 1.99'].groupby('bar').k.mean()).round(3).to_dict())
D['x']=D.mv/D.bar.map(kg); D['lead']=D.x>=D.other/D.bar.map(lambda b:kg[b[0]+str(3-int(b[1]))]); BB=sorted(kg.index); R=[]
SEL={'wall':(D.w>1)&D.lead,'no wall condition':D.lead,'opposite arm':(D.opp>100)&D.lead,'single bar only':(D.other<20)&(D.w>1)}
for n,m in SEL.items():
    q=D[m]; X={b:np.sort(q.x[q.bar==b].to_numpy())[::-1] for b in BB}; NR=(3000,2500,2000,1500,1000,600,300) if n!='opposite arm' else (100,60,30); print(n,{b:len(x) for b,x in X.items()},'counts above 3.6',{b:int((x>3.6).sum()) for b,x in X.items()})
    for r in NR:
        ref=np.mean([X['A1'][r],X['A2'][r]]); R.append(dict(sel=n,rank=r,E_A=ref,**{b:X[b][r]/ref if len(X[b])>r else np.nan for b in BB}))
    # quantiles above 3.6 (independent of the arm's rate)
    ref=np.concatenate([X['A1'],X['A2']]); ref=ref[ref>3.6]
    for qn in(20,40,60,75,85,92): R.append(dict(sel=n+' / quantile',rank=qn,E_A=np.percentile(ref,qn),**{b:np.percentile(X[b][X[b]>3.6],qn)/np.percentile(ref,qn) for b in BB}))
R=pd.DataFrame(R); R.to_csv('mu1.csv',index=False); print(R.round(3).to_string())
