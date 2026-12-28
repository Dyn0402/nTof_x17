"""mixv.py -- early mixture (3-7 MeV) for the plate variants. Room's clusters by place x library ratios variant/standard of singles and pairs (mean of 6.1 and 7.7 MeV).
Captures in the outer plate: gone if it is removed; in 'win' its Al sits in the window (kept with the inner-frame behaviour = front ratios). Two assumptions for sources outside the set-up (room, floor): unchanged, or the ratio of 'front'."""
import numpy as np,uproot
WM=np.array([40/125,37/122,29/85,40/120]); 
def rd(t):
    a=uproot.open(f'wall/sim/{t}_clu.root')['clu'].arrays(['g','p','arm','ntr'],library='np'); N=int(open(f'wall/sim/{t}_n.txt').read()); r=np.random.default_rng(1); s=lambda x:x*(1+.06*r.standard_normal(x.shape)/np.sqrt(np.maximum(x,.05)))
    p=s(a['p']).max(1); g=s(a['g']).max(1); k=(p>=3)&(p<7); h=k&(g>WM[a['arm']]); return k.sum()/N,h.sum()/N,(h&(a['ntr']>0)).sum()/N,h.sum()
def ratio(v,pl):
    R=[]
    for e in ('6.1','7.7'):
        try: x=rd(f'{v}_{pl}_{e}'); y=rd(f'L_{pl}_{e}'); R.append((x[0]/y[0],x[1]/y[1],x[2]/max(y[2],1e-9)))
        except FileNotFoundError: pass
    return np.mean(R,0)
import pandas as pd
d=pd.read_parquet('wall/clu2.parquet'); h=d[(d.E>=3)&(d.E<7)&d.cfg.isin(['he','w20'])].copy(); n=h.name.fillna('?').astype(str)
def G(s):
    if s.startswith('Mech_plate_out'): return 'out'
    if any(k in s for k in('He3','Cap','cap','Wrap')) : return 'cap'
    if s.startswith('fluka') or s.startswith('photo') or s in('World',) : return 'far'
    if s.startswith('Mech_') : return 'front'
    if any(k in s for k in('LS','Liq','Plastic','BC','Back')): return 'scint'
    if any(k in s for k in('Frame','Support','Window','PCB','Board','Cu','Mesh','Rohacell')): return 'board'
    return 'near'
h['G']=[G(s) for s in n]; h['wh']=h.w*h.hit; h['wt']=h.wh*(h.ntr>0); g=h.groupby('G')[['w','wh','wt']].sum(); print(g.assign(P=g.wh/g.w,share=g.w/g.w.sum()).round(3))
print('standard P %.3f  tracked share %.2f'%(g.wh.sum()/g.w.sum(),g.wt.sum()/g.wh.sum()))
for v in('M_noout','W_win'):
    r={p:ratio(v,p) for p in('cap','board','near','front')}; print(v,{k:x.round(2) for k,x in r.items()})
    for far in('unchanged','as front'):
        S=np.zeros(3)
        for p in g.index:
            x=g.loc[p].to_numpy()
            if p=='out': q=np.zeros(3) if v=='M_noout' else r['front']
            elif p=='scint': q=np.ones(3)
            elif p=='far': q=np.ones(3) if far=='unchanged' else r['front']
            else: q=r[p]
            S+=x*q
        print('  %s, far sources %s: P %.3f (x%.2f)  singles x%.2f pairs x%.2f tracked share of pairs %.2f'%(v,far,S[1]/S[0],S[1]/S[0]/(g.wh.sum()/g.w.sum()),S[0]/g.w.sum(),S[1]/g.wh.sum(),S[2]/S[1]))
print('data: P 0.133; tracked share A/C .10/.11 (4-5 ms), .13/.14 (5-7 ms)')
