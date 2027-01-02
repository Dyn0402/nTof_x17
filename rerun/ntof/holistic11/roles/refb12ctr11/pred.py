"""pred.py -- expected pulses without own-wall pulse (3-9, 9-13... bands of simtab) per pulse for 3He, B4C, none from the atoms of edgecar.csv (full transport), with and without liquids. Counter response: b12ctr11/simtab.csv (samples of rounds 3-4). Also partners per 100 tags."""
import pandas as pd; R='/home/dylan/PycharmProjects/nTof_x17/rerun/ntof/holistic11/roles/'; S=pd.read_csv(R+'b12ctr11/simtab.csv').set_index(['band','cls']); E=pd.read_csv('edgecar.csv').set_index(['run','cls']); M=dict(bar='plastic',liquid='liquid',vessel='lsvessel',wall='wall'); g=lambda r,c,x:E[x].get((r,c),0.)
for x in('talys','tendl'):
    for b in('3-9','3-7','8-13'):
        o={}
        for t,e,i in(('3He','eh','h'),('B4C','eh','b'),('none','en','n')): o[t]={c:(g(e,c,x)+g(i,c,x))*S.n0[(b,M[c])]/1e3 for c in M}
        T={k:sum(v.values()) for k,v in o.items()}; print(x,b,{k:round(v,2) for k,v in T.items()},'none/3He %.2f B4C/3He %.2f'%(T['none']/T['3He'],T['B4C']/T['3He']),{c:round(v,2) for c,v in o['3He'].items()})
