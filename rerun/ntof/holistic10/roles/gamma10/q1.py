"""q1: 11.4.1 (lxplus) against 11.4.3 (desktop): photons per capture by band, sums, isotopes"""
import sys; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic3/xs/cap')
from spectra import *; import pandas as pd
b=[(0,1),(1,2),(2,3),(3,5),(5,8),(8,12)]; R=[]; chi=0; nn=0
for z in SY:
    if not os.path.exists(f'o1141/z{z}.csv'): continue
    a,ia=g4('o1141',z); d,id_=g4(H+'spectra_g4/o114',z); r=dict(el=SY[z],n1=ia['n'],n3=id_['n'],mult1=ia['mult'],mult3=id_['mult'],sum1=ia['sum'],sum3=id_['sum'])
    m=[]
    for x,y in b:
        q=(mid>x)&(mid<y); u,v=a[q].sum(),d[q].sum(); e=(u/ia['n']+v/id_['n'])**.5
        if v>.02: m.append((u-v)/e); chi+=m[-1]**2; nn+=1
    r['bands_sigma']=' '.join('%.1f'%k for k in m); h=lambda s:(s*mid)[(mid>3)&(mid<8)].sum(); r['E3-8']=h(a)/h(d); r['isotopes 11.4.1']=' '.join(f'{k}:{v/ia["n"]:.3f}' for k,v in sorted(ia['A'].items()) if v/ia['n']>.01); T=sum(q[1]*q[2] for q in ISO[z]); r['true']=' '.join(f'{q[0]}:{q[1]*q[2]/T:.3f}' for q in ISO[z] if q[1]*q[2]/T>.01); R.append(r)
R=pd.DataFrame(R); pd.set_option('display.width',260); pd.set_option('display.max_colwidth',70); print(R.round(3).to_string(index=False)); print('chi2',chi,nn); R.to_csv('q1_versions.csv',index=False)
