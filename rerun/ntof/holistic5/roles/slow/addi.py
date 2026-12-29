"""addi.py -- missing prompt pulses per target, absolute (per 7e12 protons, 8 bars): (P-1) x prompt, W x wandered removed with a common W=.4; per flux-file neutron of the bin -> addi.csv"""
from wfit import *
F=pd.read_csv('perneut_flux.csv').n.values if os.path.exists('perneut_flux.csv') else None
R=[]
for p in PERS:
    O=split(p,1.)
    for k in('soft','step','hard'):
        d,v,e,ve=D(p,k); A,B=O[k][0].sum(1); g=d-e-A-.4*B; R.append(dict(per=p,win=k,prompt=A.sum(),wand=B.sum(),edge=e.sum(),data=d.sum(),missing=g.sum(),err=v.sum()**.5,bins=' '.join(f'{q:.1f}' for q in g),frac=' '.join(f'{q:.2f}' for q in g/A)))
R=pd.DataFrame(R); R.to_csv('addi.csv',index=False); pd.set_option('display.width',250); print(R.round(1).to_string())
