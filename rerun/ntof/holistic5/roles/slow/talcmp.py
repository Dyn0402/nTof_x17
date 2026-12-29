"""talcmp.py <tag> ... -- captures in the set-up (hydrogen in the bars, all else in the set-up) and in the concrete against time, per 7e12 p, my room runs (.003-.6 eV); better statistics than pulses -> talcmp.csv"""
import sys,numpy as np,pandas as pd; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic3/room'); from ana import npulse
R=[]; ed=lambda tb:10**((tb-1)/8.)/1e3
for t in sys.argv[1:]:
    d=pd.read_csv(f'sim/{t}_tally.csv'); d=d[d.kind==1]; w=npulse(.003,.6)/1e6; bar=d.name.str.startswith('BackScint')&(d.Z==1); con=d.tag=='concrete'
    for n,k in(('bar H',bar),('set-up other',(d.tag=='setup')&~bar),('concrete',con)):
        g=d[k].groupby('tb').n.sum(); r=dict(tag=t,what=n)
        for a,b in((25,28),(29,31),(32,33),(34,34),(35,36),(37,40)): s=g[(g.index>=a)&(g.index<=b)].sum(); r['%.1f-%.1f'%(ed(a),ed(b+1))]=s*w; r['e%d'%a]=s**.5*w
        R.append(r)
R=pd.DataFrame(R); R.to_csv('talcmp.csv',index=False); pd.set_option('display.width',220); print(R.round(0).to_string())
