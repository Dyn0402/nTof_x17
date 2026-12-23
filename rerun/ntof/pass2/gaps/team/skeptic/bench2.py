import numpy as np,extent as X,pandas as pd
for f in('D_26','D_28','D_30','A_27','A_29','A_31'):
    z=np.load(f'wf/bsim_{f}.npz')
    for p in 'xy':i,C,S,_=X.prep(z['W'+p],z['noise'+p],z['pos'+p],z['t'+p]);X.show(f'sim bench-like {f}{p}',z['t'+p][i],C,S)
for arm in 'DC':
    for p in 'xy':
        z=np.load(f'ext_bench_{arm}{p}.npz');g=np.ones(len(z['j']),bool)
        if arm=='D' and p=='x':g=z['cen']>200
        j,C,S,rx=z['j'][g],z['C'][g],z['S'][g],z['rx'][g];X.show(f'bench {arm}{p}',j,C,S)
        for lab,m in(('ref_x<200 (x>0)',rx<200),('ref_x>200 (x<0)',rx>=200)):
            if m.sum()>150:X.show('    '+lab,j[m],C[m],S[m])
