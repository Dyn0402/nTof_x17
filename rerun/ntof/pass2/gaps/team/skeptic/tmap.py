"""box T, start t0 and end t0+T of the median column on (x,y) cells, per arm; pass clean events."""
import sys;sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17/rerun/ntof/pass2/gaps')
import numpy as np,gap_lines as GL,gap_methods,colsum,vt_table as V
for arm in 'DAC':
    z=np.load(f'pool_{arm}.npz');_,gr,tm=V.bundle_facts(arm);G=colsum.GridFit(colsum.Kern(gr,tm),20)
    x,y=199.29-z['x_cen'],199.29-z['y_cen'];E=np.array([-200,-120,-60,0,60,120,200])
    late=z['run']>=0
    for p in 'xy':
        ok=~z[f'{p}_sat'].astype(bool)&(z[f'{p}_nsig']>=5)&(z[f'{p}_ncl']==1)&late
        S=z[f'{p}_S'].astype(float)
        print(arm,p,'n',ok.sum(),'rows y (low..high), cols x; T/start/chi2 ; n')
        for j in range(6):
            row=[]
            for i in range(6):
                m=ok&(x>=E[i])&(x<E[i+1])&(y>=E[j])&(y<E[j+1])
                if m.sum()<60: row.append('   --          ');continue
                r=G.fit(GL.med(S[m]));row.append(f'{r[1]:4.0f}/{r[0]:4.0f}({m.sum():4d})')
            print('  ',*row)
