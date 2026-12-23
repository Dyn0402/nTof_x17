"""T (mean of X,Y view fits) against distance from each of the four edges, three thirds along the edge; X/Y column correlation cut as in foil/map2"""
import sys;sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17/rerun/ntof/pass2/gaps')
import numpy as np,gap_lines as GL,colsum,vt_table as V
E=[0,8,16,28,45,70,110,160]
for arm in 'DCA':
    z=np.load(f'pool_{arm}.npz');_,gr,tm=V.bundle_facts(arm);G=colsum.GridFit(colsum.Kern(gr,tm),20)
    x,y=199.29-z['x_cen'],199.29-z['y_cen'];a,b=z['x_S'].astype(float),z['y_S'].astype(float)
    a0,b0=a-a.mean(1,keepdims=True),b-b.mean(1,keepdims=True);c=(a0*b0).sum(1)/np.sqrt((a0**2).sum(1)*(b0**2).sum(1))
    ok=(c>.5)&(z['y_nsig']>=5)&(z['y_ncl']==1)&~z['y_sat'].astype(bool)
    for lab,d,s in(('x=+200',199.29-x,y),('x=-200',199.29+x,y),('y=+200',199.29-y,x),('y=-200',199.29+y,x)):
        for q,(l,h) in enumerate(((-150,-50),(-50,50),(50,150))):
            r=[]
            for i in range(7):
                m=ok&(d>=E[i])&(d<E[i+1])&(s>=l)&(s<h)
                r.append(f'{G.fit(GL.med(b[m]))[1]:5.0f}({m.sum():4d})' if m.sum()>=40 else f'   --({m.sum():4d})')
            print(arm,lab,f'along {l:4d}..{h:4d}',' '.join(r))
print('bins mm',E)
