import sys,os; os.chdir('/media/ucla/work/ntof_pass2/holistic10/gamma10'); sys.path[:0]=['.','/media/ucla/work/ntof_pass2/holistic10/offcap10']; import src,numpy as np,pandas as pd
P=src.points2('3he'); P=P[(P.Z!=1)&P.t.between(2.8e6,16e6)]
g=P.groupby('name').agg(W=('W','sum'),n=('W','size'),x=('x','median'),y=('y','median'),z=('z','median'),tag=('tag','first'),reg=('reg','first')); D=np.sqrt(P.x**2+P.y**2+P.z**2); near=P[D<1200]; g['near']=near.groupby('name').W.sum(); print(g[g.near>0].sort_values('near',ascending=False).head(70).round(0).to_string())
for n in('GasFrame_Al','WindowFlange_Al','SupportPlate_Al'):
    q=P[P.name==n]; print(n,q[['x','y','z']].describe().loc[['min','25%','50%','75%','max']].round(0).to_string()); print(np.histogram(np.degrees(np.arctan2(q.z,q.x)),np.arange(-180,181,15),weights=q.W)[0].round(0))
