"""side2.py -- second-electron fraction of A and C when the fast beam sits elsewhere on the capsule (yield's beamoff weights, cells of azimuth x height) -> side2.csv"""
import sys,os; sys.path[:0]=['/media/ucla/work/ntof_pass2/holistic2/yield']; os.chdir('/media/ucla/work/ntof_pass2/holistic2/yield'); from beamoff import *
O='/media/ucla/work/ntof_pass2/holistic2/csecond/'; K=pd.read_parquet(O+'cache_side.parquet'); c=(K.phi//15).astype(int).to_numpy()*7+np.clip(((K.s+35)//12).astype(int).to_numpy(),0,6); R=[]
for dx,dz in ((6,0),(6,6),(12,6),(12,12),(6,-6)):
    q=dens(dx,dz); h=np.bincount(cell,q,168)/q.sum(); w=np.where(g>1e-5,h/np.maximum(g,1e-9),0)[c]; d=dict(dx=dx,dz=dz)
    for a in 'AC': m=(K.ch==a).to_numpy(); p=K.pair.to_numpy()[m]; v=w[m]; f=(v*p).sum()/v.sum(); d[a]=100*f; d['e'+a]=100*np.sqrt((v**2*p).sum())/v.sum()
    d['C/A']=d['C']/d['A']; R.append(d)
R=pd.DataFrame(R); print(R.round(3).to_string()); R.to_csv(O+'side2.csv',index=False)
