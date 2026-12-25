from lib import *; import glob
from sept26_prelim_analysis import same_chamber_g4 as G
from concurrent.futures import ProcessPoolExecutor as PP
W='/media/ucla/work/ntof_pass2/g4lib2/parts_b12/'
def one(f):
    d=pd.read_parquet(f,columns=['event','arm','track','parent','particle','op','ov','ox','oy','oz','w_min','w_max','u0','v0','w0','gx0','gy0','gz0','px0','py0','pz0','ke0','wall_bar_eV','plas_bar_eV','wall_eV','plas_eV','par_op','gamma_E']); d['file']=os.path.basename(f)[:-8]; return d
if __name__=='__main__':
    F=sorted(glob.glob(W+'*.parquet')); print(len(F))
    with PP(2) as p: L=pd.concat(p.map(one,F,chunksize=20),ignore_index=True)
    L=L[L.w_max-L.w_min>=20]; out=[]
    for arm in range(4):
        Ro,t,_=G.frame(L,arm); q=L[L.arm==arm].copy(); d=np.c_[q.px0,q.py0,q.pz0]@Ro.T; q['tu'],q['tv']=d[:,0]/d[:,2],d[:,1]/d[:,2]; q['out']=d[:,2]>0; out.append(q)
    Q=pd.concat(out); Q['ins']=(Q.tu.abs()<.5)&(Q.tv.abs()<.5); g=Q.groupby(['file','event','arm']); Q['fired']=(Q.wall_bar_eV>=.285e6)&(Q.plas_bar_eV>=3.2e6); Q['f']=g.fired.transform('any'); Q=Q[Q.f]; Q.to_parquet('cache/g4_b12_lep.parquet'); Q=Q[Q.ins]
    k=Q.groupby(['file','event','arm']).ke0.rank(ascending=False,method='first'); s=Q[k>=2]; N=(k==1).sum(); print('tracked',N,'second',len(s)); print((s.groupby(['op','ov']).size()/N*100).sort_values(ascending=False).head(25).round(4)); print((s.groupby(['particle','par_op','out']).size()/N*100).round(4))
    r=np.sqrt(s.ox**2+s.oz**2); print('origin radius',np.percentile(r,[5,25,50,75,95]).round(1)); print('|normal| hist',np.histogram(np.maximum(abs(s.ox),abs(s.oz)),[0,20,30,100,190,205,215,240,250,300,600])[0]/N*100)
