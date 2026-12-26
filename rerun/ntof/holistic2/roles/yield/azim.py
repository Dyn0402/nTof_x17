"""azim.py -- acceptance of each arm against the place of the 12B on the wrap (azimuth about the capsule axis), from parts_pose_b12_moved (1e7 posed decays; legs that enter the gas; wall bar > 0.29, plastic bar > 3.3 MeV). -> azim.csv"""
import numpy as np,pandas as pd,glob
POSE=np.array([-12.2,-35,-5.7,-.082,.097]); AX=np.array([POSE[3],1,POSE[4]]); AX/=np.linalg.norm(AX)
def loc(p): d=p-POSE[:3]; s=d@AX; q=d-s[:,None]*AX; return s,np.hypot(q[:,0],q[:,2]),np.degrees(np.arctan2(q[:,2],q[:,0]))%360   # phi 0 = +x (D), 90 = +z (A), 180 = B, 270 = C
if __name__=='__main__':
    F=sorted(glob.glob('/media/ucla/work/ntof_pass2/g4lib2/parts_pose_b12_moved/*.parquet')); L=[]
    for i,f in enumerate(F): d=pd.read_parquet(f,columns=['event','arm','op','ox','oy','oz','wall_bar_eV','plas_bar_eV','ke0']); d=d[(d.op=='Radioactivation')&(d.wall_bar_eV>.29e6)&(d.plas_bar_eV>3.3e6)].drop_duplicates(['event','arm']); d['i']=i; L.append(d)
    L=pd.concat(L); g=pd.read_csv('/media/dylan/data/x17/holistic2/yield/b12_pose1225.csv').iloc[:,1:].to_numpy(); N=1e4*len(F); s,r,ph=loc(g); sl,rl,pl=loc(L[['ox','oy','oz']].to_numpy()); print('files',len(F),'legs',len(L),'local radius',np.percentile(r,[5,50,95]).round(1),np.percentile(rl,[5,50,95]).round(1))
    L.assign(s=sl,r=rl,phi=pl).to_parquet('/media/dylan/data/x17/holistic2/yield/azim_legs.parquet',index=False)
    e=np.arange(0,361,45)-22.5; b=lambda q:np.floor(((q+22.5)%360)/45).astype(int); gn=np.bincount(b(ph),minlength=8)/len(g); R=pd.DataFrame({'phi':np.arange(0,360,45),'share_of_12B':gn})
    for k,a in((2,'A'),(1,'B'),(3,'C'),(0,'D')): m=(L.arm==k).to_numpy(); R[a]=np.bincount(b(pl[m]),minlength=8)/N/gn*1e3
    R['AD/BC']=(R.A+R.D)/(R.B+R.C); R.to_csv('azim.csv',index=False); print(R.round(3).to_string()); print('all',{a:round((L.arm==k).sum()/N*1e3,2) for k,a in((2,'A'),(1,'B'),(3,'C'),(0,'D'))})
