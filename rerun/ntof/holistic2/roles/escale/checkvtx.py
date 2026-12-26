"""checkvtx.py -- share of the 12B decay points inside the 0.9 mm CFRP of the capsule at the simulated pose, for each vertex list (shape of make_b12_vertex_lib.py)"""
import numpy as np,pandas as pd
yA=np.array([-35,-34,-33,-31,-29,-27,-25,-23,-21,-20,20,21,23,25,27,29,31,33,35,37,39,40,51.]); rA=np.array([0,3.803,5.287,7.206,8.48,9.375,9.994,10.386,10.6,10.6,10.6,10.6,10.386,9.994,9.375,8.48,7.206,5.747,4.708,4.015,3.621,3.5,3.5]); rC=rA+np.where(rA>0,.9,0)
def inside(f,P):
    q=pd.read_csv(f).iloc[:,1:4].to_numpy(); a=np.array([P[3],1,P[4]]); a/=np.linalg.norm(a); d=q-P[:3]; s=d@a; r=np.sqrt(np.maximum((d**2).sum(1)-s**2,0)); return np.mean((r>np.interp(s,yA,rA))&(r<np.interp(s,yA,rC))&(s>-35)&(s<51)),np.mean(r>np.interp(s,yA,rC))
G='/media/ucla/work/ntof_pass2/holistic2/'; p6=[-12.2,-35,-5.7,-.082,.097]
print('drawn list, pose (6,0): inside CFRP %.3f, outside the capsule %.3f'%inside(G+'escale/g4/MX17_Full_Geant/data/geometry/b12_cfrp_ear2.csv',p6)); print('right list: %.3f, %.3f'%inside('/media/dylan/data/x17/holistic2/yield/b12_pose1225.csv',p6))
import re; t=open(G+'geant/b12/RUN.txt').read(); m=re.search(r'capsule-pose[ =]([-\d.,]+)',t); print(m and m[1])
if m: print('pose 1226 list: %.3f, %.3f'%inside(G+'geant/b12/b12_cfrp_ear2_pose1226.csv',[float(v) for v in m[1].split(',')]))
