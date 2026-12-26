"""chi2pt.py -- two-point correlation (distance at the mesh) of the relative model error r and of ln(qy/qx), near-vertical tracks, C and A; 2-D maps of the correlation against (dx,dy) to find the period of the pattern -> chi2pt.csv"""
from simsplit import *; from ratio2 import h68,cKDTree; np.set_printoptions(linewidth=200,precision=3,suppress=True); out=[]
for a in 'CA':
    e=load(a); e=e[(e.n==1)&(e.x_q_sum>0)&(e.y_q_sum>0)].reset_index(drop=True); q=e[np.maximum(abs(e.tanx),abs(e.tany))<.1].reset_index(drop=True); XY=q[['x_local','y_local']].to_numpy(); T=cKDTree(XY); pr=T.query_pairs(2.3,output_type='ndarray'); dx,dy=abs(XY[pr[:,0]]-XY[pr[:,1]]).T; cell=[np.floor(q.x_local/20),np.floor(q.y_local/20)]
    V={'lnqyqx':np.log(q.y_q_sum/q.x_q_sum),'err_y':np.log(np.sqrt(np.maximum(q.chi2dof_y-.8,.02))/q.y_q_sum),'err_x':np.log(np.sqrt(np.maximum(q.chi2dof_x-.8,.02))/q.x_q_sum)}
    for n,v in V.items():
        u=(v-v.groupby(cell).transform('median')).to_numpy(); s=h68(u); u=np.clip(u,-3*s,3*s); u-=u.mean(); w=u[pr[:,0]]*u[pr[:,1]]/u.var(); E=np.array([0,.2,.4,.6,.8,1,1.2,1.4,1.6,1.8,2]); S=np.histogram2d(dx,dy,[E,E],weights=w)[0]/np.histogram2d(dx,dy,[E,E])[0]; er=1/np.sqrt(np.histogram2d(dx,dy,[E,E])[0][0,0]); print(f'\n{a} {n} n={len(q)} spread {s:.3f}: correlation, rows |dx| 0-2 mm, columns |dy| 0-2 mm in 0.2 mm; error ±{er:.3f}'); print(S)
        out+=[dict(arm=a,q=n,dx=E[i],dy=E[j],corr=S[i,j]) for i in range(10) for j in range(10)]
pd.DataFrame(out).to_csv(O+'chi2pt.csv',index=False)
