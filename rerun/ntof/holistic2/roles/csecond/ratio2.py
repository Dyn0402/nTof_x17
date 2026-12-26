"""ratio2.py -- two-point correlation of ln(q_y/q_x) of near-vertical late tracks against their distance at the mesh: is the extra x-y spread of C a fine, fixed pattern of the board? -> ratio2.csv"""
from simsplit import *; from scipy.spatial import cKDTree; out=[]
h68=lambda v:np.diff(np.percentile(v,[16,84]))[0]/2
if __name__=='__main__':
  for a in 'AC':
      e=load(a); e=e[(e.n==1)&(e.x_q_sum>0)&(e.y_q_sum>0)].reset_index(drop=True); e['lq']=np.log(e.y_q_sum/e.x_q_sum); e['m']=np.maximum(abs(e.tanx),abs(e.tany))
      for tc in (.1,.2):
          q=e[e.m<tc]; v=q.lq.to_numpy(); v=np.clip(v-np.median(v),-3*h68(v),3*h68(v)); XY=q[['x_local','y_local']].to_numpy(); loc=q.groupby([np.floor(q.x_local/20),np.floor(q.y_local/20)]).lq.transform('median').to_numpy(); u=np.clip(q.lq.to_numpy()-loc,-3*h68(v),3*h68(v)); u-=u.mean(); T=cKDTree(XY); pr=T.query_pairs(3.,output_type='ndarray'); d=np.hypot(*(XY[pr[:,0]]-XY[pr[:,1]]).T); dx,dy=abs(XY[pr[:,0]]-XY[pr[:,1]]).T; w=u[pr[:,0]]*u[pr[:,1]]/u.var(); o=[]
          for lo,hi in ((0,.15),(.15,.3),(.3,.5),(.5,.8),(.8,1.2),(1.2,2),(2,3)): k=(d>=lo)&(d<hi); o.append(f'{lo}-{hi}: {w[k].mean():.3f}±{w[k].std()/np.sqrt(k.sum()):.3f}'); out.append(dict(arm=a,tmax=tc,lo=lo,hi=hi,corr=w[k].mean(),err=w[k].std()/np.sqrt(k.sum()),pairs=k.sum()))
          print(a,'max|tan|<',tc,'n',len(q),'width %.3f'%h68(q.lq),'| corr vs distance [mm]',' '.join(o)); 
          for l,k in (('dx<.15, dy .4-3',(dx<.15)&(dy>.4)),('dy<.15, dx .4-3',(dy<.15)&(dx>.4))): print('     ',l,'%.3f±%.3f'%(w[k].mean(),w[k].std()/np.sqrt(k.sum())))
  pd.DataFrame(out).to_csv(O+'ratio2.csv',index=False)
