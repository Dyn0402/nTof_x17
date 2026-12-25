"""bench_q.py -- overlay efficiency (> 40 mm) against the charge ratio weak / strong of the two donors; how much of real / digitised comes from the charge-ratio distribution"""
from bench_ana import *
e=[0,.25,.4,.6,.8,1.01]; X=[]
for a in 'AC':
    S={}
    for s in ('real','digi'):
        r=getb(a,s); r=r[r.sep>40]; r['rq']=np.minimum(r.q_a,r.q_b)/np.maximum(r.q_a,r.q_b); r['iq']=np.digitize(r.rq,e)-1; g=r.groupby('iq').two; S[s]=(g.mean().reindex(range(5)),g.size().reindex(range(5),fill_value=0)/len(r),r.two.mean())
        for i in range(5): X.append(dict(arm=a,src=s,lo=e[i],hi=e[i+1],share=S[s][1][i],eff=S[s][0][i]))
        w=np.where(r.q_a<r.q_b,r.fa,r.fb).mean(); print(a,s,'eff',r.two.mean().round(3),'weak track found',round(w,3),'strong',round(np.where(r.q_a<r.q_b,r.fb,r.fa).mean(),3))
    d,m=S['digi'],S['real']; print(a,'digitised efficiency with the REAL charge-ratio distribution %.3f (digitised %.3f, real %.3f)'%((d[0]*m[1]).sum(),d[2],m[2]))
X=pd.DataFrame(X); print(X.pivot_table(index=['arm','src'],columns='lo',values=['eff','share']).round(2).to_string()); X.to_csv(O+'bench_charge.csv',index=False)
