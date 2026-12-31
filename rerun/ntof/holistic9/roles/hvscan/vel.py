import sys; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic2/bdrift')
import gas,numpy as np,pandas as pd
D=pd.read_parquet('spans.parquet'); rng=np.random.default_rng(5); out=[]
def ex(v,V,g,Vs): w=gas.water(v,V/g); return w,[gas.vofV(V,w,g)/gas.vofV(x,w,g) for x in Vs]
Z=dict(A=ex(36.3,700,2.77,(500,600)),C=ex(29.65,700,2.91,(600,)),D=ex(29.6,700,2.67,(550,600,650))); print(Z)
def ratio(q,V0,V1,VM,Q=.8):
    r=[]
    for b in range(200):
        s=[]
        for vm in VM:
            for vi in 'xy':
                a=q[(q.Vm==vm)&(q['view']==vi)]; u,v=a.s[a.Vd==V0].to_numpy(),a.s[a.Vd==V1].to_numpy()
                if b: u,v=rng.choice(u,len(u)),rng.choice(v,len(v))
                s.append(np.log(np.quantile(u,Q)/np.quantile(v,Q)))
        r.append(np.exp(np.mean(s)))
    return r[0],np.std(r[1:])
for g,ch,V0,V1,VM in (('161','A',500,700,(550,560,570)),('161','A',600,700,(550,560,570)),('76','A',600,700,(540,550)),('76','C',600,700,(540,550)),('76','D',550,650,(540,550))):
    q=D[(D.g==g)&(D.ch==ch)]; rs=[ratio(q,V0,V1,VM,Q) for Q in (.5,.8,.9)]; w=Z[ch][0]; G=dict(A=2.77,C=2.91,D=2.67)[ch]; e=gas.vofV(V1,w,G)/gas.vofV(V0,w,G); e0=gas.vofV(V1,0.,G)/gas.vofV(V0,0.,G); out.append(dict(ch=ch,run=g,low=V0,high=V1,ratio=rs[1][0],err=rs[1][1],r50=rs[0][0],r90=rs[2][0],expected=float(e),dry=float(e0),water=w)); print(out[-1])
pd.DataFrame(out).to_csv('duration.csv',index=False)
S=pd.read_csv('summary.csv'); S=S[(S.tag=='loose')]
def rel(grp,ch,view,Vd,V,P):
    q=S[(S.grp==grp)&(S.ch==ch)&(S['view']==view)&(S.Vd.isin(Vd))]; w=lambda m:(np.average(m.eff,weights=m.non),np.sqrt((m.err_sc**2*m.non**2).sum())/m.non.sum()); a,b=w(q[q.Vm.isin(V)]),w(q[q.Vm.isin(P)]); return round(a[0]/b[0],3),round(a[0]/b[0]*np.hypot(a[1]/a[0],b[1]/b[0]),3),round(b[0],3)
print('A161 540/550-570 (all drifts)',{v:rel('161','A',v,(500,600,700),(540,),(550,555,560,565,570)) for v in('x','y','xy')}); print('A161 520',rel('161','A','xy',(700,),(520,),(550,555,560,565,570)))
print('A76 540/550,560',{v:rel('71-76','A',v,(600,700),(540,),(550,560)) for v in('x','y','xy')})
print('C76 520, 530 /540-560',{(v,V):rel('71-76','C',v,(600,700),(V,),(540,550,560)) for v in('y','xy') for V in(520,530)}); print('D76 520,530/540-560',{V:rel('71-76','D','y',(550,650),(V,),(540,550,560)) for V in(520,530)})
print('drift low/high, same mesh, xy'); 
for g,ch,a,b,VM in (('161','A',500,700,(530,540,550,560,570)),('161','A',600,700,(530,540,550,560,570)),('71-76','A',600,700,(530,540,550)),('71-76','C',600,700,(520,530,540,550)),('71-76','D',550,650,(520,530,540,550))):
    vw='y' if ch=='D' else 'xy'; q=S[(S.grp==g)&(S.ch==ch)&(S['view']==vw)].set_index(['Vd','Vm']); r=[q.eff[a,v]/q.eff[b,v] for v in VM]; e=[r_*np.hypot(q.err_sc[a,v]/q.eff[a,v],q.err_sc[b,v]/q.eff[b,v]) for r_,v in zip(r,VM)]; w=1/np.array(e)**2
    k=S[(S.grp==g)&(S.ch==ch)&(S['view']!='xy')].set_index(['view','Vd','Vm']); dq=[k.lq60[vi,a,v]-k.lq60[vi,b,v] for v in VM for vi in 'xy']; print(ch,g,a,b,'eff',round((r*w).sum()/w.sum(),3),'+-',round(w.sum()**-.5,3),'charge ratio',round(np.exp(np.mean(dq)),3),'+-',round(np.std(dq)/np.sqrt(len(dq)),3))
