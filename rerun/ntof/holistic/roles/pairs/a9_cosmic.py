"""a9_cosmic.py -- control without 12B: beam-off muons that cross chambers A and C (a gated track in each, straight line within 60 mm / 0.15 in slope); how often is there a second track in A (or C)?"""
from lib import *
d=load(['p0_x','p0_y','p0_z','d_x','d_y','d_z','x_local','y_local','q_total','chi2dof_x','x_split_child','y_split_child','x_rescued','y_rescued']+[f'{k}_{x}' for k in('wall','plastic') for x in 'ABCD'],arms='ABCD',cosmic=True); d['t0']=(d.x_t0+d.y_t0)/2
n={a:d[d.arm==a].groupby('ev').size() for a in 'ABCD'}
A,C=d[d.arm=='A'],d[d.arm=='C']; J=A.merge(C,on='ev',suffixes=('a','c'))
# predicted crossing of the A track at C's plane
z=J.p0_zc-J.p0_za; sx=J.d_xa/J.d_za; sy=J.d_ya/J.d_za; J['rx']=J.p0_xa+sx*z-J.p0_xc; J['ry']=J.p0_ya+sy*z-J.p0_yc; J['lx']=(J.p0_xc-J.p0_xa)/z; J['ly']=(J.p0_yc-J.p0_ya)/z; J['ds']=np.hypot(sx-J.lx,sy-J.ly)
ok=J[(J.rx.abs()<80)&(J.ry.abs()<80)]; best=ok.sort_values('ds').drop_duplicates('ev').set_index('ev'); print('A-C events',J.ev.nunique(),'aligned',len(best))
act=pd.DataFrame({a:n[a].reindex(best.index).fillna(0) for a in 'ABCD'})
for x,o in (('A','C'),('C','A')):
    q=act[act[o]==1]; k=(q[x]>=2); print(f'{x}: line events with exactly one track in {o}: {len(q)}, second track in {x}: {k.sum()} = {100*k.mean():.2f} +- {100*k.sum()**.5/len(q):.2f} %'); q2=q[(q.B==0)&(q.D==0)]; k=q2[x]>=2; print(f'   and nothing in B, D: {len(q2)} {100*k.mean():.2f} +- {100*k.sum()**.5/len(q2):.2f}')
    ev=q.index[q[x]==2]; t=d[(d.arm==x)&d.ev.isin(ev)]; l=best.loc[ev]; s='a' if x=='A' else 'c'; t=t.merge(l[[f'x_local{s}',f'y_local{s}',f't0{s}',f'q_total{s}']],left_on='ev',right_index=True); r=t[(abs(t.x_local-t[f'x_local{s}'])>.01)]; sep=np.maximum(abs(r.x_local-r[f'x_local{s}']),abs(r.y_local-r[f'y_local{s}'])); print('   separation',np.histogram(sep,[0,6,12,24,40,60,80,120,160,420])[0],'dt0 rms',round((r.t0-r[f't0{s}']).std(),1),'q ratio med',round((r.q_total/r[f'q_total{s}']).median(),2),'split/rescued',round((r.x_split_child|r.y_split_child).mean(),2),round((r.x_rescued|r.y_rescued).mean(),2))
for a in 'ACD':
    e=d[d.arm==a].groupby('ev').agg(n=('ms','size'),w=('wall_'+a,'first')); 
print('all cosmic tracked, second track:',{a:round(100*(n[a]>=2).mean(),2) for a in n})
o=pd.DataFrame(n).fillna(0); 
for a in 'AC':
    oth=[x for x in 'ABCD' if x!=a]; q=o[o[a]>=1]; z=q[(q[oth].sum(axis=1)==0)]; print(a,'no track elsewhere: %.2f %% of %d; track elsewhere: %.2f %%'%(100*(z[a]>=2).mean(),len(z),100*(q[q[oth].sum(axis=1)>0][a]>=2).mean()))
print('--- direction: muons go down; the chamber where the line is higher is entered first, through its scintillators')
for x in 'AC':
    s='a' if x=='A' else 'c'; o='C' if x=='A' else 'A'; b=best.join(act); b['ytop']=b[f'p0_y{s}']-b['p0_y'+('c' if s=='a' else 'a')]; b['ang']=abs(b.ytop)/478.7
    ev2=d[(d.arm==x)].merge(b[[f'x_local{s}',f'y_local{s}',f't0{s}']],left_on='ev',right_index=True); ev2=ev2[abs(ev2.x_local-ev2[f'x_local{s}'])>.01]; sep=np.maximum(abs(ev2.x_local-ev2[f'x_local{s}']),abs(ev2.y_local-ev2[f'y_local{s}'])); sp=pd.Series(sep.values,index=ev2.ev.values).groupby(level=0).min().reindex(b.index)
    for lab,m in (('entered FIRST (scintillators upstream)',b.ytop>50),('entered LAST (outward, like a 12B electron)',b.ytop<-50),('steepness unclear |dy|<50',b.ytop.abs()<=50)):
        q=b[m&(b[o]==1)]; k=(q[x]>=2); z=sp[q.index][k]; r=d[(d.arm==x)&d.ev.isin(q.index[k])]; print(x,lab,len(q),'second %.2f +- %.2f %%'%(100*k.mean(),100*k.sum()**.5/len(q)),'sep',np.histogram(z,[0,12,24,40,80,160,420])[0], 'line angle med %.2f'%q.ang.median())
