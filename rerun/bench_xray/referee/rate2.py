"""rate2.py -- C3 with the fitted charges (points2) and the matching injection (fit/inj_A1_*, both the never-selected model pulses and recorded points): argon and upper region per 1e5 muons, r > 12 mm, 490 V and low voltage"""
from refcommon import *; import sys; B=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0]=[B,B+'/fit']; import run_points as rp; from peak import good
import rate as RR
E={}
for s in('model','data'):
    i=pd.read_parquet(W+f'fit/inj_A1_{s}.parquet'); i['f']=i.found.astype(bool); f=i[i.f&(i.kind=='pair')].copy(); f['u']=(f.u_x+f.u_y)/2; f['asym']=(f.q_x-f.q_y)/(f.q_x+f.q_y); f['r_mu']=99.; f['dead_x']=f.dead_x.astype(bool); f['dead_y']=f.dead_y.astype(bool); i['ok']=False; i.loc[f.index,'ok']=good(f).to_numpy()
    q=i[i.sep>12]; print(s,'found and good, r>12, by m',q.groupby('m').ok.agg(['mean','size']).round(2).T.to_string()); print('  good given found pair',q[q.f&(q.kind=='pair')].groupby('m').ok.mean().round(2).tolist())
    for l,ms in(('Ar',(.455,)),('up',(.97,1.22))): z=q[q.m.isin(ms)]; E[s,l]=(z.ok.mean(),(z.ok.mean()*(1-z.ok.mean())/len(z))**.5)
print({k:tuple(np.round(v,3)) for k,v in E.items()})
import rate as _
d=pool(); d=d[d.good&d.mu]; NMU={}
for r in d.row.unique():
    f=(W+f'clusters_{r}.parquet') if len(r)<4 else W+f'fit/clusters_{r}.parquet'; q=pd.read_parquet(f); mu=rp.select(q)[1]; NMU[r]=mu.groupby(['event_id','file']).ngroups
print(NMU)
S={}
for l,win in(('Ar',(.3,.6)),('sb1',(.2,.3)),('sb2',(.6,.7)),('up',(.8,1.6))):
    for k in RR.EF: RR.EF[k]=np.ones(len(RR.c))
    S[l]=RR.fold('A2',12,win,'all',ef='Ar')[1]
print('simulated, no efficiency',{k:round(v,1) for k,v in S.items()})
for s,rows in(('A1',['A1']),('A2',['A2']),('lowA',[x for x in NMU if x[:2]=='AL']),('lowB',[x for x in NMU if x[:2]=='BL']),('low',[x for x in NMU if x[1]=='L']),('low <=465 V',[x for x in NMU if x[1]=='L' and int(x[2:])<=465]),('low >=470 V',[x for x in NMU if x[1]=='L' and int(x[2:])>465])):
    m=d.mb[d.row.isin(rows)]; n=sum(NMU[x] for x in rows)/1e5; c=lambda a,b:((m>a)&(m<b)).sum(); a=c(.3,.6); sb=c(.2,.3)+c(.6,.7); up=c(.8,1.6); net=a-1.5*sb; en=(a+2.25*sb)**.5; snet=S['Ar']-1.5*(S['sb1']+S['sb2']); o=[]
    for src in('model','data'): eA,eU=E[src,'Ar'][0],E[src,'up'][0]; o.append(f"{src}: Ar raw {a/n/S['Ar']/eA:.2f}+-{a**.5/n/S['Ar']/eA:.2f} net {net/n/snet/eA:.2f}+-{en/n/snet/eA:.2f} upper {up/n/S['up']/eU:.2f}+-{up**.5/n/S['up']/eU:.2f}")
    print(f'{s:12s} muons {n*1e5:.0f} Ar {a} net {net:.0f}+-{en:.0f} up {up} | data/sim ',' | '.join(o))
