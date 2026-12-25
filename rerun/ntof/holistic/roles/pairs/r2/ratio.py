"""r2/ratio.py -- time resolution of second tracks (data beam-off pairs, late beam pairs, digitised 12B) and the final data / simulation of the late prompt part"""
from props import *; e=np.array([0,20,40,60,80,120,160,240,320,480,700]); O=[]
Z={'A':(.96,.07),'C':(.84,.06)}
s={a:simpairs(a) for a in 'AC'}
for a in 'AC':
    p=s[a][s[a].dt.notna()]; c=C[C.arm==a]; q=pB[(pB.arm==a)&(pB.b>=6)]; k=p[p.file=='pair']; f=lambda x,w=None:(100*np.histogram(abs(x),e,weights=w)[0]/(len(x) if w is None else w.sum())/np.diff(e)*20).round(1)
    print(a,'|dtb| % per 20 ns, edges',e.tolist()); print('  sim 12B pair stratum',len(k),f(k.dt)); print('  sim weighted        ',len(p),f(p.dt,p.w)); print('  beam-off pairs      ',len(c),f(c.dt)); print('  late beam           ',len(q),f(q.dt))
    for l,x in (('sim',k.dt),('beam-off',c.dt)): m=len(x); y=(abs(x)<120).mean(); print('  ',l,'68 %% |dt| %.0f ns, 90 %% %.0f ns; within 120 ns %.3f +- %.3f; 240-480 ns %.4f +- %.4f'%(*np.percentile(abs(x),[68,90]),y,(y*(1-y)/m)**.5,abs(x).between(240,480).mean(),(abs(x).between(240,480).mean()/m)**.5))
# common lone weight: A and C together
for a in 'AC':
    p=s[a]; lone=(s['A'][s['A'].file=='lone'].w.sum()+s['C'][s['C'].file=='lone'].w.sum())/2; el=(s['A'][s['A'].file=='lone'].w**2).sum()**.5/2; r=p[p.file!='lone']; tot=r.w.sum()+lone; et=np.hypot((r.w**2).sum()**.5,el); k=p[(p.file=='pair')&p.dt.notna()]; acc=(abs(k.dt)<120).mean(); ea=(acc*(1-acc)/len(k))**.5
    N=ON[(ON.K==a)&(ON.b>=6)&(ON.ntr>=1)].n.sum(); q=pB[(pB.arm==a)&(pB.b>=6)]; on=(abs(q.dt)<120).sum(); D=on/N*1e5-RH[a]; eD=np.hypot(on**.5/N*1e5,.2*RH[a]); P=tot*acc; eP=np.hypot(et*acc,tot*ea); R=D/P; F=run({x:np.histogram(abs(s[x][(s[x].file=='pair')&s[x].dt.notna()].dt),E)[0] for x in 'AC'},'digitised 12B'); f=F[(F.arm==a)&(F.win=='25-76')].iloc[0]
    O.append(dict(arm=a,sim_total=tot,sim_err=et,acc120=acc,data120=D,data120_err=eD,sim120=P,sim120_err=eP,ratio=R,ratio_err=R*np.hypot(eD/D,eP/P),ratio_real=R/Z[a][0],ratio_real_err=R/Z[a][0]*np.sqrt((eD/D)**2+(eP/P)**2+(Z[a][1]/Z[a][0])**2),fit_prompt_simtempl=f.prompt,fit_random_simtempl=f.random,fit_chi2=f.chi2))
O=pd.DataFrame(O); print(O.round(3).T.to_string()); O.to_csv('r2/ratio.csv',index=False)
