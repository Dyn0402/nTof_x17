from t6 import *
W=pd.read_csv('../refpair9/walls2.csv'); FR=667/3385.; q=w[(w.ms>=26)&(w.mv2>12)]; fm=lambda l,a,b:m[(m.s==2)&(m.t==l[0])&(m.a2l==l[2])&m.c1.abs().between(a,b)].w.sum()
nt=len(pd.read_parquet('../refpair9/trig.parquet',columns=['ms'])); print('triggers',nt,'subset',W[W.lo==0].groupby('lab').nt.max().groupby(lambda l:l[0]).max().sum())
fr=W[(W.lo==0)&(W.hi>1e8)].drop_duplicates('lab').assign(A=lambda x:x.lab.str[0]).drop_duplicates('A').nt.sum()/nt; print('fraction',fr); R=[]
for hi in (20,1e9):
    for l in sorted(W.lab.unique()):
        z=W[(W.lab==l)&(W.lo==0)&(W.hi==hi)].iloc[0]; d=((q.lab==l)&(q.c1.abs()<hi)).sum(); mm=fm(l,-1,hi)
        ws=z.nt*z.s; wd=z.on-z.off; cn=z.nt*z.cnt; cp=s[(s.lab==l)&(s.c1.abs()<hi)].w.sum(); R.append(dict(hi=hi,lab=l,walls=wd,ew=z.on**.5,g4=ws,eg=ws/max(z.ns,1)**.5,cnt=cn,tr=d*fr,trg4=mm*fr,trcnt=cp*fr))
R=pd.DataFrame(R); R['rw']=R.walls/(R.g4+R['cnt']); R['rt']=R.tr/(R.trg4+R.trcnt); R['tpw']=R.tr/R.walls; R['tpw4']=(R.trg4+R.trcnt)/(R.g4+R['cnt']); print(R.round(2).to_string())
for hi in (20,1e9):
    for sec in 'ABCD':
        k=R[(R.hi==hi)&(R.lab.str[2]==sec)].drop(columns=['lab']).sum(); print(hi,sec,'walls %.0f+-%.0f on %.0f+-%.0f = %.2f; tracks %.1f on %.1f = %.2f; tracks/wall data %.3f+-%.3f model %.3f'%(k.walls,k.walls**.5,k.g4+k['cnt'],(R[(R.hi==hi)&(R.lab.str[2]==sec)].eg**2).sum()**.5,k.walls/(k.g4+k['cnt']),k.tr,k.trg4+k.trcnt,k.tr/(k.trg4+k.trcnt),k.tr/k.walls,k.tr/k.walls*(1/(k.tr/fr)+1/k.walls)**.5,(k.trg4+k.trcnt)/(k.g4+k['cnt'])))
