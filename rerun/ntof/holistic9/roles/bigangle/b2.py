import pandas as pd,numpy as np,sys,os; sys.argv=['x','spec']; H=os.getcwd(); N6='/media/ucla/work/ntof_pass2/holistic6/neigh'; sys.path.insert(0,N6); os.chdir(N6); import nb4 as M; from nb4 import *; os.chdir(H)
j=pd.read_parquet('j_r2.parquet'); d0,n0=S.read([X3+'B2_1']); P0=M3.pool(d0,n0); print('den',P0['den'],'trg',P0['trg']); trig={a:sum(EE(a,s)*K[a,s]*CAPS[a] for s in ([2] if a=='D' else [0,1,2])) for a in 'ABCD'}; print('expected own triggers with track (8-76; D 26-76)',{a:round(v) for a,v in trig.items()})
sg=pd.read_parquet('sing.parquet',columns=['arm','good']); print('data good own tracks 26-76',sg[sg.good].arm.value_counts().to_dict())
for u,v in (('A','D'),('C','D'),('D','A'),('D','C')):
    q=j[(j.lab==u+'>'+v)&(j.tu2.abs()<.75)&(j.tv2.abs()<.75)].reset_index(drop=True); g=(q.tu2.abs()<.5)&(q.tv2.abs()<.5); r=rel(q,v)
    names=np.array(list(S.L)); rng=np.random.default_rng(1); ok={}
    for i,a in (('1',u),('2',v)):
        P=q[[f'p{c}{i}' for c in 'xyz']].to_numpy(float); z=a in 'AC'; w=P[:,2] if z else P[:,0]; T=np.stack([(P[:,0] if z else P[:,2])/w,P[:,1]/w],1); e=q['ke'+i].to_numpy(float); gg=.08*(e+.511)/(e*(e+1.022)); T=np.repeat(T,50,0); gg=np.repeat(gg,50); T=T+S.err(T,a,rng,'cos',0.)+rng.standard_t(5,size=T.shape)/1.12*gg[:,None]*(1+T**2); ok[i]=(np.abs(T).max(1)<.5).reshape(-1,50).mean(1)
    n=q.h.sum(); print(u+'>'+v,'pool <.75 %.0f in gate %.0f'%(n,q.h[g].sum()),'smeared: arm1 ok %.2f arm2 ok %.2f'%((q.h*ok['1']).sum()/n,(q.h*ok['2']).sum()/n),'both %.2f'%((q.h*ok['1']*ok['2']).sum()/n),'rel eff mean %.2f'%((q.h*r).sum()/n),'ke2 quant',np.percentile(q.ke2,[16,50,84]).round(2),'share <1 MeV %.2f'%((q.ke2<1).mean()),'expected per trigger pool*trig/(N den) %.0f'%(n*trig[u]/(9e7*P0['den'][u])))
print('REL',{a:REL[a][0].round(2).tolist() for a in REL})
