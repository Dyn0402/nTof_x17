"""cross.py -- tag and probe with DREAM triggers of the whole production (match/flags3, times corrected per bunch and channel): tag = arm X wall and plastic above the edges, probe = plastic Y > 3 MeV in another arm, was wall Y hit? Accidentals: control window +100 us. -> cross_ev.parquet"""
import glob,os,numpy as np,pandas as pd,scint_cal as SC
O=[]
for f in sorted(glob.glob('../../holistic/match/flags3/run_*.parquet')):
    r=int(os.path.basename(f).split('_')[1]); c=['t_ns']+[f'{k}_{a}' for a in 'ABCD' for k in('wmv','tw','wg','pmv','tp','pb','wboth')]+[f'c_{k}_{a}' for a in 'ABCD' for k in('wmv','pmv')]
    d=pd.read_parquet(f,columns=c); d=d[d.t_ns>1.2e7]
    E={}; h={}; 
    for a in 'ABCD':
        b=d[f'pb_{a}'].to_numpy(); m=d[f'pmv_{a}'].to_numpy(); E[a]=np.where(b==1,SC.plastic_MeV(m,a+'2')[0],np.where(b==0,SC.plastic_MeV(m,a+'1')[0],0)); g=d[f'wg_{a}'].to_numpy(); ed=np.array([SC.edge(f'W{a}{i+1}') for i in range(4)]+[1e9]); h[a]=d[f'wmv_{a}'].to_numpy()/ed[g]*d[f'wboth_{a}'].to_numpy(); ep=np.array([SC.edge(a+'1'),SC.edge(a+'2'),1e9]); h['p'+a]=m/ep[b]
    for X in 'ABCD':
        t=(h[X]>1)&(h['p'+X]>1)
        for Y in 'ABCD':
            if X==Y: continue
            s=t&((E[Y]>2)|(E[Y]<0))
            if s.any(): O.append(pd.DataFrame(dict(run=r,X=X,Y=Y,t=d.t_ns.to_numpy()[s]/1e6,EY=E[Y][s],bY=d[f'pb_{Y}'].to_numpy()[s],wY=h[Y][s],gY=d[f'wg_{Y}'].to_numpy()[s],gX=d[f'wg_{X}'].to_numpy()[s],pX=h['p'+X][s],wX=h[X][s],EX=E[X][s],dp=(d[f'tp_{Y}']-d[f'tp_{X}']).to_numpy()[s],cw=d[f'c_wmv_{Y}'].to_numpy()[s],cp=d[f'c_pmv_{Y}'].to_numpy()[s])))
O=pd.concat(O); O.to_parquet('cross_ev.parquet',index=False); print(len(O)); O=O[(O.EY>3)&(O.EY<9)]
for nm,q in(('late 25-76',O[(O.t>25)&(O.t<76)&(O.run>=84)]),):
    q=q.assign(hit=q.wY>1,half=q.wY>.5,anyw=q.wY>0); print(nm); print(q.groupby(['X','Y'])[['hit','half','anyw']].agg(['mean']).assign(n=q.groupby(['X','Y']).size()).round(3).to_string())
