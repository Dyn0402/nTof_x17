"""table.py -- final table: data / Geant4 for the three targets, with and without the sheet, without edge source, with it, and with it plus the lead in the lower pipe. Incomplete sets are marked. Edge source without the sheet = run with the sheet, sheet-born pulses removed (edgescale.py: 1-4 %); its P and triggers scale like the no-target run. Scale error: 5 % (SC = .95, 1.05). -> table.csv"""
import pandas as pd,numpy as np; six=['A1','A2','B2','C1','C2','D1']; V={k:(pd.read_csv(f'base_data{s}.csv'),pd.read_csv(f'base_mc{s}.csv')) for k,s in dict(c='',lo='_0.95_1',hi='_1.05_1').items()}; WANT={'none':368,'3He':219,'B4C':421}
def tot(d,key,s):
    q=d[d[key]==s]; x=q[q.bar.isin(six)]; return np.array([q.soft.sum(),q.hard.sum(),x.s3.sum(),x.p3.sum(),x.trig.sum()]),np.array([q.v_soft.sum(),q.v_hard.sum(),x.v_s3.sum(),x.v_p3.sum(),x.v_trig.sum()])
R=[]
for t in('none','B4C','3He'):
    for sh in(' sheet',''):
        d0=V['c'][1]; q=d0[d0.set==t+sh]
        if not len(q): print(t,sh or 'no sheet','no files yet'); continue
        nj=q.jobs.iloc[0]; done=sh!='' or nj>=WANT[t]
        for e in('no edge','edge, no lead','edge + lead'):
            o={}
            for k,(D,M) in V.items():
                m,v=tot(M,'set',t+sh)
                if e!='no edge':
                    a,b=tot(M,'set','edge '+('3He' if t=='3He' and 'no' not in e else 'none')+(' nolead' if 'no' in e else ' lead')); f=np.ones(5)
                    if sh=='': f=np.array([.99,.98,.98,1,1.]); s0,_=tot(M,'set','none sheet'); s1,_=tot(M,'set','none'); f[3:]=s1[3:]/s0[3:]
                    m=m+a*f; v=v+b*f*f
                d,_=tot(D,'per',t); o[k]=(d,m,v)
            d,m,v=o['c']; r=dict(target=t,sheet='yes' if sh else 'no',edge=e,jobs=nj,complete=done); rr={k:np.r_[(x[0]/x[1])[[0,1,4]],(x[0][3]/x[0][2])/(x[1][3]/x[1][2])] for k,x in o.items()}; st=np.r_[(v**.5/m)[[0,1,4]],v[3]**.5/m[3]]
            for i,n in enumerate(('soft','hard','trig','P')): r['G4_'+n]=[m[0],m[1],m[4],m[3]/m[2]][i]; r['R_'+n]=rr['c'][i]; r['st_'+n]=rr['c'][i]*st[i]; r['sc_'+n]=abs(rr['hi'][i]-rr['lo'][i])/2
            R.append(r)
R=pd.DataFrame(R); R.to_csv('table.csv',index=False); pd.set_option('display.width',260); pd.set_option('display.max_columns',40); print('DATA soft hard s3 p3 trig(6 bars)',{t:tot(V['c'][0],'per',t)[0].round(1).tolist() for t in('none','B4C','3He')}); print(R.round(3).to_string(index=False))
for t in('none','3He'):
    q=R[(R.target==t)&(R.sheet=='no')&R.complete&(R.edge=='no edge')]
    print('acceptance rule',t,'pending' if not len(q) else f"P data/P G4 = {q.R_P.iloc[0]:.2f} +- {q.st_P.iloc[0]:.2f}: {'PASS' if .85<q.R_P.iloc[0]<1.15 else 'FAIL'}")
