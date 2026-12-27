import pytimber,numpy as np
db=pytimber.LoggingDB(source="nxcals",sparkprops={"spark.driver.port":"5341","spark.ui.enabled":"false","spark.driver.memory":"3g","spark.master":"local[2]"})
V=['PR.DCAFTTRA:INTENSITY','PR.DCAFTINJ_1:INTENSITY','F16.BCT.126:TOTAL_INTENSITY','F16.BCT.203:TOTAL_INTENSITY','F16.BCT.212:TOTAL_INTENSITY','F16.BCT.372:TOTAL_INTENSITY','FTN.BCT.477:TOTAL_INTENSITY','FTN.BCT.468:TOTAL_INTENSITY','CPS.TT2_FTA:INTENSITY']
D=['2021-08-12','2021-08-20','2021-08-27','2021-09-03','2021-09-06','2021-09-08','2021-09-09','2021-09-12','2021-09-13','2021-10-13','2021-10-28','2025-10-15','2026-02-15','2026-03-15','2026-04-15']
for d in D:
    for v in V:
        try:
            x=db.get(v,d+' 08:00:00.000',d+' 20:00:00.000')
            if v in x and len(x[v][0]): t,y=x[v]; y=np.asarray(y,float); np.savez_compressed('nxo/R%s__%s.npz'%(d,v.replace(':','_')),t=t,v=y); print(d,v,len(y),(y>200).sum(),flush=True)
            else: print(d,v,'none',flush=True)
        except Exception as e: print(d,v,'ERR',str(e)[:100].replace('\n',' '),flush=True)
print('DONE')
