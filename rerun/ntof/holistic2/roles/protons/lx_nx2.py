import pytimber,numpy as np,sys,os,datetime as D
O='/tmp/dneff_protons/nxo/'; os.makedirs(O,exist_ok=True)
db=pytimber.LoggingDB(source="nxcals",sparkprops={"spark.driver.port":"5311","spark.ui.enabled":"false","spark.driver.memory":"4g","spark.driver.maxResultSize":"3g","spark.master":"local[4]"})
V=['FTN.BCT.477:TOTAL_INTENSITY','F16.BCT372.TOF:INTENSITY','PR.DCBEFEJE_1.TOF:INTENSITY','F16.BCT.372:TOTAL_INTENSITY','FTN.BCT.468:TOTAL_INTENSITY']
def g(v,a,b,tag):
    fn=O+f"{tag}__{v.replace(':','_')}.npz"
    if os.path.exists(fn): return
    try: d=db.get(v,a,b)
    except Exception as e: print(tag,v,'ERR',str(e)[:150],flush=True); return
    if v in d and len(d[v][0]):
        y=d[v][1]
        try: y=np.asarray(y,float)
        except Exception: y=np.array([str(np.asarray(q).ravel()[:4].tolist() if hasattr(q,'__len__') and not isinstance(q,str) else q) for q in y])
        np.savez_compressed(fn,t=d[v][0],v=y); print(tag,v,len(y),np.median(y) if y.dtype.kind=='f' else list(y[:3]),flush=True)
    else: print(tag,v,'none',flush=True)
C=['FTN.BCT477:Acquisition:'+x for x in('calibrationFactorCh1','calibrationFactorCh2','calibrationFactorNowCh1','calibrationFactorNowCh2','calResultCh1','calResultCh2','calibratorVActual','inputOffsetCh1','inputOffsetCh2','descriptionCh1','descriptionCh2','measResultCh1','measResultCh2')]
for d in ('2021-09-07','2021-10-20','2022-07-10','2023-06-15','2024-06-15','2025-06-15','2026-02-15','2026-05-15','2026-07-05','2026-07-23','2026-07-27','2026-07-29','2026-08-06','2026-08-08','2026-08-09'):
    for v in C+[c.replace('FTN.BCT477','F16.BCT372') for c in C[:4]]: g(v,d+' 12:00:00.000',d+' 12:20:00.000','cal'+d)
days=['2026-07-%02d'%x for x in(1,5,9,14,18)]+['2021-07-20','2021-08-05','2021-08-20','2021-09-07','2021-09-20','2021-10-05','2021-10-20','2021-11-05','2021-11-14']+['2022-05-10','2022-07-10','2022-09-10','2022-11-10','2023-04-20','2023-06-15','2023-08-15','2023-10-15','2024-04-20','2024-06-15','2024-08-15','2024-10-15','2025-04-20','2025-06-15','2025-08-15','2025-10-15','2026-02-15','2026-03-15','2026-04-15','2026-05-15','2026-06-15']+['2012-10-10','2012-10-25','2012-11-05','2011-09-10','2010-09-10','2010-10-15','2015-09-10','2015-10-10','2016-09-10','2018-09-10']
for d in days:
    e=(D.date.fromisoformat(d)+D.timedelta(1)).isoformat()
    for v in V: g(v,d+' 00:00:00.000',e+' 00:00:00.000',d)
g(V[1],'2026-07-22 00:00:00.000','2026-08-10 16:00:00.000','camp'); g(V[2],'2026-07-22 00:00:00.000','2026-08-10 16:00:00.000','camp')
print('DONE',flush=True)
for p in ('FTN.BCT477:Setting%','FTN.BCT477:%alibration%','FTN.BCT%:Setting%'):
    try: print(p,sorted(db.search(p))[:40],flush=True)
    except Exception as e: print('ERR')
