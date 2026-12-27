import pytimber,numpy as np
db=pytimber.LoggingDB(source="nxcals",sparkprops={"spark.driver.port":"5311","spark.ui.enabled":"false","spark.driver.memory":"2g","spark.master":"local[2]"})
for p in ('FTN.BCT%','F16.BCT%','PR.BCT%INTENS%','PR.DCAFT%','FTN%INTENSITY%','%TOF%:INTENSITY%','FT16.BCT%'):
    try: print(p,sorted(db.search(p))[:60],flush=True)
    except Exception as e: print(p,'ERR',str(e)[:300],flush=True)
for v in ('FTN.BCT.477:TOTAL_INTENSITY','FTN.BCT.468:TOTAL_INTENSITY','FTN.BCT477:AcquisitionLatest:totalIntensity','F16.BCT372.TOF:INTENSITY'):
    try: d=db.get(v,'2026-07-25 12:00:00.000','2026-07-25 12:01:00.000'); print(v,{k:(x[0][:6],x[1][:6]) for k,x in d.items()},flush=True)
    except Exception as e: print(v,'ERR',str(e)[:300],flush=True)
