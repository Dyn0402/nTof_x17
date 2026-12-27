import pytimber,numpy as np
db=pytimber.LoggingDB(source="nxcals",sparkprops={"spark.driver.port":"5331","spark.ui.enabled":"false","spark.driver.memory":"2g","spark.master":"local[2]"})
S=set()
for p in ('PR.BCT%','PR.DC%','CPS.%INTENSITY%','F16.BCT203:%otal%','F16.BCT126:%otal%','FT16%','FTN.%BPM%','FTN%BPM%','FTN.BSF%','FTN.B%','%WCM%FTN%','FTN%WCM%','TOF%TARGET%','%NTOF%'):
    try: r=sorted(db.search(p)); r=[x for x in r if 'TRIMHIST' not in x and 'Setting' not in x]; print(p,len(r),r[:45],flush=True)
    except Exception as e: print(p,'ERR',str(e)[:200],flush=True)
for v in ('PR.BCTDC:CYCLE_INTENSITY','PR.DCBEFEJE_1.TOF:INTENSITY','PR.DCAFTTRA:INTENSITY','PR.BCT:INTENSITY','CPS.NTOF:INTENSITY','PR.DCAFTEJE_1:INTENSITY','PR.DCAFTINJ_1:INTENSITY','PR.BCTDC:Measurement:beforeExtraction','F16.BCT.126:TOTAL_INTENSITY','F16.BCT.203:TOTAL_INTENSITY','F16.BCT.212:TOTAL_INTENSITY'):
    for d in ('2021-10-20','2026-07-25'):
        try:
            x=db.get(v,d+' 12:00:00.000',d+' 12:00:40.000')
            print(v,d,{k:(len(a[0]),[str(y)[:60] for y in a[1][:8]]) for k,a in x.items()},flush=True)
        except Exception as e: print(v,d,'ERR',str(e)[:100],flush=True)
