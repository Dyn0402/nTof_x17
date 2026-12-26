"""digimana.py -- does the measured misfit of C (added to digitised tracks) reduce the efficiency for a second track? folded efficiencies of the donors with and without the misfit, same seeds, same donors where both exist -> digimana.csv"""
import os; os.environ['CSBASE']='x'
from b2ana import *; a='C'; sh=shares(a); sh[0]=0; sh/=sh.sum(); L={}; out=[]
for n in ('digi','digim'): L[n]=read(a,n,O+f'b2_{a}_{n}.parquet',O+f'b2_{a}_{n}_donors.parquet')
L['old']=read(a,'old',D+f'bench_{a}_digi_s1.parquet',D+f'bench_{a}_digi_donors.parquet')
real=[read(a,x,f,g) for x,f,g in [('145',D+f'bench_{a}_real_s1.parquet',D+f'bench_{a}_real_donors.parquet')]+[(x,O+f'b2_{a}_{x}.parquet',O+f'b2_{a}_{x}_donors.parquet') for x in ('run_116','run_156')]]
for rw in (0,1):
    E={n:eff(l,a,k,rw) for n,l,k in (('digi',[L['digi']],'d'),('digi+old',[L['digi'],L['old']],'d'),('digim',[L['digim']],'d'),('real',real,'r'))}
    for n,(e,Z,m,s) in E.items(): out.append(dict(reweighted=rw,sample=n,pairs=m,rescued_pct=100*s,eff=e@sh,err=(Z@sh).std(),**{f'bin{i}':e[i] for i in range(1,7)}))
    for n in ('digi','digi+old','real'): print(rw,n,'/' ,'digim' if n=='real' else '','ratio digim/this' if n!='real' else 'real/digim','%.3f ± %.3f'%((E['digim'][0]@sh/(E[n][0]@sh),((E['digim'][1]@sh)/(E[n][1]@sh)).std()) if n!='real' else (E['real'][0]@sh/(E['digim'][0]@sh),((E['real'][1]@sh)/(E['digim'][1]@sh)).std())))
X=pd.DataFrame(out); print(X.round(3).to_string()); X.to_csv(O+'digimana.csv',index=False)
