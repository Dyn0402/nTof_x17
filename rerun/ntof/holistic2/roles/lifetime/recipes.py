"""recipes.py -- last round's fit recipes on the full sample, one ingredient at a time -> recipes.csv. Prints blinded values until UNBLINDED.txt exists."""
import main12b as m; from main12b import *
UN=os.path.exists('UNBLINDED.txt'); b=(lambda x:x) if UN else bl
raw=d.O1 if hasattr(d,'O1') else np.load('cube.npz')['O1'][:,0]; cor=d.O.copy(); rows=[]
def one(lab,E,t0,rawcos,slow_,tail_,**k):
    d.O=raw if rawcos else cor; g=get(E,t0=t0); s=slow(L) if slow_ else (0.,0.)
    if slow_ and E!=L: a,b_=pd.read_csv('const.csv').query("sample=='all' and model=='8Li'")[['slow','eslow']].iloc[0]; s=(a,b_)
    if tail_=='none':
        o=fitH(g,slow=s[0],eslow=s[1])
    else: o=fitL(g,slow=s[0],eslow=s[1],n=None if tail_=='free' else float(tail_))
    d.O=cor; rows.append(dict(recipe=lab,E=f'{E[0]}-{E[1]}',t0=t0,tau=b(o['tau']),err=o['err'],chi2=o['chi2'],ndf=o['ndf']))
A=(3.3,13.)
for t in(26.,30.,36.): one("calo: no tail, beam-off cosmics",A,t,True,False,'none')
one('yields: no tail',A,35.,True,False,'none'); one('yields: tail t^-4',A,35.,True,False,4.); one('+ tail exponent free, from 20 ms',A,20.,True,False,'free'); one('+ gain-corrected cosmics',A,20.,False,False,'free'); one('+ 8Li',A,20.,False,True,'free'); one('final sample L',L,20.,False,True,'free')
one('final, without the tail, from 35 ms',L,35.,False,True,'none')
R=pd.DataFrame(rows); R.to_csv('recipes.csv',index=False); print(R.round(3).to_string())
