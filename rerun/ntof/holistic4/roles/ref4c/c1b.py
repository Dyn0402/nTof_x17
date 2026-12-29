"""c1b.py -- linear gain at the digitiser of runs 17-19 July relative to 224490 (tube law inverted at ranks 300 and 130), and closure chi2 of response, law against straight line"""
from lib4c import *; import glob
d=pd.concat([pd.read_csv(f) for f in glob.glob('c1a_22*.csv')]).drop_duplicates(['run','bar']); O=[]; g=np.geomspace(.01,60,20000)
for b in BARS:
    r=TB.loc[('eqfan',b)]; q=d[d.bar==b].set_index('run'); L=lambda m:np.interp(m,law(g,b,'x'),g)
    f=lambda a:np.exp(np.mean([np.log(L(q.loc[a,m])/L(q.loc[224490,m])) for m in('m300','m130')])); O.append((b,*[f(a) for a in(224492,224493,224498,224503,224505)]))
print(pd.DataFrame(O,columns='bar 224492 224493 224498 224503 224505'.split()).round(3).to_string(index=False))
c=pd.read_csv('../response/closure_runs.csv'); c=c[c.w==1]; print(c[['bar','run','gain','chi2','ndf','chi2_linear']].round(1).to_string(index=False))
