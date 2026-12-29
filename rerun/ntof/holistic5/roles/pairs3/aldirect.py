"""aldirect.py -- the opposite pairs of one Al cascade counted DIRECTLY in sim12 (both arms real electrons), against the mixed-singles shape scaled to the same total (pairs2's method): angle and place -> aldirect.csv"""
import sys,os; HERE=os.getcwd(); P2='/media/ucla/work/ntof_pass2/holistic4/pairs2'; sys.path.insert(0,P2); sys.argv=['x','al=12']; os.chdir(P2)
import model3 as M; from model3 import *; b=sorted(f[:-6] for f in glob.glob('sim12/a12_*_n.txt')); d,n=read(b,seed=3); dj=twoarm(d); o=dj[(dj.arm1+dj.arm2).isin([1,5])].reset_index(drop=True); R={}
exec(open('model3.py').read().split('def run(R)')[0].split('def build')[0].split('"""',2)[2].split('LOOK=')[0]) if 0 else None
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): B=M.build()
mo=B['al'][0]; mo=mo[(mo.arm1+mo.arm2).isin([1,5])].reset_index(drop=True); os.chdir(HERE); L=[]; print('captures %.2e, direct opposite ordered pairs %d'%(n,len(o)))
for nm,j,rep in (('direct',o.assign(wt=1.),200),('mixed singles',mo,4)):
    m=smear(j,'cos',0.,rep=rep,names=None); w=(j.wt*j.h).to_numpy()[m.k]*m.w.to_numpy(); T=w.sum(); r=dict(kind=nm,pairs=len(j),total=T); 
    for lab,c in (('sig',m.sig),('sig 129.1-164.5',m.sig&(m.open>129.1)&(m.open<=164.5)),('sig > 164.5',m.sig&(m.open>164.5)),('ring 30-60',m.sb),('ring 30-60 100-150',m.sb&(m.open>100)&(m.open<150))): c=c.to_numpy(); r[lab]=w[c].sum()/T; r['e '+lab]=np.sqrt((np.bincount(m.k[c],w[c],minlength=len(j))**2).sum())/T
    L.append(r)
L=pd.DataFrame(L); L.to_csv('aldirect.csv',index=False); print(L.round(4).T.to_string())
