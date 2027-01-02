"""h3.py -- separation of the causes from the calibrated cells (a4_cells.csv; 48 cells energy x height x chamber). Main = mean of the two calibrated fits with the larger error + half their difference; each fit alone as check. -> h3.csv, by_height.csv, by_energy.csv, by_x.csv"""
import numpy as np,pandas as pd,sys; from scipy.stats import chi2 as X2
R=pd.read_csv('a4_cells.csv'); R['V']=(R.new+R.old)/2; R['e']=np.hypot(R[['e_new','e_old']].max(axis=1),(R.new-R.old)/2); R.attrs={}
BV=['wide10','wide20','half','slowplace','centred','even']
E=R[R.by=='EH'].copy(); E['const']=1.; w=1/E.e**2
for c in BV: E['p_'+c]=E.groupby(['arm','lo2'])['d_'+c].transform('mean')
def fit(g,cols,v,e):
    M=g[cols].to_numpy(float)/g[e].to_numpy()[:,None]; y=(g[v]/g[e]).to_numpy(); C=np.linalg.inv(M.T@M); p=C@M.T@y; return p,np.sqrt(np.diag(C)),((y-M@p)**2).sum(),len(y)-len(p)
O=[]
for est,(v,e) in dict(mean=('V','e'),new=('new','e_new'),old=('old','e_old')).items():
    for sel,g in(('all',E),('E>3.5',E[E.lo>=3.5])):
        for cols in [['const'],['S'],['G']]+[['p_'+c] for c in BV]+[['const','S'],['const','p_wide10'],['S','p_wide10'],['G','p_wide10'],['S','p_half'],['S','p_even']]:
            p,er,c,n=fit(g,cols,v,e); O.append(dict(est=est,cells=sel,cause='+'.join(cols),a=p[0],ea=er[0],b=p[1] if len(p)>1 else np.nan,eb=er[1] if len(p)>1 else np.nan,chi2=c,ndf=n,p=X2.sf(c,n)))
O=pd.DataFrame(O); O.to_csv('h3.csv',index=False)
pd.set_option('display.width',250); print(O.round(4).to_string())
def tab(c,key):
    L=[]
    for k,g in list(c.groupby(key))+[((*([k] if not isinstance(k,tuple) else k),),g) for k,g in []]:
        wi=1/g.e**2; L.append((*(k if isinstance(k,tuple) else (k,)),(wi*g.V).sum()/wi.sum(),wi.sum()**-.5,*[(wi*g[x]).sum()/wi.sum() for x in('new','old','S','G','Ed')],*[(wi*g['d_'+x]).sum()/wi.sum() for x in BV]))
    return pd.DataFrame(L,columns=key+['V','e','new','old','S','G','Ed']+BV)
for n,c in(('by_height','lo2'),('by_energy','lo')):
    t=pd.concat([tab(E.assign(arm='all'),[c,'arm']),tab(E,[c,'arm'])]); t.to_csv(n+'.csv',index=False); print(n); print(t.round(1).to_string(index=False))
X=R[R.by!='EH'][['arm','by','lo2','hi2','nd','ndec','V','e','new','e_new','old','e_old','chi2','ndf','bg','bias20_new','bias20_old']+['d_'+x for x in BV]]; X.to_csv('by_x.csv',index=False); print(X.round(1).to_string(index=False))
