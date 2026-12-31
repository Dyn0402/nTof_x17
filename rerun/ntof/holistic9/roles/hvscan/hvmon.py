import glob,pandas as pd,numpy as np
R=[]
for f in glob.glob('hv/run_*/*/hv_monitor.csv'):
    d=pd.read_csv(f); d.columns=[c.strip() for c in d.columns]; n=len(d); d=d.iloc[n//5:]; r=dict(run=f.split('/')[1],sub=f.split('/')[2],t=d.timestamp.iloc[0])
    for i,a in enumerate('ABCD'):
        for c,nm in ((f'5:{i+1}','m'),(f'9:{i}','d')):
            v=d[c+' vmon']; j=d[c+' imon']; r[f'{a}{nm}V0']=d[c+' v0'].median(); r[f'{a}{nm}V']=round(v.median(),1); r[f'{a}{nm}Vmin']=round(v.quantile(.02),1); r[f'{a}{nm}I']=round(j.median(),3); r[f'{a}{nm}Imean']=round(j.mean(),3)
    R.append(r)
R=pd.DataFrame(R).sort_values(['t']); R.to_csv('hvmon.csv',index=False); pd.set_option('display.width',300); print(R[['run','sub','t']+[f'{a}m{x}' for a in 'ABCD' for x in('V0','V','I')]].to_string(index=False)); print(R[[f'{a}d{x}' for a in 'ABCD' for x in('V','I')]].describe().round(2).to_string())
