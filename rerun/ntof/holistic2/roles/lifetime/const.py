"""const.py -- constant under the 12B from slow activity: triggers in windows WITHOUT protons of the beam runs = cosmics (beam-off, raw gain) + A8 i8 + A16 i16 [Hz per nominal pulse]; combined with A8 from the pulse-to-pulse regression in beam windows (slow4 'both'). Times the mean index of the beam windows -> slow.csv (read by main12b.py), const.csv"""
import numpy as np,pandas as pd
z=pd.read_parquet('zero.parquet'); e=[f'e{j}' for j in range(15)]; z=z[(z[e].sum(axis=1)<=12)&np.isfinite(z.i_li8)]; R=pd.read_csv('runs.csv'); c=np.load('cube.npz'); To=c['OR'][:,1].sum()*.08; O=c['O1'][:,0].sum((0,1)); wt=R.q0*0+R.nb0+R.nb1; mi={k:np.average(R['i_'+k],weights=wt) for k in('li8','n16','al28')}; own=(R.q0+R.q1).sum()/wt.sum()*np.exp(-.045/1.21); own16=(R.q0+R.q1).sum()/wt.sum(); print('present pulse, index',round(own,3)); mi['li8']+=own; mi['n16']+=own16; print('mean index in beam windows (with the present pulse)',{k:round(v,3) for k,v in mi.items()},' in windows without protons',z.i_li8.mean().round(3),z.i_n16.mean().round(3),len(z))
S4=pd.read_csv('slow4.csv'); rows=[];out=[]
for nm,lo,hi,a,b in(('L',0,6,3.3,7.5),('H',8,13,8.5,13.0),('all',0,15,3.3,99.)):
    y=z[e[lo:hi]].sum(axis=1).to_numpy(); c0=O[lo:hi].sum()/To; ec=O[lo:hi].sum()**.5/To
    for model,X in(('8Li',z[['i_li8']].to_numpy()),('8Li + 16N',z[['i_li8','i_n16']].to_numpy())):
        X=np.c_[np.ones(len(z)),X]; b_=np.zeros(X.shape[1]); b_[0]=c0
        for _ in range(30): w=1/np.maximum(X@b_,.2); F=(X*w[:,None]).T@X*.08; g=(X*w[:,None]).T@(y-(X@b_)*.08); F[0,0]+=1/ec**2; g[0]+=(c0-b_[0])/ec**2; b_=b_+np.linalg.solve(F,g)
        C=np.linalg.inv(F); m=np.r_[0,mi['li8'],mi['n16']][:len(b_)]; s=m@b_; es=(m@C@m)**.5; d=dict(sample=nm,model=model,A8=b_[1],e8=C[1,1]**.5,A16=b_[2] if len(b_)>2 else 0,e16=C[2,2]**.5 if len(b_)>2 else 0,slow=s,eslow=es,cosmics=c0); rows.append(d)
    if nm!='all':
        q=S4[(S4.rate=='triggers '+nm)&(S4.model=='both')].iloc[0]; d=[r for r in rows if r['sample']==nm and r['model']=='8Li'][0]; w=np.array([1/d['e8']**2,1/q.e8**2]); A=(w*[d['A8'],q.A8]).sum()/w.sum(); eA=w.sum()**-.5; rows.append(dict(sample=nm,model='8Li, with beam windows',A8=A,e8=eA,slow=A*mi['li8'],eslow=eA*mi['li8'],cosmics=c0)); out.append((f'{a}-{b}',A*mi['li8'],eA*mi['li8'],A,eA))
D=pd.DataFrame(rows); D.to_csv('const.csv',index=False); print(D.round(3).to_string()); pd.DataFrame(out,columns=['E','rate','err','A8','eA8']).set_index('E').to_csv('slow.csv'); print(open('slow.csv').read())
