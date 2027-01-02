"""p1.py -- PREDICTIONS from simulation only: change of the missing variance (mm2) if the births followed variant v while the model uses 'page'; by height, energy"""
from beamw import *
YB=dict(all=(-200,200),barrel=(-20,20),neck=(38,60)); R=[]
for a in 'ACD':
    q=load(a); s=(q.s0+q.e).to_numpy(float); w0=weight(q,VAR['page'])
    for nm,v in VAR.items():
        w=weight(q,v)
        for b,(lo,hi) in YB.items():
            k=q.yt.between(lo,hi).to_numpy(); g=lambda w,x:(lambda m:np.average((x-m)**2,weights=w))(np.average(x,weights=w)); bb=(q.bx if a!='D' else q.bz).to_numpy(float); o=dict(arm=a,var=nm,bin=b,dV_birth=g(w[k],bb[k])-g(w0[k],bb[k]),dmean=np.average(bb[k],weights=w[k])-np.average(bb[k],weights=w0[k]),sig=r68(s[k],w[k]),neff=w[k].sum()**2/(w[k]**2).sum()/3)
            # as the fit sees it: pseudo data = one half of the decays with the births of the variant, template = the other half with 'page' (both ways); minus the same for 'page'
            o['raw']=[]
            for j in(0,1):
                kd,kt=k&(q.id.to_numpy()%2==j),k&(q.id.to_numpy()%2==1-j); h=np.histogram(s[kd]-med(s[kd]),FX,weights=w[kd])[0]; x=np.repeat(FC,np.round(h/h.sum()*100000).astype(int)).astype(float); x=x+np.random.default_rng(1).uniform(-.5,.5,len(x)); o['raw'].append(fitw(x,s[kt],w0[kt],V0=(8.,))['V'])
            o['raw']=np.mean(o['raw']); o['dV_fit']=o['raw']-(R[-1]['base'][b] if nm!='page' else o['raw']); o['base']=dict(R[-1]['base'] if R and R[-1]['arm']==a else {}); 
            if nm=='page': o['base'][b]=o['raw']
            R.append(o)
R=pd.DataFrame(R).drop(columns='base'); R.to_csv('p1.csv',index=False); print(R[R.bin=='all'].round(2).to_string()); print(R[R['bin']!='all'].pivot_table(index='var',columns=['arm','bin'],values='dV_fit').round(1).to_string())
