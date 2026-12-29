"""final.py -- soft, hydrogen and hard pulses for the three targets, with lead (E_none / E_3He) and without (E_nopb): Geant4 as is; hall part x W from the fit of soft and step; and hard pulses left when the prompt part also takes the soft scale P. 'corr' multiplies by the model corrections in corr.csv if present. -> final.csv"""
from wfit import *
CO=pd.read_csv('corr.csv').set_index(['per','win','part']).f if os.path.exists('corr.csv') else None; R=[]
for p in PERS:
    O=split(p,1.)
    for lead in('lead','no lead'):
        es=('E_3He' if p=='3He' else 'E_none') if lead=='lead' else 'E_nopb'; Q={}
        for k in('soft','step','hard'):
            u,v_=WN[k][2:]; d,v,_,_=D(p,k); e=Z[es][0][:,:,u:v_].sum((0,2)); ve=Z[es][1][:,:,u:v_].sum((0,2)); A,B=O[k][0].sum(1); vA,vB=O[k][1].sum(1)
            if CO is not None: A,B=A*CO[p,k,'prompt'],B*CO[p,k,'wandered']
            Q[k]=(d,v,e,ve,A,B,vA,vB)
        q=[Q[k] for k in('soft','step')]; res={}
        for k in('soft','step','hard'):
            d,v,e,ve,A,B,vA,vB=Q[k]; a,C,c=lsq(d-e,v+ve,np.array([A,B]),np.array([vA,vB])); res[k]=(a,np.sqrt(np.diag(C)),c)
        s1,s2=res['soft'],res['step']; W=np.average([s1[0][1],s2[0][1]],weights=[s1[1][1]**-2,s2[1][1]**-2]); P=s1[0][0]
        for k in('soft','step','hard'):
            d,v,e,ve,A,B,vA,vB=Q[k]; G=A+B+e; GW=A+W*B+e; st=np.hypot(.02*d.sum(),v.sum()**.5); eg=np.sqrt((vA+vB+ve).sum()+(.15*e.sum())**2)
            R.append(dict(per=p,edge=lead,win=k,data=d.sum(),ed=st,G4=G.sum(),ratio=d.sum()/G.sum(),er=d.sum()/G.sum()*np.hypot(st/d.sum(),eg/G.sum()),W=W,P=res[k][0][0],eP=res[k][1][0],Wown=res[k][0][1],eW=res[k][1][1],chi2=res[k][2],G4W=GW.sum(),ratioW=d.sum()/GW.sum(),miss=(d-G).sum(),missW=(d-GW).sum(),missPW=(d-e-P*A-W*B).sum(),bins=' '.join(f'{x:.2f}' for x in d/G),binsW=' '.join(f'{x:.2f}' for x in d/GW)))
R=pd.DataFrame(R); R.to_csv('final.csv',index=False); pd.set_option('display.width',300); pd.set_option('display.max_colwidth',60); print(R.round(2).to_string())
