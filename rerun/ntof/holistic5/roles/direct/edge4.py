"""edge4.py -- point 4: edge size with W, P, H free: no target alone, each target alone, all; lead / no lead; how many pulses an edge of that size adds with a target. -> edge4.csv"""
from fit3b import *
R=[]
for edge in('lead','E_nopb'):
    for src in('Fe','Cl','mix'):
        for tg in(('none',),('B4C',),('3He',),PER):
            for qn,q in(('3.6-20',slice(3,9)),('1-20',slice(0,9))):
                for m,ov in(('P,W,H free',{}),('P=1,H=1 (edge and hall only)',{0:1,1:1,2:1,4:1,5:1,6:1})):
                    nm,x,e,ch,n,O=joint('M3',edge,src,q=q,Lfree=True,targets=tg,over=ov); R.append(dict(edge=edge,src=src,t='+'.join(tg),bins=qn,fit=m,chi2=ch,ndf=n,L=x[7],eL=e[7]*max(1,(ch/n)**.5),W=x[3],eW=e[3],**{f'P_{p}':x[i] for i,p in enumerate(PER) if p in tg},**{f'H_{p}':x[4+i] for i,p in enumerate(PER) if p in tg}))
R=pd.DataFrame(R).round(2); R.to_csv('edge4.csv',index=False); pd.set_option('display.width',250); print(R[~((R.src!='Fe')&(R.fit!='P,W,H free'))].to_string())
for s in('E_none','E_3He','E_nopb'): print(s,'low, hard, 3.6-20 ms',Z[s][0][3:,:6].sum().round(1),Z[s][0][3:,8:24].sum().round(1),' 1-20',Z[s][0][:,:6].sum().round(1),Z[s][0][:,8:24].sum().round(1))
