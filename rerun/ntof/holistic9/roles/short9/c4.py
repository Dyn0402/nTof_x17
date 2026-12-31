"""c4.py -- limits on nuclides with other half-lives beside the short part (54 min of 116mIn), and the target dependence reachable with the full log"""
from lib import *
G=run[OK]
for lab,y in(('walls .3-2',Yw(.3,2)[OK]),('bars 1-3',Yb(1,3)[OK]),('bars .5-1',Yb(.5,1)[OK])):
    for s in((HL['Li'],14.1,HL['Al'],HL['m18'],54.3*60,HL['Mn']),(HL['Li'],8.4,HL['Al'],HL['Mg'],20.4*60,HL['Mn'])):
        X=np.stack([idx(h) for h in s],1)[OK]; p,e,d,_=fit(y,X,G,10); k=len(s); print(lab,[round(a/60,2) for a in s],p[:k].round(0),'+-',e[:k].round(0))
