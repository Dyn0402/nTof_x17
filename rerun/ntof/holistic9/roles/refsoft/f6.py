from lib import *
Cu=5.12*60; Mg=HL['Mg']
B={'walls .5-1.2':Yw(.5,1.2),'walls .3-2':Yw(.3,2),'walls 1.2-2':Yw(1.2,2),'bars 1-3':Yb(1,3),'bars 1.4-2':Yb(1.4,2)}
SETS={'18m,Mn':[HL['m18'],HL['Mn']],'Mg,Mn':[Mg,HL['Mn']],'Cu,Mn':[Cu,HL['Mn']],'Cu,18m,Mn':[Cu,HL['m18'],HL['Mn']],'Mg,Cu,Mn':[Mg,Cu,HL['Mn']],'25m,Mn':[1500,HL['Mn']],'12m,Mn':[720,HL['Mn']],'40m,Mn':[2400,HL['Mn']],'18m,Mn,Na':[HL['m18'],HL['Mn'],HL['Na']],'18m':[HL['m18']]}
for nm,y in B.items():
    print(nm)
    for G,gl in((run,'run'),(None,'1c')):
        for k,v in SETS.items():
            X=np.stack([idx(HL['Li']),idx(8.),idx(HL['Al'])]+[idx(a) for a in v],1)[OK]; p,e,d,_=fit(y[OK],X,G[OK] if G is not None else None); print('  %-4s %-10s dev %.0f'%(gl,k,d),'short %.0f+-%.0f 28Al %.0f+-%.0f'%(p[1],e[1],p[2],e[2]),'rest',p[3:3+len(v)].round(),'+-',e[3:3+len(v)].round())
    # free half-life of main comp
    r=[]
    for T in(1.6,1.8,2.0,2.245,2.5,2.8,3.1,3.5): X=np.stack([idx(HL['Li']),idx(8.),idx(T*60),idx(HL['m18']),idx(HL['Mn'])],1)[OK]; r.append((T,round(fit(y[OK],X,run[OK])[2],1)))
    m=min(x[1] for x in r); print('  T free:',[(a,round(b-m,1)) for a,b in r])
