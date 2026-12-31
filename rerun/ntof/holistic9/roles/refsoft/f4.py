from lib import *
import lib,sys
rng=np.random.default_rng(1); G=run; y={'w':Yw(.3,2),'b':Yb(1,3)}
base=[idx(HL['Li']),idx(HL['m18']),idx(HL['Mn'])]
frac=LQ[LQ<=.8].sum()/LQ.sum()
def test(sel):
    h={}; 
    A=lambda T:(idx(T,(LT[sel],LQ[sel])))
    a=A(8.8); b=A(HL['Al']); s0,b0=idx(8.8),idx(HL['Al']); out=[]
    for k in y:
        for g in(G,None):
            p,e,d,_=fit(y[k][OK],np.stack([s0-a,a,b0-b,b]+base,1)[OK],g[OK] if g is not None else None,n=6); out+= [(p[1]-p[0])/np.hypot(*e[:2]),(p[3]-p[2])/np.hypot(*e[2:4])]
    return np.array(out)
print('cols: [short,28Al] pulls for walls run, walls 1c, bars run, bars 1c'); print('real par',test(LQ<=.8).round(1),flush=True)
P=np.array([test(rng.random(len(LT))<frac) for _ in range(12)]); print('random labels, rms pull',P.std(0).round(2),P.mean(0).round(2),flush=True)
for bl in(20.,60.,300.,1800.):
    P=[]
    for s in range(8):
        lab=rng.random(int((LT[-1]-LT[0])/bl)+2)<frac; P.append(test(lab[((LT-LT[0])/bl).astype(int)]))
    P=np.array(P); print('blocks',bl,'rms pull',np.sqrt((P**2).mean(0)).round(2),flush=True)
