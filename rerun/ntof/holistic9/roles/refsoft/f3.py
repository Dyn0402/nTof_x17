from lib import *
import lib
par=LQ<=.8; qp=LQ*par
k0=OK
# parasitic share of the 28Al index at each window
r=idx(HL['Al'],'par')/idx(HL['Al']); 
print('par share of 28Al index, percentiles',np.percentile(r[OK&(last<600)],[1,10,50,90,99]).round(2))
for x in np.unique(run[OK]):
    k=OK&(run==x)&(last<600)
    if k.sum()>=40:
        X=np.stack([idx(HL['Li']),idx(8.8),idx(HL['Al']),idx(HL['m18']),idx(HL['Mn'])],1)[k]; y=Yw(.3,2)[k]; 
        o=[]
        # per run: fix Li 105, m18 172, Mn 131, const 15ish from global; fit short+Al
        o=0
        print(x,k.sum(),'par share %.2f +- %.2f'%(r[k].mean(),r[k].std()),'Al idx mean %.4f'%idx(HL['Al'])[k].mean(),end='; ')
        off=np.stack([idx(HL['Li']),idx(HL['m18']),idx(HL['Mn'])],1)[k]@np.array([105,172,131.]); 
        A=np.stack([idx(8.8),idx(HL['Al'])],1)[k]; 
        for c in(CONST:=[17.2]):
            yy=y-off-c; w=1/np.sqrt(y.mean()); C=np.linalg.inv((A*w).T@(A*w)); b=C@((A*w*w).T@yy); e=np.sqrt(np.diag(C)); print('short %.0f+-%.0f 28Al %.0f+-%.0f'%(b[0],e[0],b[1],e[1]), 'sum rate resid %.2f'%(y.mean()-c-off.mean()-(A@np.array([245,932.])).mean()))
# const level
k=OK&(run>=224680)&(run<=224687); print('late level walls',Yw(.3,2)[k].mean())
