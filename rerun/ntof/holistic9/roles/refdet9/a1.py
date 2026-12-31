"""a1: X-ray test with OLD errors. chi2 of chamber A/C for f<.85 and f<.70, page errors only vs new"""
import sys; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic9/close2')
from sep2 import *
from scipy.stats import chi2 as C2
g=pd.read_csv(W2+'holistic9/page5/separation.csv'); ci=lambda r,V_:r@np.linalg.inv(V_)@r; g7=pd.read_csv(HERE+'/separation2.csv')
print(g.to_string())
for a in 'AC':
    p=g[g.arm==a]; pe=np.hypot(p.data_err,p.exp_err).to_numpy(); y0,Vd0,m0,V0,q0=run(a,.85,'w0'); s0=(p.exp.to_numpy())
    # page model restricted to f<.70: use old errors scaled by sqrt of counts
    for T in (.85,.75,.70,.65):
        y,Vd,m,V,q=run(a,T,'w1'); mo=m-q['xray']; dp=np.sqrt(np.diag(Vd)); relp=(p.exp_err/p.exp).to_numpy(); eo=np.hypot(dp,relp*m)
        r=y-m; rn=y-mo; print(a,T,'old-type errors: chi2 %.1f, without any X-ray in the model %.1f | stat only %.1f | new cov %.1f p=%.2f'%((r**2/eo**2).sum(),(rn**2/eo**2).sum(),(r**2/dp**2).sum(),ci(r,Vd+V),C2.sf(ci(r,Vd+V),7)),'pull',np.round(r/np.sqrt(np.diag(Vd+V)),1),'X',q['xray'].round(1))
    # size of sim errors: raw event counts per bin
    z=P[(P.arm==a)&(P.kind=='pair')&(P.fm<.85)]; w_=[z.w[(z['sep']>=BF[i])&(z['sep']<BF[i+1])].to_numpy() for i in range(7)]; print('  sim pairs n_eff per bin',[round(x.sum()**2/(x**2).sum(),1) for x in w_],'n',[len(x) for x in w_]); print('  rel err page',(p.exp_err/p.exp).round(2).tolist(),'new',(np.sqrt(np.diag(V0))/m0).round(2).tolist())
    y1,V1,_,_,_=run(a,.85,'w1',half=0); y2,V2,_,_,_=run(a,.85,'w1',half=1); u=run(a,.85,'w1')[4]['unrel']; S=np.diag(np.diag(V1)-u**2*.01+np.diag(V2)-u**2*.01); d=y1-y2; print('  halves differ chi2 %.1f/7 p %.2f'%(ci(d,S),C2.sf(ci(d,S),7)),d.round(1))
