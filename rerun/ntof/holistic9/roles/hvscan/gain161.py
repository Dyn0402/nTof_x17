from lib import *
T=pd.read_csv('eff.csv'); T=T[(T.run=='run_161')&(T.tag=='loose')&(T.ch=='A')&(T.view!='xy')]
for v in 'xy':
    for Vd in (500,600,700):
        q=T[(T['view']==v)&(T.Vd==Vd)].sort_values('Vm'); 
        for lo,hi in ((520,560),(530,570),(520,540),(545,570)):
            m=(q.Vm>=lo)&(q.Vm<=hi); 
            if m.sum()<3: continue
            x,y,s=q.Vm[m].to_numpy(float),np.log(q.q60[m]).to_numpy(),q.lq60e[m].to_numpy(); c,C=np.polyfit(x-540,y,1,w=1/s,cov='unscaled'); r=(y-np.polyval(c,x-540))/s; ya=np.log(q.a60[m]); ca=np.polyfit(x-540,ya,1)
            print(v,Vd,lo,hi,f'slope/10V {10*c[0]:.3f}+-{10*C[0,0]**.5:.3f}  q(540) {np.exp(c[1]):.0f}  chi2 {np.sum(r**2):.1f}/{m.sum()-2}  peak-strip slope {10*ca[0]:.3f}')
