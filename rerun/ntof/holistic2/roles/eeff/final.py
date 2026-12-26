"""final.py -- the efficiency of A and C per ms.  Parasitic: product of the working-channel share (eblock table1_norm.csv, mean over acquisitions) and one factor g per chamber for the extra loss, fitted to the crossing electrons (far + near tags) of 3-9 ms, the loss 1-g fading linearly from 9 to 14 ms (assumption, consistent with the points);
before 3 ms the crossing electrons themselves, combined with the model.  Dedicated: parasitic x ratio (ratio.csv).  Runs >= 84.  -> final_eff.csv"""
from lib import *; import cr3; from cr3 import *
cr3.RR=cr3.ratio(); d=pd.concat([load(40,150),load(-40,150)]); ED=np.r_[1:21,25,30,40,76.].astype(float); O=[]
AC=pd.read_csv('../eblock/table1_norm.csv')
def acc(a,c,lo,hi):
    z=AC[(AC.arm==a)&(AC.cls==c)]; w=np.clip(np.minimum(z.hi,hi)-np.maximum(z.lo,lo),0,None); return (w*z['mean']).sum()/w.sum() if w.sum()>.5*(hi-lo) else 1.
if __name__=='__main__':
    r=pd.read_csv('ratio.csv'); r=r[r.sel=='pt']
    for half in ('all','even','odd'):
        D=d if half=='all' else d[(d.si%2==1)==(half=='odd')]; X=table(D,ED); 
        for a in 'AC':
            x=X[X.probe==a]; l=x[x.lo>=30]; L=l.H.sum()/l.N.sum(); eL=np.sqrt(L*(1-L)/l.N.sum())*1.2; p=x[x.ded==0].set_index('lo'); q=x[x.ded==1].set_index('lo'); m=p[(p.index>=3)&(p.index<9)]; A=np.array([acc(a,'par',lo,lo+1) for lo in m.index]); y=m.eff/L; e=m.err/L; w=(A/e)**2; g=(y/A*w).sum()/w.sum(); eg=np.hypot(w.sum()**-.5,g*eL/L); chi=(((y-g*A)/e)**2).sum()
            print(half,a,'late',round(L,3),'g = %.3f +- %.3f chi2 %.1f/%d'%(g,eg,chi,len(m)-1),' 11-20 ms: %.3f'%((p.eff/p.err**2)[(p.index>=11)&(p.index<20)].sum()/(1/p.err**2)[(p.index>=11)&(p.index<20)].sum()/L))
            R=r[(r.half==half)&(r.arm==a)].set_index('lo')
            for lo in range(1,20):
                ac=acc(a,'par',lo,lo+1); ramp=np.clip((14-lo-.5)/5,0,1); mod=ac*(1-(1-g)*ramp); sm=np.hypot(eg*ramp+.02*(1-ramp),{1:.2,2:.08,3:.05}.get(lo,.01)); yy,ee=p.eff[lo]/L,p.err[lo]/L
                if lo<3: ep=(mod/sm**2+yy/ee**2)/(1/sm**2+1/ee**2); s=(1/sm**2+1/ee**2)**-.5; s=np.hypot(s,.5*abs(mod-yy)*(abs(mod-yy)>np.hypot(sm,ee)))
                else: ep,s=mod,sm
                s=np.hypot(s,.015+.025*ramp); rr,er=R.r[lo],R.er[lo]; er=er if er==er else .001; sr=np.hypot(er,.03 if lo<2 else .003 if lo<4 else .02*rr if lo<10 else .01); O.append(dict(half=half,arm=a,lo=lo,hi=lo+1,acc_par=ac,cross_par=yy,e_cross_par=ee,eff_par=ep,e_par=s,ratio=rr,e_ratio=er,acc_ded=acc(a,'ded',lo,lo+1),cross_ded=q.eff[lo]/L,e_cross_ded=q.err[lo]/L,eff_ded=ep*rr,e_ded=np.hypot(ep*sr,rr*s)))
    O=pd.DataFrame(O); O[O.half=='all'].drop(columns='half').to_csv('final_eff.csv',index=False); O.to_csv('final_eff_halves.csv',index=False); print(O[O.half=='all'].round(3).to_string())
    for a in 'AC':
        z=O[(O.half=='all')&(O.arm==a)&(O.lo>=6)&(O.lo<16)]; k=z.e_cross_ded>0; print(a,'check, dedicated crossing electrons against eff_ded 6-16 ms: chi2 %.1f/%d, mean ratio %.3f'%((((z.cross_ded-z.eff_ded)/z.e_cross_ded)[k]**2).sum(),k.sum(),((z.cross_ded*z.eff_ded/z.e_cross_ded**2)[k].sum()/(z.eff_ded**2/z.e_cross_ded**2)[k].sum())))
