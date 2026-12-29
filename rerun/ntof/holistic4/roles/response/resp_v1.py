"""resp.py -- the response of the eight plastic bars for every run period (role response, 29 December 2026).
  tube law:  mV = R * F(u),  u = k L / R,  F(u) = u (1 + (u/s)^p)^(-q/p)       R = 1 passive split (before 17 July 2026 17:30), R = fan-out factor after
  L = light in MeV of a 1 MeV electron; k = small-signal gain [digitiser mV/MeV] of the period.  -> curves.csv (all bars and periods, with errors), tube.csv"""
from s5 import *; G=pd.read_csv('gains.csv').set_index('bar'); W12=pd.read_csv('trk12b.csv').query('half==2').set_index('bar'); LE=1.012
PER={'none':('k_none_step','T'),'pre':('k_pre','T'),'eqfan':('k_eqfan','F'),'prod':('k_prod','F')}   # none: 9-10 July (224345-353); pre: 14-16 July 15 h (224450-466); eqfan: 17 July 19 h - 19 July 16 h (224490-503); prod: from 19 July evening
V12={p:{b:1400. for b in BARS} for p in PER}   # beta is dropped (V^beta is within errors of 1 over 1200-1450 V except D2); evaluated at the period's voltage below
V12.update(none={b:1200. for b in BARS},pre=V57,eqfan=VN[224489],prod=VP)
def mV(L,b,per='prod',dk=1.,ds=1.,path=None):
    k,pa=PER[per]; r=S.loc[b]; Rf=r.R if (path or pa)=='F' else 1.; s=r.s*ds*(V12[per][b]/1400)**r.beta; return Rf*fS(np.asarray(L,float)*G[k][b]*dk/Rf,s,r.p,r.q)
_g=np.geomspace(.01,100,8001)
def light(m,b,per='prod',**kw): return np.interp(m,mV(_g,b,per,**kw),_g)
def ab(b): return W12.a[b],W12.b[b]
if __name__=='__main__':
    EG=np.array([.5,1,2,3,4,5,6,7,8,10,12]); O=[]; SPp=pd.read_csv('../spec/plastic_new.csv').set_index('bar'); cl=pd.read_csv('muon_final.csv') if __import__('os').path.exists('muon_final.csv') else None
    for per in PER:
        for b in BARS:
            r=S.loc[b]; ek={'prod':G.e_prod[b],'pre':np.hypot(G.e_prod[b],.015),'eqfan':np.hypot(G.e_prod[b],.015),'none':np.hypot(G.e_prod[b],.03)}[per]
            m=mV(EG*LE,b,per); es=(mV(EG*LE,b,per,ds=np.exp(r.e_ls))-m)/m; x=m/(r.R if PER[per][1]=='F' else 1.)      # shape error: 1 sigma of s, plus 1 % at the tube pulse height s/2, growing linearly
            sh=.015*np.minimum(x/(r.s*.5),2.); sh=np.maximum(sh,.04*np.minimum(m/300.,1.)**2) if per=='prod' and b in('C2','D2') else sh # C2, D2: 224570 lies 4 % below the law above ~300 mV (s5.py)
            O+=[dict(per=per,bar=b,E=e,mV=v,err=np.sqrt(ek**2+a**2+c**2),compression=v/(e*LE*G[PER[per][0]][b])) for e,v,a,c in zip(EG,m,es,sh)]
    O=pd.DataFrame(O); O.to_csv('curves.csv',index=False); pd.set_option('display.width',220)
    for v in('mV','compression','err'): print(v); print(O.pivot(index=['per','bar'],columns='E',values=v).round(3 if v!='mV' else 1).to_string())
    t=S.copy(); t['s_digi_prod']=t.s*t.R; t.to_csv('tube.csv'); print(t.round(3).to_string())
