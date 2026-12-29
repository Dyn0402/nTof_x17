"""resp.py -- the response of the eight plastic bars for every run period (role response, 29 December 2026).
  tube law:  mV = R * F(u),  u = k L / R,  F(u) = u (1 + (u/s)^p)^(-q/p)       R = 1 passive split (before 17 July 2026 17:30), R = fan-out factor after
  L = light in MeV of a 1 MeV electron; k = small-signal gain [digitiser mV/MeV] of the period.  -> curves.csv (all bars and periods, with errors), tube.csv"""
from s5 import *; G=pd.read_csv('gains.csv').set_index('bar'); W12=pd.read_csv('trk12b.csv').query('half==2').set_index('bar'); LE=1.012
PER={'none':('k_none_step','T'),'pre':('k_pre','T'),'jul17':('k_eq','F'),'jul18':('k_p18','F'),'jul19':('k_p19','F'),'prod':('k_prod','P'),'beamoff':('k_off','P')}   # runs: none 224345-354, pre 224450-467, jul17 224490-492, jul18 224493-505, jul19 224507-513, prod 224516 on (beam), beamoff = prod without beam (cosmics, sources)
V12={p:{b:1400. for b in BARS} for p in PER}   # beta is dropped (V^beta is within errors of 1 over 1200-1450 V except D2); evaluated at the period's voltage below
V12.update(none={b:1200. for b in BARS},pre=V57,jul17=VN[224489],jul18=VP,jul19=VP,prod=VP,beamoff=VP)   # jul18: voltages not logged; beta moves s by < 2 % for 50 V
COMMON=.025                       # energy scale common to all bars and periods (referee's judgement: step, rates and muons agree to 1-2 %)
DS=dict(C1=.10)                   # relative error of the position of the bend: 5 %, C1 10 % (two scans at equal voltage, ref4c)
RDIR=dict(A1=1.95,A2=1.85,B1=1.41,B2=1.855,C1=1.79,C2=1.78,D1=1.39,D2=1.46)   # fan-out factor read directly from the two scans at the same voltage (ref4c, c1a/c1b)
def mV(L,b,per='prod',dk=1.,ds=1.,path=None):
    k,pa=PER[per]; r=S.loc[b]; Rf=Rp(b,path or pa); s=r.s*ds*(V12[per][b]/1400)**r.beta; return Rf*fS(np.asarray(L,float)*G[k][b]*dk/Rf,s,r.p,r.q)
_g=np.geomspace(.01,100,8001)
def light(m,b,per='prod',**kw): return np.interp(m,mV(_g,b,per,**kw),_g)
def ab(b): return W12.a[b],W12.b[b]
if __name__=='__main__':
    EG=np.array([.5,1,2,3,4,5,6,7,8,10,12]); O=[]; SPp=pd.read_csv('../spec/plastic_new.csv').set_index('bar'); cl=pd.read_csv('muon_final.csv') if __import__('os').path.exists('muon_final.csv') else None
    for per in PER:
        for b in BARS:
            r=S.loc[b]; m=mV(EG*LE,b,per); ds=DS.get(b,.05); es=(mV(EG*LE,b,per,ds=1+ds)-mV(EG*LE,b,per,ds=1-ds))/2/m; ep=dict(none=.03,pre=.015,prod=0.,beamoff=G.e_off[b]).get(per); ep=max(.02,abs(np.log(G[{'jul17':'eqfan routes','jul18':'p18 routes','jul19':'p19 routes'}[per]][b]))/2) if ep is None else ep
            sh=.04*np.minimum(m/300.,1.)**2 if per in('prod','jul19','beamoff') and b in('C2','D2') else 0*m      # C2, D2: 224570 lies up to 4 % below the law above ~300 mV
            O+=[dict(per=per,bar=b,E=e,mV=v,err=np.sqrt(COMMON**2+G.e_prod[b]**2+ep**2+a**2+c**2),err_bar=np.sqrt(G.e_prod[b]**2+ep**2+a**2+c**2),compression=v/(e*LE*G[PER[per][0]][b])) for e,v,a,c in zip(EG,m,es,sh)]
    O=pd.DataFrame(O); O.to_csv('curves.csv',index=False); pd.set_option('display.width',220)
    for v in('mV','compression','err'): print(v); print(O.pivot(index=['per','bar'],columns='E',values=v).round(3 if v!='mV' else 1).to_string())
    t=S.copy(); t['s_digi_prod']=t.s*t.R; t['R_direct']=pd.Series(RDIR); t['e_R']=np.maximum((t.R/t.R_direct-1).abs(),.02); t.to_csv('tube.csv'); print(t.round(3).to_string())
