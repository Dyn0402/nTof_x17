"""pb.py -- how many windows without protons in the runs with lead, and what they could measure (complete log)"""
import sys; sys.argv=['x']; exec(open('/media/ucla/work/ntof_pass2/holistic3/flight/xio.py').read())
L=np.load('log.npz'); LT,LQ=L['T'],L['Q']; ll=np.log(2)
def ix(t,T): d=t-LT; k=(d>.05)&(d<40*T); return (LQ[k]*np.exp(-d[k]*ll/T)).sum()*ll/T
for r in(224470,224471,224473,224474,224457):
    n=0;I=[];A=[];tot=0
    for fl in url(r):
        a=uproot.open(XF('root://eospublic.cern.ch/'+fl))['PKUP'].arrays(['BunchNumber','PulseIntensity','psTime'],library='np'); t=a['psTime']/1e9; m=(a['PulseIntensity']<1e10)&(t>1e6); tot+=len(t); I+=[ix(x+0,8.4) for x in t[m]]; A+=[ix(x,134.7) for x in t[m]]
    I=np.array(I); N=len(I); print(r,'windows',tot,'without protons',N,'8.4 s index mean %.3f sd %.3f'%(I.mean(),I.std()) if N else '', 'error on the amplitude %.0f'%(np.sqrt(N*300*.019)/(.019*np.sqrt((I**2).sum()))) if N else '')
