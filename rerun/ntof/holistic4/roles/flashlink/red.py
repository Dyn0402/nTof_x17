"""red.py <tag ...>: primary electrons in the drift gas per chamber and pulse of 8.5e12 protons, FLUKA scale (100 000 protons per run). Error: records independent (as g4/hall_ps_reduce.py).
Arms in simulation order D B A C. Multiply by 0.86 for the measured neutron flux."""
import sys,numpy as np,uproot,os
D=os.path.dirname(os.path.abspath(__file__))+'/out/'; WEV=26.; OLD=.5
def load(tag):
    out=[];H={}
    fs=[f for f in sorted(os.listdir(D)) if f==tag+'_t0.root' or (f.startswith(tag+'.') and f.endswith('_t0.root'))]
    nrec=0
    for f in fs:
        r=uproot.open(D+f); run=r['FlashRun'].arrays(library='np'); a,b,n=int(run['ps_first'][0]),int(run['ps_last'][0]),int(run['nEvents'][0]); nrec+=b-a
        e=r['FlashEvt'].arrays(['drift','driftT','ps_rec','ps_w','ps_pdg','ps_E','ps_ib','ps_fc','ps_cc'],library='np'); w=e['ps_w']*(b-a)/n*OLD/WEV
        out.append(dict(q=e['drift']*w[:,None],t=e['driftT'].sum(1)/4*w[:,None],rec=e['ps_rec'],pdg=e['ps_pdg'],E=e['ps_E'],ib=e['ps_ib'],fc=e['ps_fc'],cc=e['ps_cc']))
        for k in('hV','hVf','hTfine'):
            for i in range(4): h=r[f'{k}_{i}']; H.setdefault(k,[]).append(h.values()*(b-a)/n*OLD/WEV)
    A={k:np.concatenate([o[k] for o in out]) for k in out[0]}; T='/home/dylan/.claude/jobs/22d6414e/tmp/flashlink/'; NT=dict(slow_he=120000,r_nonefield=215504).get(tag,447081)
    if tag.startswith('ps_'): NT=nrec
    A['scale']=NT/nrec; H={k:np.array(v).reshape(-1,4,len(v[0])).sum(0)*NT/nrec for k,v in H.items()}; return A,H
def s(A,x,m=None):
    m=np.ones(len(x),bool) if m is None else m; r=np.bincount(A['rec'][m],x[m]); return x[m].sum()*A['scale'],np.sqrt((r**2).sum())*A['scale']
if __name__=='__main__':
    for tag in sys.argv[1:]:
        A,H=load(tag); m=A['q'].mean(1); n=A['pdg']==2112; f=lambda v:f'{v[0]/1e6:6.2f}+-{v[1]/1e6:4.2f}'
        print(f'{tag:12s} mean',f(s(A,m)),' DBAC',*[f(s(A,A["q"][:,i])) for i in range(4)],'| beam',f(s(A,m,A['ib']==1)),'field',f(s(A,m,A['ib']==0)))
        print(f'{"":12s} entering: n<1',f(s(A,m,n&(A['E']<1))),'n1-10',f(s(A,m,n&(A['E']>=1)&(A['E']<10))),'n10-100',f(s(A,m,n&(A['E']>=10)&(A['E']<100))),'n>100',f(s(A,m,n&(A['E']>=100))),'p',f(s(A,m,A['pdg']==2212)),'g',f(s(A,m,A['pdg']==22)))
        print(f'{"":12s} time <50,50-200,200-1000 ns,1-10,10-100,>100 us:',*[f(s(A,A['t'][:,j])) for j in range(A['t'].shape[1])])
        v=H['hV'].sum(0)[4:40]; y=(np.arange(36)-17.5); c=np.polyfit(y,v/v.mean(),1); vf=H['hVf'].sum(0)[4:40]; cf=np.polyfit(y,vf/vf.mean(),1); print(f'{"":12s} height slope per 10 cm: all {c[0]*10:+.3f}  field {cf[0]*10:+.3f}; upper half/lower half {v[18:].sum()/v[:18].sum():.2f}')
