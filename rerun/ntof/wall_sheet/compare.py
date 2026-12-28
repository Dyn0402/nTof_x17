"""compare.py [folder with the run*_*.parquet of reduce_raw.py] -- May against July 2026: how often is a wall pulse followed by a pulse in
the plastic behind the wall?  Writes results.json and figures/may_july.png.  Then: make_report.py

A wall pulse = both ends of one bar (May) or of one group of four bars (July) within 12 ns, sum of the two ends 0.7-1.6 times the MIP peak.
A hit = a pulse in the plastic behind it within 10 ns of the peak of the time difference, above 0.6 of the hydrogen step (the steep
fall of the singles spectrum that the 2.2 MeV gammas of hydrogen make, Compton edge 2.0 MeV). Accidentals: the same with six time shifts."""
import sys,os,glob,json,numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor
H=os.path.dirname(os.path.abspath(__file__)); W=sys.argv[1] if len(sys.argv)>1 else os.environ.get('WORK_DATA','/media/ucla/work')+'/claude-jobs/ce9f8b5c'
# hydrogen step of each plastic [mV as written by reduce_raw.py; the scale is arbitrary and only the ratio is used]; the high voltage differs between 224345 and 224540
STEP={223776:{'SCIN3':16.4},223758:{'SCIN3':16.4},224540:dict(A1=26.5,A2=24.5,B1=50.6,B2=36.6,C1=43.,C2=39.7,D1=31.2,D2=39.7),224345:dict(A1=9.3,A2=15.1,B2=11.9,C1=19.2,D1=10.1,D2=6.8)}
THR=(.3,.45,.6,.75,.9); SH=(0,150,-150,220,-220,290,-290)
def near(k,x):
    j=np.clip(np.searchsorted(k,x),1,len(k)-1); j=np.where(abs(k[j]-x)<abs(k[j-1]-x),j,j-1); return j,k[j]-x
def cent(d,w):
    h,e=np.histogram(d,np.arange(-w,w+1,1.)); return e[np.convolve(h,np.ones(5),'same').argmax()]+.5
def job(a):
    r,lab,wa,wb,c1,c2,ps=a; fs=sorted(glob.glob(f'{W}/run{r}_*.parquet'))
    D=pd.concat([pd.read_parquet(f,columns=['ev','det','ch','t','mV']).assign(f=i) for i,f in enumerate(fs)]); D['det']=D.det.astype(str)
    D=D[(D.t>1.2e6)&(D.t<1.99e7)]; D['k']=D.f*1e10+D.ev*1e8+D.t; D=D.sort_values('k'); s=lambda d,c,m:D[(D.det==d)&(D.ch==c)&(D.mV>m)]
    u,v=s(wa,c1,2),s(wb,c2,2); x,mu=u.k.to_numpy(),u.mV.to_numpy(); k,m=v.k.to_numpy(),v.mV.to_numpy(); j,d=near(k,x); c=cent(d[(mu>8)&(m[j]>8)],40)
    ok=abs(d-c)<12; x=x[ok]+d[ok]/2; A=mu[ok]; B=m[j[ok]]; S=A+B; best=np.zeros((len(SH),len(x)))
    for det,ch,st in ps:
        p=s(det,ch,1.5); pk,pm=p.k.to_numpy(),p.mV.to_numpy(); j,d=near(pk,x); c=cent(d[(S>15)&(pm[j]>10)&(abs(d)<60)],60)
        for i,sh in enumerate(SH): jj,dd=near(pk,x+c+sh); best[i]=np.maximum(best[i],np.where(abs(dd)<10,pm[jj]/st,0))
    q=S[best[0]>.6]; M=np.median(q[q>4])
    for _ in range(6): M=np.median(q[(q>.55*M)&(q<1.6*M)])
    g=(S>.7*M)&(S<1.6*M); la=np.log(A/B)[g]; b=best[:,g]; o=dict(run=r,lab=lab,files=len(fs),n=int(g.sum()),mip=float(M),P={},acc={})
    for t in THR: h=b>t; o['P'][t]=float(h[0].mean()-h[1:].mean()); o['acc'][t]=float(h[1:].mean())
    # position along the bar, from the ratio of the two ends, in ten equal parts of the pulses; the middle of the plastic is where the fraction peaks
    e=np.quantile(la,np.linspace(0,1,11)); h=b>.6; pr=[float(h[0,z].mean()-h[1:,z].mean()) for z in((la>=l)&(la<=u) for l,u in zip(e[:-1],e[1:]))]; o['profile']=pr
    # "middle": the mean of three neighbouring tenths, highest of the eight choices (the same rule for every bar)
    o['middle']=float(max(np.mean(pr[i:i+3]) for i in range(8))); return o
J=[(r,f'bar {b}','WALT','WALB',b,b,[('SCIN',3,STEP[r]['SCIN3'])]) for r in(223776,223758) for b in(6,8,10,14)]
for r in(224345,224540):
    for a in 'ABCD':
        ps=[('PSS'+a,c,STEP[r][a+str(c)]) for c in(1,2) if a+str(c) in STEP[r]]
        if len(ps)==2: J+=[(r,f'{a}, group {g}','WAL'+a,'WAL'+a,2*g-1,2*g,ps) for g in(2,3)]
        else: J+=[(r,f'{a}, group {3 if a=="B" else 2}','WAL'+a,'WAL'+a,*((5,6) if a=='B' else(3,4)),ps)]     # one plastic lost: only the group in front of the good one
def main():
    with ProcessPoolExecutor(6) as e: R=list(e.map(job,J))
    S={}
    for r in(223776,223758,224345,224540):
        q=[o for o in R if o['run']==r]; w=np.array([o['n'] for o in q],float); f=lambda v:(float((np.array(v)*w).sum()/w.sum()),float(np.std(v,ddof=1)))
        S[r]=dict(files=q[0]['files'],n=int(w.sum()),P={t:f([o['P'][t] for o in q]) for t in THR},middle=f([o['middle'] for o in q])); print(r,S[r])
    json.dump(dict(runs=S,bars=R),open(H+'/results.json','w'),indent=1)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10.5,'axes.spines.top':False,'axes.spines.right':False}); fig,ax=plt.subplots(1,2,figsize=(10,4.2),layout='constrained')
    C={223776:('#c0392b','16 May, empty capsule, sheet on'),223758:('#e59866','13 May, sheet on (and extra Al)'),224345:('#2471a3','9 July, no target'),224540:('#17a589','July, ³He capsule')}
    for r,(c,l) in C.items():
        for o in[o for o in R if o['run']==r]: ax[0].plot(np.arange(10)+.5,np.array(o['profile']),color=c,lw=1,alpha=.55)
        ax[0].plot([],[],color=c,label=l); p=S[r]['P']; ax[1].errorbar(THR,[p[t][0] for t in THR],[p[t][1] for t in THR],fmt='o-',color=c,label=l,capsize=2)
    ax[0].set(xlabel='position along the bar (tenths of the pulses, end to end)',ylabel='fraction with a plastic pulse behind',ylim=(0,None)); ax[1].set(xlabel='threshold of the plastic / hydrogen step',ylabel='fraction, whole bar',ylim=(0,None)); ax[0].legend(frameon=False,fontsize=9); fig.savefig(H+'/figures/may_july.png',dpi=130)
if __name__=='__main__': main()
