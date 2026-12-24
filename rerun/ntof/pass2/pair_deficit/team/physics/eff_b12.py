"""eff_b12.py: predicted late same-chamber fraction from the digitised 12B events, data cuts as in reco/steps_eff.py; strata weighted with their true shares."""
import json,os,sys,numpy as np,pandas as pd
sys.argv=['x']; src=open('../reco/steps_eff.py').read(); ns={}; exec(src[:src.index("for a in 'AC'")],ns); tr,ok=ns['tr'],ns['ok']
st=json.load(open('b12_strata.json')); tot=sum(st.values()); data={'A':(.43,.01),'C':(.385,.013)}
for a in 'AC':
    f=f'digi/b12_{a}.parquet'
    if not os.path.exists(f): continue
    R=pd.read_parquet(f); R['n']=[sum(ok(*t,4) for t in tr(c)) for c in R.cand]; num=den=v=0
    for k,s in st.items():
        g=R[R.file==k]; w=s/tot; p1,p2=(g.n>=1).mean(),(g.n>=2).mean(); num+=w*p2; den+=w*p1; c=(g.n>=2).sum(); v+=(w*np.sqrt(max(c,1))/len(g))**2
        print(f'{a} {k:5s} share {100*w:6.2f} %  n {len(g)}  P(>=1) {p1:.3f}  P(>=2) {p2:.4f} ({c})  contribution {100*w*p2:.3f} %')
    print(f'{a}: predicted fraction of 12B events with >= 2 tracks {100*num/den:.3f} +- {100*np.sqrt(v)/den:.3f} %,  data f_12B {data[a][0]} +- {data[a][1]} %  -> data/prediction {data[a][0]/(100*num/den):.2f}')
