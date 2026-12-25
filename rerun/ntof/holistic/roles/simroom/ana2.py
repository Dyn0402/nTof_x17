"""ana2.py -- S2: true second electron per tracked triggered arm and >= 2 wall groups, per Geant4 variant, at (a) the pairs reference edges 0.285/3.2 and (b) scint's per-arm edges."""
import glob,re,numpy as np,pandas as pd
AR='DBAC'; PE=np.array([[2.81,2.20],[1.75,2.41],[3.17,2.93],[2.10,2.41]]); WE=np.array([[.31,.33,.32,.475],[.32,.29,.28,.29],[.33,.32,.32,.35],[.35,.32,.32,.34]])
D=__import__('sys').argv[1] if len(__import__('sys').argv)>1 else 'sim'
if __name__=='__main__':
    rng=np.random.default_rng(4); O=[]
    fs={}
    for f in sorted(glob.glob(D+'/s2_*.parquet')): fs.setdefault(re.match(r'.*/s2_(.+)_\d+\.parquet',f)[1],[]).append(f)
    for k,v in fs.items():
        d=pd.concat([pd.read_parquet(f).assign(file=i) for i,f in enumerate(v)],ignore_index=True); n=sum(int(open(f.replace('.parquet','_n.txt')).read()) for f in v); a=d.armID.to_numpy(); G=d[['g0','g1','g2','g3']].to_numpy(); P=d[['pL','pR']].to_numpy()
        for lab,ok in(('0.285/3.2',(G.max(1)>=.285)&(P.max(1)>=3.2)),('arm edges',(G>=WE[a]).any(1)&(P>=PE[a]).any(1))):
            q=d[ok]; GG=G[ok]; tr=q.nok>=1; N=tr.sum(); s=(q.nok>=2).sum(); n2=(GG>=.285).sum(1)>=2; one=tr&(q.nok==1); fr=lambda x,y:(100*x/y,100*np.sqrt(x)/y)
            Nt=len(q); born=q.s_ov[q.nok>=2].value_counts()
            O.append(dict(var=k,edges=lab,decays=n,trig_per_decay=Nt/n,tracked=N,second=fr(s,N)[0],e_second=fr(s,N)[1],ng2_trk=fr((n2&tr).sum(),N)[0],e_ng2=fr((n2&tr).sum(),N)[1],ng2_1trk=fr((n2&one).sum(),one.sum())[0],ng2_all=fr(n2.sum(),Nt)[0],w16=100*(GG.max(1)>.76).mean(),cfrp=100*born.get('He3Cap_CFRP',0)/max(s,1)))
    O=pd.DataFrame(O); r=O[O['var']=='base'].set_index('edges')
    for c,e in(('second','e_second'),('ng2_trk','e_ng2')):
        if len(r): O[c+'/base']=[x/r.loc[i,c] for x,i in zip(O[c],O.edges)]; O['e_'+c+'/base']=[x/r.loc[i,c]*np.hypot(y/x,r.loc[i,e]/r.loc[i,c]) if v!='base' else 0 for x,y,i,v in zip(O[c],O[e],O.edges,O['var'])]
    O.to_csv('s2_table.csv',index=False); print(O.round(3).to_string())
