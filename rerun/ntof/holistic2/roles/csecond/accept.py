"""accept.py -- acceptance numbers for folding true second electrons (both >= 20 mm and |tan| < 0.5 in the gap, final edges) into found second tracks after the X-ray cut f < 0.85: digitised part (digi's 12B sample, by true separation at the mesh), real/digitised overlay factor (b2ana.py), 1.03 plastic-born share. -> accept.csv
Second tracks per tracked event = sum over bins of true pairs x eff_digi x factor / tracked, plus the small part from lone and near events ('other')."""
import sys; sys.path[:0]=['/media/ucla/work/ntof_pass2/holistic2/csecond']; import os; os.environ['CSBASE']='x'
import b2ana as BA; from b2ana import pd,np,B,shares,eff,read,D,O
H='/media/ucla/work/ntof_pass2/holistic/'; out=[]
for a in 'AC':
    E=pd.read_parquet(D+f'sim_events_{a}.parquet'); s=pd.read_parquet(D+f'sel_{a}.parquet',columns=['key','kind']); t=pd.read_parquet(D+f'truth_{a}.parquet').kind.value_counts(); w=t/s.kind.value_counts(); n1=(E.kind.map(w)*(E.nr>=1)).sum(); p=pd.read_parquet(H+'close/pairb_digi.parquet'); p=p[(p.arm==a)&(p.fm<.85)].drop_duplicates('key'); p['kind']=p.key.map(E.set_index('key').kind); p['wt']=p.kind.map(w).astype(float); W=p.wt.sum(); h=p[p.kind=='pair']; ntrue=t['pair']; tracked=t.sum()
    pf=h.wt.sum()/ntrue; e=np.sqrt((h.wt**2).sum())/ntrue; oth=(p[p.kind!='pair'].wt.sum())/tracked*1e5; print(a,'true pairs',ntrue,'of',tracked,'| one track found of tracked %.3f'%(n1/tracked),'| found and kept per true pair %.3f ± %.3f'%(pf,e),'| second tracks from lone and near events per 1e5 tracked %.1f'%oth,'| normalised to events with a found track: %.1f per 1e5'%(1e5*W/n1)); hh=np.histogram(h.s,B,weights=h.wt)[0]/ntrue; h2=np.sqrt(np.histogram(h.s,B,weights=h.wt**2)[0])/ntrue
    S={}; 
    for nm,f,fd,k in [('145',D+f'bench_{a}_real_s1.parquet',D+f'bench_{a}_real_donors.parquet','r')]+[(x,O+f'b2_{a}_{x}.parquet',O+f'b2_{a}_{x}_donors.parquet','r') for x in ('run_116','run_156')]+[('do',D+f'bench_{a}_digi_s1.parquet',D+f'bench_{a}_digi_donors.parquet','d'),('digi',O+f'b2_{a}_digi.parquet',O+f'b2_{a}_digi_donors.parquet','d')]:
        if os.path.exists(f): S[nm]=(read(a,nm,f,fd),k)
    er,Zr,*_=eff([S[n][0] for n in S if S[n][1]=='r'],a,'r',1); ed,Zd,*_=eff([S[n][0] for n in S if S[n][1]=='d'],a,'d',1)
    for i in range(7): out.append(dict(arm=a,sep_lo=B[i],sep_hi=B[i+1],found_kept_per_true_pair=hh[i],err=h2[i],eff_real=er[i] if i else np.nan,eff_digi=ed[i] if i else np.nan,factor=er[i]/ed[i] if i else 1.,factor_err=(Zr[:,i]/Zd[:,i]).std() if i else np.nan))
X=pd.DataFrame(out); print(X.round(3).to_string()); X.to_csv(O+'accept.csv',index=False)
