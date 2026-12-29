"""qv.py -- flash charge per 1e12 protons (HV current) against resist voltage in Ar/iso 90/10, 3He, per run group; local slopes and what remains after division by Garfield's gain."""
import pandas as pd,numpy as np,json
R='/home/dylan/PycharmProjects/nTof_x17/'
d=pd.read_csv(R+'ntof_gamma_flash/charge_configs/results/flash_charge_all_subruns.csv')
d['r']=d.run.str.extract(r'run_(\d+)')[0].astype(int); d=d[d.quality.isin(['ok','detrended'])&d.gas.str.contains('90/10')]
G=json.load(open(R+'garfield_sim/results/Ar_iC4H10_90_10_CERN_450m.json')); lg=np.polyfit(G['voltages'],np.log(G['gain_mean']),2)
if __name__=='__main__':
    print(d.groupby('r').agg(gas=('gas','first'),tgt=('target','first'),vmin=('resist_v','min'),vmax=('resist_v','max'),n=('r','size'),dv=('drift_v','nunique')).query('vmax-vmin>40').to_string())
    for lab,sel in {'41-42':d.r.isin([41,42]),'38-40':d.r.isin([38,39,40]),'55-68':d.r.between(52,68),'69+':d.r>=69}.items():
        for c in 'ABCD':
            q=d[sel&(d.det==c)&(d.drift_v>=500)]
            if len(q)<4: continue
            q=q.assign(v=(q.resist_v/10).round()*10).groupby('v').agg(q=('q_per_1e12p_nc','median'),e=('q_per_1e12p_nc','std'),n=('v','size')).reset_index()
            q['Nrel']=q.q/np.exp(np.polyval(lg,q.v)); print(lab,c,' '.join(f"{a:.0f}V:{b:.2f}(n{n})->{x*1e4:.2f}" for a,b,n,x in zip(q.v,q.q,q.n,q.Nrel)))
