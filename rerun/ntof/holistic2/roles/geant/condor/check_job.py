"""check_job.py <stem> -- inside every job: all decays start in the capsule wrap, late decays are kept (no cut at 1e8 ns), beta energies known"""
import sys,numpy as np,pandas as pd
e=pd.read_parquet(sys.argv[1]+'_events.parquet'); a=pd.read_parquet(sys.argv[1]+'_arms.parquet'); n=len(e); f=(e.t_decay_ms>100).mean(); x=np.exp(-100/29.14); s=(x/n)**.5
print(f'check: events {n}, births in {e.vol.value_counts().to_dict()}, decays after 100 ms {100*f:.2f} % (expected {100*x:.2f} +- {100*s:.2f}), latest {e.t_decay_ms.max():.0f} ms, events with deposits {a.event.nunique()}, beta energy known {e.beta_ke.notna().mean():.4f}')
assert (e.vol=='He3Cap_CFRP').all() and abs(f-x)<5*s and a.event.nunique()>.999*n and e.beta_ke.notna().mean()>.99
