"""sample.py -- random events for the eye scan on Run 1: 84 selected points (28 per charge range, half blind to the pairing), 24 loose ones that fail, 24 muon-only controls; order shuffled, labels hidden in eye_key.csv"""
import numpy as np, pandas as pd, cuts as C
c, p, r = C.select('A1'); rng = np.random.default_rng(7); L = []
for k, (a, b) in enumerate(((.05, .3), (.3, .65), (.65, 1.6))): q = c[c.E.between(a, b)]; L.append(q.sample(min(28, len(q)), random_state=k).assign(kind=f'E{a}-{b}'))
m = p[p.is_mu & ~p.event_id.isin(c.event_id) & p.fid].sample(24, random_state=5).assign(kind='muon'); m[['mu_strip_x', 'mu_strip_y']] = np.nan; L.append(m)
t = pd.concat(L).assign(row='A1').sample(frac=1, random_state=3).reset_index(drop=True); t.insert(0, 'n', t.index); t.drop(columns=['prof_x', 'prof_y']).to_csv(C.W + '/select/eye_key.csv', index=False)
t[['n', 'row', 'file', 'event_id', 'strip_x', 'strip_y', 'mu_strip_x', 'mu_strip_y']].to_csv(C.W + '/select/eye_list.csv', index=False); print(len(t), t.kind.value_counts().to_dict())
