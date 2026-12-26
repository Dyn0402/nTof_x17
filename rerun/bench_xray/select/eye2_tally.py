"""eye2_tally.py -- confirmation scan, 48 random selected points of Run 2 (labels hidden), frozen cuts -> select/eye2_tally.csv"""
import pandas as pd, cuts as C
t = pd.read_csv(C.W + '/select/eye2.csv'); t['eye'] = 'point'; t.loc[13, 'eye'] = 'not shown (the event starts in the previous file of one view)'; t.loc[6, 'eye'] = 'clip'; t.loc[14, 'eye'] = 'curl'; t.loc[[27, 40], 'eye'] = 'split (muon on a dead X strip)'
t.to_csv(C.W + '/select/eye2_tally.csv'); print(t.eye.value_counts()); print(t[t.eye != 'point'][['eye', 'E', 'mu', 'strip_x', 'strip_y']])
