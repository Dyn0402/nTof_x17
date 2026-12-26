"""eye_tally.py -- classes given by eye (one person, labels and charge hidden, classes fixed before the first page) joined to the hidden key -> select/eye.csv"""
import numpy as np, pandas as pd, cuts as C
G = {'point': '2 3 5 7 8 9 13 15 17 19 21 23 24 25 26 29 36 37 38 40 41 42 44 45 47 48 49 50 51 55 56 57 60 61 68 71 75 76 78 80 82 84 85 87 89 90 92 93 94 97 98 99 103 104 106',
     'curl': '6 11 16 18 27 43 53 54 63 65 66 69 74 100 102', 'split': '10 86 95', 'clip': '32 39 46 58 73 77 81 83 88 91 101 105',
     'muon': '0 1 4 12 14 20 22 28 30 31 33 34 35 52 59 62 64 67 70 72 79 96 107'}
k = pd.read_csv(C.W + '/select/eye_key.csv').set_index('n'); k['eye'] = ''
for c, s in G.items(): k.loc[[int(i) for i in s.split()], 'eye'] = c
assert (k.eye != '').all(), k.index[k.eye == '']
k['edge'] = ~k.strip_y.between(32, 474); k.to_csv(C.W + '/select/eye.csv')
if __name__ == '__main__':
    k['has_mu'] = k.mu & (k.kind != 'muon'); print(pd.crosstab([k.kind, k.edge], k.eye)); print(k[k.kind != 'muon'].groupby(['has_mu', 'edge', 'eye']).size().unstack(fill_value=0))
    print(k[k.kind != 'muon'].sort_values('eye')[['eye', 'edge', 'E', 'rtp', 'rt_x', 'rt_y', 'rs_x', 'rs_y', 'cos', 'da', 'sat', 'r', 'split_x', 'split_y']].round(2).to_string())
