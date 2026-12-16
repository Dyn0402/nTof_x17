"""Trace the copper of a readout card (M1, M2 or M4, Bertrand Mehl's Gerbers of 3-4 Sep 2025): which pogo pads (bottom)
are joined to which Mec8 pin (top). Same connectivity build as rerun/det7_pogo/m1_trace.py, for any card.

Usage: python card_trace.py M2   -> out/M2_pogo_to_mec8.json
Gerbers: ~/CLionProjects/MX17_Geant/design/gerbers/<card>/ (copies of EOS mx17_gerbers/gerber multi/*.7z).
"""
import collections
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'det7_pogo'))
import gerber_flash as g                     # noqa: E402
import m1_trace as t                         # noqa: E402

GERBERS = Path.home() / 'CLionProjects/MX17_Geant/design/gerbers'
CARD_LAYERS = {'M1': ['top', 'L2', 'L3', 'L4', 'L5', 'bot'],
               'M2': ['top'] + [f'L{i}' for i in range(2, 10)] + ['bot'],
               'M4': ['top'] + [f'L{i}' for i in range(2, 10)] + ['bot']}


def main(card):
    t.G = str(GERBERS / card / f'DFS3498A{card}_')
    t.LAYERS = CARD_LAYERS[card]
    items, uf = t.build()
    pogo = [(i, it) for i, it in enumerate(items) if it[0] == 'bot' and it[1] == 'F' and it[2][3][0] == 'BOXR']
    mec = [(i, it) for i, it in enumerate(items) if it[0] == 'top' and it[1] == 'F' and it[2][3][0] == 'R'
           and list(it[2][3][1][:2]) == [0.5, 2.0]]
    print(card, 'pogo pads', len(pogo), 'mec8 pads', len(mec))
    rows = sorted(set(round(it[2][1], 2) for _, it in mec))
    mec_info = {}
    for i, it in mec:
        y = round(it[2][1], 2); r = rows.index(y)
        xs = sorted(round(q[2][0], 3) for _, q in mec if round(q[2][1], 2) == y)
        mec_info[i] = dict(conn=r // 2, row=r % 2, pin=xs.index(round(it[2][0], 3)), x=it[2][0], y=y)
    root2mec = collections.defaultdict(list)
    for i in mec_info:
        root2mec[uf.f(i)].append(i)
    out = []
    for i, it in pogo:
        ms = root2mec.get(uf.f(i), [])
        out.append(dict(x=it[2][0], y=it[2][1], net=int(uf.f(i)), mec=[mec_info[m] for m in ms]))
    per_net = collections.Counter(o['net'] for o in out if o['mec'])
    print('  pogo pads on a Mec8 net', sum(1 for o in out if o['mec']), '; pads per net:',
          dict(sorted(collections.Counter(per_net.values()).items())))
    xs = np.array([o['x'] for o in out]); ys = np.array([o['y'] for o in out])
    print('  pogo x range', xs.min(), xs.max(), 'y range', ys.min(), ys.max())
    (HERE / 'out').mkdir(exist_ok=True)
    json.dump(out, open(HERE / 'out' / f'{card}_pogo_to_mec8.json', 'w'), indent=0)


if __name__ == '__main__':
    for c in sys.argv[1:] or ['M1', 'M2', 'M4']:
        main(c)
